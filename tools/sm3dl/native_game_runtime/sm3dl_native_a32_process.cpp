#include "sm3dl_native_a32_process.h"
#include "ctr_fast_libc_hle.h"
#include "ctr_thumb_interpreter.h"
#include "ctr_yaz0_hle.h"
#include "sm3dl_cpu_phase_probe.h"
#include "sm3dl_native_load_boost.h"

#include "sm3dl_native_compiled_functions.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <utility>

#include <nlohmann/json.hpp>

namespace Sm3dlNativeGame {
namespace {

constexpr uint32_t kFallbackBoundaryDetail = 0x41333248U;
// Guest stack words a dispatch fault reports (from SP up).
constexpr uint32_t kFaultStackWords = 16U;
using TimingClock = std::chrono::steady_clock;

uint64_t ElapsedNanoseconds(TimingClock::time_point start) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            TimingClock::now() - start).count());
}

#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
sm3dl::recomp::a32::ExecutionResult DispatchWholeAotProduct(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    uint32_t blockLimit,
    sm3dl::recomp::a32::BlockEntryCallback blockEntry,
    void* blockEntryUser, const uint32_t* blockEntryPcs,
    size_t blockEntryPcCount, std::optional<uint32_t> stopPc,
    bool enableManualCompiledFunctions,
    sm3dl::recomp::a32::NativeBlockCallback productMod, void* productModUser,
    uint32_t* outConsumedBlocks = nullptr) {
    using sm3dl::recomp::a32::ExecutionResult;
    using sm3dl::recomp::a32::ExitKind;
    using sm3dl::recomp::a32::FallbackReason;

    uint32_t consumedTotal = 0U;
    const auto finish = [&](ExecutionResult res) {
        if (outConsumedBlocks != nullptr) {
            *outConsumedBlocks = consumedTotal;
        }
        return res;
    };
    while (consumedTotal < blockLimit) {
        if (consumedTotal != 0U && stopPc.has_value() &&
            state.r[15] == *stopPc) {
            return finish({ExitKind::Branch, *stopPc, FallbackReason::None, 0U});
        }
        if ((state.r[15] & 1U) != 0U) {
            // Thumb code is never looked up as ARM: Run() interprets it.
            return finish({ExitKind::MissingBlock, state.r[15],
                           FallbackReason::MissingBlock, 0U});
        }

        ExecutionResult result{};
        uint32_t consumed = 0U;
        const uint32_t remaining = blockLimit - consumedTotal;
        const bool modHandled = productMod != nullptr && productMod(
            state.r[15], state, memory, &result, remaining, &consumed, productModUser);
        const bool handled = modHandled || ExecuteSm3dlCompiledFunction(
            state.r[15], state, memory, &result, remaining, &consumed,
            blockEntry, blockEntryUser, blockEntryPcs, blockEntryPcCount,
            false, enableManualCompiledFunctions, true, stopPc.value_or(0U));
        if (!handled) {
            return finish({
                ExitKind::MissingBlock,
                state.r[15],
                FallbackReason::MissingBlock,
                0x57414F54U,
            });
        }

        consumed = std::clamp(consumed, 1U, remaining);
        consumedTotal += consumed;
        if (result.kind != ExitKind::Branch &&
            result.kind != ExitKind::Fallthrough) {
            if (result.kind == ExitKind::BlockLimit) {
                result.detail = consumedTotal;
            }
            return finish(result);
        }
        state.r[15] = result.pc;
    }

    return finish({
        ExitKind::BlockLimit,
        state.r[15],
        FallbackReason::None,
        consumedTotal,
    });
}
#endif

// Thumb code (other titles have some; SM3DL has none): bit 0 of the PC marks
// it at this boundary, and ctr_thumb_interpreter.h runs it until the code goes
// back to ARM state or needs the host. Its stops become the exits translated
// code produces; an undefined instruction ends as Unsupported (a fault naming
// its address) instead of being retried.
sm3dl::recomp::a32::ExecutionResult RunThumbDispatch(
    sm3dl::recomp::a32::GuestState& state,
    sm3dl::recomp::a32::MemoryBus& memory, uint32_t blockBudget,
    uint32_t* outConsumedBlocks = nullptr) {
    using sm3dl::recomp::a32::ExitKind;
    using sm3dl::recomp::a32::FallbackReason;
    const uint32_t instructions = static_cast<uint32_t>(
        std::min<uint64_t>(uint64_t{std::max(blockBudget, 1U)} * 16U, 1U << 24U));
    const CtrThumbRunResult run = RunCtrThumb(state, memory, instructions);
    if (outConsumedBlocks != nullptr) {
        *outConsumedBlocks = std::max(1U, (run.Instructions + 15U) / 16U);
    }
    switch (run.Stop) {
    case CtrThumbStop::ArmState:
        return {ExitKind::Branch, state.r[15], FallbackReason::None, 0U};
    case CtrThumbStop::Svc:
        return {ExitKind::Svc, state.r[15], FallbackReason::None, run.Detail};
    case CtrThumbStop::MemoryFault:
        return {ExitKind::MemoryFault, state.r[15], FallbackReason::None,
                run.Detail};
    case CtrThumbStop::InstructionLimit:
        return {ExitKind::BlockLimit, state.r[15], FallbackReason::None,
                run.Instructions};
    case CtrThumbStop::Undefined:
    case CtrThumbStop::Breakpoint:
        break;
    }
    return {ExitKind::Unsupported, state.r[15], FallbackReason::Unsupported,
            run.Detail};
}

bool RangeFits(uint32_t baseAddress, size_t size) {
    return size != 0 &&
           static_cast<uint64_t>(baseAddress) + static_cast<uint64_t>(size) <=
               static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1U;
}

struct SynchronousInvokeCallbackContext {
    uint32_t ReturnAddress = 0U;
    sm3dl::recomp::a32::NativeFunctionCallback Delegate = nullptr;
    void* DelegateUser = nullptr;
};

bool StopSynchronousInvokeAtReturn(
    uint32_t pc, sm3dl::recomp::a32::GuestState& state,
    sm3dl::recomp::a32::MemoryBus& memory,
    sm3dl::recomp::a32::ExecutionResult* result, void* user) {
    auto& context =
        *static_cast<SynchronousInvokeCallbackContext*>(user);
    if (pc == context.ReturnAddress) {
        if (result == nullptr) {
            return false;
        }
        *result = {
            sm3dl::recomp::a32::ExitKind::MissingBlock,
            pc,
            sm3dl::recomp::a32::FallbackReason::None,
            0U,
        };
        return true;
    }
    return context.Delegate != nullptr &&
           context.Delegate(
               pc, state, memory, result, context.DelegateUser);
}

void SetError(std::string* error, const char* message) {
    if (error != nullptr) {
        *error = message;
    }
}

nlohmann::json EncodeGuestState(
    const sm3dl::recomp::a32::GuestState& state) {
    return {
        {"r", state.r},
        {"cpsr", state.cpsr},
        {"fpscr", state.fpscr},
        {"thread_pointer", state.thread_pointer},
        {"vfp", state.vfp},
        {"exclusive_address", state.exclusive_address},
        {"exclusive_token", state.exclusive_token},
        {"exclusive_size", state.exclusive_size},
        {"exclusive_valid", state.exclusive_valid},
    };
}

bool DecodeGuestState(const nlohmann::json& encoded,
                      sm3dl::recomp::a32::GuestState& state) {
    if (!encoded.is_object()) {
        return false;
    }
    state = {};
    state.r = encoded.at("r").get<decltype(state.r)>();
    state.cpsr = encoded.at("cpsr").get<uint32_t>();
    state.fpscr = encoded.at("fpscr").get<uint32_t>();
    state.thread_pointer = encoded.at("thread_pointer").get<uint32_t>();
    state.vfp = encoded.at("vfp").get<decltype(state.vfp)>();
    state.exclusive_address =
        encoded.at("exclusive_address").get<uint32_t>();
    state.exclusive_token =
        encoded.at("exclusive_token").get<uint64_t>();
    state.exclusive_size = encoded.at("exclusive_size").get<uint8_t>();
    state.exclusive_valid = encoded.at("exclusive_valid").get<bool>();
    return state.exclusive_size <= 8U;
}

template <typename Enum>
bool DecodeEnum(const nlohmann::json& encoded, Enum maximum, Enum& output) {
    const auto raw = encoded.get<uint32_t>();
    if (raw > static_cast<uint32_t>(maximum)) {
        return false;
    }
    output = static_cast<Enum>(raw);
    return true;
}

} // namespace

NativeA32HostResult NativeA32HostServices::HandleFallback(
    sm3dl::recomp::a32::FallbackReason reason, uint32_t pc,
    const sm3dl::recomp::a32::PackedOp& op,
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory) {
    static_cast<void>(reason);
    static_cast<void>(pc);
    static_cast<void>(op);
    static_cast<void>(state);
    static_cast<void>(memory);
    return {NativeA32HostAction::Fault, std::nullopt, 0,
            "unhandled native A32 fallback"};
}

bool NativeA32HostServices::CompleteSynchronousWait(
    uint32_t immediate, const NativeA32HostResult& waitResult,
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    NativeA32HostContext& context, std::string* error) {
    static_cast<void>(immediate);
    static_cast<void>(waitResult);
    static_cast<void>(state);
    static_cast<void>(memory);
    static_cast<void>(context);
    static_cast<void>(error);
    return false;
}

NativeA32Process::NativeA32Process(
    const sm3dl::recomp::a32::Registry& registry,
    NativeA32HostServices& hostServices)
    : mRegistry(registry), mHostServices(hostServices) {
}

bool NativeA32Process::MapRegion(const NativeA32MemoryRegionConfig& config,
                                 std::string* error) {
    if (mPrimaryThreadStatus != NativeA32ThreadStatus::Empty) {
        SetError(error, "guest regions cannot change after thread creation");
        return false;
    }
    return mMemory.MapRegion(config, error);
}

bool NativeA32Process::CreatePrimaryThread(
    const NativeA32PrimaryThreadConfig& config, std::string* error) {
    if (mPrimaryThreadStatus != NativeA32ThreadStatus::Empty) {
        SetError(error, "native A32 primary thread already exists");
        return false;
    }
    if (config.EntryAddress == 0 ||
        !mMemory.IsExecutable(config.EntryAddress, 1)) {
        SetError(error, "native A32 entrypoint is not executable");
        return false;
    }
    if (!RangeFits(config.StackBaseAddress, config.StackSize) ||
        !RangeFits(config.TlsBaseAddress, config.TlsSize)) {
        SetError(error, "native A32 stack or TLS range is invalid");
        return false;
    }

    const uint64_t stackEnd =
        static_cast<uint64_t>(config.StackBaseAddress) + config.StackSize;
    const uint64_t tlsEnd =
        static_cast<uint64_t>(config.TlsBaseAddress) + config.TlsSize;
    if (static_cast<uint64_t>(config.StackBaseAddress) < tlsEnd &&
        static_cast<uint64_t>(config.TlsBaseAddress) < stackEnd) {
        SetError(error, "native A32 stack and TLS ranges overlap");
        return false;
    }
    if (stackEnd > std::numeric_limits<uint32_t>::max()) {
        SetError(error, "native A32 stack top is not representable");
        return false;
    }

    NativeA32Memory stagedMemory = mMemory;
    std::string mapError;
    if (!stagedMemory.MapRegion({"primary_stack", config.StackBaseAddress,
                                 config.StackSize, true, false, {}},
                                &mapError) ||
        !stagedMemory.MapRegion({"primary_tls", config.TlsBaseAddress,
                                 config.TlsSize, true, false, {}},
                                &mapError)) {
        if (error != nullptr) {
            *error = mapError;
        }
        return false;
    }
    mMemory = std::move(stagedMemory);

    mPrimaryThreadState = {};
    mPrimaryThreadState.r[0] = config.Argument0;
    mPrimaryThreadState.r[13] =
        static_cast<uint32_t>(stackEnd) & ~7U;
    mPrimaryThreadState.r[15] = config.EntryAddress;
    mPrimaryThreadState.cpsr = config.InitialCpsr;
    mPrimaryThreadState.fpscr = config.InitialFpscr;
    mPrimaryThreadState.thread_pointer =
        config.ThreadPointer != 0 ? config.ThreadPointer
                                  : config.TlsBaseAddress;
    mPrimaryThreadPriority = config.Priority;
    mPrimaryThreadEntryAddress = config.EntryAddress;
    mPrimaryThreadArgument = config.Argument0;
    mTlsBaseAddress = config.TlsBaseAddress;
    mTlsSize = config.TlsSize;
    mNextTlsOffset = 0x200U;
    mPrimaryThreadStatus = NativeA32ThreadStatus::Ready;
    return true;
}

bool NativeA32Process::ResumePrimaryThread(
    std::optional<uint32_t> resumePc, std::string* error) {
    return ResumeThread(0, resumePc, error);
}

bool NativeA32Process::ResumeThread(
    uint32_t threadId, std::optional<uint32_t> resumePc,
    std::string* error) {
    auto* state = ThreadState(threadId);
    NativeA32ThreadStatus* status = nullptr;
    if (threadId == 0) {
        status = &mPrimaryThreadStatus;
    } else {
        const size_t index = static_cast<size_t>(threadId - 1U);
        if (index < mSecondaryThreads.size()) {
            status = &mSecondaryThreads[index].Status;
        }
    }
    if (state == nullptr || status == nullptr) {
        SetError(error, "native A32 thread does not exist");
        return false;
    }
    if (*status != NativeA32ThreadStatus::Waiting) {
        SetError(error, "native A32 thread is not waiting");
        return false;
    }
    if (resumePc.has_value()) {
        if (!mMemory.IsExecutable(*resumePc, 1)) {
            SetError(error, "native A32 resume PC is not executable");
            return false;
        }
        state->r[15] = *resumePc;
    }
    *status = NativeA32ThreadStatus::Ready;
    return true;
}

std::optional<uint32_t> NativeA32Process::CreateThread(
    const NativeA32ThreadConfig& config, std::string* error) {
    if (mPrimaryThreadStatus == NativeA32ThreadStatus::Empty) {
        SetError(error, "native A32 primary thread does not exist");
        return std::nullopt;
    }
    if (config.EntryAddress == 0 ||
        !mMemory.IsExecutable(config.EntryAddress, 1)) {
        SetError(error, "native A32 thread entrypoint is not executable");
        return std::nullopt;
    }
    if (config.StackTopAddress < 8U ||
        !mMemory.IsWritable(config.StackTopAddress - 8U, 8U)) {
        SetError(error, "native A32 thread stack top is not writable");
        return std::nullopt;
    }
    constexpr size_t kTlsEntrySize = 0x200U;
    if (mNextTlsOffset > mTlsSize ||
        kTlsEntrySize > mTlsSize - mNextTlsOffset) {
        // CTR allocates another page when its eight TLS slots are exhausted.
        // Keep old slots at stable addresses, including restored checkpoints.
        constexpr size_t kTlsPageSize = 0x1000U;
        const uint64_t nextPage = uint64_t(mTlsBaseAddress) + mTlsSize;
        if (mNextTlsOffset != mTlsSize || mTlsSize % kTlsPageSize != 0 ||
            nextPage + kTlsPageSize > uint64_t(UINT32_MAX) + 1 ||
            !mMemory.MapRegion({"thread_tls", static_cast<uint32_t>(nextPage),
                                kTlsPageSize, true, false, {}}, error)) {
            SetError(error, "native A32 process cannot allocate another TLS page");
            return std::nullopt;
        }
        mTlsSize += kTlsPageSize;
    }
    const uint32_t threadPointer =
        mTlsBaseAddress + static_cast<uint32_t>(mNextTlsOffset);
    if (!mMemory.Fill(threadPointer, kTlsEntrySize, 0)) {
        SetError(error, "native A32 TLS entry is not writable");
        return std::nullopt;
    }

    SecondaryThread thread;
    thread.Id = static_cast<uint32_t>(mSecondaryThreads.size()) + 1U;
    thread.Priority = config.Priority;
    thread.EntryAddress = config.EntryAddress;
    thread.Argument = config.Argument;
    thread.State.r[0] = config.Argument;
    thread.State.r[13] = config.StackTopAddress & ~7U;
    thread.State.r[15] = config.EntryAddress;
    thread.State.cpsr = config.InitialCpsr;
    thread.State.fpscr = config.InitialFpscr;
    thread.State.thread_pointer = threadPointer;
    thread.Status = NativeA32ThreadStatus::Ready;
    mNextTlsOffset += kTlsEntrySize;
    const uint32_t id = thread.Id;
    mSecondaryThreads.push_back(std::move(thread));
    return id;
}

sm3dl::recomp::a32::GuestState& NativeA32Process::CurrentThreadState() {
    if (mCurrentThreadId == 0) {
        return mPrimaryThreadState;
    }
    return mSecondaryThreads.at(mCurrentThreadId - 1U).State;
}

NativeA32ThreadStatus& NativeA32Process::CurrentThreadStatus() {
    if (mCurrentThreadId == 0) {
        return mPrimaryThreadStatus;
    }
    return mSecondaryThreads.at(mCurrentThreadId - 1U).Status;
}

bool NativeA32Process::HasReadyThread() const {
    if (mPrimaryThreadStatus == NativeA32ThreadStatus::Ready) {
        return true;
    }
    for (const auto& thread : mSecondaryThreads) {
        if (thread.Status == NativeA32ThreadStatus::Ready) {
            return true;
        }
    }
    return false;
}

bool NativeA32Process::OnlySecondaryThreadsReady() const {
    if (mPrimaryThreadStatus != NativeA32ThreadStatus::Waiting) return false;
    bool hasPeerOrBackgroundReady = false;
    for (const auto& thread : mSecondaryThreads) {
        if (thread.Status != NativeA32ThreadStatus::Ready &&
            thread.Status != NativeA32ThreadStatus::Running) {
            continue;
        }
        // Higher-priority system/interrupt threads (e.g. GSP interrupt dispatch
        // and DSP audio at priority <= primary - 2) must never be treated as
        // throttled secondary workers, whereas near-peer async asset/SZS
        // loaders (priority >= primary - 1, such as sead ResourceMgr at 47 when
        // primary is 48) are cooperatively budget-sliced.
        if (!IsSecondaryWorkerPriority(thread.Priority)) {
            return false;
        }
        hasPeerOrBackgroundReady = true;
    }
    return hasPeerOrBackgroundReady;
}

bool NativeA32Process::OnlyBackgroundThreadsReady() const {
    if (mPrimaryThreadStatus != NativeA32ThreadStatus::Waiting) return false;
    for (const auto& thread : mSecondaryThreads) {
        if ((thread.Status == NativeA32ThreadStatus::Ready ||
             thread.Status == NativeA32ThreadStatus::Running) &&
            thread.Priority <= mPrimaryThreadPriority) return false;
    }
    return true;
}

uint32_t NativeA32Process::DispatchBlockBudget(uint32_t requested) const {
    // Polling workers must not consume a foreground-sized quantum while all
    // foreground work waits on host events. Preserve their PC and resume them
    // after event delivery; this changes no guest clocks or thread priorities.
    // Pure zero-draw loading slices temporarily raise the quantum to 12,000
    // via ScopedNativeBackgroundBlockQuantum while gameplay draws keep 10,000.
    const uint32_t backgroundQuantum = NativeBackgroundBlockQuantum();
    if (OnlyBackgroundThreadsReady()) {
        return std::min(requested, backgroundQuantum);
    }
    const uint32_t secondaryQuantum = NativeSecondaryBlockQuantum();
    if (secondaryQuantum != 0U && mCurrentThreadId != 0U &&
        mCurrentThreadId - 1U < mSecondaryThreads.size() &&
        IsSecondaryWorkerPriority(mSecondaryThreads[mCurrentThreadId - 1U].Priority)) {
        return std::min(requested, secondaryQuantum);
    }
    return requested;
}

std::optional<uint32_t> NativeA32Process::NextReadyThreadId() const {
    if (!HasReadyThread()) {
        return std::nullopt;
    }
    const auto selectAmong = [&](bool skipDeferredSecondary) -> std::optional<uint32_t> {
        bool found = false;
        uint32_t selectedId = 0;
        uint32_t selectedPriority = std::numeric_limits<uint32_t>::max();
        if (mPrimaryThreadStatus == NativeA32ThreadStatus::Ready) {
            found = true;
            selectedId = 0;
            selectedPriority = mPrimaryThreadPriority;
        }
        for (const auto& thread : mSecondaryThreads) {
            if (thread.Status != NativeA32ThreadStatus::Ready) {
                continue;
            }
            if (skipDeferredSecondary && IsSecondaryWorkerPriority(thread.Priority)) {
                continue;
            }
            if (!found || thread.Priority < selectedPriority) {
                found = true;
                selectedId = thread.Id;
                selectedPriority = thread.Priority;
            }
        }
        if (!found) {
            return std::nullopt;
        }
        if (mYieldingThread == selectedId) {
            // svcSleepThread(0) of the selected thread: the next ready thread of
            // the same priority after it (by id, wrapping) runs instead. Without
            // this a thread that polls with SleepThread(0) kept a woken thread of
            // its own priority from ever running (for example, a main thread
            // polling on a loader thread of the same priority).
            const auto after = [&](uint32_t id) {
                return id - selectedId - 1U;  // 0 for the id right after selectedId
            };
            std::optional<uint32_t> next;
            const auto consider = [&](uint32_t id, NativeA32ThreadStatus status,
                                      uint32_t priority, bool isSecondary) {
                if (skipDeferredSecondary && isSecondary &&
                    IsSecondaryWorkerPriority(priority)) {
                    return;
                }
                if (id != selectedId && status == NativeA32ThreadStatus::Ready &&
                    priority == selectedPriority &&
                    (!next || after(id) < after(*next))) {
                    next = id;
                }
            };
            consider(0U, mPrimaryThreadStatus, mPrimaryThreadPriority, false);
            for (const auto& thread : mSecondaryThreads) {
                consider(thread.Id, thread.Status, thread.Priority, true);
            }
            if (next) selectedId = *next;
        }
        return selectedId;
    };
    if (mDeferSecondaryWorkers) {
        if (const auto nonDeferred = selectAmong(true)) {
            return nonDeferred;
        }
    }
    return selectAmong(false);
}

bool NativeA32Process::SelectReadyThread() {
    const auto selected = NextReadyThreadId();
    mYieldingThread.reset();
    if (!selected) {
        return false;
    }
    mCurrentThreadId = *selected;
    CurrentThreadStatus() = NativeA32ThreadStatus::Running;
    return true;
}

bool NativeA32Process::AllThreadsTerminated() const {
    if (mPrimaryThreadStatus != NativeA32ThreadStatus::Terminated) {
        return false;
    }
    for (const auto& thread : mSecondaryThreads) {
        if (thread.Status != NativeA32ThreadStatus::Terminated) {
            return false;
        }
    }
    return true;
}

sm3dl::recomp::a32::ExecutionResult NativeA32Process::DispatchFallback(
    sm3dl::recomp::a32::FallbackReason reason, uint32_t pc,
    const sm3dl::recomp::a32::PackedOp& op,
    sm3dl::recomp::a32::GuestState& state,
    sm3dl::recomp::a32::MemoryBus& memory, void* user) {
    auto* process = static_cast<NativeA32Process*>(user);
    if (process == nullptr) {
        return {sm3dl::recomp::a32::ExitKind::Fallback, pc, reason, op.raw};
    }
    if (reason == sm3dl::recomp::a32::FallbackReason::MissingBlock &&
        (pc & 1U) != 0U) {
        // Thumb code: Run() interprets it.
        return {sm3dl::recomp::a32::ExitKind::MissingBlock, pc, reason, 0U};
    }
    auto& nativeMemory = static_cast<NativeA32Memory&>(memory);

    const auto hostStart = process->mTimingEnabled
                               ? TimingClock::now()
                               : TimingClock::time_point{};
    NativeA32HostResult hostResult = process->mHostServices.HandleFallback(
        reason, pc, op, state, nativeMemory);
    if (process->mTimingEnabled) {
        ++process->mTimingStats.FallbackCalls;
        process->mTimingStats.FallbackNanoseconds +=
            ElapsedNanoseconds(hostStart);
    }
    if (hostResult.Action == NativeA32HostAction::Resume) {
        if (reason == sm3dl::recomp::a32::FallbackReason::MissingBlock &&
            !hostResult.ResumePc.has_value()) {
            hostResult.Action = NativeA32HostAction::Fault;
            hostResult.Error = "missing-block fallback supplied no resume PC";
        } else {
            const uint32_t resumePc =
                hostResult.ResumePc.value_or(pc + 4U);
            return {sm3dl::recomp::a32::ExitKind::Fallthrough, resumePc,
                    sm3dl::recomp::a32::FallbackReason::None,
                    hostResult.Detail};
        }
    }

    process->mPendingFallback.Active = true;
    process->mPendingFallback.Result = std::move(hostResult);
    process->mPendingFallback.Exit = {
        sm3dl::recomp::a32::ExitKind::Wait, pc, reason,
        kFallbackBoundaryDetail};
    return process->mPendingFallback.Exit;
}

NativeA32ProcessRunResult NativeA32Process::Fault(
    const sm3dl::recomp::a32::ExecutionResult& exit,
    uint32_t hostTransitions, std::string error) {
    CurrentThreadStatus() = NativeA32ThreadStatus::Faulted;
    return {NativeA32ProcessRunKind::Faulted, exit, hostTransitions,
            std::move(error)};
}

NativeA32ProcessRunResult NativeA32Process::ApplyHostResult(
    NativeA32HostResult hostResult,
    const sm3dl::recomp::a32::ExecutionResult& exit,
    uint32_t defaultResumePc, uint32_t hostTransitions) {
    const uint32_t resumePc = hostResult.ResumePc.value_or(defaultResumePc);
    auto& state = CurrentThreadState();
    auto& status = CurrentThreadStatus();
    switch (hostResult.Action) {
    case NativeA32HostAction::Resume:
        state.r[15] = resumePc;
        status = NativeA32ThreadStatus::Ready;
        return {NativeA32ProcessRunKind::Yielded, exit, hostTransitions, {}};
    case NativeA32HostAction::Wait:
        state.r[15] = resumePc;
        status = NativeA32ThreadStatus::Waiting;
        return {NativeA32ProcessRunKind::Waiting, exit, hostTransitions, {}};
    case NativeA32HostAction::Terminate:
        state.r[15] = resumePc;
        status = NativeA32ThreadStatus::Terminated;
        return {NativeA32ProcessRunKind::Terminated, exit, hostTransitions, {}};
    case NativeA32HostAction::Fault:
        return Fault(exit, hostTransitions,
                     hostResult.Error.empty()
                         ? "native A32 host service failed"
                         : std::move(hostResult.Error));
    }
    return Fault(exit, hostTransitions, "invalid native A32 host action");
}

NativeA32ProcessRunResult NativeA32Process::Run(
    uint32_t blockLimitPerDispatch, uint32_t maxHostTransitions,
    const std::chrono::steady_clock::time_point* wallDeadline,
    bool yieldOnBackgroundOnly) {
    CpuPhaseProbe::Scope cpuRun(CpuPhaseProbe::Phase::GuestScheduler);
    if (mTimingEnabled) {
        ++mTimingStats.ProcessRunCalls;
    }
    if (mPrimaryThreadStatus == NativeA32ThreadStatus::Empty) {
        return Fault({}, 0, "native A32 primary thread does not exist");
    }
    if (mPrimaryThreadStatus == NativeA32ThreadStatus::Faulted) {
        return {NativeA32ProcessRunKind::Faulted, {}, 0,
                "native A32 primary thread is faulted"};
    }
    if (blockLimitPerDispatch == 0 || maxHostTransitions == 0) {
        return Fault({}, 0, "native A32 run limits must be nonzero");
    }
    if (AllThreadsTerminated()) {
        return {NativeA32ProcessRunKind::Terminated, {}, 0, {}};
    }
    if (!SelectReadyThread()) {
        return {NativeA32ProcessRunKind::Waiting, {}, 0, {}};
    }
    if (wallDeadline != nullptr &&
        std::chrono::steady_clock::now() >= *wallDeadline) {
        CurrentThreadStatus() = NativeA32ThreadStatus::Ready;
        return {NativeA32ProcessRunKind::Yielded, {}, 0U, {}};
    }
    const bool shouldYieldOnBackgroundOnly = yieldOnBackgroundOnly;
    uint32_t cumulativeBlocks = 0U;
    uint32_t transitionsSinceClockCheck = 0U;
    for (uint32_t transitions = 0; transitions < maxHostTransitions;
         ++transitions) {
        if (mDeferSecondaryWorkers && OnlySecondaryThreadsReady()) {
            CurrentThreadStatus() = NativeA32ThreadStatus::Ready;
            return {NativeA32ProcessRunKind::Yielded, {}, transitions, {}};
        }
        mPendingFallback = {};
        auto& state = CurrentThreadState();
        const uint32_t effectiveBlockLimit =
            (wallDeadline != nullptr && cumulativeBlocks < blockLimitPerDispatch)
                ? (blockLimitPerDispatch - cumulativeBlocks)
                : blockLimitPerDispatch;
        const uint32_t dispatchBudget = DispatchBlockBudget(effectiveBlockLimit);
        const bool timed =
            mTimingEnabled || mThreadTimingEnabled || mGuestSpikeProfileEnabled;
        const uint32_t dispatchThreadId = mCurrentThreadId;
        const bool isSecondaryWorker =
            dispatchThreadId != 0U &&
            (dispatchThreadId - 1U) < mSecondaryThreads.size() &&
            IsSecondaryWorkerPriority(mSecondaryThreads[dispatchThreadId - 1U].Priority);
        ScopedNativeCurrentThreadSecondary secondaryThreadScope(isSecondaryWorker);
        const uint32_t dispatchEntryPc = state.r[15];
        const auto dispatchStart = timed ? TimingClock::now()
                                         : TimingClock::time_point{};
        CpuPhaseProbe::Scope cpuDispatch(CpuPhaseProbe::Phase::Aot);
        const bool thumb = (state.r[15] & 1U) != 0U;
        uint32_t dispatchConsumed = 0U;
        const auto exit = thumb
            ? RunThumbDispatch(state, mMemory, dispatchBudget,
                               wallDeadline != nullptr ? &dispatchConsumed : nullptr)
            :
#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
            DispatchWholeAotProduct(
                state, mMemory, dispatchBudget,
                mBlockEntryCallback, mBlockEntryUser,
                mBlockEntryFilterPcs.data(), mBlockEntryFilterPcs.size(), std::nullopt,
                mManualCompiledFunctions,
                mNativeBlockCallback, mNativeBlockUser,
                wallDeadline != nullptr ? &dispatchConsumed : nullptr);
#else
            sm3dl::recomp::a32::Dispatch(
            mRegistry, state.r[15], state, mMemory,
            &NativeA32Process::DispatchFallback, this,
            dispatchBudget, mBlockEntryCallback, mBlockEntryUser,
            mBlockEntryFilterPcs.data(), mBlockEntryFilterPcs.size(),
            mNativeFunctionCallback, mNativeFunctionUser,
            mNativeFunctionPcs.data(), mNativeFunctionPcs.size(),
            mNativeBlockCallback, mNativeBlockUser);
#endif
        cpuDispatch.Stop();
        if (wallDeadline != nullptr) {
#if !defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
            if (!thumb) {
                dispatchConsumed =
                    (exit.kind == sm3dl::recomp::a32::ExitKind::BlockLimit)
                        ? dispatchBudget
                        : 1U;
            }
#endif
            const uint32_t headroom =
                blockLimitPerDispatch > cumulativeBlocks
                    ? (blockLimitPerDispatch - cumulativeBlocks)
                    : 0U;
            cumulativeBlocks += std::min(dispatchConsumed, headroom);
            ++transitionsSinceClockCheck;
        }
        const auto wallDeadlineOrBudgetReached = [&]() noexcept -> bool {
            if (wallDeadline == nullptr) {
                return false;
            }
            if (cumulativeBlocks >= blockLimitPerDispatch) {
                return true;
            }
            if (transitionsSinceClockCheck >= 4U || dispatchConsumed >= 1024U ||
                OnlyBackgroundThreadsReady()) {
                transitionsSinceClockCheck = 0U;
                return std::chrono::steady_clock::now() >= *wallDeadline;
            }
            return false;
        };
        const auto shouldYieldAfterTransition = [&]() noexcept -> bool {
            return (shouldYieldOnBackgroundOnly && OnlyBackgroundThreadsReady()) ||
                   wallDeadlineOrBudgetReached();
        };
        if (timed) {
            const uint64_t nanoseconds = ElapsedNanoseconds(dispatchStart);
            if (mThreadTimingEnabled) AddThreadTime(dispatchThreadId, nanoseconds);
            if (mGuestSpikeProfileEnabled &&
                nanoseconds > mGuestSpikeProfile.MaxAotNanoseconds) {
                mGuestSpikeProfile.MaxAotNanoseconds = nanoseconds;
                mGuestSpikeProfile.MaxAotEntryPc = dispatchEntryPc;
                mGuestSpikeProfile.MaxAotExitPc = exit.pc;
                mGuestSpikeProfile.MaxAotThreadEntryPc =
                    ThreadEntryAddress(dispatchThreadId).value_or(0U);
            }
            if (mTimingEnabled) {
                ++mTimingStats.DispatchCalls;
                mTimingStats.DispatchNanoseconds += nanoseconds;
            }
        }

        if (mPendingFallback.Active) {
            const uint32_t defaultResumePc =
                mPendingFallback.Result.ResumePc.value_or(exit.pc);
            auto result = ApplyHostResult(std::move(mPendingFallback.Result),
                                          exit, defaultResumePc,
                                          transitions + 1U);
            if (result.Kind != NativeA32ProcessRunKind::Yielded) {
                if ((result.Kind == NativeA32ProcessRunKind::Waiting ||
                     result.Kind == NativeA32ProcessRunKind::Terminated) &&
                    SelectReadyThread()) {
                    if (shouldYieldAfterTransition()) {
                        CurrentThreadStatus() = NativeA32ThreadStatus::Ready;
                        return {NativeA32ProcessRunKind::Yielded, exit,
                                transitions + 1U, {}};
                    }
                    continue;
                }
                if (AllThreadsTerminated()) {
                    result.Kind = NativeA32ProcessRunKind::Terminated;
                } else if (result.Kind == NativeA32ProcessRunKind::Terminated) {
                    // One thread ended (ExitThread) while every other one
                    // waits: the process waits, it has not ended. (Seen with
                    // SM3DL's loader thread at a level load under 60 fps
                    // pacing: the run stopped as if the game had exited.)
                    result.Kind = NativeA32ProcessRunKind::Waiting;
                }
                return result;
            }
            SelectReadyThread();
            if (shouldYieldAfterTransition()) {
                CurrentThreadStatus() = NativeA32ThreadStatus::Ready;
                return {NativeA32ProcessRunKind::Yielded, exit,
                        transitions + 1U, {}};
            }
            continue;
        }

        // Between ARM and Thumb state: the next iteration runs the other
        // side (ARM dispatch stops at an odd PC; Thumb returns to ARM with a
        // branch).
        if ((thumb && exit.kind == sm3dl::recomp::a32::ExitKind::Branch) ||
            (!thumb && exit.kind == sm3dl::recomp::a32::ExitKind::MissingBlock &&
             (exit.pc & 1U) != 0U)) {
            state.r[15] = exit.pc;
            if (wallDeadlineOrBudgetReached()) {
                CurrentThreadStatus() = NativeA32ThreadStatus::Ready;
                return {NativeA32ProcessRunKind::Yielded, exit,
                        transitions + 1U, {}};
            }
            continue;
        }

        if (exit.kind == sm3dl::recomp::a32::ExitKind::Svc) {
            NativeA32HostContext context{*this, mCurrentThreadId, true};
            const auto svcStart = timed ? TimingClock::now()
                                        : TimingClock::time_point{};
            CpuPhaseProbe::Scope cpuSvc(CpuPhaseProbe::Phase::Svc);
            auto hostResult =
                mHostServices.HandleSvc(exit.detail, state, mMemory, context);
            cpuSvc.Stop();
            const uint64_t svcNanoseconds =
                timed ? ElapsedNanoseconds(svcStart) : 0U;
            if (mThreadTimingEnabled) AddThreadTime(dispatchThreadId, svcNanoseconds);
            if (mGuestSpikeProfileEnabled &&
                svcNanoseconds > mGuestSpikeProfile.MaxSvcNanoseconds) {
                mGuestSpikeProfile.MaxSvcNanoseconds = svcNanoseconds;
                mGuestSpikeProfile.MaxSvcImmediate = exit.detail;
                mGuestSpikeProfile.MaxSvcPc = exit.pc;
            }
            if (mTimingEnabled) {
                ++mTimingStats.SvcCalls;
                const uint64_t nanoseconds = svcNanoseconds;
                mTimingStats.SvcNanoseconds += nanoseconds;
                if (exit.detail < mTimingStats.SvcCallsByImmediate.size()) {
                    ++mTimingStats.SvcCallsByImmediate[exit.detail];
                    mTimingStats.SvcNanosecondsByImmediate[exit.detail] +=
                        nanoseconds;
                }
            }
            // The instruction after the SVC (2 bytes later in Thumb state).
            auto result = ApplyHostResult(
                std::move(hostResult), exit,
                (exit.pc & 1U) != 0U ? exit.pc + 2U : exit.pc + 4U,
                transitions + 1U);
            if (result.Kind != NativeA32ProcessRunKind::Yielded) {
                if ((result.Kind == NativeA32ProcessRunKind::Waiting ||
                     result.Kind == NativeA32ProcessRunKind::Terminated) &&
                    SelectReadyThread()) {
                    if (shouldYieldAfterTransition()) {
                        CurrentThreadStatus() = NativeA32ThreadStatus::Ready;
                        return {NativeA32ProcessRunKind::Yielded, exit,
                                transitions + 1U, {}};
                    }
                    continue;
                }
                if (AllThreadsTerminated()) {
                    result.Kind = NativeA32ProcessRunKind::Terminated;
                } else if (result.Kind == NativeA32ProcessRunKind::Terminated) {
                    // One thread ended (ExitThread) while every other one
                    // waits: the process waits, it has not ended. (Seen with
                    // SM3DL's loader thread at a level load under 60 fps
                    // pacing: the run stopped as if the game had exited.)
                    result.Kind = NativeA32ProcessRunKind::Waiting;
                }
                return result;
            }
            if (mHostAttention != nullptr &&
                mHostAttention->load(std::memory_order_acquire)) {
                // The thread is ready (ApplyHostResult): the caller looks at
                // what the host has and calls Run again.
                return result;
            }
            SelectReadyThread();
            if (shouldYieldAfterTransition()) {
                CurrentThreadStatus() = NativeA32ThreadStatus::Ready;
                return {NativeA32ProcessRunKind::Yielded, exit,
                        transitions + 1U, {}};
            }
            continue;
        }
        if (exit.kind == sm3dl::recomp::a32::ExitKind::BlockLimit) {
            CurrentThreadStatus() = NativeA32ThreadStatus::Ready;
            return {NativeA32ProcessRunKind::Yielded, exit, transitions, {}};
        }
        if (exit.kind == sm3dl::recomp::a32::ExitKind::Wait) {
            CurrentThreadStatus() = NativeA32ThreadStatus::Waiting;
            if (SelectReadyThread()) {
                if (shouldYieldAfterTransition()) {
                    CurrentThreadStatus() = NativeA32ThreadStatus::Ready;
                    return {NativeA32ProcessRunKind::Yielded, exit,
                            transitions + 1U, {}};
                }
                continue;
            }
            return {NativeA32ProcessRunKind::Waiting, exit, transitions, {}};
        }
        return Fault(
            exit, transitions,
            "native A32 dispatch exited unexpectedly: kind=" +
                std::to_string(static_cast<uint32_t>(exit.kind)) +
                " pc=0x" + [&] {
                    char encoded[9]{};
                    std::snprintf(encoded, sizeof(encoded), "%08X", exit.pc);
                    return std::string(encoded);
                }() +
                " detail=" + std::to_string(exit.detail) + [&] {
                    // The thread's registers at the fault: without them the pc
                    // says only where, not with which object. The words at the
                    // top of its stack follow: a function that pushed LR names
                    // its caller there, which finds callers that no static
                    // reference shows (a computed Thumb function pointer).
                    const auto& guest = CurrentThreadState();
                    std::string registers = " thread=" + std::to_string(mCurrentThreadId);
                    for (size_t index = 0; index < 16U; ++index) {
                        char encoded[24]{};
                        std::snprintf(encoded, sizeof(encoded), " r%zu=%08X", index, guest.r[index]);
                        registers += encoded;
                    }
                    registers += " stack=";
                    for (uint32_t index = 0; index < kFaultStackWords; ++index) {
                        uint32_t word = 0;
                        if (!mMemory.Read32(guest.r[13] + index * 4U, &word)) break;
                        char encoded[12]{};
                        std::snprintf(encoded, sizeof(encoded), index == 0U ? "%08X" : ",%08X", word);
                        registers += encoded;
                    }
                    return registers;
                }());
    }

    CurrentThreadStatus() = NativeA32ThreadStatus::Ready;
    return {NativeA32ProcessRunKind::Yielded,
            {sm3dl::recomp::a32::ExitKind::BlockLimit,
             CurrentThreadState().r[15],
             sm3dl::recomp::a32::FallbackReason::None,
             maxHostTransitions},
            maxHostTransitions, {}};
}

bool NativeA32Process::InvokeFunction(
    uint32_t entryAddress, std::span<const uint32_t> arguments,
    uint32_t returnAddress, std::string* error,
    uint32_t blockLimitPerDispatch, uint32_t maxHostTransitions) {
    return InvokeFunctionWithResult(
        entryAddress, arguments, returnAddress, nullptr, error,
        blockLimitPerDispatch, maxHostTransitions);
}

bool NativeA32Process::InvokeFunctionWithResult(
    uint32_t entryAddress, std::span<const uint32_t> arguments,
    uint32_t returnAddress, uint32_t* returnValue, std::string* error,
    uint32_t blockLimitPerDispatch, uint32_t maxHostTransitions) {
    if (arguments.size() > 4U) {
        SetError(error, "native A32 function accepts at most four arguments");
        return false;
    }
    auto state = mPrimaryThreadState;
    for (size_t index = 0; index < arguments.size(); ++index) {
        state.r[index] = arguments[index];
    }
    if (!InvokeFunctionWithState(
            entryAddress, state, returnAddress, error,
            blockLimitPerDispatch, maxHostTransitions)) {
        return false;
    }
    if (returnValue != nullptr) {
        *returnValue = state.r[0];
    }
    return true;
}

bool NativeA32Process::InvokeFunctionWithState(
    uint32_t entryAddress, sm3dl::recomp::a32::GuestState& state,
    uint32_t returnAddress, std::string* error,
    uint32_t blockLimitPerDispatch, uint32_t maxHostTransitions) {
    CpuPhaseProbe::Scope cpuInvoke(CpuPhaseProbe::Phase::GuestScheduler);
    if (!mMemory.IsExecutable(entryAddress, 1U)) {
        SetError(error, "native A32 function entry is not executable");
        return false;
    }
    if (blockLimitPerDispatch == 0U || maxHostTransitions == 0U) {
        SetError(error, "native A32 function limits must be nonzero");
        return false;
    }

    state.r[14] = returnAddress;
    state.r[15] = entryAddress;

    SynchronousInvokeCallbackContext invokeCallback{
        returnAddress,
        mNativeFunctionCallback,
        mNativeFunctionUser,
    };
    auto invokeCallbackPcs = mNativeFunctionPcs;
    if (mNativeFunctionCallback == nullptr ||
        !mNativeFunctionPcs.empty()) {
        invokeCallbackPcs.push_back(returnAddress);
        std::sort(invokeCallbackPcs.begin(), invokeCallbackPcs.end());
        invokeCallbackPcs.erase(
            std::unique(
                invokeCallbackPcs.begin(), invokeCallbackPcs.end()),
            invokeCallbackPcs.end());
    }

    for (uint32_t transition = 0U; transition < maxHostTransitions;
         ++transition) {
        CpuPhaseProbe::Scope cpuDispatch(CpuPhaseProbe::Phase::Aot);
        const auto exit =
#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
            DispatchWholeAotProduct(
                state, mMemory, blockLimitPerDispatch,
                mBlockEntryCallback, mBlockEntryUser,
                mBlockEntryFilterPcs.data(), mBlockEntryFilterPcs.size(),
                returnAddress, mManualCompiledFunctions,
                mNativeBlockCallback, mNativeBlockUser);
#else
            sm3dl::recomp::a32::Dispatch(
            mRegistry, state.r[15], state, mMemory, nullptr, nullptr,
            blockLimitPerDispatch, mBlockEntryCallback, mBlockEntryUser,
            mBlockEntryFilterPcs.data(), mBlockEntryFilterPcs.size(),
            &StopSynchronousInvokeAtReturn, &invokeCallback,
            invokeCallbackPcs.data(), invokeCallbackPcs.size(),
            mNativeBlockCallback, mNativeBlockUser);
#endif
        cpuDispatch.Stop();
#if defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
        if ((exit.kind == sm3dl::recomp::a32::ExitKind::Branch ||
             exit.kind == sm3dl::recomp::a32::ExitKind::Fallthrough) &&
            exit.pc == returnAddress) {
            return true;
        }
#else
        if (exit.kind == sm3dl::recomp::a32::ExitKind::MissingBlock &&
            exit.pc == returnAddress) {
            return true;
        }
#endif
        if (exit.kind == sm3dl::recomp::a32::ExitKind::Svc) {
            NativeA32HostContext context{*this, mCurrentThreadId};
            CpuPhaseProbe::Scope cpuSvc(CpuPhaseProbe::Phase::Svc);
            auto hostResult =
                mHostServices.HandleSvc(exit.detail, state, mMemory, context);
            cpuSvc.Stop();
            if (hostResult.Action == NativeA32HostAction::Resume) {
                state.r[15] = hostResult.ResumePc.value_or(exit.pc + 4U);
                continue;
            }
            if (hostResult.Action == NativeA32HostAction::Wait) {
                std::string completionError;
                if (mHostServices.CompleteSynchronousWait(
                        exit.detail, hostResult, state, mMemory, context,
                        &completionError)) {
                    state.r[15] =
                        hostResult.ResumePc.value_or(exit.pc + 4U);
                    continue;
                }
                if (hostResult.Error.empty() &&
                    !completionError.empty()) {
                    hostResult.Error = std::move(completionError);
                }
            }
            if (error != nullptr) {
                *error = "entry=" + std::to_string(entryAddress) +
                         " svc=" + std::to_string(exit.detail) +
                         " host_action=" + std::to_string(
                             static_cast<uint32_t>(hostResult.Action)) +
                         (hostResult.Error.empty()
                              ? std::string{}
                              : " host_error=" + hostResult.Error);
            }
            return false;
        }
        if (exit.kind == sm3dl::recomp::a32::ExitKind::BlockLimit) {
            state.r[15] = exit.pc;
            continue;
        }
        if (error != nullptr) {
            *error = "entry=" + std::to_string(entryAddress) +
                     " exit_kind=" +
                     std::to_string(static_cast<uint32_t>(exit.kind)) +
                     " exit_pc=" + std::to_string(exit.pc) +
                     " detail=" + std::to_string(exit.detail);
        }
        return false;
    }
    SetError(error, "native A32 function exceeded host-transition limit");
    return false;
}

bool NativeA32Process::InvokeSvcWithState(
    uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
    std::string* error) {
    NativeA32HostContext context{*this, mCurrentThreadId};
    const auto svcStart =
        mTimingEnabled ? TimingClock::now() : TimingClock::time_point{};
    auto hostResult =
        mHostServices.HandleSvc(immediate, state, mMemory, context);
    if (mTimingEnabled) {
        ++mTimingStats.SvcCalls;
        const uint64_t nanoseconds = ElapsedNanoseconds(svcStart);
        mTimingStats.SvcNanoseconds += nanoseconds;
        if (immediate < mTimingStats.SvcCallsByImmediate.size()) {
            ++mTimingStats.SvcCallsByImmediate[immediate];
            mTimingStats.SvcNanosecondsByImmediate[immediate] += nanoseconds;
        }
    }
    if (hostResult.Action != NativeA32HostAction::Resume) {
        if (error != nullptr) {
            *error = "svc=" + std::to_string(immediate) +
                     " host_action=" +
                     std::to_string(
                         static_cast<uint32_t>(hostResult.Action)) +
                     (hostResult.Error.empty()
                          ? std::string{}
                          : " host_error=" + hostResult.Error);
        }
        return false;
    }
    if (hostResult.ResumePc.has_value()) {
        state.r[15] = *hostResult.ResumePc;
    }
    return true;
}

void NativeA32Process::SetBlockEntryCallback(
    sm3dl::recomp::a32::BlockEntryCallback callback, void* user,
    std::vector<uint32_t> filterPcs) {
    mBlockEntryCallback = callback;
    mBlockEntryUser = callback != nullptr ? user : nullptr;
    mBlockEntryFilterPcs = callback != nullptr ? std::move(filterPcs)
                                                : std::vector<uint32_t>{};
    std::sort(mBlockEntryFilterPcs.begin(), mBlockEntryFilterPcs.end());
    mBlockEntryFilterPcs.erase(
        std::unique(mBlockEntryFilterPcs.begin(),
                    mBlockEntryFilterPcs.end()),
        mBlockEntryFilterPcs.end());
}

void NativeA32Process::SetNativeFunctionCallback(
    sm3dl::recomp::a32::NativeFunctionCallback callback, void* user,
    std::vector<uint32_t> functionPcs) {
    mNativeFunctionCallback = callback;
    mNativeFunctionUser = callback != nullptr ? user : nullptr;
    mNativeFunctionPcs = callback != nullptr ? std::move(functionPcs)
                                             : std::vector<uint32_t>{};
    std::sort(mNativeFunctionPcs.begin(), mNativeFunctionPcs.end());
    mNativeFunctionPcs.erase(
        std::unique(mNativeFunctionPcs.begin(), mNativeFunctionPcs.end()),
        mNativeFunctionPcs.end());
}

void NativeA32Process::SetNativeBlockCallback(
    sm3dl::recomp::a32::NativeBlockCallback callback, void* user) {
    mNativeBlockCallback = callback;
    mNativeBlockUser = callback != nullptr ? user : nullptr;
}

void NativeA32Process::SetTimingEnabled(bool enabled) noexcept {
    mTimingEnabled = enabled;
    mTimingStats = {};
}

NativeA32ProcessTimingStats NativeA32Process::TimingStats() const noexcept {
    return mTimingStats;
}

void NativeA32Process::SetThreadTimingEnabled(bool enabled) noexcept {
    mThreadTimingEnabled = enabled;
    mThreadTimes = {};
}

void NativeA32Process::SetGuestSpikeProfileEnabled(bool enabled) noexcept {
    mGuestSpikeProfileEnabled = enabled;
    mGuestSpikeProfile = {};
}

NativeA32GuestSpikeProfile NativeA32Process::TakeGuestSpikeProfile() noexcept {
    const NativeA32GuestSpikeProfile snapshot = mGuestSpikeProfile;
    mGuestSpikeProfile = {};
    return snapshot;
}

void NativeA32Process::AddThreadTime(uint32_t threadId,
                                     uint64_t nanoseconds) noexcept {
    for (auto& slot : mThreadTimes) {
        if (slot.Dispatches == 0U) {
            slot.Id = threadId;
            slot.EntryAddress = ThreadEntryAddress(threadId).value_or(0U);
        } else if (slot.Id != threadId) {
            continue;
        }
        slot.Nanoseconds += nanoseconds;
        ++slot.Dispatches;
        return;
    }
}

uint64_t NativeA32Process::StateFingerprint() const {
    uint64_t hash = mMemory.StateFingerprint();
    const auto append = [&](const void* data, size_t size) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t index = 0; index < size; ++index) {
            hash ^= bytes[index];
            hash *= 1099511628211ULL;
        }
    };
    const auto appendGuestState = [&](
                                      const sm3dl::recomp::a32::GuestState& state) {
        append(state.r.data(), state.r.size() * sizeof(state.r[0]));
        append(&state.cpsr, sizeof(state.cpsr));
        append(&state.fpscr, sizeof(state.fpscr));
        append(&state.thread_pointer, sizeof(state.thread_pointer));
        append(state.vfp.data(), state.vfp.size() * sizeof(state.vfp[0]));
        append(&state.exclusive_address, sizeof(state.exclusive_address));
        append(&state.exclusive_token, sizeof(state.exclusive_token));
        append(&state.exclusive_size, sizeof(state.exclusive_size));
        append(&state.exclusive_valid, sizeof(state.exclusive_valid));
    };
    appendGuestState(mPrimaryThreadState);
    append(&mPrimaryThreadStatus, sizeof(mPrimaryThreadStatus));
    append(&mPrimaryThreadPriority, sizeof(mPrimaryThreadPriority));
    append(&mPrimaryThreadEntryAddress, sizeof(mPrimaryThreadEntryAddress));
    append(&mPrimaryThreadArgument, sizeof(mPrimaryThreadArgument));
    append(&mCurrentThreadId, sizeof(mCurrentThreadId));
    append(&mTlsBaseAddress, sizeof(mTlsBaseAddress));
    append(&mTlsSize, sizeof(mTlsSize));
    append(&mNextTlsOffset, sizeof(mNextTlsOffset));
    for (const auto& thread : mSecondaryThreads) {
        append(&thread.Id, sizeof(thread.Id));
        append(&thread.Priority, sizeof(thread.Priority));
        append(&thread.EntryAddress, sizeof(thread.EntryAddress));
        append(&thread.Argument, sizeof(thread.Argument));
        appendGuestState(thread.State);
        append(&thread.Status, sizeof(thread.Status));
    }
    append(&mPendingFallback.Active, sizeof(mPendingFallback.Active));
    append(&mPendingFallback.Result.Action,
           sizeof(mPendingFallback.Result.Action));
    const bool hasResumePc = mPendingFallback.Result.ResumePc.has_value();
    append(&hasResumePc, sizeof(hasResumePc));
    if (hasResumePc) {
        const uint32_t resumePc = *mPendingFallback.Result.ResumePc;
        append(&resumePc, sizeof(resumePc));
    }
    append(&mPendingFallback.Result.Detail,
           sizeof(mPendingFallback.Result.Detail));
    append(mPendingFallback.Result.Error.data(),
           mPendingFallback.Result.Error.size());
    append(&mPendingFallback.Exit.kind, sizeof(mPendingFallback.Exit.kind));
    append(&mPendingFallback.Exit.pc, sizeof(mPendingFallback.Exit.pc));
    append(&mPendingFallback.Exit.fallback,
           sizeof(mPendingFallback.Exit.fallback));
    append(&mPendingFallback.Exit.detail,
           sizeof(mPendingFallback.Exit.detail));
    return hash;
}

struct NativeA32Process::DecodedProcessState {
    sm3dl::recomp::a32::GuestState PrimaryThreadState;
    NativeA32ThreadStatus PrimaryThreadStatus = NativeA32ThreadStatus::Empty;
    uint32_t PrimaryThreadPriority = 0;
    uint32_t PrimaryThreadEntryAddress = 0;
    uint32_t PrimaryThreadArgument = 0;
    uint32_t CurrentThreadId = 0;
    uint32_t TlsBaseAddress = 0;
    size_t TlsSize = 0;
    size_t NextTlsOffset = 0;
    std::deque<SecondaryThread> SecondaryThreads;
    PendingFallback Fallback;
};

nlohmann::json NativeA32Process::CaptureStateWithMemory(
    nlohmann::json memoryState) const {
    nlohmann::json secondaryThreads = nlohmann::json::array();
    for (const auto& thread : mSecondaryThreads) {
        secondaryThreads.push_back({
            {"id", thread.Id},
            {"priority", thread.Priority},
            {"entry_address", thread.EntryAddress},
            {"argument", thread.Argument},
            {"state", EncodeGuestState(thread.State)},
            {"status", static_cast<uint32_t>(thread.Status)},
        });
    }
    nlohmann::json pendingFallback{
        {"active", mPendingFallback.Active},
        {"action",
         static_cast<uint32_t>(mPendingFallback.Result.Action)},
        {"resume_pc", mPendingFallback.Result.ResumePc.has_value()
                          ? nlohmann::json(*mPendingFallback.Result.ResumePc)
                          : nlohmann::json(nullptr)},
        {"detail", mPendingFallback.Result.Detail},
        {"error", mPendingFallback.Result.Error},
        {"exit_kind",
         static_cast<uint32_t>(mPendingFallback.Exit.kind)},
        {"exit_pc", mPendingFallback.Exit.pc},
        {"exit_reason",
         static_cast<uint32_t>(mPendingFallback.Exit.fallback)},
        {"exit_detail", mPendingFallback.Exit.detail},
    };
    return {
        {"format", "sm3dl_native_a32_process_state_v1"},
        {"memory", std::move(memoryState)},
        {"primary_thread_state", EncodeGuestState(mPrimaryThreadState)},
        {"primary_thread_status",
         static_cast<uint32_t>(mPrimaryThreadStatus)},
        {"primary_thread_priority", mPrimaryThreadPriority},
        {"primary_thread_entry_address", mPrimaryThreadEntryAddress},
        {"primary_thread_argument", mPrimaryThreadArgument},
        {"current_thread_id", mCurrentThreadId},
        {"tls_base_address", mTlsBaseAddress},
        {"tls_size", mTlsSize},
        {"next_tls_offset", mNextTlsOffset},
        {"secondary_threads", std::move(secondaryThreads)},
        {"pending_fallback", std::move(pendingFallback)},
    };
}

bool NativeA32Process::DecodeStateWithoutMemory(
    const nlohmann::json& state,
    const std::function<bool(uint32_t, size_t)>& isWritable,
    DecodedProcessState* out, std::string* error) {
    try {
        if (!state.is_object() ||
            state.value("format", std::string{}) !=
                "sm3dl_native_a32_process_state_v1") {
            SetError(error, "native A32 process state format is invalid");
            return false;
        }
        DecodedProcessState decoded;
        if (!DecodeGuestState(state.at("primary_thread_state"),
                              decoded.PrimaryThreadState)) {
            SetError(error, "native A32 primary thread state is invalid");
            return false;
        }
        if (!DecodeEnum(state.at("primary_thread_status"),
                        NativeA32ThreadStatus::Faulted,
                        decoded.PrimaryThreadStatus)) {
            SetError(error, "native A32 primary thread status is invalid");
            return false;
        }
        decoded.PrimaryThreadPriority =
            state.at("primary_thread_priority").get<uint32_t>();
        decoded.PrimaryThreadEntryAddress =
            state.at("primary_thread_entry_address").get<uint32_t>();
        decoded.PrimaryThreadArgument =
            state.at("primary_thread_argument").get<uint32_t>();
        const auto& encodedThreads = state.at("secondary_threads");
        if (!encodedThreads.is_array()) {
            SetError(error, "native A32 secondary thread state is invalid");
            return false;
        }
        for (const auto& encoded : encodedThreads) {
            if (!encoded.is_object()) {
                SetError(error,
                         "native A32 secondary thread record is invalid");
                return false;
            }
            SecondaryThread thread;
            thread.Id = encoded.at("id").get<uint32_t>();
            thread.Priority = encoded.at("priority").get<uint32_t>();
            thread.EntryAddress =
                encoded.at("entry_address").get<uint32_t>();
            thread.Argument = encoded.at("argument").get<uint32_t>();
            if (thread.Id != decoded.SecondaryThreads.size() + 1U ||
                !DecodeGuestState(encoded.at("state"), thread.State) ||
                !DecodeEnum(encoded.at("status"),
                            NativeA32ThreadStatus::Faulted,
                            thread.Status)) {
                SetError(error,
                         "native A32 secondary thread record is invalid");
                return false;
            }
            decoded.SecondaryThreads.push_back(std::move(thread));
        }
        decoded.CurrentThreadId =
            state.at("current_thread_id").get<uint32_t>();
        if (decoded.CurrentThreadId > decoded.SecondaryThreads.size()) {
            SetError(error, "native A32 current thread ID is invalid");
            return false;
        }
        decoded.TlsBaseAddress =
            state.at("tls_base_address").get<uint32_t>();
        decoded.TlsSize = state.at("tls_size").get<size_t>();
        decoded.NextTlsOffset = state.at("next_tls_offset").get<size_t>();
        bool tlsMapped = decoded.TlsSize == 0U ||
                         RangeFits(decoded.TlsBaseAddress, decoded.TlsSize);
        for (size_t offset = 0U; tlsMapped && offset < decoded.TlsSize;
             offset += 0x200U) {
            tlsMapped = isWritable(
                decoded.TlsBaseAddress + static_cast<uint32_t>(offset),
                std::min(size_t(0x200U), decoded.TlsSize - offset));
        }
        if (decoded.NextTlsOffset > decoded.TlsSize || !tlsMapped) {
            SetError(error, "native A32 TLS state is invalid");
            return false;
        }

        const auto& encodedFallback = state.at("pending_fallback");
        if (!encodedFallback.is_object()) {
            SetError(error, "native A32 pending host action is invalid");
            return false;
        }
        decoded.Fallback.Active = encodedFallback.at("active").get<bool>();
        if (!DecodeEnum(encodedFallback.at("action"),
                        NativeA32HostAction::Fault,
                        decoded.Fallback.Result.Action)) {
            SetError(error, "native A32 pending host action is invalid");
            return false;
        }
        if (!encodedFallback.at("resume_pc").is_null()) {
            decoded.Fallback.Result.ResumePc =
                encodedFallback.at("resume_pc").get<uint32_t>();
        }
        decoded.Fallback.Result.Detail =
            encodedFallback.at("detail").get<uint32_t>();
        decoded.Fallback.Result.Error =
            encodedFallback.at("error").get<std::string>();
        if (!DecodeEnum(encodedFallback.at("exit_kind"),
                        sm3dl::recomp::a32::ExitKind::Unsupported,
                        decoded.Fallback.Exit.kind) ||
            !DecodeEnum(encodedFallback.at("exit_reason"),
                        sm3dl::recomp::a32::FallbackReason::MissingBlock,
                        decoded.Fallback.Exit.fallback)) {
            SetError(error, "native A32 pending exit state is invalid");
            return false;
        }
        decoded.Fallback.Exit.pc =
            encodedFallback.at("exit_pc").get<uint32_t>();
        decoded.Fallback.Exit.detail =
            encodedFallback.at("exit_detail").get<uint32_t>();

        if (out != nullptr) {
            *out = std::move(decoded);
        }
        return true;
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = std::string("native A32 process state decode failed: ") +
                     exception.what();
        }
        return false;
    }
}

struct NativeA32Process::RawStateSnapshot {
    NativeA32Memory::RawMetadataSnapshot MemoryMeta;
    sm3dl::recomp::a32::GuestState PrimaryThreadState{};
    NativeA32ThreadStatus PrimaryThreadStatus = NativeA32ThreadStatus::Ready;
    uint32_t PrimaryThreadPriority = 0U;
    uint32_t PrimaryThreadEntryAddress = 0U;
    uint32_t PrimaryThreadArgument = 0U;
    uint32_t CurrentThreadId = 0U;
    uint32_t TlsBaseAddress = 0U;
    size_t TlsSize = 0U;
    size_t NextTlsOffset = 0U;
    std::vector<SecondaryThread> SecondaryThreads;
    PendingFallback Fallback;
};

bool NativeA32Process::CanCaptureForRollback() const noexcept {
    return !HasActiveCtrYaz0ResumableState();
}

std::shared_ptr<const NativeA32Process::RawStateSnapshot>
NativeA32Process::CaptureRawStateSnapshotWithoutMemory(bool forRollback) const {
    auto raw = std::make_shared<RawStateSnapshot>();
    raw->MemoryMeta = mMemory.CaptureRawMetadata(!forRollback);
    raw->PrimaryThreadState = mPrimaryThreadState;
    raw->PrimaryThreadStatus = mPrimaryThreadStatus;
    raw->PrimaryThreadPriority = mPrimaryThreadPriority;
    raw->PrimaryThreadEntryAddress = mPrimaryThreadEntryAddress;
    raw->PrimaryThreadArgument = mPrimaryThreadArgument;
    raw->CurrentThreadId = mCurrentThreadId;
    raw->TlsBaseAddress = mTlsBaseAddress;
    raw->TlsSize = mTlsSize;
    raw->NextTlsOffset = mNextTlsOffset;
    raw->SecondaryThreads.assign(mSecondaryThreads.begin(), mSecondaryThreads.end());
    raw->Fallback = mPendingFallback;
    return raw;
}

bool NativeA32Process::RestoreRawStateSnapshotWithoutMemory(
    const RawStateSnapshot& raw) {
    mPrimaryThreadState = raw.PrimaryThreadState;
    mPrimaryThreadStatus = raw.PrimaryThreadStatus;
    mPrimaryThreadPriority = raw.PrimaryThreadPriority;
    mPrimaryThreadEntryAddress = raw.PrimaryThreadEntryAddress;
    mPrimaryThreadArgument = raw.PrimaryThreadArgument;
    mCurrentThreadId = raw.CurrentThreadId;
    mYieldingThread.reset();
    mTlsBaseAddress = raw.TlsBaseAddress;
    mTlsSize = raw.TlsSize;
    mNextTlsOffset = raw.NextTlsOffset;
    mSecondaryThreads.assign(raw.SecondaryThreads.begin(), raw.SecondaryThreads.end());
    mPendingFallback = raw.Fallback;
    ResetCtrYaz0ResumableState();
    ResetCtrFastTableLookupCaches();
    return true;
}

nlohmann::json NativeA32Process::EncodeRawStateSnapshotWithoutMemory(
    const RawStateSnapshot& raw) {
    nlohmann::json secondaryThreads = nlohmann::json::array();
    for (const auto& thread : raw.SecondaryThreads) {
        secondaryThreads.push_back({
            {"id", thread.Id},
            {"priority", thread.Priority},
            {"entry_address", thread.EntryAddress},
            {"argument", thread.Argument},
            {"state", EncodeGuestState(thread.State)},
            {"status", static_cast<uint32_t>(thread.Status)},
        });
    }
    nlohmann::json pendingFallback{
        {"active", raw.Fallback.Active},
        {"action", static_cast<uint32_t>(raw.Fallback.Result.Action)},
        {"resume_pc", raw.Fallback.Result.ResumePc.has_value()
                          ? nlohmann::json(*raw.Fallback.Result.ResumePc)
                          : nlohmann::json(nullptr)},
        {"detail", raw.Fallback.Result.Detail},
        {"error", raw.Fallback.Result.Error},
        {"exit_kind", static_cast<uint32_t>(raw.Fallback.Exit.kind)},
        {"exit_pc", raw.Fallback.Exit.pc},
        {"exit_reason", static_cast<uint32_t>(raw.Fallback.Exit.fallback)},
        {"exit_detail", raw.Fallback.Exit.detail},
    };
    return {
        {"format", "sm3dl_native_a32_process_state_v1"},
        {"memory", NativeA32Memory::EncodeRawMetadata(raw.MemoryMeta)},
        {"primary_thread_state", EncodeGuestState(raw.PrimaryThreadState)},
        {"primary_thread_status", static_cast<uint32_t>(raw.PrimaryThreadStatus)},
        {"primary_thread_priority", raw.PrimaryThreadPriority},
        {"primary_thread_entry_address", raw.PrimaryThreadEntryAddress},
        {"primary_thread_argument", raw.PrimaryThreadArgument},
        {"current_thread_id", raw.CurrentThreadId},
        {"tls_base_address", raw.TlsBaseAddress},
        {"tls_size", raw.TlsSize},
        {"next_tls_offset", raw.NextTlsOffset},
        {"secondary_threads", std::move(secondaryThreads)},
        {"pending_fallback", std::move(pendingFallback)},
    };
}

nlohmann::json NativeA32Process::CaptureState() const {
    return CaptureStateWithMemory(mMemory.CaptureState());
}

nlohmann::json NativeA32Process::CaptureStateWithoutMemory() const {
    return CaptureStateWithMemory(mMemory.CaptureMetadata());
}

bool NativeA32Process::ValidateMetadataWithoutMemory(
    const nlohmann::json& state,
    const std::vector<NativeA32MemoryRegionMeta>& memoryRegions,
    std::string* error) {
    const auto isWritable = [&memoryRegions](uint32_t address, size_t size) {
        if (!RangeFits(address, size)) {
            return false;
        }
        const uint64_t end = static_cast<uint64_t>(address) + size;
        for (const auto& region : memoryRegions) {
            if (region.Writable && address >= region.BaseAddress &&
                end <=
                    static_cast<uint64_t>(region.BaseAddress) + region.Size) {
                return true;
            }
        }
        return false;
    };
    return DecodeStateWithoutMemory(state, isWritable, nullptr, error);
}

bool NativeA32Process::RestoreStateWithoutMemory(const nlohmann::json& state,
                                                 std::string* error) {
    DecodedProcessState decoded;
    const auto isWritable = [this](uint32_t address, size_t size) {
        return mMemory.IsWritable(address, size);
    };
    if (!DecodeStateWithoutMemory(state, isWritable, &decoded, error)) {
        return false;
    }
    mPrimaryThreadState = decoded.PrimaryThreadState;
    mPrimaryThreadStatus = decoded.PrimaryThreadStatus;
    mPrimaryThreadPriority = decoded.PrimaryThreadPriority;
    mPrimaryThreadEntryAddress = decoded.PrimaryThreadEntryAddress;
    mPrimaryThreadArgument = decoded.PrimaryThreadArgument;
    mCurrentThreadId = decoded.CurrentThreadId;
    mYieldingThread.reset();
    mTlsBaseAddress = decoded.TlsBaseAddress;
    mTlsSize = decoded.TlsSize;
    mNextTlsOffset = decoded.NextTlsOffset;
    mSecondaryThreads = std::move(decoded.SecondaryThreads);
    mPendingFallback = std::move(decoded.Fallback);
    mTimingStats = {};
    ResetCtrYaz0ResumableState();
    ResetCtrFastTableLookupCaches();
    return true;
}

bool NativeA32Process::RestoreState(const nlohmann::json& state,
                                    std::string* error) {
    try {
        if (!state.is_object() ||
            state.value("format", std::string{}) !=
                "sm3dl_native_a32_process_state_v1") {
            SetError(error, "native A32 process state format is invalid");
            return false;
        }
        NativeA32Memory stagedMemory;
        if (!stagedMemory.RestoreState(state.at("memory"), error)) {
            return false;
        }
        DecodedProcessState decoded;
        const auto isWritable = [&stagedMemory](uint32_t address, size_t size) {
            return stagedMemory.IsWritable(address, size);
        };
        if (!DecodeStateWithoutMemory(state, isWritable, &decoded, error)) {
            return false;
        }

        stagedMemory.PreserveAccessObserversFrom(mMemory);
        mMemory = std::move(stagedMemory);
        mPrimaryThreadState = decoded.PrimaryThreadState;
        mPrimaryThreadStatus = decoded.PrimaryThreadStatus;
        mPrimaryThreadPriority = decoded.PrimaryThreadPriority;
        mPrimaryThreadEntryAddress = decoded.PrimaryThreadEntryAddress;
        mPrimaryThreadArgument = decoded.PrimaryThreadArgument;
        mCurrentThreadId = decoded.CurrentThreadId;
        mYieldingThread.reset();
        mTlsBaseAddress = decoded.TlsBaseAddress;
        mTlsSize = decoded.TlsSize;
        mNextTlsOffset = decoded.NextTlsOffset;
        mSecondaryThreads = std::move(decoded.SecondaryThreads);
        mPendingFallback = std::move(decoded.Fallback);
        mTimingStats = {};
        ResetCtrYaz0ResumableState();
        ResetCtrFastTableLookupCaches();
        return true;
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = std::string("native A32 process state decode failed: ") +
                     exception.what();
        }
        return false;
    }
}

NativeA32Memory& NativeA32Process::Memory() {
    return mMemory;
}

const NativeA32Memory& NativeA32Process::Memory() const {
    return mMemory;
}

sm3dl::recomp::a32::GuestState& NativeA32Process::PrimaryThreadState() {
    return mPrimaryThreadState;
}

const sm3dl::recomp::a32::GuestState&
NativeA32Process::PrimaryThreadState() const {
    return mPrimaryThreadState;
}

NativeA32ThreadStatus NativeA32Process::PrimaryThreadStatus() const {
    return mPrimaryThreadStatus;
}

size_t NativeA32Process::ThreadCount() const {
    return mPrimaryThreadStatus == NativeA32ThreadStatus::Empty
               ? 0
               : 1U + mSecondaryThreads.size();
}

const sm3dl::recomp::a32::GuestState* NativeA32Process::ThreadState(
    uint32_t threadId) const {
    if (threadId == 0) {
        return mPrimaryThreadStatus == NativeA32ThreadStatus::Empty
                   ? nullptr
                   : &mPrimaryThreadState;
    }
    const size_t index = threadId - 1U;
    return index < mSecondaryThreads.size()
               ? &mSecondaryThreads[index].State
               : nullptr;
}

sm3dl::recomp::a32::GuestState* NativeA32Process::ThreadState(
    uint32_t threadId) {
    return const_cast<sm3dl::recomp::a32::GuestState*>(
        std::as_const(*this).ThreadState(threadId));
}

NativeA32ThreadStatus NativeA32Process::ThreadStatus(uint32_t threadId) const {
    if (threadId == 0) {
        return mPrimaryThreadStatus;
    }
    const size_t index = threadId - 1U;
    return index < mSecondaryThreads.size()
               ? mSecondaryThreads[index].Status
               : NativeA32ThreadStatus::Empty;
}

std::optional<uint32_t> NativeA32Process::ThreadPriority(
    uint32_t threadId) const {
    if (threadId == 0) {
        return mPrimaryThreadStatus == NativeA32ThreadStatus::Empty
                   ? std::nullopt
                   : std::optional<uint32_t>(mPrimaryThreadPriority);
    }
    const size_t index = static_cast<size_t>(threadId - 1U);
    return index < mSecondaryThreads.size()
               ? std::optional<uint32_t>(mSecondaryThreads[index].Priority)
               : std::nullopt;
}

bool NativeA32Process::SetThreadPriority(uint32_t threadId, uint32_t priority) {
    if (threadId == 0) {
        if (mPrimaryThreadStatus == NativeA32ThreadStatus::Empty) return false;
        mPrimaryThreadPriority = priority;
        return true;
    }
    const size_t index = static_cast<size_t>(threadId - 1U);
    if (index >= mSecondaryThreads.size()) return false;
    mSecondaryThreads[index].Priority = priority;
    return true;
}

std::optional<uint32_t> NativeA32Process::ThreadEntryAddress(
    uint32_t threadId) const {
    if (threadId == 0) {
        return mPrimaryThreadStatus == NativeA32ThreadStatus::Empty
                   ? std::nullopt
                   : std::optional<uint32_t>(mPrimaryThreadEntryAddress);
    }
    const size_t index = static_cast<size_t>(threadId - 1U);
    return index < mSecondaryThreads.size()
               ? std::optional<uint32_t>(mSecondaryThreads[index].EntryAddress)
               : std::nullopt;
}

std::optional<uint32_t> NativeA32Process::ThreadArgument(
    uint32_t threadId) const {
    if (threadId == 0) {
        return mPrimaryThreadStatus == NativeA32ThreadStatus::Empty
                   ? std::nullopt
                   : std::optional<uint32_t>(mPrimaryThreadArgument);
    }
    const size_t index = static_cast<size_t>(threadId - 1U);
    return index < mSecondaryThreads.size()
               ? std::optional<uint32_t>(mSecondaryThreads[index].Argument)
               : std::nullopt;
}

} // namespace Sm3dlNativeGame
