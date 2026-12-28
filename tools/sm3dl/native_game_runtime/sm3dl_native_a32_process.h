#pragma once

#include "sm3dl_native_a32_memory.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace Sm3dlNativeGame {

class NativeA32Process;

struct NativeA32HostContext {
    NativeA32Process& Process;
    uint32_t ThreadId = 0;
    // The call comes from the scheduler (Run), which runs another thread when
    // this one waits: a service may leave the thread waiting and complete the
    // request later. Not set when the caller is on the native stack
    // (InvokeFunction*), where a wait has to complete at once.
    bool CanPark = false;
};

enum class NativeA32HostAction : uint8_t {
    Resume,
    Wait,
    Terminate,
    Fault,
};

struct NativeA32HostResult {
    NativeA32HostAction Action = NativeA32HostAction::Fault;
    std::optional<uint32_t> ResumePc;
    uint32_t Detail = 0;
    std::string Error;
};

class NativeA32HostServices {
  public:
    virtual ~NativeA32HostServices() = default;
    virtual NativeA32HostResult HandleSvc(
        uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
        NativeA32Memory& memory, NativeA32HostContext& context) = 0;
    virtual NativeA32HostResult HandleFallback(
        sm3dl::recomp::a32::FallbackReason reason, uint32_t pc,
        const sm3dl::recomp::a32::PackedOp& op,
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory);
    // Completes a finite wait that can be resolved atomically while an
    // InvokeFunctionWithState caller remains on the native C++ stack.
    // Synchronization waits requiring another guest thread must return false.
    virtual bool CompleteSynchronousWait(
        uint32_t immediate, const NativeA32HostResult& waitResult,
        sm3dl::recomp::a32::GuestState& state,
        NativeA32Memory& memory, NativeA32HostContext& context,
        std::string* error = nullptr);
};

struct NativeA32PrimaryThreadConfig {
    uint32_t EntryAddress = 0;
    uint32_t StackBaseAddress = 0;
    size_t StackSize = 0;
    uint32_t TlsBaseAddress = 0;
    size_t TlsSize = 0;
    uint32_t ThreadPointer = 0;
    uint32_t Argument0 = 0;
    uint32_t InitialCpsr = 0;
    uint32_t InitialFpscr = 0;
    uint32_t Priority = 0;
};

struct NativeA32ThreadConfig {
    uint32_t EntryAddress = 0;
    uint32_t Argument = 0;
    uint32_t StackTopAddress = 0;
    uint32_t InitialCpsr = 0;
    uint32_t InitialFpscr = 0;
    uint32_t Priority = 0;
};

enum class NativeA32ThreadStatus : uint8_t {
    Empty,
    Ready,
    Running,
    Waiting,
    Terminated,
    Faulted,
};

enum class NativeA32ProcessRunKind : uint8_t {
    Yielded,
    Waiting,
    Terminated,
    Faulted,
};

struct NativeA32ProcessRunResult {
    NativeA32ProcessRunKind Kind = NativeA32ProcessRunKind::Faulted;
    sm3dl::recomp::a32::ExecutionResult Exit;
    uint32_t HostTransitions = 0;
    std::string Error;
};

struct NativeA32ProcessTimingStats {
    uint64_t ProcessRunCalls = 0;
    uint64_t DispatchCalls = 0;
    uint64_t DispatchNanoseconds = 0;
    uint64_t SvcCalls = 0;
    uint64_t SvcNanoseconds = 0;
    std::array<uint64_t, 256> SvcCallsByImmediate{};
    std::array<uint64_t, 256> SvcNanosecondsByImmediate{};
    uint64_t FallbackCalls = 0;
    uint64_t FallbackNanoseconds = 0;
};

// Guest time per guest thread (dispatch + SVC), accumulated since the start;
// logs/perf.txt prints the window delta per thread entry (thr_<entry>_us).
struct NativeA32ThreadTime {
    uint32_t Id = 0;
    uint32_t EntryAddress = 0;
    uint64_t Nanoseconds = 0;
    uint64_t Dispatches = 0;
};
inline constexpr size_t kNativeA32ThreadTimeSlots = 16U;

struct NativeA32GuestSpikeProfile {
    uint64_t MaxAotNanoseconds = 0U;
    uint32_t MaxAotEntryPc = 0U;
    uint32_t MaxAotExitPc = 0U;
    uint32_t MaxAotThreadEntryPc = 0U;
    uint64_t MaxSvcNanoseconds = 0U;
    uint32_t MaxSvcImmediate = 0U;
    uint32_t MaxSvcPc = 0U;
};

class NativeA32Process {
  public:
    NativeA32Process(const sm3dl::recomp::a32::Registry& registry,
                     NativeA32HostServices& hostServices);

    bool MapRegion(const NativeA32MemoryRegionConfig& config,
                   std::string* error = nullptr);
    bool CreatePrimaryThread(const NativeA32PrimaryThreadConfig& config,
                             std::string* error = nullptr);
    bool ResumePrimaryThread(std::optional<uint32_t> resumePc = std::nullopt,
                             std::string* error = nullptr);
    bool ResumeThread(uint32_t threadId,
                      std::optional<uint32_t> resumePc = std::nullopt,
                      std::string* error = nullptr);
    std::optional<uint32_t> CreateThread(const NativeA32ThreadConfig& config,
                                         std::string* error = nullptr);
    NativeA32ProcessRunResult Run(
        uint32_t blockLimitPerDispatch = 1'000'000U,
        uint32_t maxHostTransitions = 1024U,
        const std::chrono::steady_clock::time_point* wallDeadline = nullptr,
        bool yieldOnBackgroundOnly = false);
    // While set and true, Run returns Yielded after the next system call it
    // has handled (the running thread stays ready): the host has something
    // for the guest that cannot wait for every thread to block (a GX request
    // finished by the worker). Null: Run returns as before.
    void SetHostAttention(const std::atomic<bool>* attention) noexcept {
        mHostAttention = attention;
    }
    // Executes an original guest routine synchronously against a copy of the
    // primary-thread registers. Guest-memory and host-service effects remain
    // visible, while scheduler ownership stays with Run(). Only finite waits
    // that the host can complete atomically are permitted.
    bool InvokeFunction(uint32_t entryAddress,
                        std::span<const uint32_t> arguments,
                        uint32_t returnAddress,
                        std::string* error = nullptr,
                        uint32_t blockLimitPerDispatch = 1'000'000U,
                        uint32_t maxHostTransitions = 1024U);
    bool InvokeFunctionWithResult(
        uint32_t entryAddress, std::span<const uint32_t> arguments,
        uint32_t returnAddress, uint32_t* returnValue,
        std::string* error = nullptr,
        uint32_t blockLimitPerDispatch = 1'000'000U,
        uint32_t maxHostTransitions = 1024U);
    // Executes a guest routine from a caller-prepared register image. This is
    // the ABI-complete path used by source-owner adapters for VFP and stack
    // arguments; scheduler-owned thread registers remain untouched.
    bool InvokeFunctionWithState(
        uint32_t entryAddress, sm3dl::recomp::a32::GuestState& state,
        uint32_t returnAddress, std::string* error = nullptr,
        uint32_t blockLimitPerDispatch = 1'000'000U,
        uint32_t maxHostTransitions = 1024U);
    // Invokes one host SVC against a caller-owned register image without
    // mutating scheduler-owned thread registers.
    bool InvokeSvcWithState(
        uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
        std::string* error = nullptr);
    void SetBlockEntryCallback(
        sm3dl::recomp::a32::BlockEntryCallback callback,
        void* user = nullptr,
        std::vector<uint32_t> filterPcs = {});
    void SetNativeFunctionCallback(
        sm3dl::recomp::a32::NativeFunctionCallback callback,
        void* user = nullptr,
        std::vector<uint32_t> functionPcs = {});
    void SetNativeBlockCallback(
        sm3dl::recomp::a32::NativeBlockCallback callback,
        void* user = nullptr);
    void SetTimingEnabled(bool enabled) noexcept;
    NativeA32ProcessTimingStats TimingStats() const noexcept;
    void SetThreadTimingEnabled(bool enabled) noexcept;
    bool ThreadTimingEnabled() const noexcept { return mThreadTimingEnabled; }
    void SetGuestSpikeProfileEnabled(bool enabled) noexcept;
    bool GuestSpikeProfileEnabled() const noexcept {
        return mGuestSpikeProfileEnabled;
    }
    NativeA32GuestSpikeProfile TakeGuestSpikeProfile() noexcept;
    void SetManualCompiledFunctionsEnabled(bool enabled) noexcept {
        mManualCompiledFunctions = enabled;
    }
    bool ManualCompiledFunctionsEnabled() const noexcept {
        return mManualCompiledFunctions;
    }
    const std::array<NativeA32ThreadTime, kNativeA32ThreadTimeSlots>& ThreadTimes()
        const noexcept {
        return mThreadTimes;
    }
    uint64_t StateFingerprint() const;
    nlohmann::json CaptureState() const;
    bool RestoreState(const nlohmann::json& state,
                      std::string* error = nullptr);
    struct RawStateSnapshot;
    [[nodiscard]] bool CanCaptureForRollback() const noexcept;
    std::shared_ptr<const RawStateSnapshot> CaptureRawStateSnapshotWithoutMemory(
        bool forRollback = false) const;
    bool RestoreRawStateSnapshotWithoutMemory(const RawStateSnapshot& raw);
    static nlohmann::json EncodeRawStateSnapshotWithoutMemory(const RawStateSnapshot& raw);
    nlohmann::json CaptureStateWithoutMemory() const;
    static bool ValidateMetadataWithoutMemory(
        const nlohmann::json& state,
        const std::vector<NativeA32MemoryRegionMeta>& memoryRegions,
        std::string* error = nullptr);
    bool RestoreStateWithoutMemory(const nlohmann::json& state,
                                   std::string* error = nullptr);

    NativeA32Memory& Memory();
    const NativeA32Memory& Memory() const;
    sm3dl::recomp::a32::GuestState& PrimaryThreadState();
    const sm3dl::recomp::a32::GuestState& PrimaryThreadState() const;
    NativeA32ThreadStatus PrimaryThreadStatus() const;
    bool PrimaryThreadWaiting() const noexcept {
        return mPrimaryThreadStatus == NativeA32ThreadStatus::Waiting;
    }
    bool OnlySecondaryThreadsReady() const;
    bool OnlyBackgroundThreadsReady() const;
    bool IsSecondaryWorkerPriority(uint32_t priority) const noexcept {
        return mPrimaryThreadPriority > 0U ? (priority >= mPrimaryThreadPriority - 1U) : true;
    }
    void SetDeferSecondaryWorkers(bool defer) noexcept {
        mDeferSecondaryWorkers = defer;
    }
    bool DeferSecondaryWorkers() const noexcept {
        return mDeferSecondaryWorkers;
    }
    uint32_t DispatchBlockBudget(uint32_t requested) const;
    size_t ThreadCount() const;
    // The thread the last Run call ran last (0: the primary thread).
    uint32_t CurrentThreadId() const noexcept { return mCurrentThreadId; }
    // svcSleepThread(0): the next thread selection runs another ready thread
    // of the same priority before `threadId` (the 3DS kernel puts a yielding
    // thread at the end of its priority's queue).
    void YieldThread(uint32_t threadId) noexcept { mYieldingThread = threadId; }
    // The thread the next selection runs (std::nullopt: none is ready).
    std::optional<uint32_t> NextReadyThreadId() const;
    const sm3dl::recomp::a32::GuestState* ThreadState(uint32_t threadId) const;
    sm3dl::recomp::a32::GuestState* ThreadState(uint32_t threadId);
    NativeA32ThreadStatus ThreadStatus(uint32_t threadId) const;
    std::optional<uint32_t> ThreadPriority(uint32_t threadId) const;
    bool SetThreadPriority(uint32_t threadId, uint32_t priority);
    std::optional<uint32_t> ThreadEntryAddress(uint32_t threadId) const;
    std::optional<uint32_t> ThreadArgument(uint32_t threadId) const;

  private:
    struct PendingFallback {
        bool Active = false;
        NativeA32HostResult Result;
        sm3dl::recomp::a32::ExecutionResult Exit;
    };
    struct DecodedProcessState;

    nlohmann::json CaptureStateWithMemory(nlohmann::json memoryState) const;
    static bool DecodeStateWithoutMemory(
        const nlohmann::json& state,
        const std::function<bool(uint32_t, size_t)>& isWritable,
        DecodedProcessState* out, std::string* error);

    static sm3dl::recomp::a32::ExecutionResult DispatchFallback(
        sm3dl::recomp::a32::FallbackReason reason, uint32_t pc,
        const sm3dl::recomp::a32::PackedOp& op,
        sm3dl::recomp::a32::GuestState& state,
        sm3dl::recomp::a32::MemoryBus& memory, void* user);
    NativeA32ProcessRunResult ApplyHostResult(
        NativeA32HostResult hostResult,
        const sm3dl::recomp::a32::ExecutionResult& exit,
        uint32_t defaultResumePc, uint32_t hostTransitions);
    NativeA32ProcessRunResult Fault(
        const sm3dl::recomp::a32::ExecutionResult& exit,
        uint32_t hostTransitions, std::string error);
    sm3dl::recomp::a32::GuestState& CurrentThreadState();
    NativeA32ThreadStatus& CurrentThreadStatus();
    bool SelectReadyThread();
    bool HasReadyThread() const;
    bool AllThreadsTerminated() const;
    void AddThreadTime(uint32_t threadId, uint64_t nanoseconds) noexcept;

    struct SecondaryThread {
        uint32_t Id = 0;
        uint32_t Priority = 0;
        uint32_t EntryAddress = 0;
        uint32_t Argument = 0;
        sm3dl::recomp::a32::GuestState State;
        NativeA32ThreadStatus Status = NativeA32ThreadStatus::Empty;
    };

    const std::atomic<bool>* mHostAttention = nullptr;
    const sm3dl::recomp::a32::Registry& mRegistry;
    NativeA32HostServices& mHostServices;
    // Place mMemory at offset +64 mod 128 so mMemory.mRangeGeneration (+56..63)
    // and mMemory.mRangeVersionsValid (+72) sit on distinct cache lines on both
    // 64-byte (Switch Cortex-A57) and 128-byte (Apple Silicon) CPUs.
    alignas(128) uint8_t mMemoryCacheLineOffset[64]{};
    NativeA32Memory mMemory;
    sm3dl::recomp::a32::GuestState mPrimaryThreadState;
    NativeA32ThreadStatus mPrimaryThreadStatus = NativeA32ThreadStatus::Empty;
    uint32_t mPrimaryThreadPriority = 0;
    uint32_t mPrimaryThreadEntryAddress = 0;
    uint32_t mPrimaryThreadArgument = 0;
    uint32_t mCurrentThreadId = 0;
    std::optional<uint32_t> mYieldingThread;
    bool mDeferSecondaryWorkers = false;
    uint32_t mTlsBaseAddress = 0;
    size_t mTlsSize = 0;
    size_t mNextTlsOffset = 0;
    std::deque<SecondaryThread> mSecondaryThreads;
    PendingFallback mPendingFallback;
    sm3dl::recomp::a32::BlockEntryCallback mBlockEntryCallback = nullptr;
    void* mBlockEntryUser = nullptr;
    std::vector<uint32_t> mBlockEntryFilterPcs;
    sm3dl::recomp::a32::NativeFunctionCallback mNativeFunctionCallback =
        nullptr;
    void* mNativeFunctionUser = nullptr;
    std::vector<uint32_t> mNativeFunctionPcs;
    sm3dl::recomp::a32::NativeBlockCallback mNativeBlockCallback = nullptr;
    void* mNativeBlockUser = nullptr;
    bool mTimingEnabled = false;
    NativeA32ProcessTimingStats mTimingStats;
    bool mThreadTimingEnabled = false;
    bool mGuestSpikeProfileEnabled = false;
    NativeA32GuestSpikeProfile mGuestSpikeProfile;
    bool mManualCompiledFunctions = false;
    std::array<NativeA32ThreadTime, kNativeA32ThreadTimeSlots> mThreadTimes{};
};

} // namespace Sm3dlNativeGame
