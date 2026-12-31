#include "sm3dl_native_a32_process.h"
#include "sm3dl_native_a32_memory_region.h"
#include "sm3dl_native_compiled_functions.h"
#include "sm3dl_native_load_boost.h"
#include "sm3dl_native_owner_call_adapter.h"
#include "sm3dl_native_true_aot_blocks.h"

#if defined(SM3DL_NATIVE_A32_AOT_TESTS)
#include "sm3dl_a32_generated.h"
#include "sm3dl_native_whole_aot_runtime.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <thread>

#include <nlohmann/json.hpp>

namespace {

constexpr uint32_t kEntry = 0x00001000U;
constexpr uint32_t kData = 0x00002000U;
constexpr uint32_t kStack = 0x00007000U;
constexpr uint32_t kTls = 0x00009000U;
constexpr uint32_t kInvokeEntry = kEntry + 0x20U;
constexpr uint32_t kInvokeReturn = 0x60000000U;

void Expect(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int32_t ScaleSmallSignedSample(int32_t value, int32_t coefficient) {
    return value < 0 ? -((coefficient * -value) >> 7)
                     : (coefficient * value) >> 7;
}

class TestHostServices final
    : public Sm3dlNativeGame::NativeA32HostServices {
  public:
    Sm3dlNativeGame::NativeA32HostResult HandleSvc(
        uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
        Sm3dlNativeGame::NativeA32Memory& memory,
        Sm3dlNativeGame::NativeA32HostContext& context) override {
        static_cast<void>(context);
        ++SvcCount;
        if (FirstSvc == 0) {
            FirstSvc = immediate;
        }
        if (immediate == 1U) {
            state.r[0] = 0x12345678U;
            if (!memory.Write32(kData, 0xA5A55A5AU)) {
                return {Sm3dlNativeGame::NativeA32HostAction::Fault,
                        std::nullopt, 0, "test SVC could not write guest data"};
            }
            return {Sm3dlNativeGame::NativeA32HostAction::Wait};
        }
        if (immediate == 2U) {
            uint32_t value = 0;
            StatePersisted = state.r[0] == 0x12345678U &&
                             memory.Read32(kData, &value) &&
                             value == 0xA5A55A5AU;
            return {Sm3dlNativeGame::NativeA32HostAction::Terminate};
        }
        if (immediate == 3U) {
            return {Sm3dlNativeGame::NativeA32HostAction::Terminate};
        }
        if (immediate == 4U) {
            state.r[0] ^= 0x00FF00FFU;
            if (WaitOnSvc4) {
                return {Sm3dlNativeGame::NativeA32HostAction::Wait};
            }
            return {Sm3dlNativeGame::NativeA32HostAction::Resume};
        }
        return {Sm3dlNativeGame::NativeA32HostAction::Fault, std::nullopt, 0,
                "unexpected test SVC"};
    }

    bool CompleteSynchronousWait(
        uint32_t immediate,
        const Sm3dlNativeGame::NativeA32HostResult& waitResult,
        sm3dl::recomp::a32::GuestState& state,
        Sm3dlNativeGame::NativeA32Memory& memory,
        Sm3dlNativeGame::NativeA32HostContext& context,
        std::string* error) override {
        static_cast<void>(state);
        static_cast<void>(memory);
        static_cast<void>(context);
        ++SynchronousWaitCompletionAttempts;
        if (immediate == 4U &&
            waitResult.Action ==
                Sm3dlNativeGame::NativeA32HostAction::Wait &&
            CompleteSvc4Wait) {
            ++SynchronousWaitCompletions;
            return true;
        }
        if (error != nullptr) {
            *error = "test synchronous wait cannot complete";
        }
        return false;
    }

    Sm3dlNativeGame::NativeA32HostResult HandleFallback(
        sm3dl::recomp::a32::FallbackReason reason, uint32_t pc,
        const sm3dl::recomp::a32::PackedOp& op,
        sm3dl::recomp::a32::GuestState& state,
        Sm3dlNativeGame::NativeA32Memory& memory) override {
        static_cast<void>(reason);
        static_cast<void>(pc);
        static_cast<void>(op);
        static_cast<void>(state);
        static_cast<void>(memory);
        ++FallbackCount;
        return {Sm3dlNativeGame::NativeA32HostAction::Fault, std::nullopt, 0,
                "expected test fallback fault"};
    }

    uint32_t SvcCount = 0;
    uint32_t FallbackCount = 0;
    uint32_t FirstSvc = 0;
    bool StatePersisted = false;
    bool WaitOnSvc4 = false;
    bool CompleteSvc4Wait = false;
    uint32_t SynchronousWaitCompletionAttempts = 0;
    uint32_t SynchronousWaitCompletions = 0;
};

class OwnerTransitionBudgetHostServices final
    : public Sm3dlNativeGame::NativeA32HostServices {
  public:
    Sm3dlNativeGame::NativeA32HostResult HandleSvc(
        uint32_t immediate, sm3dl::recomp::a32::GuestState&,
        Sm3dlNativeGame::NativeA32Memory&,
        Sm3dlNativeGame::NativeA32HostContext&) override {
        if (immediate != 4U) {
            return {
                Sm3dlNativeGame::NativeA32HostAction::Fault,
                std::nullopt,
                immediate,
                "unexpected owner-budget SVC",
            };
        }
        ++Calls;
        return {
            Sm3dlNativeGame::NativeA32HostAction::Resume,
            Calls < CallsBeforeReturn
                ? std::optional<uint32_t>{kInvokeEntry}
                : std::optional<uint32_t>{kInvokeReturn},
        };
    }

    uint32_t Calls = 0U;
    uint32_t CallsBeforeReturn = 1025U;
};

sm3dl::recomp::a32::Registry MakeTestRegistry() {
    static constexpr std::array<sm3dl::recomp::a32::PackedOp, 5> operations{{
        {0xEF000001U,
         sm3dl::recomp::a32::EncodeMetadata(
             sm3dl::recomp::a32::Opcode::Svc,
             sm3dl::recomp::a32::Condition::Al)},
        {0xEF000002U,
         sm3dl::recomp::a32::EncodeMetadata(
             sm3dl::recomp::a32::Opcode::Svc,
             sm3dl::recomp::a32::Condition::Al)},
        {0xEF000003U,
         sm3dl::recomp::a32::EncodeMetadata(
             sm3dl::recomp::a32::Opcode::Svc,
             sm3dl::recomp::a32::Condition::Al)},
        {0xEF000004U,
         sm3dl::recomp::a32::EncodeMetadata(
             sm3dl::recomp::a32::Opcode::Svc,
             sm3dl::recomp::a32::Condition::Al)},
        {0xEF000003U,
         sm3dl::recomp::a32::EncodeMetadata(
             sm3dl::recomp::a32::Opcode::Svc,
             sm3dl::recomp::a32::Condition::Al)},
    }};
    static const std::array<sm3dl::recomp::a32::Block, 5> blocks{{
        {kEntry, &operations[0], 1},
        {kEntry + 4U, &operations[1], 1},
        {kEntry + 0x10U, &operations[2], 1},
        {kInvokeEntry, &operations[3], 1},
        {kInvokeEntry + 4U, &operations[4], 1},
    }};
    static const sm3dl::recomp::a32::BlockShard shard{
        kEntry, kInvokeEntry + 4U, blocks.data(),
        static_cast<uint32_t>(blocks.size())};
    return {&shard, 1, nullptr, 0};
}

struct NativeEntryProbe {
    uint32_t Calls = 0U;
};

struct SynchronousReturnProbe {
    uint32_t Calls = 0U;
    uint32_t ObservedArgument = 0U;
};

struct OwnerCallProbe {
    Sm3dlNativeGame::NativeA32Process* Process = nullptr;
    Sm3dlNativeGame::NativeA32OwnerCallAdapter* Adapter = nullptr;
    uint32_t OuterCalls = 0U;
    uint32_t NestedCalls = 0U;
    bool NestedScopeRejected = false;
    bool ArgumentsMatched = false;
    std::string Error;
};

bool ExecuteSynchronousReturn(
    uint32_t pc, sm3dl::recomp::a32::GuestState& state,
    sm3dl::recomp::a32::MemoryBus&,
    sm3dl::recomp::a32::ExecutionResult* result, void* user) {
    auto& probe = *static_cast<SynchronousReturnProbe*>(user);
    if (pc != kInvokeEntry + 4U || result == nullptr) {
        return false;
    }
    ++probe.Calls;
    probe.ObservedArgument = state.r[0];
    state.r[15] = state.r[14];
    *result = {sm3dl::recomp::a32::ExitKind::Branch, state.r[15],
               sm3dl::recomp::a32::FallbackReason::None, 0U};
    return true;
}

bool ExecuteOwnerCallProbe(
    uint32_t pc, sm3dl::recomp::a32::GuestState& state,
    sm3dl::recomp::a32::MemoryBus& memory,
    sm3dl::recomp::a32::ExecutionResult* result, void* user) {
    auto& probe = *static_cast<OwnerCallProbe*>(user);
    if (result == nullptr || probe.Process == nullptr ||
        probe.Adapter == nullptr) {
        return false;
    }
    if (pc == kInvokeEntry) {
        ++probe.NestedCalls;
        uint32_t stack0 = 0U;
        uint32_t stack1 = 0U;
        probe.ArgumentsMatched =
            state.r[0] == 0x11111111U &&
            state.r[1] == 0x22222222U &&
            state.r[2] == 0x33333333U &&
            state.r[3] == 0x44444444U &&
            state.vfp[0] == 0x3F800000U &&
            state.vfp[1] == 0x40000000U &&
            memory.Read32(state.r[13], &stack0) &&
            memory.Read32(state.r[13] + 4U, &stack1) &&
            stack0 == 0x55555555U && stack1 == 0x66666666U;
        state.r[0] = 0xC001C0DEU;
        state.vfp[0] = 0x40400000U;
        state.r[15] = state.r[14];
        *result = {sm3dl::recomp::a32::ExitKind::Branch, state.r[15],
                   sm3dl::recomp::a32::FallbackReason::None, pc};
        return true;
    }
    if (pc != kEntry) {
        return false;
    }

    ++probe.OuterCalls;
    auto scope = probe.Adapter->BeginExecution(kEntry, state, &probe.Error);
    if (!scope) {
        return false;
    }
    auto nestedScope =
        probe.Adapter->BeginExecution(kInvokeEntry, state, nullptr);
    probe.NestedScopeRejected = !nestedScope;

    constexpr std::array<uint32_t, 2> stackArguments{
        0x55555555U,
        0x66666666U,
    };
    Sm3dlNativeGame::NativeA32OwnerGuestCall call;
    call.EntryAddress = kInvokeEntry;
    call.ReturnAddress = kInvokeReturn;
    call.CallerFrameSize = 0x40U;
    call.CoreArguments = {
        0x11111111U,
        0x22222222U,
        0x33333333U,
        0x44444444U,
    };
    call.CoreArgumentCount = call.CoreArguments.size();
    call.VfpArguments[0] = 0x3F800000U;
    call.VfpArguments[1] = 0x40000000U;
    call.VfpArgumentCount = 2U;
    call.StackArguments = stackArguments;
    Sm3dlNativeGame::NativeA32OwnerGuestCallResult callResult;
    if (!probe.Adapter->Invoke(call, &callResult, &probe.Error)) {
        return false;
    }
    state.r[0] = callResult.State.r[0];
    state.vfp[0] = callResult.State.vfp[0];
    scope.Reset();
    state.r[15] = kEntry + 0x10U;
    *result = {sm3dl::recomp::a32::ExitKind::Branch, state.r[15],
               sm3dl::recomp::a32::FallbackReason::None, pc};
    return true;
}

void TestSynchronousOriginalFunctionInvocation() {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 0x30> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map synchronous-call text");
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x100U, 0, 0, 0, 0},
               &error),
           "create synchronous-call thread");
    SynchronousReturnProbe probe;
    process.SetNativeFunctionCallback(&ExecuteSynchronousReturn, &probe,
                                      {kInvokeEntry + 4U});
    constexpr std::array<uint32_t, 1> arguments{0xA5A50000U};
    uint32_t returnValue = 0U;

    Expect(process.InvokeFunctionWithResult(
               kInvokeEntry, arguments, kInvokeReturn, &returnValue, &error),
           "synchronous original function did not return");
    Expect(probe.Calls == 1U &&
               probe.ObservedArgument == (arguments[0] ^ 0x00FF00FFU) &&
               returnValue == (arguments[0] ^ 0x00FF00FFU) &&
               process.PrimaryThreadState().r[0] == 0U &&
               process.PrimaryThreadState().r[15] == kEntry,
           "synchronous original function did not isolate register state");
}

void TestSynchronousFiniteWaitCompletion() {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    services.WaitOnSvc4 = true;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 0x30> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map synchronous-wait text");
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x100U, 0, 0, 0, 0},
               &error),
           "create synchronous-wait thread");
    SynchronousReturnProbe probe;
    process.SetNativeFunctionCallback(&ExecuteSynchronousReturn, &probe,
                                      {kInvokeEntry + 4U});
    constexpr std::array<uint32_t, 1> arguments{0xA5A50000U};
    uint32_t returnValue = 0U;

    Expect(!process.InvokeFunctionWithResult(
               kInvokeEntry, arguments, kInvokeReturn, &returnValue,
               &error) &&
               error.find("test synchronous wait cannot complete") !=
                   std::string::npos &&
               services.SynchronousWaitCompletionAttempts == 1U &&
               services.SynchronousWaitCompletions == 0U &&
               probe.Calls == 0U,
           "unresolved synchronous wait did not fail closed");

    services.CompleteSvc4Wait = true;
    error.clear();
    Expect(process.InvokeFunctionWithResult(
               kInvokeEntry, arguments, kInvokeReturn, &returnValue,
               &error),
           "finite synchronous wait did not resume guest execution");
    Expect(
        error.empty() && probe.Calls == 1U &&
            returnValue == (arguments[0] ^ 0x00FF00FFU) &&
            services.SynchronousWaitCompletionAttempts == 2U &&
            services.SynchronousWaitCompletions == 1U &&
            process.PrimaryThreadState().r[15] == kEntry,
        "finite synchronous wait did not preserve invocation state");
}

void TestSynchronousReturnAtRegisteredBlock() {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 0x30> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map registered-return text");
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x100U, 0, 0, 0, 0},
               &error),
           "create registered-return thread");
    SynchronousReturnProbe probe;
    process.SetNativeFunctionCallback(&ExecuteSynchronousReturn, &probe,
                                      {kInvokeEntry + 4U});
    constexpr std::array<uint32_t, 1> arguments{0x01020304U};
    uint32_t returnValue = 0U;

    Expect(process.InvokeFunctionWithResult(
               kInvokeEntry, arguments, kEntry + 0x10U, &returnValue,
               &error),
           "synchronous invocation ran through a registered return block");
    Expect(probe.Calls == 1U && services.SvcCount == 1U &&
               services.FirstSvc == 4U &&
               returnValue == (arguments[0] ^ 0x00FF00FFU),
           "registered return stop did not preserve callback composition");
}

void TestSourceOwnerCallAdapterReentrantDispatch() {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 0x30> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map source-owner text");
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x100U, 0, 0, 0, 0},
               &error),
           "create source-owner thread");

    Sm3dlNativeGame::NativeA32OwnerCallAdapter adapter(process);
    OwnerCallProbe probe{&process, &adapter};
    process.SetNativeFunctionCallback(
        &ExecuteOwnerCallProbe, &probe, {kEntry, kInvokeEntry});

    const auto run = process.Run();
    Expect(run.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated,
           "source-owner outer dispatch did not terminate");
    Expect(probe.Error.empty() && probe.OuterCalls == 1U &&
               probe.NestedCalls == 1U && probe.NestedScopeRejected &&
               probe.ArgumentsMatched && !adapter.IsActive(),
           "source-owner nested dispatch contract mismatch");
    Expect(process.PrimaryThreadState().r[0] == 0xC001C0DEU &&
               process.PrimaryThreadState().vfp[0] == 0x40400000U,
           "source-owner nested return values were not propagated");

    const auto* stackPointer = process.Memory().GetReadPointer(
        process.PrimaryThreadState().r[13] - 0x40U, 8U);
    Expect(stackPointer != nullptr &&
               adapter.ResolveRead(kEntry) == nullptr &&
               !adapter.ResolveGuestAddress(stackPointer).has_value(),
           "inactive source-owner adapter exposed guest memory");
}

void TestSourceOwnerCallAdapterPerCallBudget() {
    const auto registry = MakeTestRegistry();
    OwnerTransitionBudgetHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 0x30> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map owner-budget text");
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x100U, 0, 0, 0, 0},
               &error),
           "create owner-budget thread");

    Sm3dlNativeGame::NativeA32OwnerCallAdapter adapter(process);
    auto scope = adapter.BeginExecution(
        kEntry, process.PrimaryThreadState(), &error);
    Expect(static_cast<bool>(scope), "begin owner-budget execution");

    Sm3dlNativeGame::NativeA32OwnerGuestCall call;
    call.EntryAddress = kInvokeEntry;
    call.ReturnAddress = kInvokeReturn;
    Sm3dlNativeGame::NativeA32OwnerGuestCallResult result;
    Expect(!adapter.Invoke(call, &result, &error) &&
               error == "native A32 function exceeded host-transition limit",
           "default owner-call budget did not stop a long dispatch");

    services.Calls = 0U;
    call.Limits.MaxHostTransitions = 2048U;
    error.clear();
    Expect(adapter.Invoke(call, &result, &error) &&
               services.Calls == services.CallsBeforeReturn,
           "explicit owner-call transition budget was not honored");

    call.Limits.MaxHostTransitions = 0U;
    error.clear();
    Expect(!adapter.Invoke(call, &result, &error) &&
               error == "native A32 owner call limits must be nonzero",
           "owner-call adapter accepted a zero transition budget");
}

bool ExecuteNativeEntryProbe(
    uint32_t pc, sm3dl::recomp::a32::GuestState& state,
    sm3dl::recomp::a32::MemoryBus&,
    sm3dl::recomp::a32::ExecutionResult* result, void* user) {
    auto& probe = *static_cast<NativeEntryProbe*>(user);
    if (pc != kEntry || result == nullptr) {
        return false;
    }
    ++probe.Calls;
    state.r[0] = 0xC001C0DEU;
    *result = {sm3dl::recomp::a32::ExitKind::Branch, kEntry + 0x10U,
               sm3dl::recomp::a32::FallbackReason::None, 0U};
    return true;
}

void TestNativeFunctionAtDispatchEntry() {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 0x20> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map native-entry text");
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x100U, 0, 0, 0, 0},
               &error),
           "create native-entry thread");
    NativeEntryProbe probe;
    process.SetNativeFunctionCallback(
        &ExecuteNativeEntryProbe, &probe, {kEntry});

    const auto run = process.Run();
    Expect(run.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated &&
               probe.Calls == 1U && services.SvcCount == 1U &&
               services.FirstSvc == 3U &&
               process.PrimaryThreadState().r[0] == 0xC001C0DEU,
           "dispatch-entry native function did not bypass packed execution");
}

// A thread that ends while every other thread waits leaves the process
// waiting: it has not ended (the run used to report Terminated, and the
// window then closed the game: SM3DL's loader thread at a level load).
void TestThreadExitWhileOthersWait() {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 0x20> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map thread-exit text");
    Expect(process.MapRegion({"data", kData, 0x100U, true, false, {}},
                             &error),
           "map thread-exit data");
    // The primary thread has the higher priority: it runs first and waits.
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x1000U, 0,
                0, 0x10U, 0x03C00010U, 24U},
               &error),
           "create thread-exit primary thread");
    const auto worker = process.CreateThread(
        {kEntry + 0x10U, 0x11223344U, kData + 0x100U,
         0x10U, 0x03C00000U, 48U},
        &error);
    Expect(worker == 1U, "create thread-exit worker");
    const auto result = process.Run();
    Expect(services.FirstSvc == 1U &&
               process.ThreadStatus(*worker) ==
                   Sm3dlNativeGame::NativeA32ThreadStatus::Terminated &&
               result.Kind ==
                   Sm3dlNativeGame::NativeA32ProcessRunKind::Waiting,
           "a thread ending while the primary thread waits must leave the "
           "process waiting");
}

void TestPrioritySchedulerAndTls(bool testScheduler = true) {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 0x20> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map scheduler text");
    Expect(process.MapRegion({"data", kData, 0x100U, true, false, {}},
                             &error),
           "map scheduler data");
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x1000U, 0,
                0, 0x10U, 0x03C00010U, 48U},
               &error),
           "create scheduler primary thread");
    const auto worker = process.CreateThread(
        {kEntry + 0x10U, 0x11223344U, kData + 0x100U,
         0x10U, 0x03C00000U, 24U},
        &error);
    Expect(worker == 1U && process.ThreadCount() == 2U,
           "create secondary guest thread");
    const auto* workerState = process.ThreadState(*worker);
    Expect(workerState != nullptr && workerState->r[0] == 0x11223344U &&
               workerState->r[13] == kData + 0x100U &&
               workerState->thread_pointer == kTls + 0x200U,
           "secondary registers, stack and TLS initialization");

    if (testScheduler) {
      const auto result = process.Run();
      Expect(services.FirstSvc == 3U &&
               process.ThreadStatus(*worker) ==
                   Sm3dlNativeGame::NativeA32ThreadStatus::Terminated &&
               result.Kind ==
                   Sm3dlNativeGame::NativeA32ProcessRunKind::Waiting,
           "higher-priority worker must run before the primary thread");
    }
    // Movie services exceed the first page's eight TLS entries.
    for (uint32_t id = 2; id <= 17; ++id) {
        const auto extra = process.CreateThread(
            {kEntry + 0x10U, id, kData + 0x100U, 0x10U, 0x03C00000U, 24U}, &error);
        Expect(extra == id && process.ThreadState(id)->thread_pointer == kTls + id * 0x200U,
               "TLS must grow by pages without moving existing threads");
    }
    const auto grown = process.CaptureState();
    Expect(process.RestoreState(grown, &error), error.c_str());
    Expect(process.ThreadState(17)->thread_pointer == kTls + 17U * 0x200U,
           "extended TLS pages must survive savestate restore");
    auto background = grown;
    background["primary_thread_status"] =
        static_cast<uint32_t>(Sm3dlNativeGame::NativeA32ThreadStatus::Waiting);
    for (auto& thread : background["secondary_threads"]) thread["priority"] = 52U;
    Expect(process.RestoreState(background, &error) && process.OnlyBackgroundThreadsReady(),
           "background polling must not starve host event delivery");
    Expect(process.DispatchBlockBudget(1'000'000U) == 10'000U &&
               process.DispatchBlockBudget(128U) == 128U,
           "background work uses a bounded quantum without enlarging a smaller caller budget");
    background["primary_thread_priority"] = 48U;
    background["secondary_threads"][0]["priority"] = 24U;
    background["secondary_threads"][0]["status"] =
        static_cast<uint32_t>(Sm3dlNativeGame::NativeA32ThreadStatus::Ready);
    Expect(process.RestoreState(background, &error) && !process.OnlyBackgroundThreadsReady(),
           "foreground-priority service work must complete before host yield");
    Expect(process.PrimaryThreadWaiting() && !process.OnlySecondaryThreadsReady(),
           "elevated-priority interrupt/service threads (priority < primary) must never be throttled");
    Expect(process.DispatchBlockBudget(1'000'000U) == 1'000'000U,
           "foreground service work must retain its full dispatch budget");
    {
        background["current_thread_id"] = 1U;
        Expect(process.RestoreState(background, &error), error.c_str());
        Sm3dlNativeGame::ScopedNativeSecondaryBlockQuantum secScope(16'384U);
        Expect(process.DispatchBlockBudget(1'000'000U) == 1'000'000U,
               "scoped secondary block quantum must NOT throttle elevated-priority system threads");
    }
    // Peer-priority secondary worker (priority == primary, e.g. area/asset loader)
    // IS eligible for bounded secondary slices once primary & elevated threads wait.
    background["secondary_threads"][0]["priority"] = 48U;
    background["current_thread_id"] = 1U;
    Expect(process.RestoreState(background, &error) && !process.OnlyBackgroundThreadsReady() &&
               process.OnlySecondaryThreadsReady(),
           "OnlySecondaryThreadsReady must report peer-priority workers when primary and elevated threads wait");
    {
        Sm3dlNativeGame::ScopedNativeSecondaryBlockQuantum secScope(16'384U);
        Expect(process.DispatchBlockBudget(1'000'000U) == 16'384U &&
                   process.DispatchBlockBudget(4096U) == 4096U,
               "scoped secondary block quantum must bound peer-priority secondary workers");
    }
    Expect(process.DispatchBlockBudget(1'000'000U) == 1'000'000U,
           "secondary block quantum must restore to unbounded on scope exit");

    // Near-peer async loader (priority == primary - 1, e.g. sead ResourceMgr at
    // 47 when primary is 48) is also treated as a cooperatively sliced secondary
    // worker, and SetDeferSecondaryWorkers lets primary run ahead of it when
    // the refresh's secondary wall-clock budget has expired.
    background["secondary_threads"][0]["priority"] = 47U;
    background["current_thread_id"] = 1U;
    Expect(process.RestoreState(background, &error) && !process.OnlyBackgroundThreadsReady() &&
               process.OnlySecondaryThreadsReady(),
           "OnlySecondaryThreadsReady must include near-peer loaders at primary - 1");
    {
        Sm3dlNativeGame::ScopedNativeSecondaryBlockQuantum secScope(4096U);
        Expect(process.DispatchBlockBudget(1'000'000U) == 4096U,
               "scoped secondary block quantum must bound near-peer loaders at primary - 1");
    }
    background["primary_thread_status"] =
        static_cast<uint32_t>(Sm3dlNativeGame::NativeA32ThreadStatus::Ready);
    Expect(process.RestoreState(background, &error) && process.NextReadyThreadId() == 1U,
           "without deferral, priority 47 loader runs ahead of priority 48 primary");
    process.SetDeferSecondaryWorkers(true);
    Expect(process.NextReadyThreadId() == 0U,
           "with SetDeferSecondaryWorkers(true), primary runs ahead of priority 47 loader");
    process.SetDeferSecondaryWorkers(false);
    Expect(process.NextReadyThreadId() == 1U,
           "clearing SetDeferSecondaryWorkers restores priority 47 ahead of primary");

    // svcSleepThread(0) yields to the next ready thread of its own priority.
    const auto ready = static_cast<uint32_t>(Sm3dlNativeGame::NativeA32ThreadStatus::Ready);
    const auto waiting = static_cast<uint32_t>(Sm3dlNativeGame::NativeA32ThreadStatus::Waiting);
    auto equal = grown;
    equal["primary_thread_status"] = ready;
    equal["primary_thread_priority"] = 0x30U;
    for (auto& thread : equal["secondary_threads"]) {
        thread["priority"] = 0x38U;
        thread["status"] = waiting;
    }
    const uint32_t loader = equal["secondary_threads"][2]["id"].get<uint32_t>();
    const uint32_t later = equal["secondary_threads"][5]["id"].get<uint32_t>();
    equal["secondary_threads"][2]["priority"] = 0x30U;
    equal["secondary_threads"][2]["status"] = ready;
    equal["secondary_threads"][5]["priority"] = 0x30U;
    equal["secondary_threads"][5]["status"] = ready;
    Expect(process.RestoreState(equal, &error) && process.NextReadyThreadId() == 0U,
           "the primary thread runs first among threads of its priority");
    process.YieldThread(0U);
    Expect(process.NextReadyThreadId() == loader,
           "SleepThread(0) of the primary thread runs the next ready thread of its priority");
    process.YieldThread(loader);
    Expect(process.NextReadyThreadId() == 0U,
           "a yield of a thread that is not selected changes nothing");
    process.YieldThread(0U);
    equal["secondary_threads"][2]["status"] = waiting;
    Expect(process.RestoreState(equal, &error), error.c_str());
    process.YieldThread(0U);
    Expect(process.NextReadyThreadId() == later, "the yield skips threads that are not ready");
    equal["secondary_threads"][5]["priority"] = 0x31U;
    Expect(process.RestoreState(equal, &error), error.c_str());
    process.YieldThread(0U);
    Expect(process.NextReadyThreadId() == 0U,
           "a yield never runs a thread of lower priority");
    equal["secondary_threads"][5]["priority"] = 0x1AU;
    Expect(process.RestoreState(equal, &error) && process.NextReadyThreadId() == later,
           "a higher-priority ready thread runs first without a yield");
    process.YieldThread(later);
    Expect(process.NextReadyThreadId() == later,
           "a yield leaves a thread that has no peer of its priority running");
}

void TestProcessStateRoundTrip() {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 0x20> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error) &&
               process.MapRegion(
                   {"data", kData, 0x100U, true, false, {}}, &error) &&
               process.CreatePrimaryThread(
                   {kEntry, kStack, 0x1000U, kTls, 0x1000U, 0,
                    0, 0x10U, 0x03C00010U, 48U},
                   &error),
           "create state round-trip process");
    const auto waiting = process.Run();
    Expect(waiting.Kind ==
               Sm3dlNativeGame::NativeA32ProcessRunKind::Waiting,
           "state round-trip process did not reach wait boundary");

    const auto encoded = process.CaptureState();
    const auto bytes = nlohmann::json::to_msgpack(encoded);
    const auto decoded = nlohmann::json::from_msgpack(bytes);
    process.PrimaryThreadState().r[0] = 0U;
    Expect(process.Memory().Write32(kData, 0U) &&
               process.ResumePrimaryThread(std::nullopt, &error) &&
               process.Run().Kind ==
                   Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated,
           "mutate state round-trip process");
    Expect(process.RestoreState(decoded, &error), error.c_str());
    uint32_t restoredData = 0U;
    Expect(process.PrimaryThreadStatus() ==
               Sm3dlNativeGame::NativeA32ThreadStatus::Waiting &&
               process.PrimaryThreadState().r[0] == 0x12345678U &&
               process.Memory().Read32(kData, &restoredData) &&
               restoredData == 0xA5A55A5AU,
           "process state did not restore registers, scheduler and memory");
    Expect(process.ResumePrimaryThread(std::nullopt, &error) &&
               process.Run().Kind ==
                   Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated &&
               services.StatePersisted,
           "restored process did not resume deterministically");
}

void TestMemoryContract() {
    Sm3dlNativeGame::NativeA32Memory memory;
    const std::array<uint8_t, 4> initial{1, 2, 3, 4};
    std::string error;
    Expect(memory.MapRegion(
               {"readonly", 0x1000U, 0x100U, false, true, initial}, &error),
           "map read-only executable region");
    Expect(memory.MapRegion({"data", 0x2000U, 0x100U, true, false, {}},
                            &error),
           "map writable data region");
    Expect(memory.MapRegion({"fast", 0x4000U, 0x2000U, true, false, {}},
                            &error),
           "map page-aligned fast memory region");
    Expect(!memory.MapRegion({"overlap", 0x2080U, 0x100U, true, false, {}},
                             &error),
           "overlapping map must fail");
    uint32_t value = 0;
    Expect(memory.Read32(0x1000U, &value) && value == 0x04030201U,
           "initial bytes must be copied little-endian");
    Expect(!memory.Write32(0x1000U, 7U),
           "read-only guest memory must reject writes");
    Expect(memory.WriteHost<uint32_t>(0x1000U, 0x55667788U) &&
               memory.Read32(0x1000U, &value) && value == 0x55667788U &&
               !memory.Write32(0x1000U, 7U),
           "host-owned shared memory must remain writable without relaxing guest protection");
    Expect(memory.Read32(0x2000U, &value) && value == 0,
           "uninitialized guest data must be zero-filled");

    const auto* readOnlyPointer = memory.GetReadPointer(0x1002U, 2U);
    const auto* writablePointer = memory.GetReadPointer(0x20FFU, 1U);
    const uint32_t unrelatedStorage = 0U;
    Expect(readOnlyPointer != nullptr &&
               memory.GetGuestAddress(readOnlyPointer, 2U) == 0x1002U &&
               writablePointer != nullptr &&
               memory.GetGuestAddress(writablePointer, 1U) == 0x20FFU &&
               !memory.GetGuestAddress(writablePointer, 2U).has_value() &&
               !memory.GetGuestAddress(nullptr).has_value() &&
               !memory.GetGuestAddress(readOnlyPointer, 0U).has_value() &&
               !memory.GetGuestAddress(&unrelatedStorage).has_value(),
           "host-to-guest pointer mapping must preserve region bounds");

    Expect(memory.WriteFast<uint32_t>(0x4123U, 0xA1B2C3D4U) &&
               memory.ReadFast<uint32_t>(0x4123U, &value) &&
               value == 0xA1B2C3D4U,
           "non-virtual fast memory must preserve unaligned little-endian IO");
    uint16_t crossPage = 0;
    Expect(memory.WriteFast<uint16_t>(0x4FFFU, 0x7788U) &&
               memory.ReadFast<uint16_t>(0x4FFFU, &crossPage) &&
               crossPage == 0x7788U,
           "fast memory must preserve checked cross-page IO");
    Expect(!memory.WriteFast<uint32_t>(0x1000U, 7U),
           "fast memory must preserve read-only protection");

    Sm3dlNativeGame::NativeA32Memory copiedMemory = memory;
    Expect(copiedMemory.WriteFast<uint32_t>(0x4123U, 0x11223344U) &&
               copiedMemory.ReadFast<uint32_t>(0x4123U, &value) &&
               value == 0x11223344U,
           "copied fast memory must rebuild its host page view");
    Expect(memory.ReadFast<uint32_t>(0x4123U, &value) &&
               value == 0xA1B2C3D4U,
           "copied fast memory must not alias its source storage");
    const auto* copiedPointer = copiedMemory.GetReadPointer(0x4123U, 4U);
    Expect(copiedPointer != nullptr &&
               copiedMemory.GetGuestAddress(copiedPointer, 4U) == 0x4123U &&
               !memory.GetGuestAddress(copiedPointer, 4U).has_value(),
           "copied memory must reverse-map only its own backing storage");

    Expect(memory.Write32(0x2000U, 11U), "write exclusive seed");
    uint64_t loaded = 0;
    uint64_t token = 0;
    Expect(memory.LoadExclusive(0x2000U, 4, &loaded, &token, nullptr) &&
               loaded == 11U,
           "load-exclusive contract");
    Expect(memory.Write32(0x2004U, 12U), "intervening guest write");
    Expect(memory.StoreExclusive(0x2000U, 4, 13U, token, nullptr) ==
               sm3dl::recomp::a32::ExclusiveStoreResult::ReservationLost,
           "intervening write must invalidate exclusive token");
}

void TestMemoryFastBlockEquivalence() {
    using Sm3dlNativeGame::NativeA32Memory;
    std::string error;
    const auto prepare = [&](NativeA32Memory& memory) {
        Expect(memory.MapRegion({"data", 0x1101U, 0x4000U, true, false, {}}, &error) &&
                   memory.MapRegion({"rom", 0x8000U, 0x1000U, false, false, {}}, &error),
               "map fast-block memory");
        for (uint32_t address = 0x2000U; address < 0x5000U; address += 4U) {
            Expect(memory.Write32(address, address * 2654435761U), "seed memory");
        }
    };
    const auto sameState = [&](NativeA32Memory& checked, NativeA32Memory& fast,
                               const char* label) {
        Expect(checked.WriteGeneration() == fast.WriteGeneration() &&
                   checked.ContentFingerprint() == fast.ContentFingerprint() &&
                   checked.StateFingerprint() == fast.StateFingerprint(),
               label);
        for (uint32_t page = 0x2000U; page < 0x5000U; page += 0x1000U) {
            Expect(checked.RangeWriteGeneration(page, 4U) ==
                       fast.RangeWriteGeneration(page, 4U),
                   label);
        }
    };
    std::array<uint8_t, 48> block{};
    for (size_t index = 0; index < block.size(); ++index) {
        block[index] = static_cast<uint8_t>(0xA0U + index);
    }

    NativeA32Memory checked;
    NativeA32Memory fast;
    prepare(checked);
    prepare(fast);
    Expect(fast.SpanOnFastReadPage(0x2100U, 48U) &&
               fast.SpanOnFastWritePage(0x2100U, 48U) &&
               checked.WriteBytes(0x2100U, block) &&
               fast.WriteBytesFast(0x2100U, block),
           "an in-page block takes the fast form");
    sameState(checked, fast, "a fast block write equals the checked write");
    std::array<uint8_t, 48> readChecked{};
    std::array<uint8_t, 48> readFast{};
    Expect(checked.ReadBytes(0x2100U, readChecked) &&
               fast.ReadBytesFast(0x2100U, readFast) && readChecked == readFast &&
               readFast == block,
           "a fast block read equals the checked read");

    const auto declines = [&](NativeA32Memory& memory, uint32_t address,
                              size_t size, const char* label) {
        const uint64_t generation = memory.WriteGeneration();
        const uint64_t content = memory.ContentFingerprint();
        std::vector<uint8_t> bytes(size, 0xEEU);
        Expect(!memory.WriteBytesFast(address, bytes) &&
                   memory.WriteGeneration() == generation &&
                   memory.ContentFingerprint() == content,
               label);
    };
    declines(fast, 0x2FF0U, 48U, "a page-crossing block declines without effect");
    declines(fast, 0x1100U, 8U, "a partially mapped page declines");
    declines(fast, 0x8000U, 8U, "a read-only page declines writes");
    declines(fast, 0x9000U, 8U, "an unmapped page declines");
    declines(fast, 0x2100U, 0U, "an empty block declines");
    Expect(fast.SpanOnFastReadPage(0x8000U, 8U) &&
               !fast.SpanOnFastWritePage(0x8000U, 8U) &&
               !fast.SpanOnFastReadPage(0x9000U, 8U) &&
               !fast.ReadBytesFast(0x2FF0U, readFast),
           "fast span queries follow their pages");

    fast.EnableWriteTraceFingerprint(true);
    declines(fast, 0x2100U, 8U, "write tracing keeps the checked path");
    fast.EnableWriteTraceFingerprint(false);

    fast.SetWriteObserver([](uint32_t, size_t) {});
    Expect(fast.ObserveWrites(0x3100U, 16U), "observe a range");
    declines(fast, 0x3000U, 8U, "an observed page declines");

    const std::array ranges{std::pair<uint32_t, size_t>{0x4100U, 16U}};
    Expect(fast.DeferWrites(ranges, [](uint32_t, std::span<uint8_t> bytes) {
               std::fill(bytes.begin(), bytes.end(), 0x5AU);
               return true;
           }),
           "defer a device range");
    Expect(!fast.SpanOnFastReadPage(0x4000U, 4U) &&
               !fast.ReadBytesFast(0x4000U, std::span<uint8_t>(readFast.data(), 4U)),
           "a deferred page keeps the checked read");
    // Fingerprinting materializes deferred bytes, so probe the write first.
    const uint64_t beforeDeferredWrite = fast.WriteGeneration();
    const std::array<uint8_t, 4> deferredBytes{1U, 2U, 3U, 4U};
    Expect(!fast.WriteBytesFast(0x4000U, deferredBytes) &&
               fast.WriteGeneration() == beforeDeferredWrite,
           "a deferred page declines writes");
}

// The inline typed reads use a table that mirrors the page table's read
// pointers (mFlatRead). After every operation that changes a page's read
// pointer the two must agree, and typed reads must give the bytes.
// B54 part 3: the NativeA32Memory fields that the generated game code reads by offset (the .S generator's
// _OFF_MEM_*, the Rust translator's OFF_MEM_*), checked without changing the hands-off header: a member pointer
// named in an explicit instantiation's template argument is not access-checked, and the field's offset is then
// measured on a real object. tools/sm3dl/native_a32_runtime/test_aot_abi_offsets.py reads the expected values from
// the Expect lines of TestMemoryTranslatorOffsets: keep their form.
template <typename Tag, auto Member>
struct MemoryFieldProbe {
    friend std::ptrdiff_t MemoryFieldOffset(Tag, const Sm3dlNativeGame::NativeA32Memory& memory) {
        return reinterpret_cast<const char*>(&(memory.*Member)) - reinterpret_cast<const char*>(&memory);
    }
};
#define SM3DL_MEMORY_FIELD_TAG(Tag)                                                                        \
    struct Tag {                                                                                           \
        friend std::ptrdiff_t MemoryFieldOffset(Tag, const Sm3dlNativeGame::NativeA32Memory& memory);      \
    }
SM3DL_MEMORY_FIELD_TAG(RangeGenerationField);
SM3DL_MEMORY_FIELD_TAG(RangeGenerationBiasField);
SM3DL_MEMORY_FIELD_TAG(RangeVersionsValidField);
SM3DL_MEMORY_FIELD_TAG(FlatReadField);
SM3DL_MEMORY_FIELD_TAG(FastPageGroupsField);
#undef SM3DL_MEMORY_FIELD_TAG
template struct MemoryFieldProbe<RangeGenerationField, &Sm3dlNativeGame::NativeA32Memory::mRangeGeneration>;
template struct MemoryFieldProbe<RangeGenerationBiasField, &Sm3dlNativeGame::NativeA32Memory::mRangeGenerationBias>;
template struct MemoryFieldProbe<RangeVersionsValidField, &Sm3dlNativeGame::NativeA32Memory::mRangeVersionsValid>;
template struct MemoryFieldProbe<FlatReadField, &Sm3dlNativeGame::NativeA32Memory::mFlatRead>;
template struct MemoryFieldProbe<FastPageGroupsField, &Sm3dlNativeGame::NativeA32Memory::mFastPageGroups>;

void TestMemoryTranslatorOffsets() {
    const Sm3dlNativeGame::NativeA32Memory memory;
    Expect(MemoryFieldOffset(RangeGenerationField{}, memory) == 56, "MEM_RANGE_GEN: mRangeGeneration is not at 56");
    Expect(MemoryFieldOffset(RangeGenerationBiasField{}, memory) == 64, "MEM_RANGE_GEN_BIAS: mRangeGenerationBias is not at 64");
    Expect(MemoryFieldOffset(RangeVersionsValidField{}, memory) == 72, "MEM_VERSIONS_VALID: mRangeVersionsValid is not at 72");
    Expect(MemoryFieldOffset(FlatReadField{}, memory) == 80, "MEM_FLAT_READ: mFlatRead is not at 80");
    Expect(MemoryFieldOffset(FastPageGroupsField{}, memory) == 88, "MEM_FAST_GROUPS: mFastPageGroups is not at 88");
}

void TestMemoryFlatReadTable() {
    using Sm3dlNativeGame::NativeA32Memory;
    constexpr uint32_t kImage = 0x00100000U;
    constexpr uint32_t kData = 0x08000800U; // starts in the middle of a page
    std::vector<uint8_t> image(0x3000U);
    for (size_t index = 0; index < image.size(); ++index) {
        image[index] = static_cast<uint8_t>(index * 7U + (index >> 8U) + 3U);
    }
    const auto imageWord = [&](size_t offset) {
        return static_cast<uint32_t>(image[offset]) |
               (static_cast<uint32_t>(image[offset + 1U]) << 8U) |
               (static_cast<uint32_t>(image[offset + 2U]) << 16U) |
               (static_cast<uint32_t>(image[offset + 3U]) << 24U);
    };
    std::string error;
    NativeA32Memory memory;
    Expect(memory.MapRegion({"image", kImage, image.size(), false, true, image}, &error),
           "flat table: map image");
    Expect(memory.MapRegion({"data", kData, 0x2800U, true, false, {}}, &error),
           "flat table: map data");
    Expect(memory.WriteFast<uint32_t>(kData + 0x900U, 0xA1B2C3D4U) &&
               memory.WriteFast<uint32_t>(kData + 0x10U, 0x55667788U),
           "flat table: seed data");
    // wordsInline: the multi-word read completes inline (it declines, for
    // the per-word path, on a page without a typed entry).
    const auto check = [&](const NativeA32Memory& target, const char* what, bool wordsInline = true) {
        uint8_t byte = 0;
        uint16_t half = 0;
        uint32_t word = 0;
        std::array<uint32_t, 3> words{};
        Expect(target.FlatReadTableConsistent(), what);
        Expect(target.ReadFast<uint32_t>(kImage + 4U, &word) && word == imageWord(4U) &&
                   target.ReadFast<uint8_t>(kImage + 0x2FFFU, &byte) && byte == image[0x2FFFU] &&
                   target.ReadFast<uint16_t>(kImage + 0x1FFEU, &half) &&
                   half == (imageWord(0x1FFEU) & 0xFFFFU) &&
                   // Across two pages: the checked path.
                   target.ReadFast<uint32_t>(kImage + 0xFFEU, &word) && word == imageWord(0xFFEU) &&
                   target.ReadWordsFast(kImage + 0x1008U, words.data(), 3U) == wordsInline &&
                   (!wordsInline ||
                    (words[0] == imageWord(0x1008U) && words[2] == imageWord(0x1010U))) &&
                   !target.ReadWordsFast(kImage + 0xFFCU, words.data(), 3U) &&
                   // A page the region covers in part, and a whole page.
                   target.ReadFast<uint32_t>(kData + 0x10U, &word) && word == 0x55667788U &&
                   target.ReadFast<uint32_t>(kData + 0x900U, &word) && word == 0xA1B2C3D4U &&
                   !target.ReadFast<uint32_t>(kImage + 0x3000U, &word) &&
                   !target.ReadFast<uint8_t>(0x20000000U, &byte),
               what);
    };
    check(memory, "flat table: after mapping");

    const std::array<std::pair<uint32_t, uint32_t>, 1> watch{{{kImage + 0x1000U, kImage + 0x2000U}}};
    memory.SetRangeWatch(watch);
    check(memory, "flat table: with a watched range", false);
    memory.ClearRangeWatch();
    check(memory, "flat table: watch cleared");

    memory.EnableWriteTraceFingerprint(true);
    check(memory, "flat table: write trace on", false);
    memory.EnableWriteTraceFingerprint(false);
    check(memory, "flat table: write trace off");

    // A deferred device write: the page has no fast entry until a reader
    // asks for its bytes.
    const std::array<std::pair<uint32_t, size_t>, 1> deferred{{{kData + 0x1800U, 0x1000U}}};
    Expect(memory.DeferWrites(deferred,
                              [](uint32_t, std::span<uint8_t> output) {
                                  std::fill(output.begin(), output.end(), uint8_t{0x5AU});
                                  return true;
                              }),
           "flat table: defer a write");
    Expect(memory.FlatReadTableConsistent(), "flat table: write deferred");
    uint32_t deferredWord = 0;
    Expect(memory.ReadFast<uint32_t>(kData + 0x1810U, &deferredWord) && deferredWord == 0x5A5A5A5AU,
           "flat table: deferred bytes read");
    check(memory, "flat table: deferred write read back");
    Expect(memory.MaterializeDeferredWrites(), "flat table: materialize");
    check(memory, "flat table: deferred writes materialized");

    NativeA32Memory copy(memory);
    check(copy, "flat table: copy constructed");
    NativeA32Memory assigned;
    Expect(assigned.MapRegion({"other", 0x30000000U, 0x4000U, true, false, {}}, &error),
           "flat table: map other");
    Expect(assigned.FlatReadTableConsistent(), "flat table: other image");
    assigned = memory;
    check(assigned, "flat table: copy assigned");
    NativeA32Memory moved(std::move(copy));
    check(moved, "flat table: move constructed");
    uint8_t byte = 0;
    Expect(copy.FlatReadTableConsistent() && !copy.ReadFast<uint8_t>(kImage, &byte),
           "flat table: moved-from image has no fast page");
    assigned = std::move(moved);
    check(assigned, "flat table: move assigned");
    Expect(moved.FlatReadTableConsistent() && !moved.ReadFast<uint8_t>(kImage, &byte),
           "flat table: moved-from image after assignment");

    NativeA32Memory restored;
    Expect(restored.MapRegion({"stale", 0x40000000U, 0x2000U, true, false, {}}, &error) &&
               restored.RestoreState(memory.CaptureState(), &error),
           "flat table: restore state");
    check(restored, "flat table: state restored");
    Expect(!restored.ReadFast<uint8_t>(0x40000000U, &byte), "flat table: replaced image unmapped");
}

void TestMemoryRangeGenerations() {
    using Sm3dlNativeGame::NativeA32Memory;
    NativeA32Memory memory;
    std::string error;
    Expect(memory.MapRegion({"data", 0x1101U, 0x3000U, true, false, {}}, &error),
           "map partial boundary pages");
    const auto first = memory.RangeWriteGeneration(0x1200U, 4U);
    const auto second = memory.RangeWriteGeneration(0x2200U, 4U);
    Expect(first && second, "mapped ranges provide certificates");
    Expect(memory.WriteFast<uint32_t>(0x2200U, 17U) &&
               memory.RangeWriteGeneration(0x1200U, 4U) == first &&
               memory.RangeWriteGeneration(0x2200U, 4U) != second,
           "a native store must invalidate only its page");
    const auto beforeCrossing = memory.RangeWriteGeneration(0x2000U, 4U);
    Expect(memory.WriteFast<uint16_t>(0x1FFFU, 0x1234U) &&
               memory.RangeWriteGeneration(0x1200U, 4U) != first &&
               memory.RangeWriteGeneration(0x2000U, 4U) != beforeCrossing,
           "a checked crossing-page store must invalidate both pages");

    auto saved = memory.CaptureState();
    Expect(memory.Write32(0x2200U, 29U), "change snapshot bytes");
    const auto replaced = memory.RangeWriteGeneration(0x2200U, 4U);
    const auto architecturalGeneration = saved.at("write_generation").get<uint64_t>();
    Expect(memory.RestoreState(saved, &error) &&
               memory.WriteGeneration() == architecturalGeneration &&
               memory.RangeWriteGeneration(0x2200U, 4U) != replaced,
           "restore invalidates certificates without changing architectural generation");
    uint32_t word = 0;
    Expect(memory.Read32(0x2200U, &word) && word == 17U, "restore original bytes");

    const auto beforeDevice = memory.RangeWriteGeneration(0x3000U, 4U);
    const std::array ranges{std::pair<uint32_t, size_t>{0x3000U, 4U}};
    Expect(memory.DeferWrites(ranges, [](uint32_t, std::span<uint8_t> bytes) {
               std::fill(bytes.begin(), bytes.end(), 0x5AU);
               return true;
           }) && memory.RangeWriteGeneration(0x3000U, 4U) != beforeDevice &&
               memory.Read32(0x3000U, &word) && word == 0x5A5A5A5AU,
           "logical device publication invalidates before lazy readback");
    {
        // Deferred writes and the page pre-check of ResolveDeferredRead: a
        // read is resolved exactly when it overlaps a piece that is still
        // deferred, also after a write in the middle split the range and
        // when the read crosses a page boundary into the deferred range.
        NativeA32Memory lazy;
        Expect(lazy.MapRegion({"lazy", 0x10000U, 0x8000U, true, false, {}}, &error), "map lazy region");
        std::vector<std::pair<uint32_t, size_t>> resolved;
        const std::array lazyRanges{std::pair<uint32_t, size_t>{0x12F00U, 0x1200U},
                                    std::pair<uint32_t, size_t>{0x16000U, 0x100U}};
        Expect(lazy.DeferWrites(lazyRanges, [&](uint32_t address, std::span<uint8_t> bytes) {
                   resolved.emplace_back(address, bytes.size());
                   std::fill(bytes.begin(), bytes.end(), 0xA7U);
                   return true;
               }), "defer two ranges");
        uint8_t byte = 0;
        Expect(lazy.ReadBytes(0x11000U, {&byte, 1U}) && byte == 0U && lazy.ReadBytes(0x15FFFU, {&byte, 1U}) &&
                   byte == 0U && lazy.ReadBytes(0x14100U, {&byte, 1U}) && byte == 0U && resolved.empty(),
               "reads outside the deferred ranges resolve nothing");
        // Same page as the first range's start, below it.
        Expect(lazy.ReadBytes(0x12E00U, {&byte, 1U}) && byte == 0U && resolved.empty(),
               "a read in a deferred page but outside the range resolves nothing");
        // Writes outside the ranges (another page, and a deferred page
        // below the range) leave every piece deferred.
        Expect(lazy.Write8(0x11000U, 0x22U) && lazy.Write8(0x12E00U, 0x33U) && resolved.empty(),
               "writes outside the deferred ranges discard nothing");
        // A write in the middle splits the first range.
        Expect(lazy.Write8(0x13800U, 0x11U) && lazy.ReadBytes(0x13800U, {&byte, 1U}) && byte == 0x11U &&
                   resolved.empty(),
               "a guest write replaces the deferred byte without a readback");
        std::array<uint8_t, 0x20> across{};
        Expect(lazy.ReadBytes(0x12EF0U, across) && resolved.size() == 1U && resolved[0].first == 0x12F00U &&
                   resolved[0].second == 0x10U && across[0x0FU] == 0U && across[0x10U] == 0xA7U,
               "a read that reaches into the range resolves exactly the overlap");
        Expect(lazy.ReadBytes(0x13FFFU, {&byte, 1U}) && byte == 0xA7U && resolved.size() == 2U &&
                   resolved[1].first == 0x13FFFU,
               "the piece after the split is still deferred");
        std::array<uint8_t, 2> boundary{};
        Expect(lazy.ReadBytes(0x15FFFU, boundary) && boundary[0] == 0U && boundary[1] == 0xA7U &&
                   resolved.size() == 3U && resolved[2].first == 0x16000U && resolved[2].second == 1U,
               "a read crossing a page boundary into the second range resolves it");
        Expect(lazy.ReadBytes(0x160FFU, {&byte, 1U}) && byte == 0xA7U && resolved.size() == 4U,
               "the rest of the second range is still deferred");
    }
    auto* escaped = memory.GetWritePointer(0x2200U, 4U);
    Expect(escaped && !memory.RangeWriteGeneration(0x2200U, 4U),
           "an escaped writable pointer cannot yield an unchanged certificate");
    escaped[0] = 0x2CU;
    Expect(!memory.RangeWriteGeneration(0x2200U, 4U) &&
               memory.Read32(0x2200U, &word) && word == 0x2CU,
           "later untracked writes remain uncertified and visible");

    NativeA32Memory replacement;
    NativeA32Memory destination;
    Expect(replacement.MapRegion({"move", 0x1000U, 4096U, true, false, {}}, &error) &&
               destination.MapRegion({"move", 0x1000U, 4096U, true, false, {}}, &error) &&
               replacement.Write32(0x1000U, 11U) && destination.Write32(0x1000U, 22U),
           "prepare different images with identical architectural generations");
    const auto beforeMove = destination.RangeWriteGeneration(0x1000U, 4U);
    const auto movedGeneration = replacement.WriteGeneration();
    destination = std::move(replacement);
    Expect(destination.Read32(0x1000U, &word) && word == 11U &&
               destination.WriteGeneration() == movedGeneration &&
               destination.RangeWriteGeneration(0x1000U, 4U) != beforeMove,
           "moving a replacement image must invalidate destination certificates");
    Expect(replacement.MapRegion({"reused", 0x1000U, 4096U, true, false, {}}, &error) &&
               replacement.RangeWriteGeneration(0x1000U, 4U) != beforeMove,
           "reusing a moved-from image must not revive its certificates");

    NativeA32Memory batched;
    Expect(batched.MapRegion({"batch", 0x1000U, 0x3000U, true, false, {}}, &error),
           "map batched memory");
    const auto untouched = batched.RangeWriteGeneration(0x1000U, 4U);
    const auto crossing = batched.RangeWriteGeneration(0x2FFFU, 2U);
    const auto beforeBatch = batched.WriteGeneration();
    {
        Sm3dlNativeGame::NativeA32UnobservedMemory region(batched);
        Expect(region.WriteFast<uint16_t>(0x2FFFU, 0x1234U) &&
                   region.WriteFast<uint32_t>(0x2000U, 17U),
               "batched stores across a page boundary");
        Expect(!region.ReadFast<uint32_t>(0U, &word),
               "a checked fault must commit preceding batched stores");
    }
    uint16_t halfword = 0;
    Expect(batched.Read16(0x2FFFU, &halfword) && halfword == 0x1234U &&
               batched.Read32(0x2000U, &word) && word == 17U &&
               batched.WriteGeneration() == beforeBatch + 2U &&
               batched.RangeWriteGeneration(0x1000U, 4U) == untouched &&
               batched.RangeWriteGeneration(0x2FFFU, 2U) != crossing,
           "batched fault exits preserve bytes, write counts and range-local invalidation");
}

#if defined(SM3DL_NATIVE_A32_AOT_TESTS)
void TestWholeAotShiftAndFlagSemantics() {
    using Sm3dlNativeGame::Sm3dlAotShiftImmediate;
    using Sm3dlNativeGame::Sm3dlAotShiftRegister;
    const auto lslZero = Sm3dlAotShiftImmediate(0x80000001U, 0U, 0U, true);
    const auto lsr32 = Sm3dlAotShiftImmediate(0x80000001U, 1U, 0U, false);
    const auto asr32 = Sm3dlAotShiftImmediate(0x80000001U, 2U, 0U, false);
    const auto rrx = Sm3dlAotShiftImmediate(0x00000003U, 3U, 0U, true);
    const auto lslRegister32 =
        Sm3dlAotShiftRegister(0x80000001U, 0U, 32U, false);
    const auto rorRegister32 =
        Sm3dlAotShiftRegister(0x80000001U, 3U, 32U, false);
    Expect(lslZero.Value == 0x80000001U && lslZero.Carry &&
               lsr32.Value == 0U && lsr32.Carry &&
               asr32.Value == 0xFFFFFFFFU && asr32.Carry &&
               rrx.Value == 0x80000001U && rrx.Carry &&
               lslRegister32.Value == 0U && lslRegister32.Carry &&
               rorRegister32.Value == 0x80000001U && rorRegister32.Carry,
           "whole-AOT ARM shifter edge semantics differ");

    sm3dl::recomp::a32::GuestState guestState{};
    Sm3dlNativeGame::Sm3dlWholeAotFrame frame(guestState);
    frame.Guest.cpsr = sm3dl::recomp::a32::kFlagV;
    Sm3dlNativeGame::Sm3dlAotSetLogicalFlags(frame, 0U, true);
    Expect((frame.Guest.cpsr & sm3dl::recomp::a32::kFlagZ) != 0U &&
               (frame.Guest.cpsr & sm3dl::recomp::a32::kFlagC) != 0U &&
               (frame.Guest.cpsr & sm3dl::recomp::a32::kFlagV) != 0U,
           "whole-AOT logical flags did not preserve V");
    Expect(guestState.cpsr == frame.Guest.cpsr,
           "whole-AOT frame must update canonical guest state directly");
    const uint32_t sum = Sm3dlNativeGame::Sm3dlAotAddWithCarry(
        frame, 0x7FFFFFFFU, 0U, true, true);
    Expect(sum == 0x80000000U &&
               (frame.Guest.cpsr & sm3dl::recomp::a32::kFlagN) != 0U &&
               (frame.Guest.cpsr & sm3dl::recomp::a32::kFlagV) != 0U &&
               (frame.Guest.cpsr & sm3dl::recomp::a32::kFlagC) == 0U,
           "whole-AOT add-with-carry flags differ");
}

#if defined(SM3DL_NATIVE_WHOLE_AOT_TESTS)
void TestWholeAotNativeCurveDifferential() {
    using sm3dl::recomp::a32::ExitKind;
    constexpr uint32_t kEntry = 0x003087A4U;
    constexpr uint32_t kReturn = 0x60000000U;
    constexpr uint32_t kCurveReference = 0x00010000U;
    constexpr uint32_t kCurve = 0x00011000U;
    constexpr uint32_t kStackTop = 0x00021000U;

    Sm3dlNativeGame::NativeA32Memory armMemory;
    std::string error;
    Expect(armMemory.MapRegion(
               {"curve", 0x00010000U, 0x2000U, true, false, {}}, &error) &&
               armMemory.MapRegion(
                   {"stack", 0x00020000U, 0x2000U, true, false, {}}, &error),
           "map whole-AOT curve differential memory");
    Expect(armMemory.Write32(kCurveReference, kCurve) &&
               armMemory.Write32(kCurveReference + 4U, 0U) &&
               armMemory.Write8(kCurve, 1U) &&
               armMemory.Write32(kCurve + 4U, 2U) &&
               armMemory.Write32(kCurve + 0x10U, 0U) &&
               armMemory.Write32(kCurve + 0x14U, 0x41200000U) &&
               armMemory.Write32(kCurve + 0x18U, 10U) &&
               armMemory.Write32(kCurve + 0x1CU, 0x41A00000U),
           "seed whole-AOT native linear curve");
    auto aotMemory = armMemory;

    sm3dl::recomp::a32::GuestState armState{};
    armState.r[0] = kCurveReference;
    armState.r[4] = 0x44444444U;
    armState.r[5] = 0x55555555U;
    armState.r[6] = 0x66666666U;
    armState.r[13] = kStackTop;
    armState.r[14] = kReturn;
    armState.vfp[0] = 0x40A00000U;
    auto aotState = armState;

    const auto armResult = sm3dl::recomp::a32::Dispatch(
        sm3dl::recomp::GetA32GeneratedRegistry(), kEntry, armState,
        armMemory, nullptr, nullptr, 1000U);
    Expect(armResult.kind == ExitKind::MissingBlock &&
               armResult.pc == kReturn,
           "ARM native curve must return to the differential sentinel");

    sm3dl::recomp::a32::ExecutionResult aotResult{};
    Sm3dlNativeGame::ResetSm3dlCompiledFunctionStats();
    Expect(Sm3dlNativeGame::ExecuteSm3dlCompiledFunction(
               kEntry, aotState, aotMemory, &aotResult, nullptr) &&
               aotResult.kind == ExitKind::Branch &&
               aotResult.pc == kReturn,
           "whole-function AOT native curve must return directly");
    Expect(aotState.r == armState.r && aotState.cpsr == armState.cpsr &&
               aotState.fpscr == armState.fpscr &&
               aotState.vfp == armState.vfp &&
               aotState.thread_pointer == armState.thread_pointer &&
               aotState.exclusive_address == armState.exclusive_address &&
               aotState.exclusive_token == armState.exclusive_token &&
               aotState.exclusive_size == armState.exclusive_size &&
               aotState.exclusive_valid == armState.exclusive_valid &&
               aotState.vfp[0] == 0x41700000U,
           "whole-function AOT native curve state must match original ARM");

    std::array<uint8_t, 12> armStack{};
    std::array<uint8_t, 12> aotStack{};
    Expect(armMemory.ReadBytes(kStackTop - 12U, armStack) &&
               aotMemory.ReadBytes(kStackTop - 12U, aotStack) &&
               armStack == aotStack,
           "whole-function AOT stack effects must match original ARM");
    const auto stats = Sm3dlNativeGame::GetSm3dlCompiledFunctionStats();
    Expect(stats.WholeAotCalls == 1U &&
               stats.WholeAotMemoryFaults == 0U &&
               stats.WholeAotUnsupportedExits == 0U,
           "whole-function AOT differential must use the new backend");
}

void TestWholeAotAllocatorLeafDifferential() {
    using sm3dl::recomp::a32::ExitKind;
    constexpr uint32_t kEntry = 0x00477D30U;
    constexpr uint32_t kReturn = 0x60000000U;
    constexpr uint32_t kOwner = 0x00010000U;
    constexpr uint32_t kNode = 0x00012000U;
    constexpr uint32_t kNext = 0x00013000U;
    constexpr uint32_t kStackTop = 0x00021000U;
    constexpr std::array<uint8_t, 4> kLiteral{0x73U, 0x73U, 0U, 0U};

    Sm3dlNativeGame::NativeA32Memory armMemory;
    std::string error;
    Expect(armMemory.MapRegion(
               {"allocator", 0x00010000U, 0x4000U, true, false, {}},
               &error) &&
               armMemory.MapRegion(
                   {"stack", 0x00020000U, 0x2000U, true, false, {}},
                   &error) &&
               armMemory.MapRegion(
                   {"allocator_literal", 0x00477E2CU, kLiteral.size(),
                    false, false, kLiteral},
                   &error),
           "map whole-AOT allocator differential memory");
    Expect(armMemory.Write32(kOwner, kNode) &&
               armMemory.Write16(kNode + 2U, 1U) &&
               armMemory.Write32(kNode + 4U, 0x100U) &&
               armMemory.Write32(kNode + 8U, kNext) &&
               armMemory.Write16(kNext, 0x7373U),
           "seed whole-AOT allocator free list");
    auto aotMemory = armMemory;

    sm3dl::recomp::a32::GuestState armState{};
    armState.r[0] = kOwner;
    armState.r[1] = 0x20U;
    armState.r[4] = 0x44444444U;
    armState.r[5] = 0x55555555U;
    armState.r[13] = kStackTop;
    armState.r[14] = kReturn;
    auto aotState = armState;

    const auto armResult = sm3dl::recomp::a32::Dispatch(
        sm3dl::recomp::GetA32GeneratedRegistry(), kEntry, armState,
        armMemory, nullptr, nullptr, 1000U);
    Expect(armResult.kind == ExitKind::MissingBlock &&
               armResult.pc == kReturn,
           "ARM allocator leaf must return to the differential sentinel");

    sm3dl::recomp::a32::ExecutionResult aotResult{};
    Sm3dlNativeGame::ResetSm3dlCompiledFunctionStats();
    Expect(Sm3dlNativeGame::ExecuteSm3dlCompiledFunction(
               kEntry, aotState, aotMemory, &aotResult, nullptr) &&
               aotResult.kind == ExitKind::Branch &&
               aotResult.pc == kReturn,
           "whole-function AOT allocator leaf must return directly");
    Expect(aotState.r == armState.r && aotState.cpsr == armState.cpsr &&
               aotState.fpscr == armState.fpscr &&
               aotState.vfp == armState.vfp &&
               aotState.r[0] == kNode + 0x10U,
           "whole-function AOT allocator state must match original ARM");

    std::array<uint8_t, 0x1100> armData{};
    std::array<uint8_t, 0x1100> aotData{};
    std::array<uint8_t, 8> armStack{};
    std::array<uint8_t, 8> aotStack{};
    Expect(armMemory.ReadBytes(kNode, armData) &&
               aotMemory.ReadBytes(kNode, aotData) &&
               armData == aotData &&
               armMemory.ReadBytes(kStackTop - armStack.size(), armStack) &&
               aotMemory.ReadBytes(kStackTop - aotStack.size(), aotStack) &&
               armStack == aotStack,
           "whole-function AOT allocator memory effects must match ARM");
    const auto stats = Sm3dlNativeGame::GetSm3dlCompiledFunctionStats();
    Expect(stats.WholeAotCalls == 1U &&
               stats.WholeAotMemoryFaults == 0U &&
               stats.WholeAotUnsupportedExits == 0U,
           "allocator differential must use the whole-function backend");
}
#endif
#endif

void TestPersistentProcess() {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 8> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map process text");
    Expect(process.MapRegion({"data", kData, 0x100U, true, false, {}},
                             &error),
           "map process data");
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x100U, 0,
                0x55U, 0x10U, 0x03C00010U}, &error),
           "create persistent primary thread");
    Expect(process.PrimaryThreadState().r[13] == kStack + 0x1000U &&
               process.PrimaryThreadState().thread_pointer == kTls &&
               process.PrimaryThreadState().r[0] == 0x55U &&
               process.PrimaryThreadState().cpsr == 0x10U &&
               process.PrimaryThreadState().fpscr == 0x03C00010U,
           "register, stack and TLS initialization");

    const auto first = process.Run();
    Expect(first.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Waiting &&
               process.PrimaryThreadStatus() ==
                   Sm3dlNativeGame::NativeA32ThreadStatus::Waiting &&
               process.PrimaryThreadState().r[15] == kEntry + 4U,
           "first SVC must suspend at its continuation PC");
    Expect(process.ResumePrimaryThread(std::nullopt, &error),
           "resume persistent primary thread");
    const auto second = process.Run();
    Expect(second.Kind ==
               Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated &&
               services.SvcCount == 2 && services.StatePersisted,
           "register and memory state must persist across wait/resume");
}

// Thumb code (ctr_thumb_interpreter.h): a thread whose entry is a Thumb
// address runs SVC #4 in Thumb state, resumes at the next halfword, and (in
// the interpreter-dispatcher build) goes to ARM state with BX into the
// registry's SVC #3 block.
void TestThumbInterworking(bool armBlocks) {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    constexpr uint32_t kThumb = 0x00003000U;
    const std::array<uint8_t, 16> toArm{
        0x21, 0x20,             // movs r0, #0x21
        0x04, 0xDF,             // svc #4
        0x01, 0x49,             // ldr r1, [pc, #4]
        0x08, 0x47,             // bx r1
        0x00, 0x00, 0x00, 0x00, // (pad)
        0x10, 0x10, 0x00, 0x00, // kEntry + 0x10: svc #3 in ARM state
    };
    const std::array<uint8_t, 16> thumbOnly{
        0x21, 0x20, // movs r0, #0x21
        0x04, 0xDF, // svc #4
        0x03, 0xDF, // svc #3
    };
    const std::array<uint8_t, 8> code{};
    std::string error;
    Expect(process.MapRegion({"text", kEntry, code.size(), false, true, code}, &error) &&
               process.MapRegion({"thumb", kThumb, 16U, false, true,
                                  armBlocks ? std::span<const uint8_t>(toArm)
                                            : std::span<const uint8_t>(thumbOnly)},
                                 &error) &&
               process.MapRegion({"data", kData, 0x100U, true, false, {}}, &error),
           "map Thumb test regions");
    Expect(process.CreatePrimaryThread(
               {kThumb | 1U, kStack, 0x1000U, kTls, 0x100U, 0, 0U, 0x10U, 0x03C00000U}, &error),
           "create a thread at a Thumb entry");
    const auto run = process.Run();
    Expect(run.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated, "Thumb thread runs to its end");
    Expect(services.SvcCount == 2U && services.FirstSvc == 4U,
           "SVC from Thumb state, then the terminating SVC");
    Expect(process.PrimaryThreadState().r[0] == (0x21U ^ 0x00FF00FFU),
           "Thumb SVC resumes at the next halfword with the host's result");
}

// A dispatch fault reports the words at the top of the faulting thread's
// stack: Thumb code pushes a word and stops at an undefined instruction.
void TestFaultReportsGuestStack() {
    const sm3dl::recomp::a32::Registry emptyRegistry{};
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(emptyRegistry, services);
    constexpr uint32_t kThumb = 0x00003000U;
    const std::array<uint8_t, 8> thumb{
        0x5A, 0x20, // movs r0, #0x5A
        0x01, 0xB4, // push {r0}
        0x00, 0xDE, // udf #0
        0x00, 0x00,
    };
    std::string error;
    Expect(process.MapRegion({"thumb", kThumb, thumb.size(), false, true, thumb}, &error) &&
               process.MapRegion({"data", kData, 0x100U, true, false, {}}, &error),
           "map the stack-report regions");
    Expect(process.CreatePrimaryThread(
               {kThumb | 1U, kStack, 0x1000U, kTls, 0x100U, 0, 0U, 0x10U, 0x03C00000U}, &error),
           "create the stack-report thread");
    const auto run = process.Run();
    if (run.Kind != Sm3dlNativeGame::NativeA32ProcessRunKind::Faulted ||
        run.Error.find(" stack=0000005A") == std::string::npos) {
        throw std::runtime_error("a dispatch fault reports the pushed word at the top of the stack: " + run.Error);
    }
}

void TestFallbackBoundary() {
    const sm3dl::recomp::a32::Registry emptyRegistry{};
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(emptyRegistry, services);
    const std::array<uint8_t, 4> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map fallback text");
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x100U, 0, 0, 0, 0},
               &error),
           "create fallback thread");
    const auto result = process.Run();
    Expect(result.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Faulted &&
               services.FallbackCount == 1 &&
               result.Error == "expected test fallback fault",
           "missing block must cross the typed host boundary and fail closed");
}

struct BlockEntryProbe {
    uint32_t Calls = 0;
};

void CountBlockEntry(uint32_t pc, sm3dl::recomp::a32::GuestState& state,
                     sm3dl::recomp::a32::MemoryBus& memory, void* user) {
    static_cast<void>(state);
    static_cast<void>(memory);
    auto& probe = *static_cast<BlockEntryProbe*>(user);
    if (pc == kEntry) {
        ++probe.Calls;
    }
}

void TestBlockEntryCallback() {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 8> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map block-entry text");
    Expect(process.MapRegion({"data", kData, 0x100U, true, false, {}},
                             &error),
           "map block-entry data");
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x100U, 0, 0, 0, 0},
               &error),
           "create block-entry thread");
    BlockEntryProbe probe;
    process.SetBlockEntryCallback(&CountBlockEntry, &probe, {kEntry});
    const auto result = process.Run();
    Expect(result.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Waiting &&
               probe.Calls == 1U,
           "block-entry callback must observe the dispatched guest block");
}

void TestBlockEntryCallbackFilter() {
    const auto registry = MakeTestRegistry();
    TestHostServices services;
    Sm3dlNativeGame::NativeA32Process process(registry, services);
    const std::array<uint8_t, 8> code{};
    std::string error;
    Expect(process.MapRegion(
               {"text", kEntry, code.size(), false, true, code}, &error),
           "map filtered block-entry text");
    Expect(process.MapRegion({"data", kData, 0x100U, true, false, {}},
                             &error),
           "map filtered block-entry data");
    Expect(process.CreatePrimaryThread(
               {kEntry, kStack, 0x1000U, kTls, 0x100U, 0, 0, 0, 0},
               &error),
           "create filtered block-entry thread");
    BlockEntryProbe probe;
    process.SetBlockEntryCallback(&CountBlockEntry, &probe, {kEntry + 4U});
    const auto result = process.Run();
    Expect(result.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Waiting &&
               probe.Calls == 0U,
           "block-entry callback must ignore blocks outside its filter");
}

bool ExecuteManualCompiledFunctionForTest(
    uint32_t pc, sm3dl::recomp::a32::GuestState& state,
    Sm3dlNativeGame::NativeA32Memory& memory,
    sm3dl::recomp::a32::ExecutionResult* result) {
    return Sm3dlNativeGame::ExecuteSm3dlCompiledFunction(
        pc, state, memory, result, 1'000'000U, nullptr, nullptr, nullptr,
        nullptr, 0U, false, true, true, 0U);
}

void TestManualCompiledFunctionsDisabledByDefault() {
    const auto defaultEntries = Sm3dlNativeGame::Sm3dlCompiledFunctionEntryPoints();
    for (const uint32_t sm3dlPc : {0x00307BD8U, 0x0036C174U, 0x00371738U}) {
        Expect(std::find(defaultEntries.begin(), defaultEntries.end(), sm3dlPc) ==
                   defaultEntries.end(),
               "default compiled entry points must not advertise SM3DL manual overrides");
    }
    const auto manualEntries =
        Sm3dlNativeGame::Sm3dlCompiledFunctionEntryPoints(true, true);
    Expect(std::find(manualEntries.begin(), manualEntries.end(), 0x00371738U) !=
               manualEntries.end(),
           "explicit opt-in must expose manual compiled entry points for testing");

    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    Expect(memory.MapRegion({"copy", 0x1000U, 0x200U, true, false, {}}, &error),
           error.c_str());
    const std::array<uint8_t, 16> source{
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    Expect(memory.WriteBytes(0x1000U, source), "seed source bytes failed");
    sm3dl::recomp::a32::GuestState state{};
    state.r[0] = 0x1080U;
    state.r[1] = 0x1000U;
    state.r[2] = 16U;
    state.r[14] = 0x2000U;
    sm3dl::recomp::a32::ExecutionResult result{};
    Expect(!Sm3dlNativeGame::ExecuteSm3dlCompiledFunction(
               0x00371738U, state, memory, &result, 1'000'000U, nullptr,
               nullptr, nullptr, nullptr, 0U, false, false, false, 0U),
           "manual memcpy PC must not hijack execution when manual overrides are off");
#if !defined(SM3DL_NATIVE_WHOLE_AOT_TESTS)
    Expect(!Sm3dlNativeGame::ExecuteSm3dlCompiledFunction(
               0x00371738U, state, memory, &result, nullptr),
           "5-arg ExecuteSm3dlCompiledFunction must keep manual overrides off by default");
#endif
    std::array<uint8_t, 16> destination{};
    Expect(memory.ReadBytes(0x1080U, destination) &&
               destination == std::array<uint8_t, 16>{} &&
               state.r[0] == 0x1080U && state.r[1] == 0x1000U,
           "disabled manual compiled function mutated memory or registers");

    sm3dl::recomp::a32::Registry emptyRegistry;
    TestHostServices hostServices;
    Sm3dlNativeGame::NativeA32Process process(emptyRegistry, hostServices);
    Expect(!process.ManualCompiledFunctionsEnabled(),
           "NativeA32Process must disable manual compiled functions by default");
    process.SetManualCompiledFunctionsEnabled(true);
    Expect(process.ManualCompiledFunctionsEnabled(),
           "NativeA32Process must allow explicit manual compiled opt-in");
}

void TestCompiledRuntimeMemcpy() {
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    Expect(memory.MapRegion(
               {"copy", 0x1000U, 0x200U, true, false, {}}, &error),
           error.c_str());
    const std::array<uint8_t, 16> source{
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    Expect(memory.WriteBytes(0x1000U, source),
           "compiled memcpy source write failed");
    sm3dl::recomp::a32::GuestState state{};
    state.r[0] = 0x1080U;
    state.r[1] = 0x1000U;
    state.r[2] = static_cast<uint32_t>(source.size());
    state.r[14] = 0x2000U;
    sm3dl::recomp::a32::ExecutionResult result{};
    Expect(ExecuteManualCompiledFunctionForTest(
               0x00371738U, state, memory, &result),
           "compiled memcpy was not handled");
    std::array<uint8_t, 16> copied{};
    Expect(memory.ReadBytes(0x1080U, copied),
           "compiled memcpy destination read failed");
    Expect(copied == source, "compiled memcpy payload differs");
    Expect(state.r[0] == 0x1090U && state.r[1] == 0x1010U &&
               result.kind == sm3dl::recomp::a32::ExitKind::Branch &&
               result.pc == 0x2000U,
           "compiled memcpy ABI result differs");

    std::array<uint8_t, 16> aliasBefore{};
    Expect(memory.ReadBytes(0x1000U, aliasBefore),
           "compiled memcpy alias source read failed");
    state.r[0] = 0x1000U;
    state.r[1] = 0x1000U;
    state.r[2] = 16U;
    Expect(ExecuteManualCompiledFunctionForTest(
               0x00371738U, state, memory, &result),
           "same-address memcpy was not handled");
    std::array<uint8_t, 16> aliasAfter{};
    Expect(memory.ReadBytes(0x1000U, aliasAfter) && aliasAfter == aliasBefore &&
               state.r[0] == 0x1010U && state.r[1] == 0x1010U &&
               result.kind == sm3dl::recomp::a32::ExitKind::Branch &&
               result.pc == 0x2000U,
           "same-address memcpy ABI result differs");

    state.r[0] = 0x1004U;
    state.r[1] = 0x1000U;
    state.r[2] = 16U;
    Expect(!ExecuteManualCompiledFunctionForTest(
               0x00371738U, state, memory, &result),
           "overlapping memcpy must retain the ARM fallback");
}

void TestCompiledPicaRegisterRangeWriter() {
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    const std::array<uint8_t, 4> headerLiteral{0x00, 0x00, 0x0F, 0x00};
    Expect(memory.MapRegion(
               {"literal", 0x00307C7CU, headerLiteral.size(), false, true,
                headerLiteral},
               &error),
           error.c_str());
    Expect(memory.MapRegion(
               {"data", 0x1000U, 0x1000U, true, false, {}}, &error),
           error.c_str());
    Expect(memory.Write32(0x1008U, 0x1400U), "seed PICA writer cursor");
    Expect(memory.Write32(0x1100U, 0x01020304U) &&
               memory.Write32(0x1104U, 0x11121314U) &&
               memory.Write32(0x1108U, 0x21222324U),
           "seed PICA register values");
    Expect(memory.Write32(0x1200U, 0x5U) &&
               memory.Write32(0x1204U, 0x1100U),
           "seed stacked PICA writer arguments");

    sm3dl::recomp::a32::GuestState state{};
    state.r[0] = 0x1000U;
    state.r[1] = 0x82U;
    state.r[2] = 3U;
    state.r[3] = 1U;
    state.r[13] = 0x1200U;
    state.r[14] = 0x2000U;
    sm3dl::recomp::a32::ExecutionResult result{};
    Expect(ExecuteManualCompiledFunctionForTest(
               0x00307BD8U, state, memory, &result),
           "compiled PICA register writer was not handled");
    std::array<uint32_t, 4> words{};
    for (size_t index = 0; index < words.size(); ++index) {
        Expect(memory.Read32(0x1400U + static_cast<uint32_t>(index * 4U),
                             &words[index]),
               "read compiled PICA command word");
    }
    const uint32_t expectedHeader =
        0x000F0000U + (3U << 20U) | 0x82U | (5U << 16U) |
        0x80000000U;
    Expect(words == std::array<uint32_t, 4>{
                        0x01020304U, expectedHeader,
                        0x11121314U, 0x21222324U},
           "compiled PICA command payload differs");
    uint32_t cursor = 0U;
    Expect(memory.Read32(0x1008U, &cursor) && cursor == 0x1410U &&
               result.kind == sm3dl::recomp::a32::ExitKind::Branch &&
               result.pc == 0x2000U,
           "compiled PICA writer cursor or ABI result differs");
}

void TestCompiledPicaVertexFloatUniformWriter() {
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    const std::array<uint8_t, 4> configLiteral{0x21, 0x43, 0x65, 0x87};
    const std::array<uint8_t, 4> dataLiteral{0xBA, 0x0C, 0x00, 0x00};
    Expect(memory.MapRegion(
               {"config_literal", 0x00307D84U, configLiteral.size(), false,
                true, configLiteral},
               &error),
           error.c_str());
    Expect(memory.MapRegion(
               {"data_literal", 0x00307D88U, dataLiteral.size(), false, true,
                dataLiteral},
               &error),
           error.c_str());
    Expect(memory.MapRegion(
               {"data", 0x1000U, 0x1000U, true, false, {}}, &error),
           error.c_str());
    Expect(memory.Write32(0x1008U, 0x1400U),
           "seed float-uniform writer cursor");
    for (uint32_t index = 0U; index < 8U; ++index) {
        Expect(memory.Write32(0x1100U + index * 4U, 0x10000000U + index),
               "seed float-uniform input");
    }

    sm3dl::recomp::a32::GuestState state{};
    state.r[0] = 0x1000U;
    state.r[1] = 0x2C0U;
    state.r[2] = 2U;
    state.r[3] = 0x1100U;
    state.r[14] = 0x2000U;
    sm3dl::recomp::a32::ExecutionResult result{};
    Expect(ExecuteManualCompiledFunctionForTest(
               0x00307C94U, state, memory, &result),
           "compiled float-uniform writer was not handled");

    const std::array<uint32_t, 12> expected{
        0x800002C0U, 0x87654321U, 0x10000003U,
        (7U << 20U) | 0x00000CBAU, 0x10000002U, 0x10000001U,
        0x10000000U, 0x10000007U, 0x10000006U, 0x10000005U,
        0x10000004U, 0U,
    };
    std::array<uint32_t, expected.size()> words{};
    for (size_t index = 0; index < words.size(); ++index) {
        Expect(memory.Read32(0x1400U + static_cast<uint32_t>(index * 4U),
                             &words[index]),
               "read compiled float-uniform command word");
    }
    uint32_t cursor = 0U;
    Expect(words == expected && memory.Read32(0x1008U, &cursor) &&
               cursor == 0x1430U &&
               result.kind == sm3dl::recomp::a32::ExitKind::Branch &&
               result.pc == 0x2000U,
           "compiled float-uniform command or ABI result differs");
}

void TestCompiledPicaMaterialFramebufferAccess() {
    struct TestCase {
        uint16_t Type;
        uint16_t Flags;
        uint8_t AccessMode;
        uint8_t AccessOverride;
        uint8_t ColorAccess;
        uint8_t DepthAccess;
        std::array<uint32_t, 6> Expected;
    };
    const std::array cases{
        TestCase{0x7000U, 0U, 0U, 0U, 0U, 0U,
                 {0xFU, 0x803F0112U, 0xFU, 0U, 0U, 0U}},
        TestCase{0x6030U, 0U, 0U, 0U, 0U, 0U,
                 {0U, 0x803F0112U, 0U, 0U, 0U, 0U}},
        TestCase{0x6030U, 0xFU, 0U, 0U, 1U, 0U,
                 {0U, 0x803F0112U, 0xFU, 0x2U, 0U, 0U}},
        TestCase{0x6030U, 0x1U, 0U, 0U, 0U, 0U,
                 {0xFU, 0x803F0112U, 0xFU, 0U, 0U, 0U}},
        TestCase{0x6030U, 0xFU, 0U, 1U, 0U, 0U,
                 {0xFU, 0x803F0112U, 0xFU, 0U, 0U, 0U}},
        TestCase{0x6030U, 0x1U, 1U, 0U, 1U, 1U,
                 {0xFU, 0x803F0112U, 0xFU, 0x2U, 0x2U, 0U}},
        TestCase{0x6051U, 0U, 0U, 0U, 0U, 0U,
                 {0xFU, 0x803F0112U, 0xFU, 0x2U, 0U, 0U}},
    };

    for (size_t caseIndex = 0U; caseIndex < cases.size(); ++caseIndex) {
        constexpr uint32_t materialAddress = 0x1000U;
        constexpr uint32_t ownerAddress = 0x1100U;
        const uint32_t commandAddress =
            0x1200U + static_cast<uint32_t>(caseIndex * 0x40U);
        Sm3dlNativeGame::NativeA32Memory memory;
        std::string error;
        Expect(memory.MapRegion(
                   {"data", 0x1000U, 0x1000U, true, false, {}}, &error),
               error.c_str());
        const auto& test = cases[caseIndex];
        Expect(memory.Write32(materialAddress, ownerAddress) &&
                   memory.Write16(materialAddress + 0x0CU, test.Type) &&
                   memory.Write16(materialAddress + 0x0EU, test.Flags) &&
                   memory.Write8(materialAddress + 0x10U, test.AccessMode) &&
                   memory.Write8(materialAddress + 0x11U,
                                 test.AccessOverride) &&
                   memory.Write8(materialAddress + 0x12U,
                                 test.ColorAccess) &&
                   memory.Write8(materialAddress + 0x13U,
                                 test.DepthAccess) &&
                   memory.Write32(ownerAddress + 8U, commandAddress),
               "seed framebuffer-access material state");

        sm3dl::recomp::a32::GuestState state{};
        state.r[0] = materialAddress;
        state.r[14] = 0x3000U;
        sm3dl::recomp::a32::ExecutionResult result{};
        Expect(ExecuteManualCompiledFunctionForTest(
                   0x00313D6CU, state, memory, &result),
               "compiled framebuffer-access emitter was not handled");
        std::array<uint32_t, 6> actual{};
        for (size_t word = 0U; word < actual.size(); ++word) {
            Expect(memory.Read32(commandAddress +
                                     static_cast<uint32_t>(word * 4U),
                                 &actual[word]),
                   "read framebuffer-access command");
        }
        uint32_t cursor = 0U;
        Expect(actual == test.Expected &&
                   memory.Read32(ownerAddress + 8U, &cursor) &&
                   cursor == commandAddress + 24U &&
                   state.r[0] == ownerAddress &&
                   state.r[1] == commandAddress + 24U &&
                   state.r[2] == 0x6030U &&
                   result.kind == sm3dl::recomp::a32::ExitKind::Branch &&
                   result.pc == 0x3000U,
               "compiled framebuffer-access packet or ABI differs");
    }
}

void TestCompiledMtx3x4CopyIfDistinct() {
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    Expect(memory.MapRegion(
               {"data", 0x1000U, 0x1000U, true, false, {}}, &error),
           error.c_str());
    std::array<uint32_t, 12> expected{};
    for (uint32_t index = 0U; index < expected.size(); ++index) {
        expected[index] = 0x3F000000U + index;
        Expect(memory.Write32(0x1100U + index * 4U, expected[index]),
               "seed matrix source");
    }

    sm3dl::recomp::a32::GuestState state{};
    state.r[0] = 0x1104U;
    state.r[1] = 0x1100U;
    state.r[14] = 0x2000U;
    sm3dl::recomp::a32::ExecutionResult result{};
    Expect(ExecuteManualCompiledFunctionForTest(
               0x00372224U, state, memory, &result),
           "compiled matrix copy was not handled");
    for (size_t index = 0U; index < expected.size(); ++index) {
        uint32_t word = 0U;
        Expect(memory.Read32(0x1104U + static_cast<uint32_t>(index * 4U),
                             &word) &&
                   word == expected[index],
               "compiled overlapping matrix copy differs");
    }
    Expect(result.kind == sm3dl::recomp::a32::ExitKind::Branch &&
               result.pc == 0x2000U,
           "compiled matrix-copy ABI result differs");
}

void TestCompiledMtx3x4Multiply() {
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    Expect(memory.MapRegion(
               {"data", 0x1000U, 0x1000U, true, false, {}}, &error),
           error.c_str());
    const std::array<uint32_t, 12> left{
        0x3F800000U, 0x40000000U, 0x40400000U, 0x40800000U,
        0x40A00000U, 0x40C00000U, 0x40E00000U, 0x41000000U,
        0x41100000U, 0x41200000U, 0x41300000U, 0x41400000U,
    };
    const std::array<uint32_t, 12> identity{
        0x3F800000U, 0U, 0U, 0U,
        0U, 0x3F800000U, 0U, 0U,
        0U, 0U, 0x3F800000U, 0U,
    };
    Expect(memory.WriteBytes(
               0x1100U,
               std::span<const uint8_t>(
                   reinterpret_cast<const uint8_t*>(left.data()),
                   left.size() * sizeof(uint32_t))) &&
               memory.WriteBytes(
                   0x1200U,
                   std::span<const uint8_t>(
                       reinterpret_cast<const uint8_t*>(identity.data()),
                       identity.size() * sizeof(uint32_t))),
           "seed matrix-multiply inputs");

    sm3dl::recomp::a32::GuestState state{};
    state.r[0] = 0x1104U;
    state.r[1] = 0x1100U;
    state.r[2] = 0x1200U;
    state.r[14] = 0x2000U;
    state.fpscr = 0x03C00010U;
    sm3dl::recomp::a32::ExecutionResult result{};
    Expect(ExecuteManualCompiledFunctionForTest(
               0x0036C174U, state, memory, &result),
           "compiled matrix multiply was not handled");
    std::array<uint32_t, left.size()> output{};
    Expect(memory.ReadBytes(
               0x1104U,
               std::span<uint8_t>(reinterpret_cast<uint8_t*>(output.data()),
                                  output.size() * sizeof(uint32_t))) &&
               output == left,
           "compiled matrix multiply differs from identity product");
    Expect(std::equal(left.begin(), left.end(), state.vfp.begin()) &&
               std::equal(identity.begin() + 8, identity.end(),
                          state.vfp.begin() + 12) &&
               state.r[1] == 0x1114U && state.r[2] == 0x1220U &&
               result.kind == sm3dl::recomp::a32::ExitKind::Branch &&
               result.pc == 0x2000U,
           "compiled matrix-multiply ABI result differs");
}

void TestCompiledMeshCommandPacketSubmit() {
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    const std::array<uint8_t, 4> currentPointerLiteral{
        0x00, 0x20, 0x00, 0x00};
    const std::array<uint8_t, 4> statsPointerLiteral{
        0x00, 0x20, 0x00, 0x00};
    Expect(memory.MapRegion(
               {"current_pointer_literal", 0x002F9E60U,
                currentPointerLiteral.size(), false, true,
                currentPointerLiteral},
               &error),
           error.c_str());
    Expect(memory.MapRegion(
               {"stats_pointer_literal", 0x002F9C9CU,
                statsPointerLiteral.size(), false, true,
                statsPointerLiteral},
               &error),
           error.c_str());
    Expect(memory.MapRegion(
               {"data", 0x1000U, 0x2000U, true, false, {}}, &error),
           error.c_str());
    Expect(memory.Write32(0x1008U, 0x1100U) &&
               memory.Write32(0x1010U, 16U) &&
               memory.Write32(0x1014U, 0U) &&
               memory.Write32(0x2000U, 0x1400U),
           "seed mesh packet metadata");
    for (uint32_t index = 0U; index < 5U; ++index) {
        Expect(memory.Write32(0x1100U + index * 4U,
                              0xA0B00000U + index),
               "seed mesh packet words");
    }

    sm3dl::recomp::a32::GuestState state{};
    state.r[0] = 0x1000U;
    state.r[1] = 0x11111111U;
    state.r[2] = 0x22222222U;
    state.r[3] = 0x33333333U;
    state.r[14] = 0x3000U;
    sm3dl::recomp::a32::ExecutionResult result{};
    Expect(ExecuteManualCompiledFunctionForTest(
               0x00466E2CU, state, memory, &result),
           "compiled mesh-packet submit was not handled");
    for (uint32_t index = 0U; index < 4U; ++index) {
        uint32_t word = 0U;
        Expect(memory.Read32(0x1400U + index * 4U, &word) &&
                   word == 0xA0B00000U + index,
               "compiled mesh packet payload differs");
    }
    uint32_t commandPointer = 0U;
    Expect(memory.Read32(0x2000U, &commandPointer) &&
               commandPointer == 0x1410U && state.r[0] == 0x1410U &&
               state.r[1] == 0x2000U && state.r[2] == 0x1400U &&
               state.r[3] == 0x33333333U &&
               result.kind == sm3dl::recomp::a32::ExitKind::Branch &&
               result.pc == 0x3000U,
           "compiled mesh-packet cursor or ABI result differs");
}

void TestCompiledAudioFourChannelDelay() {
    constexpr uint32_t stateAddress = 0x1000U;
    constexpr uint32_t channelsAddress = 0x1200U;
    constexpr uint32_t inputAddress = 0x2000U;
    constexpr uint32_t delayAddress = 0x3000U;
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    Expect(memory.MapRegion(
               {"audio", stateAddress, 0x4000U, true, false, {}}, &error),
           error.c_str());
    Expect(memory.Write8(stateAddress + 0x56U, 1U) &&
               memory.Write8(stateAddress + 0x55U, 1U) &&
               memory.Write32(stateAddress + 0x1CU, delayAddress) &&
               memory.Write32(stateAddress + 0x2CU, 32U) &&
               memory.Write32(stateAddress + 0x3CU, 2U) &&
               memory.Write32(stateAddress + 0x40U, 0U) &&
               memory.Write32(stateAddress + 0x44U, 128U) &&
               memory.Write32(stateAddress + 0x48U, 64U) &&
               memory.Write32(stateAddress + 0x4CU, 64U) &&
               memory.Write32(channelsAddress, inputAddress),
           "seed four-channel delay metadata");

    std::array<uint32_t, 160> expectedOutput{};
    std::array<uint32_t, 160> expectedDelay{};
    int32_t expectedState = 32;
    for (uint32_t sample = 0U; sample < 160U; ++sample) {
        const int32_t input = 1000 + static_cast<int32_t>(sample);
        const int32_t delayed = 200 + static_cast<int32_t>(sample);
        Expect(memory.Write32(inputAddress + sample * 4U,
                              static_cast<uint32_t>(input)) &&
                   memory.Write32(delayAddress + sample * 4U,
                                  static_cast<uint32_t>(delayed)),
               "seed four-channel delay samples");
        expectedOutput[sample] = static_cast<uint32_t>(delayed);
        expectedState =
            (64 * (input - ScaleSmallSignedSample(delayed, 128)) +
             64 * expectedState) >>
            7;
        expectedDelay[sample] = static_cast<uint32_t>(expectedState);
    }

    sm3dl::recomp::a32::GuestState state{};
    state.r[0] = stateAddress;
    state.r[1] = channelsAddress;
    state.r[14] = 0x5000U;
    sm3dl::recomp::a32::ExecutionResult result{};
    Expect(ExecuteManualCompiledFunctionForTest(
               0x004A022CU, state, memory, &result),
           "compiled four-channel delay was not handled");
    for (uint32_t sample = 0U; sample < 160U; ++sample) {
        uint32_t output = 0U;
        uint32_t delayed = 0U;
        Expect(memory.Read32(inputAddress + sample * 4U, &output) &&
                   memory.Read32(delayAddress + sample * 4U, &delayed) &&
                   output == expectedOutput[sample] &&
                   delayed == expectedDelay[sample],
               "compiled four-channel delay samples differ");
    }
    uint32_t feedback = 0U;
    uint32_t cursor = 0U;
    Expect(memory.Read32(stateAddress + 0x2CU, &feedback) &&
               memory.Read32(stateAddress + 0x40U, &cursor) &&
               feedback == static_cast<uint32_t>(expectedState) &&
               cursor == 1U && result.pc == 0x5000U,
           "compiled four-channel delay state differs");
}

void TestCompiledAudioStereoReverb() {
    constexpr uint32_t stateAddress = 0x1000U;
    constexpr uint32_t channelsAddress = 0x1200U;
    const std::array<uint32_t, 2> inputAddresses{0x2000U, 0x3000U};
    const std::array<uint32_t, 2> primaryAddresses{0x4000U, 0x5000U};
    const std::array<uint32_t, 2> secondaryAddresses{0x6000U, 0x7000U};
    const std::array<uint32_t, 2> delayAAddresses{0x8000U, 0x9000U};
    const std::array<uint32_t, 2> delayBAddresses{0xA000U, 0xB000U};
    const std::array<uint32_t, 2> feedbackAddresses{0xC000U, 0xD000U};
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    Expect(memory.MapRegion(
               {"audio", stateAddress, 0xE000U, true, false, {}}, &error),
           error.c_str());
    Expect(memory.Write8(stateAddress + 0x100U, 1U) &&
               memory.Write32(stateAddress + 0x98U, 320U) &&
               memory.Write32(stateAddress + 0xA0U, 320U) &&
               memory.Write32(stateAddress + 0xA8U, 320U) &&
               memory.Write32(stateAddress + 0xACU, 320U) &&
               memory.Write32(stateAddress + 0xC0U, 320U) &&
               memory.Write32(stateAddress + 0xB8U, 64U) &&
               memory.Write32(stateAddress + 0xBCU, 64U) &&
               memory.Write32(stateAddress + 0xC8U, 64U) &&
               memory.Write32(stateAddress + 0xDCU, 64U) &&
               memory.Write32(stateAddress + 0xE0U, 64U) &&
               memory.Write32(stateAddress + 0xE8U, 16U),
           "seed stereo reverb metadata");

    std::array<std::array<uint32_t, 160>, 2> expectedOutputs{};
    std::array<std::array<uint32_t, 160>, 2> expectedDelayA{};
    std::array<std::array<uint32_t, 160>, 2> expectedDelayB{};
    std::array<std::array<uint32_t, 160>, 2> expectedFeedback{};
    std::array<int32_t, 2> expectedStates{10, 20};
    for (uint32_t channel = 0U; channel < 2U; ++channel) {
        Expect(memory.Write32(channelsAddress + channel * 4U,
                              inputAddresses[channel]) &&
                   memory.Write32(stateAddress + 0x38U + channel * 4U,
                                  primaryAddresses[channel]) &&
                   memory.Write32(stateAddress + 0x48U + channel * 4U,
                                  secondaryAddresses[channel]) &&
                   memory.Write32(stateAddress + 0x58U + channel * 8U,
                                  delayAAddresses[channel]) &&
                   memory.Write32(stateAddress + 0x5CU + channel * 8U,
                                  delayBAddresses[channel]) &&
                   memory.Write32(stateAddress + 0x78U + channel * 4U,
                                  feedbackAddresses[channel]) &&
                   memory.Write32(stateAddress + 0xCCU + channel * 4U,
                                  static_cast<uint32_t>(expectedStates[channel])),
               "seed stereo reverb channel metadata");
        for (uint32_t sample = 0U; sample < 160U; ++sample) {
            const int32_t input = 1000 + static_cast<int32_t>(channel * 100U + sample);
            const int32_t primary = 20 + static_cast<int32_t>(sample);
            const int32_t secondary = 30 + static_cast<int32_t>(sample);
            const int32_t delayA = 300 + static_cast<int32_t>(sample);
            const int32_t delayB = 100 + static_cast<int32_t>(sample);
            const int32_t feedback = 50 + static_cast<int32_t>(sample);
            Expect(memory.Write32(inputAddresses[channel] + sample * 4U,
                                  static_cast<uint32_t>(input)) &&
                       memory.Write32(primaryAddresses[channel] + sample * 4U,
                                      static_cast<uint32_t>(primary)) &&
                       memory.Write32(secondaryAddresses[channel] + sample * 4U,
                                      static_cast<uint32_t>(secondary)) &&
                       memory.Write32(delayAAddresses[channel] + sample * 4U,
                                      static_cast<uint32_t>(delayA)) &&
                       memory.Write32(delayBAddresses[channel] + sample * 4U,
                                      static_cast<uint32_t>(delayB)) &&
                       memory.Write32(feedbackAddresses[channel] + sample * 4U,
                                      static_cast<uint32_t>(feedback)),
                   "seed stereo reverb samples");
            expectedDelayA[channel][sample] = static_cast<uint32_t>(
                ScaleSmallSignedSample(delayA, 64) + secondary);
            expectedDelayB[channel][sample] = static_cast<uint32_t>(
                secondary + ScaleSmallSignedSample(delayB, 64));
            const int32_t mixedFeedback =
                delayA - delayB + ScaleSmallSignedSample(feedback, 64);
            expectedFeedback[channel][sample] =
                static_cast<uint32_t>(mixedFeedback);
            const int32_t feedbackDifference =
                feedback - ScaleSmallSignedSample(mixedFeedback, 64);
            const int32_t filtered =
                feedbackDifference -
                ((16 * (expectedStates[channel] + feedbackDifference)) >> 7);
            expectedStates[channel] = filtered;
            expectedOutputs[channel][sample] = static_cast<uint32_t>(
                (filtered * 64 + primary * 64) >> 7);
        }
    }

    sm3dl::recomp::a32::GuestState state{};
    state.r[0] = stateAddress;
    state.r[1] = channelsAddress;
    state.r[14] = 0xF000U;
    sm3dl::recomp::a32::ExecutionResult result{};
    Expect(ExecuteManualCompiledFunctionForTest(
               0x004A0338U, state, memory, &result),
           "compiled stereo reverb was not handled");
    for (uint32_t channel = 0U; channel < 2U; ++channel) {
        for (uint32_t sample = 0U; sample < 160U; ++sample) {
            uint32_t output = 0U;
            uint32_t delayA = 0U;
            uint32_t delayB = 0U;
            uint32_t feedback = 0U;
            Expect(memory.Read32(inputAddresses[channel] + sample * 4U,
                                 &output) &&
                       memory.Read32(delayAAddresses[channel] + sample * 4U,
                                     &delayA) &&
                       memory.Read32(delayBAddresses[channel] + sample * 4U,
                                     &delayB) &&
                       memory.Read32(feedbackAddresses[channel] + sample * 4U,
                                     &feedback) &&
                       output == expectedOutputs[channel][sample] &&
                       delayA == expectedDelayA[channel][sample] &&
                       delayB == expectedDelayB[channel][sample] &&
                       feedback == expectedFeedback[channel][sample],
                   "compiled stereo reverb samples differ");
        }
        uint32_t channelState = 0U;
        Expect(memory.Read32(stateAddress + 0xCCU + channel * 4U,
                             &channelState) &&
                   channelState == static_cast<uint32_t>(expectedStates[channel]),
               "compiled stereo reverb channel state differs");
    }
    for (const uint32_t offset :
         std::array<uint32_t, 5>{0x9CU, 0xA4U, 0xB0U, 0xB4U, 0xC4U}) {
        uint32_t cursor = 0U;
        Expect(memory.Read32(stateAddress + offset, &cursor) && cursor == 160U,
               "compiled stereo reverb cursor differs");
    }
    Expect(result.pc == 0xF000U,
           "compiled stereo reverb ABI result differs");
}

void TestTrueAotBgCheckClearBlock() {
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    Expect(memory.MapRegion(
               {"data", 0x1000U, 0x1000U, true, false, {}}, &error),
           error.c_str());
    Expect(memory.Write32(0x104CU, 0x1100U),
           "seed true-AOT clear-block base");
    sm3dl::recomp::a32::GuestState state{};
    state.r[0] = 0x1100U;
    state.r[1] = 2U;
    state.r[5] = 0xABU;
    state.r[8] = 0x1000U;
    state.cpsr = sm3dl::recomp::a32::kFlagV;
    sm3dl::recomp::a32::ExecutionResult result{};
    Sm3dlNativeGame::ResetSm3dlTrueAotBlockStats();
    Expect(Sm3dlNativeGame::ExecuteSm3dlTrueAotBlock(
               0x003247B0U, state, memory, &result, nullptr) &&
               result.kind == sm3dl::recomp::a32::ExitKind::Fallthrough &&
               result.pc == 0x003247C4U && state.r[0] == 0x1102U,
           "true-AOT clear loop differs");
    uint8_t first = 0U;
    uint8_t second = 0U;
    const auto stats = Sm3dlNativeGame::GetSm3dlTrueAotBlockStats();
    Expect(memory.Read8(0x1100U, &first) && memory.Read8(0x1101U, &second) &&
               first == 0xABU && second == 0xABU && stats.Calls == 1U &&
               stats.Iterations == 2U && stats.MemoryFaults == 0U &&
               (state.cpsr & sm3dl::recomp::a32::kFlagZ) != 0U &&
               (state.cpsr & sm3dl::recomp::a32::kFlagC) != 0U &&
               (state.cpsr & sm3dl::recomp::a32::kFlagV) == 0U,
           "true-AOT clear block memory, flags, or stats differ");
}

void TestTrueAotCopyU32x16Loop() {
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    Expect(memory.MapRegion(
               {"data", 0x1000U, 0x1000U, true, false, {}}, &error),
           error.c_str());
    std::array<uint32_t, 16> expected{};
    for (uint32_t index = 0U; index < expected.size(); ++index) {
        expected[index] = 0xA0B00000U + index;
        Expect(memory.Write32(0x1100U + index * 4U, expected[index]),
               "seed true-AOT copy-loop source");
    }

    sm3dl::recomp::a32::GuestState state{};
    state.r[4] = 0x1200U;
    state.r[5] = 0x1100U;
    state.r[7] = 0U;
    state.r[8] = 0U;
    state.r[10] = 0xFFFFFFFFU;
    state.cpsr = sm3dl::recomp::a32::kFlagV;
    sm3dl::recomp::a32::ExecutionResult result{};
    Sm3dlNativeGame::ResetSm3dlTrueAotBlockStats();
    Expect(Sm3dlNativeGame::ExecuteSm3dlTrueAotBlock(
               0x00303C70U, state, memory, &result, nullptr) &&
               result.kind == sm3dl::recomp::a32::ExitKind::Fallthrough &&
               result.pc == 0x00303CB8U,
           "true-AOT copy region was not handled");
    for (uint32_t index = 0U; index < expected.size(); ++index) {
        uint32_t actual = 0U;
        Expect(memory.Read32(0x1200U + index * 4U, &actual) &&
                   actual == expected[index],
               "true-AOT copy-loop payload differs");
    }
    const auto stats = Sm3dlNativeGame::GetSm3dlTrueAotBlockStats();
    Expect(state.r[0] == 0x113CU && state.r[1] == 0x123CU &&
               state.r[2] == 0U && state.r[4] == 0x1240U &&
               state.r[7] == 16U && state.r[8] == 1U &&
               state.r[9] == 1U && stats.Calls == 1U &&
               stats.Iterations == 1U && stats.MemoryFaults == 0U &&
               (state.cpsr & sm3dl::recomp::a32::kFlagZ) != 0U &&
               (state.cpsr & sm3dl::recomp::a32::kFlagC) != 0U &&
               (state.cpsr & sm3dl::recomp::a32::kFlagV) == 0U,
           "true-AOT copy-loop registers, flags, or stats differ");
}

void TestTrueAotNativeCurveType2Scan() {
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    Expect(memory.MapRegion(
               {"curve", 0x1100U, 0x100U, true, false, {}}, &error),
           error.c_str());
    Expect(memory.Write32(0x1110U, 0U) &&
               memory.Write32(0x1120U, 10U) &&
               memory.Write32(0x1130U, 20U),
           "seed true-AOT native-curve key frames");

    sm3dl::recomp::a32::GuestState state{};
    state.r[1] = 3U;
    state.r[2] = 0x1100U;
    state.vfp[0] = 0x41700000U;
    state.fpscr = 0x03C00010U;
    sm3dl::recomp::a32::ExecutionResult result{};
    Sm3dlNativeGame::ResetSm3dlTrueAotBlockStats();
    Expect(Sm3dlNativeGame::ExecuteSm3dlTrueAotBlock(
               0x00308910U, state, memory, &result, nullptr) &&
               result.kind == sm3dl::recomp::a32::ExitKind::Branch &&
               result.pc == 0x0030894CU,
           "true-AOT native-curve scan was not handled");
    const auto stats = Sm3dlNativeGame::GetSm3dlTrueAotBlockStats();
    Expect(state.r[0] == 2U && state.r[2] == 0x1130U &&
               state.r[6] == 20U && state.vfp[1] == state.vfp[0] &&
               state.vfp[2] == 0x41A00000U &&
               (state.cpsr & 0xF0000000U) == 0x20000000U &&
               (state.fpscr & 0xF0000000U) == 0x20000000U &&
               stats.Calls == 1U && stats.Iterations == 1U &&
               stats.MemoryFaults == 0U,
           "true-AOT native-curve scan state differs");
}

void TestHotRegionsAndSinglePassRangeGenerations() {
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    // Map 6 regions of varying sizes so top-3 hot regions and fallback
    // smaller regions are both exercised across incremental MapRegion calls.
    Expect(memory.MapRegion({"small_lo", 0x00100000U, 0x00004000U, true, false, {}}, &error),
           "map small_lo failed");
    Expect(memory.MapRegion({"heap_big", 0x14000000U, 0x00020000U, true, false, {}}, &error),
           "map heap_big failed");
    Expect(memory.MapRegion({"vram", 0x1F000000U, 0x00010000U, true, false, {}}, &error),
           "map vram failed");
    Expect(memory.MapRegion({"app_heap", 0x08000000U, 0x00018000U, true, false, {}}, &error),
           "map app_heap failed");
    Expect(memory.MapRegion({"code_ro", 0x00200000U, 0x00008000U, false, true, {}}, &error),
           "map code_ro failed");
    Expect(memory.MapRegion({"small_hi", 0x30000000U, 0x00002000U, true, false, {}}, &error),
           "map small_hi failed");

    // Every region (hot top-3 AND fallback 4th/5th/6th) must report exact flags.
    Expect(memory.IsMapped(0x14000000U, 0x00020000U) && memory.IsWritable(0x14000000U, 0x4000U),
           "hot region 0 mapped+writable");
    Expect(memory.IsMapped(0x08000000U, 0x00018000U) && !memory.IsExecutable(0x08000000U, 0x1000U),
           "hot region 1 mapped+non-exec");
    Expect(memory.IsMapped(0x1F000000U, 0x00010000U), "hot region 2 mapped");
    Expect(memory.IsMapped(0x00200000U, 0x00008000U) && memory.IsExecutable(0x00200000U, 0x1000U) &&
               !memory.IsWritable(0x00200000U, 0x1000U),
           "fallback region 3 ro+exec");
    Expect(memory.IsMapped(0x00100000U, 0x00004000U), "fallback small_lo mapped");
    Expect(memory.IsMapped(0x30000000U, 0x00002000U), "fallback small_hi mapped");
    Expect(!memory.IsMapped(0x1401F000U, 0x2000U), "range past end of hot region rejected");
    Expect(!memory.IsMapped(0x13FFF000U, 0x2000U), "range before start of hot region rejected");

    // Single-pass 4-way unrolled RangeWriteGeneration across 1..15 pages:
    // test max generation landing in every unrolled lane [0..3] and tail.
    const uint32_t base = 0x14000000U;
    for (uint32_t pageCount = 1U; pageCount <= 15U; ++pageCount) {
        const size_t spanBytes = static_cast<size_t>(pageCount) * 4096U;
        const auto uniform = memory.RangeWriteGeneration(base, spanBytes);
        Expect(uniform.has_value() && *uniform != 0U, "uniform span has non-zero generation");
        for (uint32_t targetPage = 0U; targetPage < pageCount; ++targetPage) {
            Expect(memory.Write32(base + targetPage * 4096U + 16U, 0x12340000U + targetPage),
                   "write target page");
            const auto pageGen = memory.RangeWriteGeneration(base + targetPage * 4096U, 4096U);
            const auto spanGen = memory.RangeWriteGeneration(base, spanBytes);
            Expect(pageGen.has_value() && spanGen.has_value() && *spanGen == *pageGen,
                   "single-pass scan finds exact max generation in every lane/tail");
        }
    }

    // Move assignment preserves hot-region lookup and range generation semantics.
    Sm3dlNativeGame::NativeA32Memory moved;
    moved = std::move(memory);
    Expect(moved.IsMapped(0x14000000U, 0x00020000U) && moved.IsMapped(0x30000000U, 0x00002000U),
           "moved memory keeps hot and fallback regions");
    const auto movedGen = moved.RangeWriteGeneration(0x14000000U, 10U * 4096U);
    Expect(movedGen.has_value() && *movedGen != 0U, "moved memory range generation valid");
}

void TestMultiRangeDeferredWritesMergeAndDiscard() {
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    constexpr uint32_t kBase = 0x1F100000U;
    constexpr uint32_t kStride = 8192U;
    constexpr uint32_t kSpanLen = 7680U; // 512-byte gap between 50 strided spans
    Expect(memory.MapRegion({"vram", kBase, 0x00100000U, true, false, {}}, &error),
           error.c_str());

    // Build 50 strided ranges in reverse order to exercise sorting + merge.
    std::vector<std::pair<uint32_t, size_t>> ranges;
    ranges.reserve(50U);
    for (int i = 49; i >= 0; --i) {
        ranges.emplace_back(kBase + static_cast<uint32_t>(i) * kStride, kSpanLen);
    }
    uint32_t reader1Calls = 0U;
    Expect(memory.DeferWrites(
               ranges,
               [&](uint32_t, std::span<uint8_t> out) {
                   ++reader1Calls;
                   std::fill(out.begin(), out.end(), 0x11U);
                   return true;
               }),
           "register first 50-span deferred write batch");

    // Reading inside a 512-byte gap (even though it shares a 4 KiB page with
    // deferred spans!) must NOT invoke the deferred reader.
    std::array<uint8_t, 64> gapBuf{};
    Expect(memory.ReadBytes(kBase + kSpanLen + 16U, gapBuf) && reader1Calls == 0U,
           "gap-only read must not trigger deferred reader");

    // Overwrite all 50 ranges with a second reader in ascending order.
    uint32_t reader2Calls = 0U;
    std::reverse(ranges.begin(), ranges.end());
    Expect(memory.DeferWrites(
               ranges,
               [&](uint32_t, std::span<uint8_t> out) {
                   ++reader2Calls;
                   std::fill(out.begin(), out.end(), 0x22U);
                   return true;
               }),
           "overwrite 50-span deferred write batch with second reader");

    // Overwrite middle of span 10 with a CPU write: splits span 10 cleanly.
    Expect(memory.Write32(kBase + 10U * kStride + 1024U, 0xAABBCCDDU),
           "middle write into deferred span");
    uint32_t middleWord = 0U;
    Expect(memory.Read32(kBase + 10U * kStride + 1024U, &middleWord) &&
               middleWord == 0xAABBCCDDU && reader1Calls == 0U && reader2Calls == 0U,
           "overwritten middle subrange must not invoke deferred readers");

    // Reading left and right halves of span 10 invokes reader2 (not reader1).
    uint8_t leftByte = 0U;
    uint8_t rightByte = 0U;
    Expect(memory.Read8(kBase + 10U * kStride + 16U, &leftByte) && leftByte == 0x22U &&
               memory.Read8(kBase + 10U * kStride + 2048U, &rightByte) && rightByte == 0x22U &&
               reader1Calls == 0U && reader2Calls == 2U,
           "split deferred span halves must resolve via latest reader");
}

void TestRunWallDeadlineAndCumulativeBudget() {
    class LoopSvcHost final : public Sm3dlNativeGame::NativeA32HostServices {
      public:
        uint32_t SvcCalls = 0U;
        uint32_t TerminateAt = 32U;
        uint32_t SleepMicrosecondsPerSvc = 0U;

        Sm3dlNativeGame::NativeA32HostResult HandleSvc(
            uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
            Sm3dlNativeGame::NativeA32Memory& memory,
            Sm3dlNativeGame::NativeA32HostContext& context) override {
            static_cast<void>(state);
            static_cast<void>(memory);
            static_cast<void>(context);
            if (immediate != 4U) {
                return {Sm3dlNativeGame::NativeA32HostAction::Fault,
                        std::nullopt, 0, "unexpected wall-deadline test SVC"};
            }
            ++SvcCalls;
            if (SleepMicrosecondsPerSvc > 0U) {
                std::this_thread::sleep_for(
                    std::chrono::microseconds(SleepMicrosecondsPerSvc));
            }
            if (SvcCalls >= TerminateAt) {
                return {Sm3dlNativeGame::NativeA32HostAction::Terminate};
            }
            return {Sm3dlNativeGame::NativeA32HostAction::Resume};
        }

        Sm3dlNativeGame::NativeA32HostResult HandleFallback(
            sm3dl::recomp::a32::FallbackReason, uint32_t,
            const sm3dl::recomp::a32::PackedOp&,
            sm3dl::recomp::a32::GuestState&,
            Sm3dlNativeGame::NativeA32Memory&) override {
            return {Sm3dlNativeGame::NativeA32HostAction::Fault, std::nullopt,
                    0, "unexpected fallback in wall-deadline test"};
        }
    };

    const sm3dl::recomp::a32::Registry emptyRegistry{};
    constexpr uint32_t kThumb = 0x00003000U;
    // Thumb loop: svc #4; b .-2 (jumps back to kThumb on every iteration).
    const std::array<uint8_t, 8> thumbLoop{
        0x04, 0xDF, // svc #4
        0xFD, 0xE7, // b kThumb
        0x00, 0x00, 0x00, 0x00,
    };

    auto makeProcess = [&](LoopSvcHost& host) {
        Sm3dlNativeGame::NativeA32Process proc(emptyRegistry, host);
        std::string error;
        Expect(proc.MapRegion({"thumb", kThumb, thumbLoop.size(), false, true,
                               thumbLoop},
                              &error) &&
                   proc.MapRegion({"data", kData, 0x100U, true, false, {}},
                                  &error) &&
                   proc.CreatePrimaryThread(
                       {kThumb | 1U, kStack, 0x1000U, kTls, 0x100U, 0, 0U,
                        0x10U, 0x03C00000U},
                       &error),
               "setup wall-deadline test process");
        return proc;
    };

    // 1. Null wallDeadline fast path runs all 32 SVCs across continue; to completion.
    {
        LoopSvcHost host;
        host.TerminateAt = 32U;
        auto proc = makeProcess(host);
        const auto run = proc.Run(10000U, 1024U, nullptr);
        Expect(run.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated &&
                   host.SvcCalls == 32U,
               "null wallDeadline must preserve full completion behavior");
    }

    // 2. Already-expired wallDeadline yields immediately with zero transitions.
    {
        LoopSvcHost host;
        host.TerminateAt = 32U;
        auto proc = makeProcess(host);
        const auto expired =
            std::chrono::steady_clock::now() - std::chrono::milliseconds(1);
        const auto run = proc.Run(10000U, 1024U, &expired);
        Expect(run.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded &&
                   run.HostTransitions == 0U && host.SvcCalls == 0U,
               "already-expired wallDeadline must yield immediately");
        const auto resumed = proc.Run(10000U, 1024U, nullptr);
        Expect(resumed.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated &&
                   host.SvcCalls == 32U,
               "resuming after immediate deadline yield must complete cleanly");
    }

    // 3. Live wallDeadline yields cleanly across repeated Svc continue; transitions.
    {
        LoopSvcHost host;
        host.TerminateAt = 40U;
        host.SleepMicrosecondsPerSvc = 1500U;
        auto proc = makeProcess(host);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(6);
        const auto run = proc.Run(10000U, 1024U, &deadline);
        Expect(run.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded &&
                   host.SvcCalls >= 4U && host.SvcCalls < 40U,
               "Run() must yield cleanly when wallDeadline expires across Svc continue");
        host.SleepMicrosecondsPerSvc = 0U;
        const auto resumed = proc.Run(10000U, 1024U, nullptr);
        Expect(resumed.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated &&
                   host.SvcCalls == 40U,
               "resuming after wallDeadline yield must finish remaining iterations");
    }

    // 4. Cumulative block budget across Svc continue; bounds execution when
    //    wallDeadline is active instead of resetting blockLimitPerDispatch to full.
    {
        LoopSvcHost host;
        host.TerminateAt = 40U;
        auto proc = makeProcess(host);
        const auto distant =
            std::chrono::steady_clock::now() + std::chrono::seconds(10);
        const auto run = proc.Run(/*blockLimitPerDispatch=*/6U, 1024U, &distant);
        Expect(run.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded &&
                   host.SvcCalls > 0U && host.SvcCalls <= 6U,
               "cumulative block cap must bound Run() across repeated Svc continue");
    }

    // 5. Fix D: When the primary thread enters Wait via ExitKind::Svc and only
    //    a background thread (priority > primary) remains Ready, Run() with
    //    wallDeadline == nullptr (or yieldOnBackgroundOnly == true) MUST yield
    //    immediately instead of executing up to 1024 background SVCs unbounded!
    // 6. When boostLowPriorityThreads runs the background thread with an
    //    explicit boostDeadline (yieldOnBackgroundOnly == false), Run() checks
    //    *wallDeadline on EVERY ExitKind::Svc transition (not only every 4th)
    //    so slow Yaz0/FS SVCs cannot overrun the refresh budget.
    {
        class BgYieldHost final : public Sm3dlNativeGame::NativeA32HostServices {
          public:
            uint32_t PrimaryWaits = 0U;
            uint32_t BgSvcCalls = 0U;
            uint32_t BgSleepMicroseconds = 0U;

            Sm3dlNativeGame::NativeA32HostResult HandleSvc(
                uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
                Sm3dlNativeGame::NativeA32Memory& memory,
                Sm3dlNativeGame::NativeA32HostContext& context) override {
                static_cast<void>(state);
                static_cast<void>(memory);
                static_cast<void>(context);
                if (immediate == 5U) {
                    ++PrimaryWaits;
                    return {Sm3dlNativeGame::NativeA32HostAction::Wait};
                }
                if (immediate == 4U) {
                    ++BgSvcCalls;
                    if (BgSleepMicroseconds > 0U) {
                        std::this_thread::sleep_for(
                            std::chrono::microseconds(BgSleepMicroseconds));
                    }
                    return {Sm3dlNativeGame::NativeA32HostAction::Resume};
                }
                return {Sm3dlNativeGame::NativeA32HostAction::Fault,
                        std::nullopt, 0, "unexpected SVC in BgYieldHost"};
            }

            Sm3dlNativeGame::NativeA32HostResult HandleFallback(
                sm3dl::recomp::a32::FallbackReason, uint32_t,
                const sm3dl::recomp::a32::PackedOp&,
                sm3dl::recomp::a32::GuestState&,
                Sm3dlNativeGame::NativeA32Memory&) override {
                return {Sm3dlNativeGame::NativeA32HostAction::Fault,
                        std::nullopt, 0, "unexpected fallback in BgYieldHost"};
            }
        };

        constexpr uint32_t kPrimaryThumb = 0x00003100U;
        const std::array<uint8_t, 8> primaryWaitLoop{
            0x05, 0xDF, // svc #5 (primary waits)
            0xFD, 0xE7, // b kPrimaryThumb
            0x00, 0x00, 0x00, 0x00,
        };
        BgYieldHost host;
        Sm3dlNativeGame::NativeA32Process proc(emptyRegistry, host);
        std::string error;
        Expect(proc.MapRegion({"bg_thumb", kThumb, thumbLoop.size(), false, true, thumbLoop}, &error) &&
                   proc.MapRegion({"pri_thumb", kPrimaryThumb, primaryWaitLoop.size(), false, true,
                                   primaryWaitLoop},
                                  &error) &&
                   proc.MapRegion({"data", kData, 0x100U, true, false, {}}, &error) &&
                   proc.CreatePrimaryThread(
                       {kPrimaryThumb | 1U, kStack, 0x1000U, kTls, 0x1000U, 0, 0U,
                        0x10U, 0x03C00010U, 48U},
                       &error),
               "setup Fix D background-yield test process");
        const auto bgThread = proc.CreateThread(
            {kThumb | 1U, 0U, kData + 0x100U, 0x10U, 0x03C00000U, 52U}, &error);
        Expect(bgThread.has_value(), "create background loader thread");

        // Primary waits via svc #5 with wallDeadline == nullptr and
        // yieldOnBackgroundOnly == true (RunUntilGuestWait foreground path):
        // must yield immediately before running any background loader SVC!
        const auto nullDeadlineYield = proc.Run(10000U, 1024U, nullptr, /*yieldOnBackgroundOnly=*/true);
        Expect(nullDeadlineYield.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded &&
                   host.PrimaryWaits == 1U && host.BgSvcCalls == 0U &&
                   proc.OnlyBackgroundThreadsReady(),
               "Run(wallDeadline=nullptr, yieldOnBackgroundOnly=true) must yield immediately when primary waits and only background thread is Ready");

        // Resuming primary with a distant foreground deadline + yieldOnBackgroundOnly=true
        // must also yield immediately when primary waits again!
        Expect(proc.ResumePrimaryThread(std::nullopt, &error), "resume primary thread");
        const auto distant = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        const auto fgCapYield = proc.Run(10000U, 1024U, &distant, /*yieldOnBackgroundOnly=*/true);
        Expect(fgCapYield.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded &&
                   host.PrimaryWaits == 2U && host.BgSvcCalls == 0U &&
                   proc.OnlyBackgroundThreadsReady(),
               "Run(yieldOnBackgroundOnly=true) must yield immediately when only background thread is Ready");

        // Boost slice (yieldOnBackgroundOnly=false) with a 2 ms boostDeadline and a
        // 5 ms background SVC must check *wallDeadline right after SVC #1 (not after 4!).
        host.BgSleepMicroseconds = 5000U;
        const auto boostDeadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
        const auto boostRun = proc.Run(10000U, 1024U, &boostDeadline, /*yieldOnBackgroundOnly=*/false);
        Expect(boostRun.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Yielded &&
                   host.BgSvcCalls == 1U,
               "background boost slice must check wallDeadline after every ExitKind::Svc");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--memory-only") {
            TestMemoryContract();
            TestMemoryFastBlockEquivalence();
            TestMemoryRangeGenerations();
            TestHotRegionsAndSinglePassRangeGenerations();
            TestMultiRangeDeferredWritesMergeAndDiscard();
            TestMemoryFlatReadTable();
            TestMemoryTranslatorOffsets();
            std::cout << "sm3dl_native_a32_process_tests: memory ok\n";
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--tls-only") {
            TestPrioritySchedulerAndTls(false);
            std::cout << "sm3dl_native_a32_process_tests: TLS ok\n";
            return 0;
        }
        TestMemoryContract();
        TestMemoryFastBlockEquivalence();
        TestMemoryRangeGenerations();
        TestHotRegionsAndSinglePassRangeGenerations();
        TestMultiRangeDeferredWritesMergeAndDiscard();
        TestMemoryFlatReadTable();
        TestMemoryTranslatorOffsets();
#if defined(SM3DL_NATIVE_A32_AOT_TESTS)
        TestWholeAotShiftAndFlagSemantics();
#if defined(SM3DL_NATIVE_WHOLE_AOT_TESTS)
        TestWholeAotNativeCurveDifferential();
        TestWholeAotAllocatorLeafDifferential();
#endif
#endif
#if !defined(SM3DL_NATIVE_A32_PRODUCT_DISPATCH_TESTS)
        TestNativeFunctionAtDispatchEntry();
        TestSynchronousOriginalFunctionInvocation();
        TestSynchronousFiniteWaitCompletion();
        TestSynchronousReturnAtRegisteredBlock();
        TestSourceOwnerCallAdapterReentrantDispatch();
        TestSourceOwnerCallAdapterPerCallBudget();
        TestPersistentProcess();
        TestThreadExitWhileOthersWait();
    TestPrioritySchedulerAndTls();
        TestProcessStateRoundTrip();
        TestThumbInterworking(true);
        TestFaultReportsGuestStack();
        TestRunWallDeadlineAndCumulativeBudget();
        TestFallbackBoundary();
        TestBlockEntryCallback();
        TestBlockEntryCallbackFilter();
#else
        // Whole-AOT product mode: Run() and InvokeFunction() dispatch the title's
        // compiled blocks, not the synthetic registry code these cases execute
        // through the interpreter dispatcher, so they apply to the interpreter
        // configuration only (the game scenarios exercise scheduling, state
        // round trips and block-entry callbacks in this one). Thread and TLS
        // initialization does not dispatch.
        TestPrioritySchedulerAndTls(false);
        TestThumbInterworking(false);
        TestFaultReportsGuestStack();
        TestRunWallDeadlineAndCumulativeBudget();
        std::cout << "sm3dl_native_a32_process_tests: 12 interpreter-dispatcher cases "
                     "do not apply in whole-AOT product mode\n";
#endif
        TestManualCompiledFunctionsDisabledByDefault();
        TestCompiledRuntimeMemcpy();
        TestCompiledPicaRegisterRangeWriter();
        TestCompiledPicaVertexFloatUniformWriter();
        TestCompiledPicaMaterialFramebufferAccess();
        TestCompiledMtx3x4Multiply();
        TestCompiledMtx3x4CopyIfDistinct();
        TestCompiledMeshCommandPacketSubmit();
        TestCompiledAudioFourChannelDelay();
        TestCompiledAudioStereoReverb();
        TestTrueAotBgCheckClearBlock();
        {
            // DeferWritesBatch: 50 strided spans collapse into 1 batch callback,
            // and CPU-overwritten strips are never clobbered by batch materialization.
            Sm3dlNativeGame::NativeA32Memory mem;
            std::string mapErr;
            constexpr uint32_t kBase = 0x14000000U;
            constexpr size_t kRegionSize = 0x100000U;
            Expect(mem.MapRegion({"ram", kBase, kRegionSize, true, false}, &mapErr), mapErr.c_str());

            std::vector<std::pair<uint32_t, size_t>> ranges;
            ranges.reserve(50U);
            for (uint32_t s = 0U; s < 50U; ++s) {
                ranges.emplace_back(kBase + s * 0x2000U, 0x1E00U);
            }
            uint32_t batchCalls = 0U;
            size_t totalSpansSeen = 0U;
            Expect(mem.DeferWritesBatch(
                       ranges,
                       [&](std::span<const std::pair<uint32_t, std::span<uint8_t>>> spans) -> bool {
                           ++batchCalls;
                           totalSpansSeen += spans.size();
                           for (const auto& [addr, buf] : spans) {
                               const uint8_t tag = static_cast<uint8_t>(((addr - kBase) / 0x2000U) + 1U);
                               std::fill(buf.begin(), buf.end(), tag);
                           }
                           return true;
                       }),
                   "DeferWritesBatch 50-span registration failed");
            Expect(mem.HasDeferredWrites(), "DeferWritesBatch must arm deferred writes");
            Expect(mem.HasDeferredWriteCovering(kBase, 0x1E00U) &&
                       mem.HasDeferredWriteCovering(kBase + 49U * 0x2000U, 0x1E00U) &&
                       !mem.HasDeferredWriteCovering(kBase, 0x2000U) &&
                       !mem.HasDeferredWriteCovering(kBase + 0x1E00U, 0x10U),
                   "HasDeferredWriteCovering must match exact armed spans");
            uint8_t b0 = 0U, b49 = 0U;
            Expect(mem.ReadFast<uint8_t>(kBase, &b0) && b0 == 1U, "span 0 batch read mismatch");
            Expect(mem.ReadFast<uint8_t>(kBase + 49U * 0x2000U, &b49) && b49 == 50U,
                   "span 49 batch read mismatch");
            Expect(batchCalls == 1U && totalSpansSeen == 50U && !mem.HasDeferredWrites() &&
                       !mem.HasDeferredWriteCovering(kBase, 0x1E00U),
                   "50 strided spans must materialize in exactly 1 batch callback");

            // Partial CPU overwrite of span 10 before read: callback must only receive 49 spans.
            batchCalls = 0U;
            totalSpansSeen = 0U;
            Expect(mem.DeferWritesBatch(
                       ranges,
                       [&](std::span<const std::pair<uint32_t, std::span<uint8_t>>> spans) -> bool {
                           ++batchCalls;
                           totalSpansSeen += spans.size();
                           for (const auto& [addr, buf] : spans) {
                               std::fill(buf.begin(), buf.end(), 0x5AU);
                           }
                           return true;
                       }),
                   "second DeferWritesBatch failed");
            std::vector<uint8_t> cpuStrip(0x1E00U, 0xA5U);
            Expect(mem.WriteBytes(kBase + 10U * 0x2000U, cpuStrip), "CPU overwrite span 10 failed");
            Expect(!mem.HasDeferredWriteCovering(kBase + 10U * 0x2000U, 0x1E00U) &&
                       mem.HasDeferredWriteCovering(kBase + 11U * 0x2000U, 0x1E00U),
                   "HasDeferredWriteCovering must reflect CPU-overwritten span immediately");
            uint8_t check0 = 0U, check10 = 0U, check11 = 0U;
            Expect(mem.ReadFast<uint8_t>(kBase, &check0) && check0 == 0x5AU &&
                       mem.ReadFast<uint8_t>(kBase + 10U * 0x2000U, &check10) && check10 == 0xA5U &&
                       mem.ReadFast<uint8_t>(kBase + 11U * 0x2000U, &check11) && check11 == 0x5AU,
                   "CPU-overwritten span 10 must stay untouched when sibling spans batch-materialize");
            Expect(batchCalls == 1U && totalSpansSeen == 49U && !mem.HasDeferredWrites(),
                   "batch resolve after overwriting 1 span must receive 49 remaining spans in 1 call");
        }
#if defined(SM3DL_NATIVE_A32_AOT_TESTS)
        // These blocks exist only in the generated true-AOT set, which the
        // process library compiles when the A32 AOT inputs are generated.
        TestTrueAotCopyU32x16Loop();
        TestTrueAotNativeCurveType2Scan();
#else
        std::cout << "sm3dl_native_a32_process_tests: 2 generated true-AOT cases "
                     "need the generated A32 AOT inputs\n";
#endif
        std::cout << "sm3dl_native_a32_process_tests: ok\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "sm3dl_native_a32_process_tests: " << ex.what() << '\n';
        return 1;
    }
}
