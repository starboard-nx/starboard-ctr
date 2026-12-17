// Host tests for whole-AOT product-mode dispatch meeting external functions:
// - an RVCT library native (__aeabi_f2ulz / __aeabi_f2lz) handled by the
//   library-native block callback, and
// - an unrecognised external function (e.g. 0x0010748C) that has no library
//   native and must stop cleanly with MissingBlock ("WAOT").

#if !defined(SM3DL_WHOLE_AOT_PRODUCT_MODE)
#error "sm3dl_native_a32_product_library_native_tests must be compiled with SM3DL_WHOLE_AOT_PRODUCT_MODE=1"
#endif

#include "ctr_library_natives.h"
#include "sm3dl_native_a32_process.h"
#include "sm3dl_native_compiled_functions.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kTextBase = 0x00100000U;
constexpr uint32_t kStackBase = 0x10000000U;
constexpr uint32_t kStackSize = 0x4000U;
constexpr uint32_t kTlsBase = 0x1FF82000U;
constexpr uint32_t kTlsSize = 0x1000U;
constexpr uint32_t kOutAddr = 0x10000100U;

constexpr uint32_t kCallerF2ulz = 0x00100000U;
constexpr uint32_t kResumeF2ulz = 0x00100010U;
constexpr uint32_t kCallerF2lz = 0x00100020U;
constexpr uint32_t kResumeF2lz = 0x00100030U;
constexpr uint32_t kCallerUnknownExt = 0x00100040U;
constexpr uint32_t kResumeUnknownExt = 0x00100050U;
constexpr uint32_t kCallerSyncF2ulz = 0x00100060U;
constexpr uint32_t kResumeSyncF2ulz = 0x00100070U;
constexpr uint32_t kSyncStopPc = 0x0010FF00U;

constexpr uint32_t kExtF2ulzPc = 0x003A0D38U;
constexpr uint32_t kExtF2lzPc = 0x005E9F38U;
constexpr uint32_t kExtNonNativePc = 0x0010748CU;
constexpr uint32_t kWaotDetail = 0x57414F54U;

void Require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

class MinimalProductHost final : public Sm3dlNativeGame::NativeA32HostServices {
  public:
    Sm3dlNativeGame::NativeA32HostResult HandleSvc(
        uint32_t immediate, sm3dl::recomp::a32::GuestState&,
        Sm3dlNativeGame::NativeA32Memory&,
        Sm3dlNativeGame::NativeA32HostContext&) override {
        ++SvcCalls;
        LastSvc = immediate;
        if (immediate == 0x09U) {
            return {Sm3dlNativeGame::NativeA32HostAction::Terminate,
                    std::nullopt, 0U, {}};
        }
        return {Sm3dlNativeGame::NativeA32HostAction::Fault, std::nullopt,
                immediate, "unexpected SVC in product library-native test"};
    }

    uint32_t SvcCalls = 0U;
    uint32_t LastSvc = 0U;
};

struct LibraryNativeCallbackState {
    std::vector<Sm3dlNativeGame::CtrLibraryNativeEntry> LibraryNatives;
    uint32_t Hits = 0U;
    uint32_t Misses = 0U;
};

// Mirrors Sm3dlA32Window::ExecuteLibraryNative installed by product-mode window setup.
bool ExecuteLibraryNativeCallback(
    uint32_t pc, sm3dl::recomp::a32::GuestState& state,
    sm3dl::recomp::a32::MemoryBus&,
    sm3dl::recomp::a32::ExecutionResult* result, uint32_t,
    uint32_t* blocksConsumed, void* user) {
    auto& dispatch = *static_cast<LibraryNativeCallbackState*>(user);
    if (dispatch.LibraryNatives.empty()) {
        ++dispatch.Misses;
        return false;
    }
    const auto* library =
        Sm3dlNativeGame::FindCtrLibraryNative(dispatch.LibraryNatives, pc);
    if (library == nullptr) {
        ++dispatch.Misses;
        return false;
    }
    ++dispatch.Hits;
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

uint32_t gSavedSyncLr = 0U;
std::vector<bool> gManualCompiledFlagsSeen;

} // namespace

namespace Sm3dlNativeGame {

// Minimal compiled whole-AOT stub exercising external-call Branch exits and
// continuations in product-mode DispatchWholeAotProduct.
bool ExecuteSm3dlCompiledFunction(
    uint32_t pc, sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    sm3dl::recomp::a32::ExecutionResult* result, uint32_t,
    uint32_t* blocksConsumed, sm3dl::recomp::a32::BlockEntryCallback, void*,
    const uint32_t*, size_t, bool, bool enableManualCompiledFunctions, bool, uint32_t) {
    gManualCompiledFlagsSeen.push_back(enableManualCompiledFunctions);
    using sm3dl::recomp::a32::ExitKind;
    using sm3dl::recomp::a32::FallbackReason;

    auto setResult = [&](ExitKind kind, uint32_t nextPc, uint32_t detail = 0U) {
        if (result != nullptr) {
            *result = {kind, nextPc, FallbackReason::None, detail};
        }
        if (blocksConsumed != nullptr) {
            *blocksConsumed = 1U;
        }
    };

    switch (pc) {
    case kCallerF2ulz:
        // External direct call to __aeabi_f2ulz (as emitted by Sm3dlAotCallExternal).
        state.r[14] = kResumeF2ulz;
        state.r[15] = kExtF2ulzPc;
        setResult(ExitKind::Branch, kExtF2ulzPc);
        return true;

    case kResumeF2ulz:
        Require(memory.Write32(kOutAddr, state.r[0]), "failed to store f2ulz low word");
        Require(memory.Write32(kOutAddr + 4U, state.r[1]), "failed to store f2ulz high word");
        setResult(ExitKind::Svc, kResumeF2ulz + 4U, 0x09U);
        return true;

    case kCallerF2lz:
        state.r[14] = kResumeF2lz;
        state.r[15] = kExtF2lzPc;
        setResult(ExitKind::Branch, kExtF2lzPc);
        return true;

    case kResumeF2lz:
        Require(memory.Write32(kOutAddr, state.r[0]), "failed to store f2lz low word");
        Require(memory.Write32(kOutAddr + 4U, state.r[1]), "failed to store f2lz high word");
        setResult(ExitKind::Svc, kResumeF2lz + 4U, 0x09U);
        return true;

    case kCallerUnknownExt:
        state.r[14] = kResumeUnknownExt;
        state.r[15] = kExtNonNativePc;
        setResult(ExitKind::Branch, kExtNonNativePc);
        return true;

    case kResumeUnknownExt:
        setResult(ExitKind::Svc, kResumeUnknownExt + 4U, 0x09U);
        return true;

    case kCallerSyncF2ulz:
        gSavedSyncLr = state.r[14];
        state.r[14] = kResumeSyncF2ulz;
        state.r[15] = kExtF2ulzPc;
        setResult(ExitKind::Branch, kExtF2ulzPc);
        return true;

    case kResumeSyncF2ulz:
        state.r[15] = gSavedSyncLr;
        setResult(ExitKind::Branch, gSavedSyncLr);
        return true;

    default:
        return false;
    }
}

} // namespace Sm3dlNativeGame

namespace {

LibraryNativeCallbackState BuildLibraryNativesFromBytes() {
    LibraryNativeCallbackState state;
    // Place real RVCT __aeabi_f2ulz at 0x003A0D38 and __aeabi_f2lz at 0x005E9F38,
    // matching real-title layout, plus non-matching words at 0x0010748C.
    std::vector<uint8_t> f2ulzBuf(Sm3dlNativeGame::kRvctAeabiF2ulzWords.size() * 4U, 0U);
    std::memcpy(f2ulzBuf.data(), Sm3dlNativeGame::kRvctAeabiF2ulzWords.data(),
                f2ulzBuf.size());
    Sm3dlNativeGame::FindCtrLibraryNatives(kExtF2ulzPc, f2ulzBuf,
                                           state.LibraryNatives);

    std::vector<uint8_t> f2lzBuf(Sm3dlNativeGame::kRvctAeabiF2lzWords.size() * 4U, 0U);
    std::memcpy(f2lzBuf.data(), Sm3dlNativeGame::kRvctAeabiF2lzWords.data(),
                f2lzBuf.size());
    Sm3dlNativeGame::FindCtrLibraryNatives(kExtF2lzPc, f2lzBuf,
                                           state.LibraryNatives);

    // Non-native open-CFG function at 0x0010748C must not match any signature.
    std::array<uint32_t, 8> otherWords = {
        0xE92D4010U, 0xE1A04000U, 0xE59F0008U, 0xE12FFF1EU,
        0xDEADBEEFU, 0x00000000U, 0xE12FFF1EU, 0x00000000U,
    };
    std::vector<uint8_t> otherBuf(otherWords.size() * 4U, 0U);
    std::memcpy(otherBuf.data(), otherWords.data(), otherBuf.size());
    Sm3dlNativeGame::FindCtrLibraryNatives(kExtNonNativePc, otherBuf,
                                           state.LibraryNatives);

    Require(state.LibraryNatives.size() == 2U,
            "expected exactly two discovered RVCT library natives");
    Require(Sm3dlNativeGame::FindCtrLibraryNative(state.LibraryNatives, kExtF2ulzPc) !=
                nullptr,
            "__aeabi_f2ulz missing at 0x003A0D38");
    Require(Sm3dlNativeGame::FindCtrLibraryNative(state.LibraryNatives, kExtF2lzPc) !=
                nullptr,
            "__aeabi_f2lz missing at 0x005E9F38");
    Require(Sm3dlNativeGame::FindCtrLibraryNative(state.LibraryNatives, kExtNonNativePc) ==
                nullptr,
            "non-native 0x0010748C unexpectedly matched a library native");
    return state;
}

constexpr uint32_t kDataBase = 0x10010000U;
constexpr uint32_t kDataSize = 0x1000U;

void SetupProcess(Sm3dlNativeGame::NativeA32Process& process, uint32_t entryPc,
                  uint32_t arg0) {
    std::string error;
    Require(process.MapRegion({"text", kTextBase, 0x20000U, false, true, {}},
                              &error),
            ("failed to map text region: " + error).c_str());
    Require(process.MapRegion({"data", kDataBase, kDataSize, true, false, {}},
                              &error),
            ("failed to map data region: " + error).c_str());
    Sm3dlNativeGame::NativeA32PrimaryThreadConfig cfg{};
    cfg.EntryAddress = entryPc;
    cfg.StackBaseAddress = kStackBase;
    cfg.StackSize = kStackSize;
    cfg.TlsBaseAddress = kTlsBase;
    cfg.TlsSize = kTlsSize;
    cfg.ThreadPointer = kTlsBase;
    cfg.Argument0 = arg0;
    Require(process.CreatePrimaryThread(cfg, &error),
            ("failed to create primary thread: " + error).c_str());
}

void TestWithoutCallbackStopsAtMissingBlock() {
    sm3dl::recomp::a32::Registry registry;
    MinimalProductHost host;
    Sm3dlNativeGame::NativeA32Process process(registry, host);
    SetupProcess(process, kCallerF2ulz, 0x4F32D05EU);

    const auto run = process.Run(1000U, 16U);
    Require(run.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Faulted,
            "product mode without library-native callback should fault");
    Require(run.Exit.kind == sm3dl::recomp::a32::ExitKind::MissingBlock &&
                run.Exit.pc == kExtF2ulzPc &&
                run.Exit.fallback == sm3dl::recomp::a32::FallbackReason::MissingBlock &&
                run.Exit.detail == kWaotDetail,
            "product mode without callback did not stop at MissingBlock 0x003A0D38 (WAOT)");
    Require(host.SvcCalls == 0U, "caller continuation should not have run without callback");
}

void TestProductRunHandlesLibraryNativeF2ulz() {
    auto callbackState = BuildLibraryNativesFromBytes();
    struct Case {
        uint32_t FloatBits;
        uint64_t Expected;
    };
    const Case cases[] = {
        {0x4F32D05EU, 3000000000ULL},               // fits in low 32 bits
        {0x50800000U, 0x0000000400000000ULL},       // exercises high 32-bit word r1
        {0xBF800000U, 0ULL},                        // negative -> 0
    };
    for (const auto& item : cases) {
        sm3dl::recomp::a32::Registry registry;
        MinimalProductHost host;
        Sm3dlNativeGame::NativeA32Process process(registry, host);
        SetupProcess(process, kCallerF2ulz, item.FloatBits);
        process.SetNativeBlockCallback(&ExecuteLibraryNativeCallback, &callbackState);

        const uint32_t hitsBefore = callbackState.Hits;
        const auto run = process.Run(1000U, 16U);
        Require(run.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated,
                "product mode with library-native callback failed to complete f2ulz");
        Require(callbackState.Hits == hitsBefore + 1U,
                "library-native callback was not hit for __aeabi_f2ulz");
        Require(host.SvcCalls == 1U && host.LastSvc == 0x09U,
                "caller continuation did not exit cleanly after __aeabi_f2ulz");

        uint32_t lo = 0U;
        uint32_t hi = 0U;
        Require(process.Memory().Read32(kOutAddr, &lo) &&
                    process.Memory().Read32(kOutAddr + 4U, &hi),
                "failed to read stored f2ulz result from guest memory");
        const uint64_t got =
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32U);
        Require(got == item.Expected,
                "product-mode __aeabi_f2ulz returned wrong 64-bit value");
    }
}

void TestProductRunHandlesLibraryNativeF2lz() {
    auto callbackState = BuildLibraryNativesFromBytes();
    sm3dl::recomp::a32::Registry registry;
    MinimalProductHost host;
    Sm3dlNativeGame::NativeA32Process process(registry, host);
    SetupProcess(process, kCallerF2lz, 0xCF32D05EU); // -3.0e9f
    process.SetNativeBlockCallback(&ExecuteLibraryNativeCallback, &callbackState);

    const auto run = process.Run(1000U, 16U);
    Require(run.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated,
            "product mode with library-native callback failed to complete f2lz");
    Require(callbackState.Hits == 1U,
            "library-native callback was not hit for __aeabi_f2lz");

    uint32_t lo = 0U;
    uint32_t hi = 0U;
    Require(process.Memory().Read32(kOutAddr, &lo) &&
                process.Memory().Read32(kOutAddr + 4U, &hi),
            "failed to read stored f2lz result from guest memory");
    const uint64_t got =
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32U);
    Require(got == (0ULL - 3000000000ULL),
            "product-mode __aeabi_f2lz returned wrong signed 64-bit value");
}

void TestProductRunStopsOnNonNativeExternal() {
    auto callbackState = BuildLibraryNativesFromBytes();
    sm3dl::recomp::a32::Registry registry;
    MinimalProductHost host;
    Sm3dlNativeGame::NativeA32Process process(registry, host);
    SetupProcess(process, kCallerUnknownExt, 0U);
    process.SetNativeBlockCallback(&ExecuteLibraryNativeCallback, &callbackState);

    const auto run = process.Run(1000U, 16U);
    Require(run.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Faulted,
            "product mode should fault when hitting a non-native external function");
    Require(run.Exit.kind == sm3dl::recomp::a32::ExitKind::MissingBlock &&
                run.Exit.pc == kExtNonNativePc &&
                run.Exit.fallback == sm3dl::recomp::a32::FallbackReason::MissingBlock &&
                run.Exit.detail == kWaotDetail,
            "non-native external 0x0010748C did not stop with MissingBlock (WAOT)");
    Require(callbackState.Hits == 0U && callbackState.Misses >= 1U,
            "library-native callback should miss on non-native external 0x0010748C");
    Require(host.SvcCalls == 0U,
            "continuation after missing non-native external must not execute");
}

void TestProductInvokeFunctionWithLibraryNativeAndMiss() {
    auto callbackState = BuildLibraryNativesFromBytes();
    sm3dl::recomp::a32::Registry registry;
    MinimalProductHost host;
    Sm3dlNativeGame::NativeA32Process process(registry, host);
    SetupProcess(process, kCallerF2ulz, 0U);
    process.SetNativeBlockCallback(&ExecuteLibraryNativeCallback, &callbackState);

    // 1. Synchronous InvokeFunctionWithResult calling library native __aeabi_f2ulz.
    const std::array<uint32_t, 1> args = {0x50800000U};
    uint32_t ret0 = 0U;
    std::string error;
    Require(process.InvokeFunctionWithResult(kCallerSyncF2ulz, args, kSyncStopPc,
                                             &ret0, &error, 1000U, 16U),
            "product-mode InvokeFunctionWithResult failed across __aeabi_f2ulz");
    Require(ret0 == 0U && callbackState.Hits == 1U,
            "InvokeFunctionWithResult did not run __aeabi_f2ulz via callback");

    const std::array<uint32_t, 1> argsLow = {0x4F32D05EU};
    Require(process.InvokeFunctionWithResult(kCallerSyncF2ulz, argsLow, kSyncStopPc,
                                             &ret0, &error, 1000U, 16U),
            "product-mode InvokeFunctionWithResult failed for 3e9f");
    Require(ret0 == 3000000000U && callbackState.Hits == 2U,
            "InvokeFunctionWithResult returned wrong r0 from __aeabi_f2ulz");

    // 2. Synchronous InvokeFunction hitting non-native external 0x0010748C must fail.
    error.clear();
    const bool ok = process.InvokeFunction(kCallerUnknownExt, {}, kSyncStopPc,
                                           &error, 1000U, 16U);
    Require(!ok && !error.empty(),
            "product-mode InvokeFunction should fail on non-native external 0x0010748C");
}

void TestProductDispatchHonoursManualCompiledFlag() {
    auto callbackState = BuildLibraryNativesFromBytes();
    sm3dl::recomp::a32::Registry registry;
    MinimalProductHost host;
    Sm3dlNativeGame::NativeA32Process process(registry, host);
    SetupProcess(process, kCallerF2ulz, 0x4F32D05EU);
    process.SetNativeBlockCallback(&ExecuteLibraryNativeCallback, &callbackState);

    gManualCompiledFlagsSeen.clear();
    const auto defaultRun = process.Run(1000U, 16U);
    Require(defaultRun.Kind == Sm3dlNativeGame::NativeA32ProcessRunKind::Terminated,
            "product run failed while checking default ManualCompiledFunctions flag");
    Require(!gManualCompiledFlagsSeen.empty() &&
                std::all_of(gManualCompiledFlagsSeen.begin(),
                            gManualCompiledFlagsSeen.end(),
                            [](bool v) { return !v; }),
            "DispatchWholeAotProduct must pass enableManualCompiledFunctions=false by default");

    uint32_t ret0 = 0U;
    std::string error;
    gManualCompiledFlagsSeen.clear();
    Require(process.InvokeFunctionWithResult(
                kCallerSyncF2ulz, std::array<uint32_t, 1>{0x4F32D05EU},
                kSyncStopPc, &ret0, &error, 1000U, 16U),
            "product InvokeFunctionWithResult failed checking default ManualCompiledFunctions flag");
    Require(!gManualCompiledFlagsSeen.empty() &&
                std::all_of(gManualCompiledFlagsSeen.begin(),
                            gManualCompiledFlagsSeen.end(),
                            [](bool v) { return !v; }),
            "InvokeFunctionWithState in product mode must pass enableManualCompiledFunctions=false by default");

    process.SetManualCompiledFunctionsEnabled(true);
    gManualCompiledFlagsSeen.clear();
    Require(process.InvokeFunctionWithResult(
                kCallerSyncF2ulz, std::array<uint32_t, 1>{0x4F32D05EU},
                kSyncStopPc, &ret0, &error, 1000U, 16U),
            "product InvokeFunctionWithResult failed checking enabled ManualCompiledFunctions flag");
    Require(!gManualCompiledFlagsSeen.empty() &&
                std::all_of(gManualCompiledFlagsSeen.begin(),
                            gManualCompiledFlagsSeen.end(),
                            [](bool v) { return v; }),
            "DispatchWholeAotProduct did not forward SetManualCompiledFunctionsEnabled(true)");
}

} // namespace

int main() {
    try {
        TestWithoutCallbackStopsAtMissingBlock();
        TestProductRunHandlesLibraryNativeF2ulz();
        TestProductRunHandlesLibraryNativeF2lz();
        TestProductRunStopsOnNonNativeExternal();
        TestProductInvokeFunctionWithLibraryNativeAndMiss();
        TestProductDispatchHonoursManualCompiledFlag();
        std::cout << "sm3dl_native_a32_product_library_native_tests: ok\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "sm3dl_native_a32_product_library_native_tests: "
                  << ex.what() << '\n';
        return 1;
    }
}
