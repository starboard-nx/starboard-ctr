#include "sm3dl_native_a32_savestate.h"

#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "sm3dl_native_a32_process.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_submission.h"
#include "sm3dl_savestate_library.h"
#include "fast/renderer3ds/pica_guest_extent_snapshot.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <zstd.h>

namespace {

using namespace Sm3dlNativeGame;

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "sm3dl_native_a32_savestate_tests: " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) {
        Fail(message);
    }
}

// Save states and file reads that a host worker is making for a waiting
// guest thread (AsyncBackgroundFileReads): a capture is refused while such a
// read is in flight, the drain completes it so the state holds the reply and
// a runnable thread, and a load completes or drops the reads in flight.
void TestSaveStateWithParkedFileRead() {
    const auto root = std::filesystem::temp_directory_path() /
                      "sm3dl_native_a32_savestate_test_parked_read";
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    std::filesystem::create_directories(root, ignored);
    constexpr size_t kImageSize = 24U * 64U * 1024U + 777U;
    std::vector<uint8_t> image(kImageSize);
    for (size_t i = 0U; i < image.size(); ++i) {
        image[i] = static_cast<uint8_t>((i * 197U + (i >> 9U) + 11U) & 0xFFU);
    }
    const auto romfsPath = root / "parked.romfs";
    {
        std::ofstream out(romfsPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(image.data()),
                  static_cast<std::streamsize>(image.size()));
        Require(out.good(), "cannot write the parked read test image");
    }
    constexpr uint32_t kGuestBuf = 0x10000000U;
    constexpr uint32_t kReadLen = 300U * 1024U;
    constexpr uint64_t kRefreshTicks = 268111856ULL / 60U;

    Sm3dlNativePicaFrontend picaFrontend;
    NativeA32CtrHostConfig hostConfig;
    hostConfig.LinearHeapBaseAddress = 0x14000000U;
    hostConfig.LinearHeapSize = 0x04000000U;
    hostConfig.HeapBaseAddress = 0x08000000U;
    hostConfig.HeapSize = 0x08000000U;
    hostConfig.PicaFrontend = &picaFrontend;
    hostConfig.SaveDataDirectory = root / "savedata";
    hostConfig.RomFsImagePath = romfsPath;
    hostConfig.RomFsImageOffset = 0U;
    hostConfig.RomFsImageSize = kImageSize;
    hostConfig.AsyncBackgroundFileReads = true;
    hostConfig.FileReadDelayMicroseconds = 40'000U; // a slow card
    NativeA32CtrHostServices host(hostConfig);
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    std::string error;
    Require(process.MapRegion({"text", 0x00100000U, 0x1000U, true, true, {}}, &error) &&
                process.MapRegion({"stacks", 0x0FF00000U, 0x00010000U, true, false, {}}, &error) &&
                process.MapRegion({"file_buf", kGuestBuf, 0x00100000U, true, false, {}}, &error),
            error);
    NativeA32PrimaryThreadConfig primary;
    primary.EntryAddress = 0x00100000U;
    primary.StackBaseAddress = 0x0FF10000U;
    primary.StackSize = 0x4000U;
    primary.TlsBaseAddress = 0x1FF82000U;
    primary.TlsSize = 0x1000U;
    primary.ThreadPointer = 0x1FF82000U;
    primary.InitialCpsr = 0x10U;
    primary.Priority = 0x30U;
    Require(process.CreatePrimaryThread(primary, &error), error);
    Require(process.CreateThread({0x00100000U, 1U, 0x0FF08000U, 0x10U, 0U, 0x20U}, &error) == 1U &&
                process.CreateThread({0x00100000U, 2U, 0x0FF0C000U, 0x10U, 0U, 0x31U}, &error) == 2U,
            "cannot create the guest threads: " + error);
    auto& memory = process.Memory();
    const auto state = [&](uint32_t thread) -> auto& {
        auto* found = process.ThreadState(thread);
        Require(found != nullptr, "guest thread does not exist");
        return *found;
    };
    const auto svc = [&](uint32_t thread, uint32_t immediate, bool canPark = false) {
        NativeA32HostContext context{process, thread, canPark};
        return host.HandleSvc(immediate, state(thread), memory, context).Action;
    };
    // srv: -> fs:USER -> OpenFileDirectly(RomFS).
    constexpr std::array<uint8_t, 5> portName{'s', 'r', 'v', ':', 0};
    Require(memory.WriteBytes(0x0FF00100U, portName), "cannot write the port name");
    state(0).r[1] = 0x0FF00100U;
    Require(svc(0, 0x2D) == NativeA32HostAction::Resume, "ConnectToPort(srv:) failed");
    const uint32_t srv = state(0).r[1];
    constexpr uint32_t kCmd0 = 0x1FF82080U;
    uint32_t addr = kCmd0;
    for (const uint32_t w : {0x00050100U, 0x553A7366U /* "fs:U" */, 0x00524553U /* "SER" */, 7U}) {
        Require(memory.Write32(addr, w), "cannot write GetServiceHandle");
        addr += 4U;
    }
    state(0).r[0] = srv;
    uint32_t fs = 0U;
    Require(svc(0, 0x32) == NativeA32HostAction::Resume && memory.Read32(kCmd0 + 12U, &fs) &&
                fs != 0U,
            "fs:USER open failed");
    constexpr uint32_t kPathBuf = 0x0FF00200U;
    Require(memory.Fill(kPathBuf, 16U, 0U), "cannot clear the path");
    addr = kCmd0;
    for (const uint32_t w : {0x08030204U, 0U, 3U, 1U, 1U, 2U, 12U, 1U, 0U, (1U << 14U) | 2U,
                             kPathBuf, (12U << 14U) | 2U, kPathBuf}) {
        Require(memory.Write32(addr, w), "cannot write OpenFileDirectly");
        addr += 4U;
    }
    state(0).r[0] = fs;
    uint32_t result = 1U;
    uint32_t rom = 0U;
    Require(svc(0, 0x32) == NativeA32HostAction::Resume && memory.Read32(kCmd0 + 4U, &result) &&
                result == 0U && memory.Read32(kCmd0 + 12U, &rom) && rom != 0U,
            "OpenFileDirectly(RomFS) failed");
    // FSFILE_Read as the scheduler passes it (the thread may wait).
    const auto read = [&](uint32_t thread, uint64_t offset, uint32_t guestAddress) {
        uint32_t at = state(thread).thread_pointer + 0x80U;
        for (const uint32_t w : {0x080200C2U, static_cast<uint32_t>(offset),
                                 static_cast<uint32_t>(offset >> 32U), kReadLen,
                                 (kReadLen << 4U) | 0xCU, guestAddress}) {
            Require(memory.Write32(at, w), "cannot write FSFILE_Read");
            at += 4U;
        }
        state(thread).r[0] = rom;
        return svc(thread, 0x32, true);
    };
    const auto replied = [&](uint32_t thread, uint64_t offset, uint32_t guestAddress) {
        const uint32_t cmd = state(thread).thread_pointer + 0x80U;
        uint32_t header = 0U, code = 1U, size = 0U;
        std::vector<uint8_t> bytes(kReadLen);
        return memory.Read32(cmd, &header) && memory.Read32(cmd + 4U, &code) &&
               memory.Read32(cmd + 8U, &size) && header == 0x08020082U && code == 0U &&
               size == kReadLen && state(thread).r[0] == 0U &&
               memory.ReadBytes(guestAddress, bytes) &&
               std::equal(bytes.begin(), bytes.end(), image.begin() + static_cast<size_t>(offset));
    };

    Sm3dlPicaPhysicalMemoryView picaMemory(memory, {{0x20000000U, 0x00100000U, 0x1000U}});
    Sm3dlNativePicaSubmissionQueue submissionQueue(picaMemory, true);
    NativeA32DspHle dspHle({{0x20000000U, 0x00100000U, 0x1000U}});
    const NativeA32SavestateCompatibility compatibility{"code-sha", "sm3dl", "source-snapshot"};
    const NativeA32SavestateRuntimeState runtime{
        321U, 17U, 0x123456789ULL, static_cast<uint32_t>(NativeA32ProcessRunKind::Waiting)};
    const auto statePath = root / "parked.sm3dlsav";

    // 1. A capture while the read is with the worker is refused, on every
    //    capture path, and leaves the read where it is.
    Require(read(1U, 70'000U, kGuestBuf) == NativeA32HostAction::Wait &&
                host.ParkedFileReadCount() == 1U,
            "the background read was not parked");
    error.clear();
    Require(!SaveNativeA32State(statePath, compatibility, runtime, process, host, picaFrontend,
                                submissionQueue, dspHle, nullptr, &error) &&
                error.find("file read in flight") != std::string::npos &&
                host.ParkedFileReadCount() == 1U,
            "a state was captured while a file read was in flight: " + error);
    error.clear();
    Require(!SaveNativeA32StateFastStreaming(statePath, compatibility, runtime, process, host,
                                             picaFrontend, submissionQueue, dspHle, nullptr,
                                             &error) &&
                error.find("file read in flight") != std::string::npos,
            "the fast capture path took a state while a file read was in flight: " + error);

    // 2. After the drain the state has the reply and a thread that can run.
    host.DrainParkedFileReads();
    Require(host.ParkedFileReadCount() == 0U && replied(1U, 70'000U, kGuestBuf) &&
                process.ThreadStatus(1U) != NativeA32ThreadStatus::Waiting,
            "the drain did not complete the parked read");
    error.clear();
    Require(SaveNativeA32State(statePath, compatibility, runtime, process, host, picaFrontend,
                               submissionQueue, dspHle, nullptr, &error),
            "capture after the drain failed: " + error);

    // 3. Loading while another read is in flight: no read is left parked, the
    //    loaded state is the drained one (reply, bytes, runnable thread) and
    //    the worker still serves the next read.
    Require(memory.Fill(kGuestBuf, kReadLen, 0xEEU), "cannot clear the file buffer");
    state(1U).r[0] = 0xDEADBEEFU;
    Require(read(2U, 800'000U, kGuestBuf + 0x80000U) == NativeA32HostAction::Wait &&
                host.ParkedFileReadCount() == 1U,
            "the second background read was not parked");
    NativeA32SavestateRuntimeState restored;
    error.clear();
    Require(LoadNativeA32State(statePath, compatibility, restored, process, host, picaFrontend,
                               submissionQueue, dspHle, nullptr, &error),
            "load with a file read in flight failed: " + error);
    Require(host.ParkedFileReadCount() == 0U && replied(1U, 70'000U, kGuestBuf) &&
                process.ThreadStatus(1U) != NativeA32ThreadStatus::Waiting &&
                process.ThreadStatus(2U) != NativeA32ThreadStatus::Waiting,
            "the loaded state has a thread waiting for a file read");
    Require(read(2U, 1'200'000U, kGuestBuf + 0x80000U) == NativeA32HostAction::Wait,
            "a background read after the load was not parked");
    for (uint32_t frame = 0U; frame < 5000U && host.ParkedFileReadCount() != 0U; ++frame) {
        host.AdvanceSystemTicks(kRefreshTicks);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    Require(host.ParkedFileReadCount() == 0U && replied(2U, 1'200'000U, kGuestBuf + 0x80000U),
            "a background read after the load was not completed");
    std::filesystem::remove_all(root, ignored);
}

void TestDspRegionExpansionAndV4AtomicRollback() {
    const auto root = std::filesystem::temp_directory_path() /
                      "sm3dl_native_a32_savestate_test_dsp_region_v4";
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    std::filesystem::create_directories(root, ignored);
    ClearHotSavestateCache();

    constexpr uint32_t kLinearPhys = 0x20000000U;
    constexpr uint32_t kLinearVirt = 0x14000000U;
    constexpr uint32_t kVramPhys = 0x18000000U;
    constexpr uint32_t kVramVirt = 0x1F000000U;
    constexpr size_t kSmallLinearSize = 0x10000U;
    constexpr size_t kExpandedLinearSize = 0x20000U;
    constexpr size_t kLargerLinearSize = 0x30000U;
    constexpr size_t kVramSize = 0x2000U;
    constexpr uint32_t kTestHwRegOffset = 0x40U;

    std::string error;

    // 1. Direct DSP HLE RestoreState: allow smaller non-zero saved region size
    //    into a larger current region (same physical/virtual base), preserve
    //    current PhysicalRegions size, and reject zero, larger, or base mismatch.
    {
        NativeA32DspHle smallDsp(
            {{kLinearPhys, kLinearVirt, kSmallLinearSize},
             {kVramPhys, kVramVirt, kVramSize}});
        const auto smallSnapshot = smallDsp.CaptureState(/*binaryCurrentBuffer=*/true);

        NativeA32DspHle expandedDsp(
            {{kLinearPhys, kLinearVirt, kExpandedLinearSize},
             {kVramPhys, kVramVirt, kVramSize}});
        Require(expandedDsp.RestoreState(smallSnapshot, &error),
                "DSP HLE rejected smaller saved physical region: " + error);
        Require(expandedDsp.PhysicalRegions().size() == 2U &&
                    expandedDsp.PhysicalRegions()[0].PhysicalAddress == kLinearPhys &&
                    expandedDsp.PhysicalRegions()[0].VirtualAddress == kLinearVirt &&
                    expandedDsp.PhysicalRegions()[0].Size == kExpandedLinearSize,
                "DSP HLE did not keep expanded live physical region size after restore");

        auto zeroSizeSnapshot = smallSnapshot;
        zeroSizeSnapshot["physical_regions"][0]["size"] = 0U;
        error.clear();
        Require(!expandedDsp.RestoreState(zeroSizeSnapshot, &error) && !error.empty(),
                "DSP HLE accepted zero-sized saved physical region");

        const auto expandedSnapshot =
            expandedDsp.CaptureState(/*binaryCurrentBuffer=*/true);
        error.clear();
        Require(!smallDsp.RestoreState(expandedSnapshot, &error) && !error.empty(),
                "DSP HLE accepted saved physical region larger than current");

        auto badPhysSnapshot = smallSnapshot;
        badPhysSnapshot["physical_regions"][0]["physical_address"] = kLinearPhys + 0x1000U;
        error.clear();
        Require(!expandedDsp.RestoreState(badPhysSnapshot, &error) && !error.empty(),
                "DSP HLE accepted mismatched physical_address");

        auto badVirtSnapshot = smallSnapshot;
        badVirtSnapshot["physical_regions"][0]["virtual_address"] = kLinearVirt + 0x1000U;
        error.clear();
        Require(!expandedDsp.RestoreState(badVirtSnapshot, &error) && !error.empty(),
                "DSP HLE accepted mismatched virtual_address");
    }

    const NativeA32SavestateCompatibility compatibility{
        "dsp-region-code-sha", "sm3dl", "dsp-region-snapshot"};
    const sm3dl::recomp::a32::Registry registry{};

    struct Fixture {
        Sm3dlNativePicaFrontend Frontend;
        NativeA32CtrHostConfig HostConfig;
        std::unique_ptr<NativeA32CtrHostServices> Host;
        std::unique_ptr<NativeA32Process> Process;
        std::unique_ptr<Sm3dlPicaPhysicalMemoryView> PicaMemory;
        std::unique_ptr<Sm3dlNativePicaSubmissionQueue> Submission;
        std::unique_ptr<NativeA32DspHle> Dsp;
    };

    const auto buildFixture = [&](size_t mappedLinearSize,
                                  uint32_t dspPhysBase,
                                  uint32_t dspVirtBase,
                                  size_t dspLinearSize,
                                  uint32_t hwRegValue,
                                  uint32_t r6Value,
                                  uint32_t linearWord,
                                  uint32_t vramWord) {
        auto f = std::make_unique<Fixture>();
        f->HostConfig.LinearHeapBaseAddress = kLinearVirt;
        f->HostConfig.LinearHeapSize = mappedLinearSize;
        f->HostConfig.HeapBaseAddress = 0x08000000U;
        f->HostConfig.HeapSize = 0x1000U;
        f->HostConfig.PicaFrontend = &f->Frontend;
        f->Host = std::make_unique<NativeA32CtrHostServices>(f->HostConfig);
        f->Process = std::make_unique<NativeA32Process>(registry, *f->Host);

        std::string mapErr;
        Require(f->Process->MapRegion(
                    {"code", 0x00100000U, 0x2000U, true, true, {}}, &mapErr) &&
                    f->Process->MapRegion(
                        {"ctr_linear_heap_0", kLinearVirt, mappedLinearSize, true,
                         false, {}},
                        &mapErr) &&
                    f->Process->MapRegion(
                        {"ctr_vram", kVramVirt, kVramSize, true, false, {}},
                        &mapErr),
                "fixture region map failed: " + mapErr);

        NativeA32PrimaryThreadConfig primary;
        primary.EntryAddress = 0x00100000U;
        primary.StackBaseAddress = 0x0FF00000U;
        primary.StackSize = 0x2000U;
        primary.TlsBaseAddress = 0x1FF82000U;
        primary.TlsSize = 0x1000U;
        primary.ThreadPointer = 0x1FF82000U;
        primary.InitialCpsr = 0x10U;
        primary.Priority = 0x30U;
        Require(f->Process->CreatePrimaryThread(primary, &mapErr), mapErr);
        f->Process->PrimaryThreadState().r[6] = r6Value;
        Require(f->Process->Memory().Write32(kLinearVirt + 0x100U, linearWord) &&
                    f->Process->Memory().Write32(kVramVirt + 0x40U, vramWord),
                "fixture RAM seed failed");
        const std::array<uint32_t, 1> regVals{hwRegValue};
        Require(f->Frontend.WriteHardwareRegisters(kTestHwRegOffset, regVals, &mapErr),
                "fixture PICA register write failed: " + mapErr);

        f->PicaMemory = std::make_unique<Sm3dlPicaPhysicalMemoryView>(
            f->Process->Memory(),
            std::vector<Sm3dlPicaPhysicalMemoryRegion>{
                {kLinearPhys, kLinearVirt, mappedLinearSize},
                {kVramPhys, kVramVirt, kVramSize}});
        f->Submission =
            std::make_unique<Sm3dlNativePicaSubmissionQueue>(*f->PicaMemory, true);
        f->Dsp = std::make_unique<NativeA32DspHle>(
            std::vector<NativeA32DspPhysicalRegion>{
                {dspPhysBase, dspVirtBase, dspLinearSize},
                {kVramPhys, kVramVirt, kVramSize}});
        return f;
    };

    // 2. Save a V4 savestate with smaller linear heap (64 KiB) and load it into
    //    an expanded runtime (128 KiB) via cold V4 streaming.
    const auto smallPath = root / "v4-small-linear.sm3dlsav";
    {
        auto small = buildFixture(kSmallLinearSize, kLinearPhys, kLinearVirt,
                                  kSmallLinearSize, 0x11223344U, 0xA1A2A3A4U,
                                  0x12345678U, 0x87654321U);
        NativeA32SavestateRuntimeState rt;
        rt.FrameCount = 404U;
        rt.GameplayClockAvailable = true;
        rt.GameplayTiming = GameplayTimingMode::Native30Interpolated;
        rt.GameplayClock = {12U, 6.0, 7.0};
        Require(SaveNativeA32StateFastStreaming(
                    smallPath, compatibility, rt, *small->Process, *small->Host,
                    small->Frontend, *small->Submission, *small->Dsp, nullptr,
                    &error),
                "save small-linear v4 failed: " + error);
    }

    ClearHotSavestateCache();
    {
        auto expanded = buildFixture(kExpandedLinearSize, kLinearPhys, kLinearVirt,
                                     kExpandedLinearSize, 0x99887766U, 0xDEADBEEFU,
                                     0xCAFEBABEU, 0x0BADF00DU);
        NativeA32SavestateRuntimeState loadedRt;
        NativeA32SavestateIoResult loadIo;
        Require(LoadNativeA32State(
                    smallPath, compatibility, loadedRt, *expanded->Process,
                    *expanded->Host, expanded->Frontend, *expanded->Submission,
                    *expanded->Dsp, &loadIo, &error),
                "cold v4 load of smaller DSP region into expanded runtime failed: " +
                    error);
        uint32_t gotLinear = 0U;
        uint32_t gotVram = 0U;
        Require(!loadIo.HotCacheHit && loadedRt.FrameCount == 404U &&
                    expanded->Process->Memory().Read32(kLinearVirt + 0x100U,
                                                       &gotLinear) &&
                    gotLinear == 0x12345678U &&
                    expanded->Process->Memory().Read32(kVramVirt + 0x40U,
                                                       &gotVram) &&
                    gotVram == 0x87654321U &&
                    expanded->Process->PrimaryThreadState().r[6] == 0xA1A2A3A4U &&
                    expanded->Frontend.ReadHardwareRegister(kTestHwRegOffset) ==
                        std::optional<uint32_t>(0x11223344U) &&
                    expanded->Dsp->PhysicalRegions()[0].Size ==
                        kExpandedLinearSize,
                "cold v4 expanded-region load did not restore expected state");
    }

    // 3. Save a V4 savestate with expanded linear heap (128 KiB) for both cold
    //    streaming AND raw hot-cache paths, and verify:
    //    (a) loading into an even larger runtime (192 KiB) via raw hot cache
    //        succeeds cleanly with HotCacheHit == true;
    //    (b) loading into a smaller DSP region (64 KiB) or mismatched phys/virt
    //        base FAILS cleanly AND leaves live guest RAM, thread state, PICA
    //        frontend, DSP state, and BeforeRestore completely untouched in
    //        BOTH V4 streaming and V4 raw cached paths!
    const auto expandedStreamPath = root / "v4-expanded-stream.sm3dlsav";
    const auto expandedCachedPath = root / "v4-expanded-cached.sm3dlsav";
    {
        auto expanded = buildFixture(kExpandedLinearSize, kLinearPhys, kLinearVirt,
                                     kExpandedLinearSize, 0x44556677U, 0xB1B2B3B4U,
                                     0xABCDEF01U, 0x10FEDCBAU);
        NativeA32SavestateRuntimeState rt;
        rt.FrameCount = 505U;
        rt.GameplayClockAvailable = true;
        rt.GameplayTiming = GameplayTimingMode::Native30Interpolated;
        rt.GameplayClock = {20U, 10.0, 11.0};
        Require(SaveNativeA32StateFastStreaming(
                    expandedStreamPath, compatibility, rt, *expanded->Process,
                    *expanded->Host, expanded->Frontend, *expanded->Submission,
                    *expanded->Dsp, nullptr, &error),
                "save expanded-linear v4 streaming failed: " + error);
    }

    const auto checkAtomicRejection =
        [&](const std::filesystem::path& statePath, bool expectCached,
            size_t targetMappedLinear, uint32_t targetDspPhys,
            uint32_t targetDspVirt, size_t targetDspSize,
            std::string_view label) {
            if (!expectCached) {
                ClearHotSavestateCache();
            } else {
                Require(HasHotSavestateCache(statePath),
                        std::string("expected hot savestate cache for ") +
                            std::string(label));
            }
            constexpr uint32_t kLiveHwReg = 0x5A5A5A5AU;
            constexpr uint32_t kLiveR6 = 0xB16B00B5U;
            constexpr uint32_t kLiveLinearWord = 0xFEEDFACEU;
            constexpr uint32_t kLiveVramWord = 0xC0FFEE42U;
            auto target = buildFixture(targetMappedLinear, targetDspPhys,
                                       targetDspVirt, targetDspSize, kLiveHwReg,
                                       kLiveR6, kLiveLinearWord, kLiveVramWord);
            const auto dspBefore =
                target->Dsp->CaptureState(/*binaryCurrentBuffer=*/true);
            bool beforeCalled = false;
            NativeA32SavestateLoadHooks guardHooks;
            guardHooks.BeforeRestore =
                [&](const NativeA32SavestateRuntimeState&, std::string*) {
                    beforeCalled = true;
                    return true;
                };
            NativeA32SavestateRuntimeState rejectedRt;
            std::string rejectErr;
            const bool loaded = LoadNativeA32State(
                statePath, compatibility, rejectedRt, *target->Process,
                *target->Host, target->Frontend, *target->Submission,
                *target->Dsp, nullptr, &rejectErr, &guardHooks);
            uint32_t gotLinear = 0U;
            uint32_t gotVram = 0U;
            Require(!loaded && !rejectErr.empty() && !beforeCalled &&
                        target->Process->Memory().Read32(kLinearVirt + 0x100U,
                                                         &gotLinear) &&
                        gotLinear == kLiveLinearWord &&
                        target->Process->Memory().Read32(kVramVirt + 0x40U,
                                                         &gotVram) &&
                        gotVram == kLiveVramWord &&
                        target->Process->PrimaryThreadState().r[6] == kLiveR6 &&
                        target->Frontend.ReadHardwareRegister(kTestHwRegOffset) ==
                            std::optional<uint32_t>(kLiveHwReg) &&
                        target->Dsp->CaptureState(/*binaryCurrentBuffer=*/true) ==
                            dspBefore,
                    std::string("v4 atomic rollback failed for ") +
                        std::string(label) + ": " + rejectErr);
        };

    // Cold V4 streaming path rejections (both matching and differing RAM layout).
    checkAtomicRejection(expandedStreamPath, false, kSmallLinearSize,
                         kLinearPhys, kLinearVirt, kSmallLinearSize,
                         "v4 streaming encodedSize > expectedSize (smaller RAM)");
    checkAtomicRejection(expandedStreamPath, false, kExpandedLinearSize,
                         kLinearPhys, kLinearVirt, kSmallLinearSize,
                         "v4 streaming encodedSize > expectedSize (matching RAM)");
    checkAtomicRejection(expandedStreamPath, false, kExpandedLinearSize,
                         kLinearPhys + 0x01000000U, kLinearVirt,
                         kExpandedLinearSize,
                         "v4 streaming physical_address mismatch");
    checkAtomicRejection(expandedStreamPath, false, kExpandedLinearSize,
                         kLinearPhys, kLinearVirt + 0x01000000U,
                         kExpandedLinearSize,
                         "v4 streaming virtual_address mismatch");

    // Raw hot-cache V4 path (SaveNativeA32StateFastStreamingAsync populates
    // GlobalHotRawSavestateCache).
    {
        auto expanded = buildFixture(kExpandedLinearSize, kLinearPhys, kLinearVirt,
                                     kExpandedLinearSize, 0x44556677U, 0xB1B2B3B4U,
                                     0xABCDEF01U, 0x10FEDCBAU);
        NativeA32SavestateRuntimeState rt;
        rt.FrameCount = 606U;
        rt.GameplayClockAvailable = true;
        rt.GameplayTiming = GameplayTimingMode::Native30Interpolated;
        rt.GameplayClock = {24U, 12.0, 13.0};
        Require(SaveNativeA32StateFastStreamingAsync(
                    expandedCachedPath, compatibility, rt, *expanded->Process,
                    *expanded->Host, expanded->Frontend, *expanded->Submission,
                    *expanded->Dsp, nullptr, &error),
                "async save expanded-linear v4 failed: " + error);
        std::string joinErr;
        Require(JoinPendingAsyncSavestate(&joinErr),
                "async flush for cached v4 test failed: " + joinErr);
        (void)ConsumeAsyncSavestateCompleted();
    }

    // Raw cached path rejections must leave live RAM, frontend, DSP, and
    // BeforeRestore untouched.
    checkAtomicRejection(expandedCachedPath, true, kSmallLinearSize,
                         kLinearPhys, kLinearVirt, kSmallLinearSize,
                         "v4 raw-cached encodedSize > expectedSize");
    checkAtomicRejection(expandedCachedPath, true, kExpandedLinearSize,
                         kLinearPhys + 0x01000000U, kLinearVirt,
                         kExpandedLinearSize,
                         "v4 raw-cached physical_address mismatch");
    checkAtomicRejection(expandedCachedPath, true, kExpandedLinearSize,
                         kLinearPhys, kLinearVirt + 0x01000000U,
                         kExpandedLinearSize,
                         "v4 raw-cached virtual_address mismatch");

    // Raw cached path into an even larger runtime (192 KiB) must succeed!
    {
        auto larger = buildFixture(kLargerLinearSize, kLinearPhys, kLinearVirt,
                                   kLargerLinearSize, 0x77777777U, 0x0U,
                                   0x0U, 0x0U);
        NativeA32SavestateRuntimeState loadedRt;
        NativeA32SavestateIoResult loadIo;
        Require(LoadNativeA32State(
                    expandedCachedPath, compatibility, loadedRt,
                    *larger->Process, *larger->Host, larger->Frontend,
                    *larger->Submission, *larger->Dsp, &loadIo, &error),
                "v4 raw-cached load of smaller DSP region into larger runtime failed: " +
                    error);
        uint32_t gotLinear = 0U;
        Require(loadIo.HotCacheHit && loadedRt.FrameCount == 606U &&
                    larger->Process->Memory().Read32(kLinearVirt + 0x100U,
                                                     &gotLinear) &&
                    gotLinear == 0xABCDEF01U &&
                    larger->Process->PrimaryThreadState().r[6] == 0xB1B2B3B4U &&
                    larger->Frontend.ReadHardwareRegister(kTestHwRegOffset) ==
                        std::optional<uint32_t>(0x44556677U) &&
                    larger->Dsp->PhysicalRegions()[0].Size == kLargerLinearSize,
                "v4 raw-cached expanded-region load did not restore expected state");
    }

    ClearHotSavestateCache();
    std::filesystem::remove_all(root, ignored);
}

void TestRomFsOverridePreValidationIsAtomic() {
    const auto root = std::filesystem::temp_directory_path() /
                      "sm3dl_native_a32_savestate_test_romfs_prevalidate";
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    std::filesystem::create_directories(root, ignored);
    ClearHotSavestateCache();

    class FakeRomFsFile final : public NativeA32CtrFile {
      public:
        explicit FakeRomFsFile(std::vector<uint8_t> bytes)
            : mBytes(std::move(bytes)) {}
        bool Read(uint64_t offset, std::span<uint8_t> dst,
                  uint32_t* returnedSize) override {
            if (returnedSize != nullptr) {
                *returnedSize = 0U;
            }
            if (offset >= mBytes.size()) {
                return true;
            }
            const size_t n = static_cast<size_t>(
                std::min<uint64_t>(dst.size(), mBytes.size() - offset));
            std::copy_n(mBytes.data() + offset, n, dst.data());
            if (returnedSize != nullptr) {
                *returnedSize = static_cast<uint32_t>(n);
            }
            return true;
        }
        bool Write(uint64_t, std::span<const uint8_t>, uint32_t*) override {
            return false;
        }
        bool Resize(uint64_t) override { return false; }
        uint64_t Size() const noexcept override { return mBytes.size(); }

      private:
        std::vector<uint8_t> mBytes;
    };

    const auto baseRomFsPath = root / "base.romfs";
    constexpr size_t kBaseRomFsSize = 4096U;
    std::vector<uint8_t> baseRomFsBytes(kBaseRomFsSize, 0x22U);
    {
        std::ofstream out(baseRomFsPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(baseRomFsBytes.data()),
                  static_cast<std::streamsize>(baseRomFsBytes.size()));
        Require(out.good(), "write base.romfs fixture");
    }

    auto buildHostProcess = [&](std::shared_ptr<NativeA32CtrFile> romFsOverride,
                                uint64_t configuredBaseSize,
                                uint32_t heapWord,
                                uint32_t regWord) {
        struct Bundle {
            Sm3dlNativePicaFrontend Frontend;
            std::unique_ptr<NativeA32CtrHostServices> Host;
            sm3dl::recomp::a32::Registry Registry;
            std::unique_ptr<NativeA32Process> Process;
            std::unique_ptr<Sm3dlPicaPhysicalMemoryView> PicaMem;
            std::unique_ptr<Sm3dlNativePicaSubmissionQueue> Submission;
            std::unique_ptr<NativeA32DspHle> Dsp;
        };
        auto bundle = std::make_unique<Bundle>();
        NativeA32CtrHostConfig cfg;
        cfg.LinearHeapBaseAddress = 0x14000000U;
        cfg.LinearHeapSize = 0x10000U;
        cfg.HeapBaseAddress = 0x08000000U;
        cfg.HeapSize = 0x10000U;
        cfg.PicaFrontend = &bundle->Frontend;
        cfg.SaveDataDirectory = root / "savedata";
        cfg.RomFsImagePath = baseRomFsPath;
        cfg.RomFsImageOffset = 0U;
        cfg.RomFsImageSize = configuredBaseSize;
        cfg.RomFsOverride = std::move(romFsOverride);
        bundle->Host = std::make_unique<NativeA32CtrHostServices>(cfg);
        bundle->Process =
            std::make_unique<NativeA32Process>(bundle->Registry, *bundle->Host);
        std::string err;
        Require(bundle->Process->MapRegion(
                    {"text", 0x00100000U, 0x1000U, true, true, {}}, &err) &&
                    bundle->Process->MapRegion(
                        {"heap", 0x14000000U, 0x10000U, true, false, {}}, &err),
                "map regions for romfs pre-validation test: " + err);
        NativeA32PrimaryThreadConfig primary;
        primary.EntryAddress = 0x00100000U;
        primary.StackBaseAddress = 0x0FF00000U;
        primary.StackSize = 0x4000U;
        primary.TlsBaseAddress = 0x1FF82000U;
        primary.TlsSize = 0x1000U;
        primary.ThreadPointer = 0x1FF82000U;
        primary.InitialCpsr = 0x10U;
        primary.Priority = 0x30U;
        Require(bundle->Process->CreatePrimaryThread(primary, &err), err);
        Require(bundle->Process->Memory().Write32(0x14000100U, heapWord),
                "write heap sentinel");
        bundle->Process->PrimaryThreadState().r[5] = regWord;
        bundle->PicaMem = std::make_unique<Sm3dlPicaPhysicalMemoryView>(
            bundle->Process->Memory(),
            std::vector<Sm3dlPicaPhysicalMemoryRegion>{{0x20000000U, 0x14000000U, 0x10000U}});
        bundle->Submission = std::make_unique<Sm3dlNativePicaSubmissionQueue>(
            *bundle->PicaMem, true);
        bundle->Dsp = std::make_unique<NativeA32DspHle>(
            std::vector<NativeA32DspPhysicalRegion>{{0x20000000U, 0x14000000U, 0x10000U}});

        // Open RomFS handle via srv: -> fs:USER -> OpenFileDirectly(RomFS).
        auto& memory = bundle->Process->Memory();
        auto& st = bundle->Process->PrimaryThreadState();
        const auto svc = [&](uint32_t imm) {
            NativeA32HostContext ctx{*bundle->Process, 0U, false};
            return bundle->Host->HandleSvc(imm, st, memory, ctx).Action;
        };
        constexpr std::array<uint8_t, 5> kSrvPort{'s', 'r', 'v', ':', 0};
        Require(memory.WriteBytes(0x0FF00100U, kSrvPort), "write srv:");
        st.r[1] = 0x0FF00100U;
        Require(svc(0x2D) == NativeA32HostAction::Resume, "ConnectToPort");
        const uint32_t srv = st.r[1];
        constexpr uint32_t kCmd = 0x1FF82080U;
        uint32_t addr = kCmd;
        for (const uint32_t w :
             {0x00050100U, 0x553A7366U, 0x00524553U, 7U}) {
            Require(memory.Write32(addr, w), "write GetServiceHandle");
            addr += 4U;
        }
        st.r[0] = srv;
        uint32_t fs = 0U;
        Require(svc(0x32) == NativeA32HostAction::Resume &&
                    memory.Read32(kCmd + 12U, &fs) && fs != 0U,
                "open fs:USER");
        constexpr uint32_t kPathBuf = 0x0FF00200U;
        Require(memory.Fill(kPathBuf, 16U, 0U), "clear path");
        addr = kCmd;
        for (const uint32_t w :
             {0x08030204U, 0U, 3U, 1U, 1U, 2U, 12U, 1U, 0U, (1U << 14U) | 2U,
              kPathBuf, (12U << 14U) | 2U, kPathBuf}) {
            Require(memory.Write32(addr, w), "write OpenFileDirectly");
            addr += 4U;
        }
        st.r[0] = fs;
        uint32_t res = 1U;
        uint32_t rom = 0U;
        Require(svc(0x32) == NativeA32HostAction::Resume &&
                    memory.Read32(kCmd + 4U, &res) && res == 0U &&
                    memory.Read32(kCmd + 12U, &rom) && rom != 0U,
                "open RomFS handle");
        return bundle;
    };

    const NativeA32SavestateCompatibility compatibility{
        "code-sha", "romfs-prevalidate", "source-snapshot"};
    const NativeA32SavestateRuntimeState savedRt{
        123U, 4U, 5678ULL, static_cast<uint32_t>(NativeA32ProcessRunKind::Yielded)};

    // 1. Save V4 state with override size 8192 bytes, then try loading into a
    //    live session with override size 12288 bytes (both raw hot-cache and
    //    cold disk V4). Live RAM & registers must remain 100% untouched and
    //    BeforeRestore must never fire.
    const auto overridePath = root / "override_v4.sm3dlsav";
    {
        auto overrideA =
            std::make_shared<FakeRomFsFile>(std::vector<uint8_t>(8192U, 0x41U));
        auto src = buildHostProcess(overrideA, kBaseRomFsSize, 0x11112222U,
                                    0x33334444U);
        std::string err;
        Require(SaveNativeA32StateFastStreaming(
                    overridePath, compatibility, savedRt, *src->Process,
                    *src->Host, src->Frontend, *src->Submission, *src->Dsp,
                    nullptr, &err),
                "save override V4 state: " + err);
    }
    auto checkAtomicRomFsReject = [&](bool clearCacheFirst,
                                      std::string_view label) {
        if (clearCacheFirst) {
            ClearHotSavestateCache();
        }
        auto overrideB = std::make_shared<FakeRomFsFile>(
            std::vector<uint8_t>(12288U, 0x42U));
        auto dst = buildHostProcess(overrideB, kBaseRomFsSize, 0xDEADBEEFU,
                                    0xCAFEBABEU);
        bool beforeRestoreCalled = false;
        NativeA32SavestateLoadHooks hooks;
        hooks.BeforeRestore = [&](const NativeA32SavestateRuntimeState&,
                                  std::string*) {
            beforeRestoreCalled = true;
            return true;
        };
        NativeA32SavestateRuntimeState loadedRt;
        std::string err;
        const bool ok = LoadNativeA32State(
            overridePath, compatibility, loadedRt, *dst->Process, *dst->Host,
            dst->Frontend, *dst->Submission, *dst->Dsp, nullptr, &err, &hooks);
        uint32_t liveWord = 0U;
        Require(!ok, std::string(label) + ": mismatched RomFS override loaded");
        Require(!beforeRestoreCalled,
                std::string(label) + ": BeforeRestore fired before RomFS check");
        Require(err == "RomFS layout changed (mods or update); savestate incompatible",
                std::string(label) + ": unexpected error text: " + err);
        Require(dst->Process->Memory().Read32(0x14000100U, &liveWord) &&
                    liveWord == 0xDEADBEEFU &&
                    dst->Process->PrimaryThreadState().r[5] == 0xCAFEBABEU,
                std::string(label) + ": live guest RAM/regs mutated on failed load");
    };
    checkAtomicRomFsReject(false, "raw hot-cache V4");
    checkAtomicRomFsReject(true, "cold disk V4");

    // 2. Pre-override savestate captured against base.romfs (file_offset == 0,
    //    file_size == baseRomFsFileSize) must still load cleanly via base RomFS
    //    fallback even when RomFsOverride is active and RomFsImageSize == 0.
    const auto baseStatePath = root / "base_v4.sm3dlsav";
    {
        auto src = buildHostProcess(nullptr, kBaseRomFsSize, 0x55667788U,
                                    0x99AABBCCU);
        std::string err;
        Require(SaveNativeA32StateFastStreaming(
                    baseStatePath, compatibility, savedRt, *src->Process,
                    *src->Host, src->Frontend, *src->Submission, *src->Dsp,
                    nullptr, &err),
                "save base RomFS V4 state: " + err);
    }
    ClearHotSavestateCache();
    {
        auto overrideActive = std::make_shared<FakeRomFsFile>(
            std::vector<uint8_t>(12288U, 0x43U));
        auto dst = buildHostProcess(overrideActive, /*configuredBaseSize=*/0U,
                                    0x01020304U, 0x05060708U);
        NativeA32SavestateRuntimeState loadedRt;
        std::string err;
        Require(LoadNativeA32State(
                    baseStatePath, compatibility, loadedRt, *dst->Process,
                    *dst->Host, dst->Frontend, *dst->Submission, *dst->Dsp,
                    nullptr, &err),
                "base RomFS fallback failed with active override: " + err);
        uint32_t restoredWord = 0U;
        Require(dst->Process->Memory().Read32(0x14000100U, &restoredWord) &&
                    restoredWord == 0x55667788U &&
                    dst->Process->PrimaryThreadState().r[5] == 0x99AABBCCU,
                "base RomFS fallback did not restore guest RAM/regs");
    }

    // 3. Legacy virtual RomFS fallback (ResolveLegacyRomFsOverride) rescues
    //    savestates created under an earlier virtual RomFS layout size.
    ClearHotSavestateCache();
    {
        auto overrideB = std::make_shared<FakeRomFsFile>(
            std::vector<uint8_t>(12288U, 0x42U));
        auto legacyA = std::make_shared<FakeRomFsFile>(
            std::vector<uint8_t>(8192U, 0x41U));
        size_t resolverCalls = 0U;
        auto dst = buildHostProcess(overrideB, kBaseRomFsSize, 0xDEADBEEFU,
                                    0xCAFEBABEU);
        NativeA32CtrHostConfig legacyCfg;
        legacyCfg.LinearHeapBaseAddress = 0x14000000U;
        legacyCfg.LinearHeapSize = 0x4000U;
        legacyCfg.HeapBaseAddress = 0x08000000U;
        legacyCfg.HeapSize = 0x1000U;
        legacyCfg.PicaFrontend = &dst->Frontend;
        legacyCfg.RomFsImagePath = baseRomFsPath;
        legacyCfg.RomFsImageOffset = 0U;
        legacyCfg.RomFsImageSize = kBaseRomFsSize;
        legacyCfg.RomFsOverride = overrideB;
        legacyCfg.ResolveLegacyRomFsOverride =
            [&](uint64_t expectedSize) -> std::shared_ptr<NativeA32CtrFile> {
            ++resolverCalls;
            return expectedSize == legacyA->Size() ? legacyA : nullptr;
        };
        NativeA32CtrHostServices legacyHost(std::move(legacyCfg));
        NativeA32SavestateRuntimeState loadedRt;
        std::string err;
        Require(LoadNativeA32State(
                    overridePath, compatibility, loadedRt, *dst->Process,
                    legacyHost, dst->Frontend, *dst->Submission, *dst->Dsp,
                    nullptr, &err),
                "legacy virtual RomFS fallback failed: " + err);
        uint32_t restoredWord = 0U;
        Require(resolverCalls >= 1U &&
                    dst->Process->Memory().Read32(0x14000100U, &restoredWord) &&
                    restoredWord == 0x11112222U &&
                    dst->Process->PrimaryThreadState().r[5] == 0x33334444U,
                "legacy virtual RomFS fallback did not restore guest RAM/regs");
    }

    ClearHotSavestateCache();
    std::filesystem::remove_all(root, ignored);
}

} // namespace

int main() {
    TestSaveStateWithParkedFileRead();
    TestDspRegionExpansionAndV4AtomicRollback();
    TestRomFsOverridePreValidationIsAtomic();
    Require(!ShouldCaptureNativeA32AutomatedState(false, false, 100U, 0U),
            "automated capture ignored an unavailable frame contract");
    Require(!ShouldCaptureNativeA32AutomatedState(true, true, 100U, 0U),
            "automated capture repeated an accepted request");
    Require(!ShouldCaptureNativeA32AutomatedState(true, false, 66U, 66U),
            "automated capture treated a zero-based frame as a count");
    Require(ShouldCaptureNativeA32AutomatedState(true, false, 67U, 66U),
            "automated capture did not use the completed run-frame count");
    Require(!ShouldCaptureNativeA32AutomatedState(
                true, false, 67U, 28576U),
            "automated capture leaked the restored guest frame domain");

    const auto root = std::filesystem::temp_directory_path() /
                      "sm3dl_native_a32_savestate_test";
    const auto statePath = root / "checkpoint.sm3dlsav";
    std::error_code cleanupError;
    std::filesystem::remove_all(root, cleanupError);

    Sm3dlNativePicaFrontend picaFrontend;
    NativeA32CtrHostConfig hostConfig;
    hostConfig.LinearHeapBaseAddress = 0x00100000U;
    hostConfig.LinearHeapSize = 0x1000U;
    hostConfig.HeapBaseAddress = 0x00200000U;
    hostConfig.HeapSize = 0x1000U;
    hostConfig.PicaFrontend = &picaFrontend;
    hostConfig.SaveDataDirectory = root / "savedata";
    NativeA32CtrHostServices host(hostConfig);
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    std::string error;
    Require(process.MapRegion(
                {"test", 0x00100000U, 0x1000U, true, false, {}}, &error),
            error);
    Require(process.Memory().Write32(0x00100020U, 0x12345678U),
            "cannot initialize guest memory");

    Sm3dlPicaPhysicalMemoryView picaMemory(
        process.Memory(), {{0x20000000U, 0x00100000U, 0x1000U}});
    Sm3dlNativePicaSubmissionQueue submissionQueue(picaMemory, true);
    NativeA32DspHle dspHle({{0x20000000U, 0x00100000U, 0x1000U}});
    const NativeA32SavestateCompatibility compatibility{
        "code-sha", "sm3dl", "source-snapshot"};
    NativeA32SavestateRuntimeState runtime{
        321U, 17U, 0x123456789ULL,
        static_cast<uint32_t>(NativeA32ProcessRunKind::Waiting)};
    runtime.GameplayClockAvailable = true;
    runtime.GameplayTiming = GameplayTimingMode::Enhanced60;
    runtime.GameplayClock = {44U, 21.5, 22.0};
    runtime.PresentationSchedulerAvailable = true;
    runtime.PresentationScheduler = {0.25, 0.5, true};
    runtime.FrameRatePolicyTemporalStateAvailable = true;
    runtime.FrameRatePolicyTemporalState = {0x12340000U, false};
    runtime.TopScreenTemporalStateAvailable = true;
    runtime.TopScreenTemporalState = {
        true, true, 7U, true, true, 11U, 4U, 2U, 13U,
        2U, 1U, 17U, true};
    runtime.TopScreenTemporalState.ProjectionAvailable = true;
    runtime.TopScreenTemporalState.Projection.OffsetX = 280.0F;
    runtime.TopScreenTemporalState.Projection.MapX = {0x1000U, 0x42400000U, 0x43a40000U, true};
    runtime.TopScreenTemporalState.Projection.IconX[255] = {0x1004U, 0x42000000U, 0x439c0000U, true};
    runtime.PicaVisualReplayStateAvailable = true;
    runtime.PicaVisualReplayState = {0x50U, 0x56U, 0x52U, 0x31U};
    runtime.PicaTextureCacheAvailable = true;
    Sm3dl::Renderer::PicaTextureCacheEntrySnapshot cachedTexture;
    cachedTexture.ContentHash = 0x1122334455667788ULL;
    cachedTexture.ReplacementGeneration = 3U;
    cachedTexture.PhysicalAddress = 0x20000100U;
    cachedTexture.SourceWidth = 2U;
    cachedTexture.SourceHeight = 1U;
    cachedTexture.NativeFormat = 0U;
    cachedTexture.NativeWrapS = 2U;
    cachedTexture.NativeWrapT = 3U;
    cachedTexture.MinLinear = true;
    cachedTexture.ImageWidth = 2U;
    cachedTexture.ImageHeight = 1U;
    cachedTexture.CustomReplacementHash = 0x8877665544332211ULL;
    cachedTexture.CustomReplacementPending = true;
    cachedTexture.PixelBytes = {
        0x01U, 0x02U, 0x03U, 0x04U,
        0x05U, 0x06U, 0x07U, 0x08U};
    runtime.PicaTextureCache.push_back(cachedTexture);
    // A GPU copy version carries its identity in CopyProducer; the renderer
    // leaves every ordinary native cache key field zero for these entries.
    Sm3dl::Renderer::PicaTextureCacheEntrySnapshot copiedTexture;
    copiedTexture.ImageWidth = 2U;
    copiedTexture.ImageHeight = 1U;
    copiedTexture.PixelBytes = {
        0x11U, 0x22U, 0x33U, 0x44U,
        0x55U, 0x66U, 0x77U, 0x88U};
    copiedTexture.HasCopyProducer = true;
    copiedTexture.CopyProducer.RenderTargetNamespace = 0U;
    copiedTexture.CopyProducer.CompletionId = 41U;
    copiedTexture.CopyProducer.AfterDrawSubmissionId = 39U;
    copiedTexture.CopyProducer.SourcePhysicalAddress = 0x20000200U;
    copiedTexture.CopyProducer.SourceWidth = 2U;
    copiedTexture.CopyProducer.SourceHeight = 1U;
    copiedTexture.CopyProducer.SourceNativeFormat = 0U;
    copiedTexture.CopyProducer.Spans = {{0x20000200U, 0x20000300U, 8U}};
    copiedTexture.CopyProducer.ColorEncoding = 1U;
    copiedTexture.CopyProducer.SceneEffectsResolved = true;
    runtime.PicaTextureCache.push_back(copiedTexture);
    // Equal native cache keys can still name different immutable GPU versions.
    copiedTexture.CopyProducer.CompletionId = 42U;
    copiedTexture.CopyProducer.AfterDrawSubmissionId = 40U;
    copiedTexture.PixelBytes[0] = 0x99U;
    runtime.PicaTextureCache.push_back(copiedTexture);
    runtime.PicaColorTargetsAvailable = true;
    Sm3dl::Renderer::PicaRenderTargetColorSnapshot target;
    target.ColorPhysicalAddress = 0x20000200U;
    target.DepthPhysicalAddress = 0x20000400U;
    target.FramebufferWidth = 2U;
    target.FramebufferHeight = 1U;
    target.FramebufferDepthFormat = 2U;
    target.ImageWidth = 2U;
    target.ImageHeight = 1U;
    target.SceneEffectsResolved = true;
    target.ColorRgba8 = {
        0x10U, 0x20U, 0x30U, 0x40U,
        0x50U, 0x60U, 0x70U, 0x80U};
    target.NormalGuideRgba8 = {
        0x80U, 0x80U, 0xFFU, 0U,
        0x80U, 0x80U, 0xFFU, 0U};
    target.MaterialGuideRgba8.assign(8U, 0U);
    target.RigidMotionGuideRgba16FloatLe.assign(16U, 0U);
    target.AmbientGuideRgba8 = {
        0xFFU, 0xFFU, 0xFFU, 0U,
        0xFFU, 0xFFU, 0xFFU, 0U};
    target.ShadowR32UintLe.assign(8U, 0xFFU);
    target.DepthValues = {0.25F, 0.75F};
    target.StencilValues = {1U, 2U};
    runtime.PicaColorTargets.push_back(target);
    runtime.PicaPresentationStateAvailable = true;
    Sm3dl::Renderer::PicaDisplayImageColorSnapshot displayImage;
    displayImage.OutputPhysicalAddress = 0x20000600U;
    displayImage.ImageWidth = 2U;
    displayImage.ImageHeight = 1U;
    displayImage.Initialized = true;
    displayImage.SceneEffectsResolved = true;
    displayImage.ColorRgba8 = {
        0x80U, 0x70U, 0x60U, 0x50U,
        0x40U, 0x30U, 0x20U, 0x10U};
    displayImage.HasDepthTarget = true;
    displayImage.DepthTargetColorPhysicalAddress = 0x20000200U;
    displayImage.DepthTargetDepthPhysicalAddress = 0x20000400U;
    displayImage.DepthTargetFramebufferWidth = 2U;
    displayImage.DepthTargetFramebufferHeight = 1U;
    displayImage.DepthTargetFramebufferDepthFormat = 2U;
    runtime.PicaPresentationState.DisplayImages.push_back(displayImage);
    runtime.PicaPresentationState.LastPresentedTransfer =
        Sm3dl::Renderer::PicaDisplayTransferView{
            9U, 0U, 0x20000200U, 0x20000600U,
            2U, 1U, 2U, 1U, 0U, true,
            Sm3dl::Renderer::PicaPresentationMode::Replace};
    NativeA32SavestateIoResult io;
    Require(SaveNativeA32State(
                statePath, compatibility, runtime, process, host,
                picaFrontend, submissionQueue, dspHle, &io, &error),
            error);
    Require(io.FileBytes > 40U && io.PayloadBytes != 0U &&
                io.SemanticFingerprint != 0U &&
                std::filesystem::is_regular_file(statePath),
            "savestate container was not written");
    const uint64_t semanticFingerprint = io.SemanticFingerprint;
    const auto redundantStatePath = root / "redundant-write.sm3dlsav";
    Require(process.Memory().Write32(0x00100020U, 0x12345678U),
            "cannot issue redundant guest-memory write");
    NativeA32SavestateIoResult redundantIo;
    Require(SaveNativeA32State(
                redundantStatePath, compatibility, runtime, process, host,
                picaFrontend, submissionQueue, dspHle, &redundantIo, &error),
            error);
    Require(redundantIo.SemanticFingerprint == semanticFingerprint,
            "host write generation leaked into savestate semantic identity");
    std::cout << "save capture=" << io.CaptureSeconds
              << " encode=" << io.EncodeSeconds
              << " io=" << io.IoSeconds << '\n';

    // A producer-only entry is judged by its producer schema: malformed
    // identity, layout or pixels must still be rejected.
    {
        auto malformed = runtime;
        malformed.PicaTextureCache[1].CopyProducer.CompletionId = 0U;
        std::string producerError;
        Require(!SaveNativeA32State(
                    root / "malformed-producer-id.sm3dlsav", compatibility,
                    malformed, process, host, picaFrontend, submissionQueue,
                    dspHle, nullptr, &producerError),
                "savestate accepted a producer without a completion identity");
    }
    {
        auto malformed = runtime;
        malformed.PicaTextureCache[1].CopyProducer.Spans[0].SourceAddress =
            0x20000100U;
        std::string producerError;
        Require(!SaveNativeA32State(
                    root / "malformed-producer-layout.sm3dlsav", compatibility,
                    malformed, process, host, picaFrontend, submissionQueue,
                    dspHle, nullptr, &producerError),
                "savestate accepted a producer span outside its source");
    }
    {
        auto malformed = runtime;
        malformed.PicaTextureCache[1].PixelBytes.resize(4U);
        std::string producerError;
        Require(!SaveNativeA32State(
                    root / "malformed-producer-pixels.sm3dlsav", compatibility,
                    malformed, process, host, picaFrontend, submissionQueue,
                    dspHle, nullptr, &producerError),
                "savestate accepted a producer with incomplete pixels");
    }

    // The container is compressed (version 2); version 1 files still load and
    // a size that disagrees with the compressed frame is refused.
    {
        std::ifstream input(statePath, std::ios::binary);
        std::vector<uint8_t> file((std::istreambuf_iterator<char>(input)),
                                  std::istreambuf_iterator<char>());
        const auto readWord = [&](size_t offset, size_t count) {
            uint64_t value = 0U;
            for (size_t i = 0; i < count; ++i)
                value |= uint64_t{file[offset + i]} << (8U * i);
            return value;
        };
        const auto writeWord = [](std::vector<uint8_t>& bytes, size_t offset,
                                  size_t count, uint64_t value) {
            for (size_t i = 0; i < count; ++i)
                bytes[offset + i] = static_cast<uint8_t>(value >> (8U * i));
        };
        const auto fnv = [](const uint8_t* bytes, size_t size) {
            uint64_t hash = 14695981039346656037ULL;
            for (size_t i = 0; i < size; ++i)
                hash = (hash ^ bytes[i]) * 1099511628211ULL;
            return hash;
        };
        Require(file.size() > 40U && readWord(8U, 4U) == 2U &&
                    readWord(32U, 8U) == io.PayloadBytes &&
                    file.size() - 40U < io.PayloadBytes,
                "savestate payload was not compressed");
        std::vector<uint8_t> document(io.PayloadBytes);
        Require(ZSTD_decompress(document.data(), document.size(),
                                file.data() + 40U, file.size() - 40U) ==
                    document.size(),
                "savestate payload is not one Zstandard frame");

        std::vector<uint8_t> legacy(file.begin(), file.begin() + 40);
        writeWord(legacy, 8U, 4U, 1U);
        writeWord(legacy, 16U, 8U, document.size());
        writeWord(legacy, 24U, 8U, fnv(document.data(), document.size()));
        writeWord(legacy, 32U, 8U, 0U);
        legacy.insert(legacy.end(), document.begin(), document.end());
        const auto legacyPath = root / "uncompressed-v1.sm3dlsav";
        std::ofstream(legacyPath, std::ios::binary)
            .write(reinterpret_cast<const char*>(legacy.data()),
                   static_cast<std::streamsize>(legacy.size()));

        auto wrongSize = file;
        writeWord(wrongSize, 32U, 8U, io.PayloadBytes + 1U);
        const auto wrongSizePath = root / "wrong-document-size.sm3dlsav";
        std::ofstream(wrongSizePath, std::ios::binary)
            .write(reinterpret_cast<const char*>(wrongSize.data()),
                   static_cast<std::streamsize>(wrongSize.size()));

        Require(process.Memory().Write32(0x00100020U, 0xDEADBEEFU),
                "cannot mutate guest memory");
        NativeA32SavestateRuntimeState refused;
        std::string refusal;
        uint32_t word = 0U;
        Require(!LoadNativeA32State(wrongSizePath, compatibility, refused,
                                    process, host, picaFrontend,
                                    submissionQueue, dspHle, nullptr,
                                    &refusal) &&
                    process.Memory().Read32(0x00100020U, &word) &&
                    word == 0xDEADBEEFU,
                "savestate accepted a document size the frame contradicts");
        NativeA32SavestateRuntimeState legacyRuntime;
        Require(LoadNativeA32State(legacyPath, compatibility, legacyRuntime,
                                   process, host, picaFrontend,
                                   submissionQueue, dspHle, nullptr, &error),
                error);
        Require(process.Memory().Read32(0x00100020U, &word) &&
                    word == 0x12345678U && legacyRuntime.FrameCount == 321U,
                "uncompressed version 1 savestate did not restore");
    }

    Require(process.Memory().Write32(0x00100020U, 0xDEADBEEFU),
            "cannot mutate guest memory");
    runtime = {};
    const bool loaded = LoadNativeA32State(
                statePath, compatibility, runtime, process, host,
                picaFrontend, submissionQueue, dspHle, &io, &error);
    Require(loaded, error);
    uint32_t restoredWord = 0;
    Require(process.Memory().Read32(0x00100020U, &restoredWord) &&
                restoredWord == 0x12345678U && runtime.FrameCount == 321U &&
                runtime.RefreshTickRemainder == 17U &&
                runtime.NextVblankTick == 0x123456789ULL &&
                runtime.GameplayClockAvailable &&
                runtime.GameplayTiming == GameplayTimingMode::Enhanced60 &&
                runtime.GameplayClock.SimulationTick == 44U &&
                runtime.GameplayClock.PreviousLogicalFrame == 21.5 &&
                runtime.GameplayClock.CurrentLogicalFrame == 22.0 &&
                runtime.PresentationSchedulerAvailable &&
                runtime.PresentationScheduler.GuestRefreshPhase == 0.25 &&
                runtime.PresentationScheduler.VisualSamplePhase == 0.5 &&
                runtime.PresentationScheduler.Started &&
                runtime.FrameRatePolicyTemporalStateAvailable &&
                runtime.FrameRatePolicyTemporalState
                        .FramePacingStateAddress == 0x12340000U &&
                !runtime.FrameRatePolicyTemporalState
                     .FramePacingDecisionPending &&
                runtime.TopScreenTemporalStateAvailable &&
                runtime.TopScreenTemporalState.ProfileActive &&
                runtime.TopScreenTemporalState.PausePageRedrawActive &&
                runtime.TopScreenTemporalState.PausePageRedrawDelayCalls ==
                    7U &&
                runtime.TopScreenTemporalState
                    .PauseDrawNativeTransitionLatched &&
                runtime.TopScreenTemporalState
                    .PauseDrawSuppressionDelayArmed &&
                runtime.TopScreenTemporalState
                        .PauseDrawSuppressionDelayCommands == 11U &&
                runtime.TopScreenTemporalState
                        .PauseRoutePreviousRuntimeMode == 4U &&
                runtime.TopScreenTemporalState.PauseRouteTransitionPhase ==
                    2U &&
                runtime.TopScreenTemporalState.PauseRouteRemainingCalls ==
                    13U &&
                runtime.TopScreenTemporalState
                        .AotPauseRoutePreviousRuntimeMode == 2U &&
                runtime.TopScreenTemporalState
                        .AotPauseRouteTransitionPhase == 1U &&
                runtime.TopScreenTemporalState
                        .AotPauseRouteRemainingCalls == 17U &&
                runtime.TopScreenTemporalState
                    .TouchCoordinateRuntimeSceneLatch &&
                runtime.TopScreenTemporalState.ProjectionAvailable &&
                runtime.TopScreenTemporalState.Projection.OffsetX == 280.0F &&
                runtime.TopScreenTemporalState.Projection.MapX ==
                    TopScreenPauseProjectionState::TrackedPosition{0x1000U, 0x42400000U, 0x43a40000U, true} &&
                runtime.TopScreenTemporalState.Projection.IconX[255] ==
                    TopScreenPauseProjectionState::TrackedPosition{0x1004U, 0x42000000U, 0x439c0000U, true} &&
                runtime.PicaVisualReplayStateAvailable &&
                runtime.PicaVisualReplayState ==
                    std::vector<uint8_t>({0x50U, 0x56U, 0x52U, 0x31U}) &&
                runtime.PicaTextureCacheAvailable &&
                runtime.PicaTextureCache.size() == 3U &&
                !runtime.PicaTextureCache[0].HasCopyProducer &&
                runtime.PicaTextureCache[1].HasCopyProducer &&
                runtime.PicaTextureCache[1].CopyProducer
                        .RenderTargetNamespace == 0U &&
                runtime.PicaTextureCache[1].CopyProducer.CompletionId == 41U &&
                runtime.PicaTextureCache[1].CopyProducer
                        .AfterDrawSubmissionId == 39U &&
                runtime.PicaTextureCache[1].CopyProducer
                        .SourcePhysicalAddress == 0x20000200U &&
                runtime.PicaTextureCache[1].CopyProducer.SourceWidth == 2U &&
                runtime.PicaTextureCache[1].CopyProducer.SourceHeight == 1U &&
                runtime.PicaTextureCache[1].CopyProducer
                        .SourceNativeFormat == 0U &&
                runtime.PicaTextureCache[1].CopyProducer.ColorEncoding == 1U &&
                runtime.PicaTextureCache[1].CopyProducer.SceneEffectsResolved &&
                runtime.PicaTextureCache[1].CopyProducer.Spans.size() == 1U &&
                runtime.PicaTextureCache[1].CopyProducer.Spans[0]
                        .DestinationAddress == 0x20000300U &&
                runtime.PicaTextureCache[1].CopyProducer.Spans[0].ByteCount ==
                    8U &&
                runtime.PicaTextureCache[1].PixelBytes ==
                    std::vector<uint8_t>({0x11U, 0x22U, 0x33U, 0x44U, 0x55U,
                                          0x66U, 0x77U, 0x88U}) &&
                runtime.PicaTextureCache[2].CopyProducer.CompletionId == 42U &&
                runtime.PicaTextureCache[2].CopyProducer.AfterDrawSubmissionId == 40U &&
                runtime.PicaTextureCache[2].CopyProducer.SceneEffectsResolved &&
                runtime.PicaTextureCache[2].PixelBytes[0] == 0x99U &&
                runtime.PicaTextureCache[1].ContentHash == 0U &&
                runtime.PicaTextureCache[1].PhysicalAddress == 0U &&
                runtime.PicaTextureCache[1].SourceWidth == 0U &&
                runtime.PicaTextureCache[1].SourceHeight == 0U &&
                runtime.PicaTextureCache[0].ContentHash ==
                    0x1122334455667788ULL &&
                runtime.PicaTextureCache[0].ReplacementGeneration == 3U &&
                runtime.PicaTextureCache[0].PhysicalAddress ==
                    0x20000100U &&
                runtime.PicaTextureCache[0].SourceWidth == 2U &&
                runtime.PicaTextureCache[0].SourceHeight == 1U &&
                runtime.PicaTextureCache[0].MinLinear &&
                runtime.PicaTextureCache[0].CustomReplacementPending &&
                runtime.PicaTextureCache[0].PixelBytes ==
                    std::vector<uint8_t>({
                        0x01U, 0x02U, 0x03U, 0x04U,
                        0x05U, 0x06U, 0x07U, 0x08U}) &&
                runtime.PicaColorTargetsAvailable &&
                runtime.PicaColorTargets.size() == 1U &&
                runtime.PicaColorTargets[0].ColorPhysicalAddress ==
                    0x20000200U &&
                runtime.PicaColorTargets[0].ImageWidth == 2U &&
                runtime.PicaColorTargets[0].ImageHeight == 1U &&
                runtime.PicaColorTargets[0].SceneEffectsResolved &&
                runtime.PicaColorTargets[0].ColorRgba8 ==
                    std::vector<uint8_t>({
                        0x10U, 0x20U, 0x30U, 0x40U,
                        0x50U, 0x60U, 0x70U, 0x80U}) &&
                runtime.PicaColorTargets[0].DepthValues ==
                    std::vector<float>({0.25F, 0.75F}) &&
                runtime.PicaColorTargets[0].StencilValues ==
                    std::vector<uint8_t>({1U, 2U}) &&
                runtime.PicaPresentationStateAvailable &&
                runtime.PicaPresentationState.DisplayImages.size() == 1U &&
                runtime.PicaPresentationState.DisplayImages[0]
                        .OutputPhysicalAddress == 0x20000600U &&
                runtime.PicaPresentationState.DisplayImages[0]
                        .HasDepthTarget &&
                runtime.PicaPresentationState.DisplayImages[0].SceneEffectsResolved &&
                runtime.PicaPresentationState.DisplayImages[0].ColorRgba8 ==
                    std::vector<uint8_t>({
                        0x80U, 0x70U, 0x60U, 0x50U,
                        0x40U, 0x30U, 0x20U, 0x10U}) &&
                runtime.PicaPresentationState.LastPresentedTransfer
                    .has_value() &&
                runtime.PicaPresentationState.LastPresentedTransfer
                        ->CompletionId == 9U,
            "savestate did not restore guest memory and runtime clock");
    std::cout << "load io=" << io.IoSeconds
              << " decode=" << io.DecodeSeconds
              << " restore=" << io.RestoreSeconds << '\n';

    auto incompatible = compatibility;
    incompatible.CodeBinSha256 = "other-code";
    Require(!LoadNativeA32State(
                statePath, incompatible, runtime, process, host,
                picaFrontend, submissionQueue, dspHle, nullptr, &error),
            "savestate accepted an incompatible code.bin identity");

    // A state holds the game moment at the guest extent: targets carry colour,
    // depth and stencil only, and the optional host settings travel beside it.
    {
        auto moment = runtime;
        auto& guestTarget = moment.PicaColorTargets[0];
        guestTarget.RenderScalePermille =
            Fast::Renderer3ds::kPicaGuestExtentRenderScalePermille;
        guestTarget.NormalGuideRgba8.clear();
        guestTarget.MaterialGuideRgba8.clear();
        guestTarget.RigidMotionGuideRgba16FloatLe.clear();
        guestTarget.AmbientGuideRgba8.clear();
        guestTarget.ShadowR32UintLe.clear();
        moment.PicaPresentationState.DisplayImages[0]
            .DepthTargetRenderScalePermille =
            Fast::Renderer3ds::kPicaGuestExtentRenderScalePermille;
        moment.HostSettingsAvailable = true;
        moment.HostSettingsJson = R"({"schema":1,"language":"it"})";
        moment.TitleCheatsStateAvailable = true;
        moment.TitleCheatsState = {0x43U, 0x4FU, 0x4FU, 0x50U, 0x01U, 0xAAU, 0x55U, 0xFFU};
        const auto momentPath = root / "moment.sm3dlsav";
        Require(SaveNativeA32State(momentPath, compatibility, moment, process,
                                   host, picaFrontend, submissionQueue, dspHle,
                                   nullptr, &error),
                error);
        NativeA32SavestateRuntimeState restored;
        Require(LoadNativeA32State(momentPath, compatibility, restored, process,
                                   host, picaFrontend, submissionQueue, dspHle,
                                   nullptr, &error),
                error);
        const auto& restoredTarget = restored.PicaColorTargets.at(0);
        Require(restoredTarget.RenderScalePermille == 0U &&
                    restoredTarget.NormalGuideRgba8.empty() &&
                    restoredTarget.ShadowR32UintLe.empty() &&
                    restoredTarget.ColorRgba8 == guestTarget.ColorRgba8 &&
                    restoredTarget.DepthValues == guestTarget.DepthValues &&
                    restored.HostSettingsAvailable &&
                    restored.HostSettingsJson ==
                        R"({"language":"it","schema":1})" &&
                    restored.TitleCheatsStateAvailable &&
                    restored.TitleCheatsState == moment.TitleCheatsState,
                "guest-extent state, host settings, or title cheats state did not round-trip");

        auto withGuides = moment;
        withGuides.PicaColorTargets[0].NormalGuideRgba8.assign(8U, 0x80U);
        Require(!SaveNativeA32State(root / "guest-guides.sm3dlsav",
                                    compatibility, withGuides, process, host,
                                    picaFrontend, submissionQueue, dspHle,
                                    nullptr, &error),
                "guest-extent target accepted enhancement guides");
        auto scaled = moment;
        scaled.PicaColorTargets[0].ImageWidth = 4U;
        scaled.PicaColorTargets[0].ColorRgba8.resize(16U);
        scaled.PicaColorTargets[0].DepthValues.resize(4U, 1.0F);
        scaled.PicaColorTargets[0].StencilValues.resize(4U);
        Require(!SaveNativeA32State(root / "guest-scaled.sm3dlsav",
                                    compatibility, scaled, process, host,
                                    picaFrontend, submissionQueue, dspHle,
                                    nullptr, &error),
                "guest-extent target accepted a renderer extent");

        // The simulation rate is part of the moment: refused before any
        // guest state is touched.
        auto thirtyHz = compatibility;
        thirtyHz.GameplayTiming = GameplayTimingMode::Native30Interpolated;
        Require(process.Memory().Write32(0x00100020U, 0xCAFEF00DU),
                "cannot mutate guest memory");
        std::string rateError;
        Require(!LoadNativeA32State(momentPath, thirtyHz, restored, process,
                                    host, picaFrontend, submissionQueue,
                                    dspHle, nullptr, &rateError) &&
                    rateError.find("60 Hz") != std::string::npos,
                "a 60 Hz state loaded into a 30 Hz run");
        uint32_t untouched = 0;
        Require(process.Memory().Read32(0x00100020U, &untouched) &&
                    untouched == 0xCAFEF00DU,
                "a refused state changed guest memory");
        auto sixtyHz = compatibility;
        sixtyHz.GameplayTiming = GameplayTimingMode::Enhanced60;
        Require(LoadNativeA32State(momentPath, sixtyHz, restored, process,
                                   host, picaFrontend, submissionQueue, dspHle,
                                   nullptr, &error),
                error);
        // Backwards compatibility: savestates without "savedata_snapshot" load
        // cleanly with SaveDataSnapshot.Present == false.
        nlohmann::json momentDoc;
        Require(ReadNativeA32StateDocument(momentPath, momentDoc, nullptr, &error) &&
                    !momentDoc.contains("savedata_snapshot") &&
                    !restored.SaveDataSnapshot.Present &&
                    restored.SaveDataSnapshot.Files.empty(),
                "older savestate without savedata_snapshot did not keep Present == false");
    }

    // Save-data snapshot round-trip, validation, tampered payload rejection,
    // load hooks (pre-load backup + atomic apply + rollback), and Horizon
    // crash-safe .sm3dlsav replacement.
    {
        const auto saveDir = root / "savedata";
        std::filesystem::create_directories(saveDir / "slot");
        const std::vector<uint8_t> save00{0x10U, 0x20U, 0x30U, 0x40U, 0x50U};
        const std::vector<uint8_t> nested{0xAAU, 0xBBU, 0xCCU};
        const std::string formatText = "8192 2 8 1\n";
        const auto writeBin = [](const std::filesystem::path& p,
                                 const std::vector<uint8_t>& data) {
            std::filesystem::create_directories(p.parent_path());
            std::ofstream out(p, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size()));
            Require(static_cast<bool>(out), "write fixture file");
        };
        const auto readBin = [](const std::filesystem::path& p) {
            std::ifstream in(p, std::ios::binary);
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                        std::istreambuf_iterator<char>());
        };
        writeBin(saveDir / "save00.bin", save00);
        writeBin(saveDir / "slot" / "nested.bin", nested);
        writeBin(CtrSaveFormatPath(saveDir),
                 std::vector<uint8_t>(formatText.begin(), formatText.end()));

        auto withSave = runtime;
        Require(CaptureCtrSaveDataSnapshot(saveDir, nullptr,
                                           &withSave.SaveDataSnapshot, &error) &&
                    withSave.SaveDataSnapshot.Present &&
                    withSave.SaveDataSnapshot.Files.size() == 2U,
                "failed to capture save snapshot for savestate: " + error);

        // Invalid snapshot entries are rejected on save.
        {
            auto badChecksum = withSave;
            badChecksum.SaveDataSnapshot.Files[0].Fnv1a64 ^= 0xFFULL;
            std::string saveErr;
            Require(!SaveNativeA32State(root / "bad-save-fnv.sm3dlsav",
                                        compatibility, badChecksum, process,
                                        host, picaFrontend, submissionQueue,
                                        dspHle, nullptr, &saveErr),
                    "savestate save accepted mismatched savedata_snapshot checksum");

            auto badTraversal = withSave;
            badTraversal.SaveDataSnapshot.Files[0].RelativePath = "../escape.bin";
            Require(!SaveNativeA32State(root / "bad-save-path.sm3dlsav",
                                        compatibility, badTraversal, process,
                                        host, picaFrontend, submissionQueue,
                                        dspHle, nullptr, &saveErr),
                    "savestate save accepted path traversal in savedata_snapshot");

            auto badAbsolute = withSave;
            badAbsolute.SaveDataSnapshot.Files[0].RelativePath = "/etc/passwd";
            Require(!SaveNativeA32State(root / "bad-save-abs.sm3dlsav",
                                        compatibility, badAbsolute, process,
                                        host, picaFrontend, submissionQueue,
                                        dspHle, nullptr, &saveErr),
                    "savestate save accepted absolute path in savedata_snapshot");

            auto dupPath = withSave;
            dupPath.SaveDataSnapshot.Files.push_back(dupPath.SaveDataSnapshot.Files[0]);
            Require(!SaveNativeA32State(root / "bad-save-dup.sm3dlsav",
                                        compatibility, dupPath, process,
                                        host, picaFrontend, submissionQueue,
                                        dspHle, nullptr, &saveErr),
                    "savestate save accepted duplicate path in savedata_snapshot");
        }

        Require(process.Memory().Write32(0x00100020U, 0x11223344U),
                "cannot write marker word before save");
        const auto withSavePath = root / "with-savedata.sm3dlsav";
        Require(SaveNativeA32State(withSavePath, compatibility, withSave,
                                   process, host, picaFrontend, submissionQueue,
                                   dspHle, nullptr, &error),
                error);

        // Re-wrap a tampered savedata_snapshot inside a valid v2 container
        // (valid outer Zstd + checksum) and verify LoadNativeA32State rejects it
        // BEFORE invoking BeforeRestore or mutating RAM.
        const auto writeRepackedDoc = [&](const nlohmann::json& doc,
                                          const std::filesystem::path& outPath) {
            const auto docBytes = nlohmann::json::to_msgpack(doc);
            std::vector<uint8_t> compressed(ZSTD_compressBound(docBytes.size()));
            const size_t csize = ZSTD_compress(
                compressed.data(), compressed.size(), docBytes.data(),
                docBytes.size(), 1);
            Require(ZSTD_isError(csize) == 0U, "repack zstd compress");
            compressed.resize(csize);
            auto fnv = [](const std::vector<uint8_t>& b) {
                uint64_t h = 14695981039346656037ULL;
                for (uint8_t v : b) h = (h ^ v) * 1099511628211ULL;
                return h;
            };
            const auto origBytes = readBin(withSavePath);
            Require(origBytes.size() >= 8U, "original savestate header");
            std::vector<uint8_t> out(origBytes.begin(), origBytes.begin() + 8);
            auto appendLe = [&](auto v) {
                for (size_t i = 0; i < sizeof(v); ++i)
                    out.push_back(static_cast<uint8_t>(v >> (8U * i)));
            };
            appendLe(uint32_t{2U});
            appendLe(uint32_t{40U});
            appendLe(static_cast<uint64_t>(compressed.size()));
            appendLe(fnv(compressed));
            appendLe(static_cast<uint64_t>(docBytes.size()));
            out.insert(out.end(), compressed.begin(), compressed.end());
            writeBin(outPath, out);
        };
        nlohmann::json validDoc;
        Require(ReadNativeA32StateDocument(withSavePath, validDoc, nullptr, &error) &&
                    validDoc.contains("savedata_snapshot"),
                "savedata_snapshot missing from saved document");
        Require(process.Memory().Write32(0x00100020U, 0xFACEB00CU),
                "cannot write sentinel word");
        for (int kind = 0; kind < 2; ++kind) {
            auto tampered = validDoc;
            if (kind == 0) {
                tampered["savedata_snapshot"]["files"][0]["fnv1a64"] =
                    tampered["savedata_snapshot"]["files"][0]["fnv1a64"].get<uint64_t>() ^ 1ULL;
            } else {
                tampered["savedata_snapshot"]["files"][0]["path"] = "../pwn.bin";
            }
            const auto tamperedPath =
                root / (kind == 0 ? "tampered-fnv.sm3dlsav" : "tampered-path.sm3dlsav");
            writeRepackedDoc(tampered, tamperedPath);
            bool beforeCalled = false;
            NativeA32SavestateLoadHooks guardHooks;
            guardHooks.BeforeRestore = [&](const NativeA32SavestateRuntimeState&, std::string*) {
                beforeCalled = true;
                return true;
            };
            NativeA32SavestateRuntimeState rejected;
            std::string rejectErr;
            uint32_t word = 0U;
            Require(!LoadNativeA32State(tamperedPath, compatibility, rejected,
                                        process, host, picaFrontend,
                                        submissionQueue, dspHle, nullptr,
                                        &rejectErr, &guardHooks) &&
                        !beforeCalled &&
                        process.Memory().Read32(0x00100020U, &word) &&
                        word == 0xFACEB00CU,
                    "tampered savedata_snapshot invoked BeforeRestore or mutated guest RAM");
        }

        // BeforeRestore returning false aborts cleanly with zero RAM mutation;
        // AfterRestore returning false rolls back guest RAM cleanly.
        {
            NativeA32SavestateLoadHooks abortBefore;
            abortBefore.BeforeRestore = [](const NativeA32SavestateRuntimeState&, std::string* err) {
                if (err != nullptr) *err = "pre-load backup failed";
                return false;
            };
            NativeA32SavestateRuntimeState ignored;
            std::string hookErr;
            uint32_t word = 0U;
            Require(!LoadNativeA32State(withSavePath, compatibility, ignored,
                                        process, host, picaFrontend,
                                        submissionQueue, dspHle, nullptr,
                                        &hookErr, &abortBefore) &&
                        process.Memory().Read32(0x00100020U, &word) &&
                        word == 0xFACEB00CU,
                    "BeforeRestore failure mutated guest RAM");

            NativeA32SavestateLoadHooks abortAfter;
            abortAfter.AfterRestore = [](const NativeA32SavestateRuntimeState&, std::string* err) {
                if (err != nullptr) *err = "save apply failed";
                return false;
            };
            Require(!LoadNativeA32State(withSavePath, compatibility, ignored,
                                        process, host, picaFrontend,
                                        submissionQueue, dspHle, nullptr,
                                        &hookErr, &abortAfter) &&
                        process.Memory().Read32(0x00100020U, &word) &&
                        word == 0xFACEB00CU,
                    "AfterRestore failure did not roll back guest RAM");
        }

        // End-to-end round-trip with preload backup + atomic save-data apply.
        const std::vector<uint8_t> later00{0x99U, 0x88U, 0x77U, 0x66U, 0x55U};
        const std::vector<uint8_t> extraFile{0x01U, 0x02U};
        writeBin(saveDir / "save00.bin", later00);
        writeBin(saveDir / "extra_later.bin", extraFile);
        std::filesystem::path preloadBackup;
        NativeA32SavestateLoadHooks applyHooks;
        applyHooks.BeforeRestore = [&](const NativeA32SavestateRuntimeState& rt, std::string* err) {
            Require(rt.SaveDataSnapshot.Present, "BeforeRestore saw absent snapshot");
            return CreateCtrPreloadSaveBackup(saveDir, nullptr, &preloadBackup, err);
        };
        applyHooks.AfterRestore = [&](const NativeA32SavestateRuntimeState& rt, std::string* err) {
            return ApplyCtrSaveDataSnapshotAtomically(
                saveDir, rt.SaveDataSnapshot, nullptr, preloadBackup, err);
        };
        NativeA32SavestateRuntimeState restoredWithSave;
        uint32_t restoredWord = 0U;
        Require(LoadNativeA32State(withSavePath, compatibility, restoredWithSave,
                                   process, host, picaFrontend, submissionQueue,
                                   dspHle, nullptr, &error, &applyHooks),
                error);
        Require(process.Memory().Read32(0x00100020U, &restoredWord) &&
                    restoredWord == 0x11223344U &&
                    restoredWithSave.SaveDataSnapshot.Present &&
                    restoredWithSave.SaveDataSnapshot.FormatText == formatText &&
                    restoredWithSave.SaveDataSnapshot.Files.size() == 2U &&
                    readBin(saveDir / "save00.bin") == save00 &&
                    readBin(saveDir / "slot" / "nested.bin") == nested &&
                    !std::filesystem::exists(saveDir / "extra_later.bin") &&
                    readBin(preloadBackup / "save00.bin") == later00 &&
                    readBin(preloadBackup / "extra_later.bin") == extraFile,
                "savestate with savedata_snapshot did not round-trip RAM, disk, and preload backup");

        // Horizon crash-safe .sm3dlsav replacement via ReplaceCtrSaveFile:
        // overwriting an existing state succeeds under EEXIST, and a rename
        // failure during swap preserves the previous .sm3dlsav intact.
        SetCtrSaveRenameFailsOnExistingForTesting(true);
        Require(process.Memory().Write32(0x00100020U, 0x55667788U),
                "cannot update marker word for overwrite");
        Require(SaveNativeA32State(withSavePath, compatibility, withSave,
                                   process, host, picaFrontend, submissionQueue,
                                   dspHle, nullptr, &error),
                "Horizon overwrite of .sm3dlsav failed: " + error);
        SetCtrSaveRenameFaultForTesting([&](const std::filesystem::path& from,
                                            const std::filesystem::path& to) {
            return from.filename().string().ends_with(".tmp") && to == withSavePath;
        });
        Require(process.Memory().Write32(0x00100020U, 0x99AABBCCU),
                "cannot update marker word for faulted overwrite");
        std::string replaceErr;
        Require(!SaveNativeA32State(withSavePath, compatibility, withSave,
                                    process, host, picaFrontend, submissionQueue,
                                    dspHle, nullptr, &replaceErr),
                "faulted Horizon .sm3dlsav overwrite succeeded unexpectedly");
        SetCtrSaveRenameFaultForTesting(nullptr);
        SetCtrSaveRenameFailsOnExistingForTesting(false);
        NativeA32SavestateRuntimeState preserved;
        uint32_t preservedWord = 0U;
        Require(LoadNativeA32State(withSavePath, compatibility, preserved,
                                   process, host, picaFrontend, submissionQueue,
                                   dspHle, nullptr, &error) &&
                    process.Memory().Read32(0x00100020U, &preservedWord) &&
                    preservedWord == 0x55667788U,
                "faulted .sm3dlsav replacement lost or corrupted previous savestate");
    }

    // Guest-extent resampling: area average down, bilinear up, nearest for
    // values that must not blend.
    {
        const std::vector<uint8_t> source{
            0U, 0U, 0U, 0U,   100U, 100U, 100U, 100U,
            200U, 0U, 0U, 255U, 0U, 200U, 0U, 255U};
        const auto down = Fast::Renderer3ds::ResamplePicaRgba8(source, 4U, 1U, 2U, 1U);
        Require(down == std::vector<uint8_t>({50U, 50U, 50U, 50U, 100U, 100U, 0U, 255U}),
                "area-average downsample is wrong");
        const std::vector<uint8_t> flat{10U, 20U, 30U, 40U};
        const auto up = Fast::Renderer3ds::ResamplePicaRgba8(flat, 1U, 1U, 3U, 2U);
        Require(up.size() == 24U && up[0] == 10U && up[23] == 40U,
                "bilinear upsample is wrong");
        const std::vector<float> depth{0.1F, 0.2F, 0.3F, 0.4F};
        const auto nearest =
            Fast::Renderer3ds::ResamplePicaNearest<float>(depth, 2U, 2U, 4U, 4U);
        Require(nearest.size() == 16U && nearest[0] == 0.1F && nearest[3] == 0.2F &&
                    nearest[12] == 0.3F && nearest[15] == 0.4F,
                "nearest resample is wrong");
        const auto shrink =
            Fast::Renderer3ds::ResamplePicaNearest<float>(depth, 2U, 2U, 1U, 1U);
        Require(shrink.size() == 1U, "nearest shrink is wrong");
    }

    // The default folder: next to the executable in the portable layout,
    // beside the save data where the executable sits in a read-only image.
    {
        const std::filesystem::path exe = "/opt/app", data = "/home/u/Sm3dl/data";
        Require(DefaultSavestateDirectory(true, exe, data / "savedata") == exe / "savestates",
                "the portable layout does not keep states next to the executable");
        Require(DefaultSavestateDirectory(false, exe, data / "savedata") == data / "savestates" &&
                    DefaultSavestateDirectory(false, exe, data / "savedata" / "") == data / "savestates",
                "a read-only package does not keep states beside the save data");
        Require(DefaultSavestateDirectory(false, exe, {}) == exe / "savestates",
                "no save data folder does not fall back to the executable's");
    }

    // The library: default folder, timestamped names, last state and
    // preferences that survive a restart, newest-first listing, fixed slot.
    {
        const auto libraryRoot = root / "library";
        const auto preferences = libraryRoot / "config" / "savestates.json";
        const auto defaultFolder = libraryRoot / "exe" / "savestates";
        SavestateLibrary library(preferences, defaultFolder);
        Require(library.Directory() == defaultFolder &&
                    library.UsingDefaultDirectory() && !library.LastState(),
                "library does not start at the default folder");
        const auto now = std::chrono::system_clock::now();
        const auto plain = library.NewStatePath(false, now);
        const auto withSettings = library.NewStatePath(true, now);
        Require(plain.parent_path() == defaultFolder &&
                    plain.extension() == ".sm3dlsav" &&
                    !SavestateLibrary::NameCarriesSettings(plain) &&
                    SavestateLibrary::NameCarriesSettings(withSettings),
                "state names do not record their kind");
        std::filesystem::create_directories(defaultFolder);
        { std::ofstream(plain, std::ios::binary) << "a"; }
        Require(library.NewStatePath(false, now) != plain,
                "a new state would overwrite an existing file");
        { std::ofstream(withSettings, std::ios::binary) << "bb"; }
        std::filesystem::last_write_time(
            withSettings, std::filesystem::last_write_time(plain) + std::chrono::seconds(5));
        const auto entries = library.List(&error);
        Require(entries.size() == 2U && entries[0].Path == withSettings &&
                    entries[0].WithSettings && entries[1].Bytes == 1U,
                "listing is not newest first");
        const auto chosen = libraryRoot / "chosen";
        Require(library.SetDirectory(chosen, &error), error);
        library.SetLastState(plain);
        Require(library.PreferencesError().empty(), library.PreferencesError());
        SavestateLibrary reopened(preferences, defaultFolder);
        Require(reopened.Directory() == chosen && !reopened.UsingDefaultDirectory() &&
                    reopened.LastState() == plain,
                "folder or last state was not remembered");
        Require(reopened.SetDirectory(defaultFolder, &error) &&
                    reopened.UsingDefaultDirectory(),
                "choosing the default folder did not restore the default");
        reopened.Request({SavestateRequestKind::Load, true, {}});
        reopened.Request({SavestateRequestKind::Save, false, {}});
        const auto request = reopened.TakeRequest();
        Require(request && request->Kind == SavestateRequestKind::Save &&
                    !reopened.TakeRequest(),
                "the latest request must replace an unserviced one");
        const auto slot = libraryRoot / "scripted" / "quick.sm3dlsav";
        SavestateLibrary fixed(preferences, defaultFolder, slot);
        Require(fixed.NewStatePath(true) == slot && fixed.LastState() == slot &&
                    !fixed.SetDirectory(chosen, &error),
                "--quick-state does not pin one file");
    }

    // Streaming Zstd v3 savestate tests:
    // 1. Multi-region (> 256 KiB chunk boundary) + threads + TLS + HLE +
    //    savedata_snapshot + GuestMemoryOverlays round-trip with in-place
    //    zero-alloc buffer reuse.
    // 2. Corrupt byte in compressed stream and corrupt checksum rejected in
    //    Pass 1 with ZERO RAM mutation and ZERO BeforeRestore invocation.
    // 3. Truncated stream (both file-size mismatch and header-adjusted Zstd
    //    premature EOF), trailing garbage, and tampered uncompressed_size
    //    rejected cleanly in Pass 1.
    // 4. Region-layout mismatch restores cleanly via fallback path while
    //    preserving write observers.
    {
        const auto v3Root = root / "v3_streaming";
        const auto v3SaveDir = v3Root / "savedata";
        const auto v3Path = v3Root / "streaming-v3.sm3dlsav";
        std::filesystem::create_directories(v3SaveDir / "nested");

        const auto writeBin = [](const std::filesystem::path& p,
                                 const std::vector<uint8_t>& data) {
            std::filesystem::create_directories(p.parent_path());
            std::ofstream out(p, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size()));
            Require(static_cast<bool>(out), "write v3 fixture file");
        };
        const auto readBin = [](const std::filesystem::path& p) {
            std::ifstream in(p, std::ios::binary);
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                        std::istreambuf_iterator<char>());
        };
        const auto readWordLe = [](const std::vector<uint8_t>& buf,
                                   size_t offset, size_t count) {
            uint64_t value = 0U;
            for (size_t i = 0U; i < count; ++i) {
                value |= uint64_t{buf[offset + i]} << (8U * i);
            }
            return value;
        };
        const auto writeWordLe = [](std::vector<uint8_t>& buf, size_t offset,
                                    size_t count, uint64_t value) {
            for (size_t i = 0U; i < count; ++i) {
                buf[offset + i] = static_cast<uint8_t>(value >> (8U * i));
            }
        };

        const std::vector<uint8_t> v3SaveBytes{0x31U, 0x32U, 0x33U, 0x34U, 0x35U};
        const std::vector<uint8_t> v3NestedBytes{0xDEU, 0xADU, 0xBEU, 0xEFU};
        const std::string v3FormatText = "4096 1 4 1\n";
        writeBin(v3SaveDir / "slot0.bin", v3SaveBytes);
        writeBin(v3SaveDir / "nested" / "sub.bin", v3NestedBytes);
        writeBin(CtrSaveFormatPath(v3SaveDir),
                 std::vector<uint8_t>(v3FormatText.begin(), v3FormatText.end()));

        Sm3dlNativePicaFrontend v3Frontend;
        NativeA32CtrHostConfig v3HostConfig;
        v3HostConfig.LinearHeapBaseAddress = 0x00200000U;
        v3HostConfig.LinearHeapSize = 0x50000U;
        v3HostConfig.HeapBaseAddress = 0x00400000U;
        v3HostConfig.HeapSize = 0x1000U;
        v3HostConfig.PicaFrontend = &v3Frontend;
        v3HostConfig.SaveDataDirectory = v3SaveDir;
        NativeA32CtrHostServices v3Host(v3HostConfig);
        const sm3dl::recomp::a32::Registry v3Registry{};
        NativeA32Process v3Process(v3Registry, v3Host);

        // Map code region + 320 KiB data region (straddling 256 KiB streaming
        // chunk boundary) + create primary & secondary threads (mapping stack
        // and TLS regions).
        Require(v3Process.MapRegion(
                    {"code", 0x00100000U, 0x2000U, true, true, {}}, &error),
                error);
        Require(v3Process.MapRegion(
                    {"heap", 0x00200000U, 0x50000U, true, false, {}}, &error),
                error);
        NativeA32PrimaryThreadConfig primaryCfg;
        primaryCfg.EntryAddress = 0x00100000U;
        primaryCfg.StackBaseAddress = 0x00300000U;
        primaryCfg.StackSize = 0x2000U;
        primaryCfg.TlsBaseAddress = 0x00304000U;
        primaryCfg.TlsSize = 0x1000U;
        primaryCfg.ThreadPointer = 0x00304000U;
        primaryCfg.Argument0 = 0xCAFE1234U;
        primaryCfg.InitialCpsr = 0x60000010U;
        primaryCfg.InitialFpscr = 0x03000000U;
        primaryCfg.Priority = 0x30U;
        Require(v3Process.CreatePrimaryThread(primaryCfg, &error), error);

        NativeA32ThreadConfig secondaryCfg;
        secondaryCfg.EntryAddress = 0x00100100U;
        secondaryCfg.Argument = 0xBEEF5678U;
        secondaryCfg.StackTopAddress = 0x00301800U;
        secondaryCfg.InitialCpsr = 0x20000010U;
        secondaryCfg.InitialFpscr = 0x01000000U;
        secondaryCfg.Priority = 0x24U;
        const auto secondaryId = v3Process.CreateThread(secondaryCfg, &error);
        Require(secondaryId.has_value() && *secondaryId == 1U, error);

        v3Process.PrimaryThreadState().r[4] = 0x13579BDFU;
        v3Process.PrimaryThreadState().vfp[3] = 0x89ABCDEFU;
        v3Process.ThreadState(*secondaryId)->r[7] = 0x2468ACE0U;
        v3Host.AdvanceSystemTicks(0x987654ULL);

        // Fill 320 KiB heap region with deterministic non-trivial bytes.
        std::vector<uint8_t> initialHeap(0x50000U);
        for (size_t i = 0U; i < initialHeap.size(); ++i) {
            initialHeap[i] = static_cast<uint8_t>((i * 37U + (i >> 8U) * 13U) & 0xFFU);
        }
        Require(v3Process.Memory().WriteBytes(0x00200000U, initialHeap),
                "cannot populate v3 heap memory");
        Require(v3Process.Memory().Write32(0x00100040U, 0xEA0000FEU) &&
                    v3Process.Memory().Write32(0x00300100U, 0x778899AAU) &&
                    v3Process.Memory().Write32(0x00304010U, 0xAABBCCDDU),
                "cannot populate v3 code/stack/tls memory");

        Sm3dlPicaPhysicalMemoryView v3PicaMemory(
            v3Process.Memory(), {{0x20000000U, 0x00200000U, 0x50000U}});
        Sm3dlNativePicaSubmissionQueue v3Submission(v3PicaMemory, true);
        NativeA32DspHle v3Dsp({{0x20000000U, 0x00200000U, 0x50000U}});

        NativeA32SavestateRuntimeState v3Runtime;
        v3Runtime.FrameCount = 777U;
        v3Runtime.RefreshTickRemainder = 19U;
        v3Runtime.NextVblankTick = 0x5566778899ULL;
        v3Runtime.ProcessRunKind =
            static_cast<uint32_t>(NativeA32ProcessRunKind::Yielded);
        v3Runtime.GameplayClockAvailable = true;
        v3Runtime.GameplayTiming = GameplayTimingMode::Native30Interpolated;
        v3Runtime.GameplayClock = {88U, 43.0, 44.0};
        // Overlay straddling the 256 KiB chunk boundary inside heap (0x0023FF80..0x00240080).
        constexpr uint32_t kOverlayAddr = 0x0023FF80U;
        std::vector<uint8_t> overlayBytes(256U);
        for (size_t i = 0U; i < overlayBytes.size(); ++i) {
            overlayBytes[i] = static_cast<uint8_t>(0xA5U ^ static_cast<uint8_t>(i));
        }
        v3Runtime.GuestMemoryOverlays.push_back({kOverlayAddr, overlayBytes});
        Require(CaptureCtrSaveDataSnapshot(v3SaveDir, nullptr,
                                           &v3Runtime.SaveDataSnapshot, &error),
                error);

        NativeA32SavestateIoResult v3SaveIo;
        Require(SaveNativeA32StateStreaming(
                    v3Path, compatibility, v3Runtime, v3Process, v3Host,
                    v3Frontend, v3Submission, v3Dsp, &v3SaveIo, &error),
                error);
        Require(v3SaveIo.FileBytes > 40U && v3SaveIo.PayloadBytes > 0x50000U &&
                    v3SaveIo.SemanticFingerprint != 0U,
                "streaming v3 savestate did not report valid IO stats");

        // Live guest memory must NOT be mutated by GuestMemoryOverlays during save.
        std::vector<uint8_t> liveOverlaySlice(overlayBytes.size());
        Require(v3Process.Memory().ReadBytes(kOverlayAddr, liveOverlaySlice) &&
                    liveOverlaySlice ==
                        std::vector<uint8_t>(
                            initialHeap.begin() + (kOverlayAddr - 0x00200000U),
                            initialHeap.begin() + (kOverlayAddr - 0x00200000U) +
                                static_cast<std::ptrdiff_t>(overlayBytes.size())),
                "streaming v3 save mutated live guest memory with overlay");

        // Verify v3 container header fields.
        const auto v3FileBytes = readBin(v3Path);
        Require(v3FileBytes.size() == v3SaveIo.FileBytes &&
                    readWordLe(v3FileBytes, 8U, 4U) == 3U &&
                    readWordLe(v3FileBytes, 12U, 4U) == 40U &&
                    readWordLe(v3FileBytes, 16U, 8U) == v3FileBytes.size() - 40U &&
                    readWordLe(v3FileBytes, 24U, 8U) == v3SaveIo.SemanticFingerprint &&
                    readWordLe(v3FileBytes, 32U, 8U) == v3SaveIo.PayloadBytes,
                "streaming v3 container header mismatch");

        // Redundant write must not change SemanticFingerprint.
        Require(v3Process.Memory().Write32(0x00100040U, 0xEA0000FEU),
                "cannot issue redundant write for v3 fingerprint check");
        NativeA32SavestateIoResult v3RedundantIo;
        Require(SaveNativeA32StateStreaming(
                    v3Root / "streaming-v3-redundant.sm3dlsav", compatibility,
                    v3Runtime, v3Process, v3Host, v3Frontend, v3Submission,
                    v3Dsp, &v3RedundantIo, &error) &&
                    v3RedundantIo.SemanticFingerprint ==
                        v3SaveIo.SemanticFingerprint,
                "host write generation leaked into streaming v3 semantic identity");

        // ReadNativeA32StateDocument must inspect and hydrate v3 containers too.
        {
            nlohmann::json v3Doc;
            NativeA32SavestateIoResult readIo;
            Require(ReadNativeA32StateDocument(v3Path, v3Doc, &readIo, &error) &&
                        v3Doc.at("process").at("memory").at("format") ==
                            "sm3dl_native_a32_memory_state_v1" &&
                        v3Doc.at("process").at("memory").at("regions").size() == 4U &&
                        v3Doc.contains("savedata_snapshot"),
                    "ReadNativeA32StateDocument failed on v3 savestate: " + error);
            const auto& heapRegion =
                v3Doc.at("process").at("memory").at("regions").at(1);
            Require(heapRegion.at("base_address").get<uint32_t>() == 0x00200000U &&
                        heapRegion.at("bytes").is_binary() &&
                        heapRegion.at("bytes").get_binary().size() == 0x50000U &&
                        heapRegion.at("bytes").get_binary()[0x3FF80U] ==
                            overlayBytes[0],
                    "ReadNativeA32StateDocument did not hydrate v3 memory bytes");
        }

        // Expected restored heap has overlayBytes applied across 256 KiB boundary.
        std::vector<uint8_t> expectedRestoredHeap = initialHeap;
        std::copy(overlayBytes.begin(), overlayBytes.end(),
                  expectedRestoredHeap.begin() + (kOverlayAddr - 0x00200000U));

        // Corrupt byte in compressed stream -> rejected in Pass 1 with ZERO
        // RAM mutation and ZERO BeforeRestore invocation.
        const auto checkRejectedWithoutMutation =
            [&](const std::filesystem::path& badPath, std::string_view label) {
                Require(v3Process.Memory().Write32(0x00200000U, 0xDEADC0DEU),
                        "cannot plant sentinel word");
                bool beforeCalled = false;
                NativeA32SavestateLoadHooks guardHooks;
                guardHooks.BeforeRestore =
                    [&](const NativeA32SavestateRuntimeState&, std::string*) {
                        beforeCalled = true;
                        return true;
                    };
                NativeA32SavestateRuntimeState rejectedRt;
                std::string rejectErr;
                uint32_t sentinel = 0U;
                Require(!LoadNativeA32State(
                            badPath, compatibility, rejectedRt, v3Process,
                            v3Host, v3Frontend, v3Submission, v3Dsp, nullptr,
                            &rejectErr, &guardHooks) &&
                            !beforeCalled &&
                            v3Process.Memory().Read32(0x00200000U, &sentinel) &&
                            sentinel == 0xDEADC0DEU,
                        std::string("v3 rejection check failed: ") +
                            std::string(label));
            };

        {
            // Flip a byte in the middle of the compressed Zstd stream.
            auto corruptStream = v3FileBytes;
            corruptStream[40U + (corruptStream.size() - 40U) / 2U] ^= 0x55U;
            const auto corruptPath = v3Root / "corrupt-stream.sm3dlsav";
            writeBin(corruptPath, corruptStream);
            checkRejectedWithoutMutation(corruptPath, "corrupt compressed byte");

            // Flip a bit in the stored FNV-1a-64 checksum.
            auto corruptChecksum = v3FileBytes;
            corruptChecksum[24U] ^= 0x01U;
            const auto corruptChecksumPath =
                v3Root / "corrupt-checksum.sm3dlsav";
            writeBin(corruptChecksumPath, corruptChecksum);
            checkRejectedWithoutMutation(corruptChecksumPath,
                                         "corrupt checksum");

            // Raw file truncation (header compressed_size mismatches file size).
            auto rawTrunc = v3FileBytes;
            rawTrunc.resize(v3FileBytes.size() - 17U);
            const auto rawTruncPath = v3Root / "truncated-raw.sm3dlsav";
            writeBin(rawTruncPath, rawTrunc);
            checkRejectedWithoutMutation(rawTruncPath, "raw truncated stream");

            // Truncated Zstd frame with header compressed_size updated to match.
            auto frameTrunc = v3FileBytes;
            frameTrunc.resize(v3FileBytes.size() - 17U);
            writeWordLe(frameTrunc, 16U, 8U, frameTrunc.size() - 40U);
            const auto frameTruncPath = v3Root / "truncated-frame.sm3dlsav";
            writeBin(frameTruncPath, frameTrunc);
            checkRejectedWithoutMutation(frameTruncPath,
                                         "header-adjusted truncated Zstd frame");

            // Trailing garbage bytes after Zstd frame with header updated.
            auto trailing = v3FileBytes;
            trailing.push_back(0x00U);
            trailing.push_back(0xFFU);
            writeWordLe(trailing, 16U, 8U, trailing.size() - 40U);
            const auto trailingPath = v3Root / "trailing-bytes.sm3dlsav";
            writeBin(trailingPath, trailing);
            checkRejectedWithoutMutation(trailingPath,
                                         "trailing garbage after Zstd frame");

            // Tampered uncompressed_size in header.
            auto badUncomp = v3FileBytes;
            writeWordLe(badUncomp, 32U, 8U, v3SaveIo.PayloadBytes + 1U);
            const auto badUncompPath = v3Root / "bad-uncompressed-size.sm3dlsav";
            writeBin(badUncompPath, badUncomp);
            checkRejectedWithoutMutation(badUncompPath,
                                         "mismatched uncompressed_size");
        }

        // Full in-place fast-path streaming load: mutate RAM, registers, HLE,
        // and on-disk savedata, then load and verify bit-exact restoration AND
        // zero-alloc heap buffer reuse!
        const uint8_t* const heapPtrBeforeLoad =
            v3Process.Memory().SynchronousReadView(0x00200000U, 4U).data();
        const auto rangeGenBeforeLoad =
            v3Process.Memory().RangeWriteGeneration(0x00200000U, 64U);
        Require(heapPtrBeforeLoad != nullptr && rangeGenBeforeLoad.has_value(),
                "expected valid heap buffer and range write generation");

        Require(v3Process.Memory().Fill(0x00200000U, 0x50000U, 0x33U),
                "cannot overwrite v3 heap");
        Require(v3Process.Memory().Write32(0x00100040U, 0x00000000U) &&
                    v3Process.Memory().Write32(0x00300100U, 0x00000000U) &&
                    v3Process.Memory().Write32(0x00304010U, 0x00000000U),
                "cannot overwrite v3 code/stack/tls");
        v3Process.PrimaryThreadState().r[4] = 0x0U;
        v3Process.PrimaryThreadState().vfp[3] = 0x0U;
        v3Process.ThreadState(*secondaryId)->r[7] = 0x0U;
        v3Host.AdvanceSystemTicks(0x555555ULL);
        writeBin(v3SaveDir / "slot0.bin", {0x00U, 0x01U});
        writeBin(v3SaveDir / "stale.bin", {0x99U});

        std::filesystem::path v3PreloadBackup;
        NativeA32SavestateLoadHooks v3Hooks;
        v3Hooks.BeforeRestore =
            [&](const NativeA32SavestateRuntimeState& rt, std::string* err) {
                Require(rt.SaveDataSnapshot.Present,
                        "v3 BeforeRestore saw absent SaveDataSnapshot");
                if (!CreateCtrPreloadSaveBackup(v3SaveDir, nullptr,
                                                &v3PreloadBackup, err)) {
                    return false;
                }
                return ApplyCtrSaveDataSnapshotAtomically(
                    v3SaveDir, rt.SaveDataSnapshot, nullptr, v3PreloadBackup,
                    err);
            };
        NativeA32SavestateRuntimeState v3RestoredRuntime;
        NativeA32SavestateIoResult v3LoadIo;
        Require(LoadNativeA32State(
                    v3Path, compatibility, v3RestoredRuntime, v3Process, v3Host,
                    v3Frontend, v3Submission, v3Dsp, &v3LoadIo, &error,
                    &v3Hooks),
                error);

        const uint8_t* const heapPtrAfterLoad =
            v3Process.Memory().SynchronousReadView(0x00200000U, 4U).data();
        const auto rangeGenAfterLoad =
            v3Process.Memory().RangeWriteGeneration(0x00200000U, 64U);
        std::vector<uint8_t> restoredHeap(0x50000U);
        uint32_t codeWord = 0U, stackWord = 0U, tlsWord = 0U;
        Require(heapPtrAfterLoad == heapPtrBeforeLoad,
                "v3 matching-layout load reallocated guest RAM instead of "
                "restoring in place");
        Require(v3Process.Memory().FlatReadTableConsistent() &&
                    v3Process.Memory().WriteGeneration() == 1U &&
                    rangeGenAfterLoad.has_value() &&
                    *rangeGenAfterLoad > *rangeGenBeforeLoad,
                "v3 in-place restore broke page table or range generations");
        Require(v3Process.Memory().ReadBytes(0x00200000U, restoredHeap) &&
                    restoredHeap == expectedRestoredHeap &&
                    v3Process.Memory().Read32(0x00100040U, &codeWord) &&
                    codeWord == 0xEA0000FEU &&
                    v3Process.Memory().Read32(0x00300100U, &stackWord) &&
                    stackWord == 0x778899AAU &&
                    v3Process.Memory().Read32(0x00304010U, &tlsWord) &&
                    tlsWord == 0xAABBCCDDU,
                "v3 streaming load did not restore bit-exact guest RAM");
        Require(v3Process.ThreadCount() == 2U &&
                    v3Process.PrimaryThreadState().r[0] == 0xCAFE1234U &&
                    v3Process.PrimaryThreadState().r[4] == 0x13579BDFU &&
                    v3Process.PrimaryThreadState().vfp[3] == 0x89ABCDEFU &&
                    v3Process.ThreadState(1U) != nullptr &&
                    v3Process.ThreadState(1U)->r[0] == 0xBEEF5678U &&
                    v3Process.ThreadState(1U)->r[7] == 0x2468ACE0U &&
                    v3Process.ThreadPriority(1U) == std::optional<uint32_t>(0x24U) &&
                    v3Host.SystemTicks() == 0x987654ULL &&
                    v3RestoredRuntime.FrameCount == 777U &&
                    v3RestoredRuntime.SaveDataSnapshot.Present &&
                    v3RestoredRuntime.SaveDataSnapshot.FormatText == v3FormatText &&
                    readBin(v3SaveDir / "slot0.bin") == v3SaveBytes &&
                    readBin(v3SaveDir / "nested" / "sub.bin") == v3NestedBytes &&
                    !std::filesystem::exists(v3SaveDir / "stale.bin") &&
                    readBin(v3PreloadBackup / "stale.bin") ==
                        std::vector<uint8_t>({0x99U}),
                "v3 streaming load did not restore threads, HLE, or savedata");

        // Region-layout mismatch (fallback path): destination process has a
        // completely different region map and an active write observer.
        {
            Sm3dlNativePicaFrontend fbFrontend;
            NativeA32CtrHostConfig fbHostConfig = v3HostConfig;
            fbHostConfig.PicaFrontend = &fbFrontend;
            NativeA32CtrHostServices fbHost(fbHostConfig);
            NativeA32Process fbProcess(v3Registry, fbHost);
            Require(fbProcess.MapRegion(
                        {"different", 0x00800000U, 0x4000U, true, false, {}},
                        &error),
                    error);
            std::vector<std::pair<uint32_t, size_t>> observedWrites;
            fbProcess.Memory().SetWriteObserver(
                [&](uint32_t addr, size_t sz) {
                    observedWrites.emplace_back(addr, sz);
                });
            Sm3dlPicaPhysicalMemoryView fbPicaMemory(
                fbProcess.Memory(), {{0x20000000U, 0x00200000U, 0x50000U}});
            Sm3dlNativePicaSubmissionQueue fbSubmission(fbPicaMemory, true);
            NativeA32DspHle fbDsp({{0x20000000U, 0x00200000U, 0x50000U}});

            NativeA32SavestateRuntimeState fbRuntime;
            Require(LoadNativeA32State(
                        v3Path, compatibility, fbRuntime, fbProcess, fbHost,
                        fbFrontend, fbSubmission, fbDsp, nullptr, &error),
                    "v3 fallback region-mismatch load failed: " + error);

            std::vector<uint8_t> fbHeap(0x50000U);
            Require(fbProcess.Memory().RegionCount() == 4U &&
                        !fbProcess.Memory().IsMapped(0x00800000U, 4U) &&
                        fbProcess.Memory().IsExecutable(0x00100000U, 4U) &&
                        fbProcess.Memory().FlatReadTableConsistent() &&
                        fbProcess.Memory().ReadBytes(0x00200000U, fbHeap) &&
                        fbHeap == expectedRestoredHeap &&
                        fbProcess.ThreadCount() == 2U &&
                        fbProcess.PrimaryThreadState().r[4] == 0x13579BDFU &&
                        fbProcess.ThreadState(1U)->r[7] == 0x2468ACE0U &&
                        fbHost.SystemTicks() == 0x987654ULL &&
                        fbRuntime.FrameCount == 777U,
                    "v3 fallback load did not restore mismatched region layout");
            Require(fbProcess.Memory().ObserveWrites(0x00200000U, 16U) &&
                        fbProcess.Memory().WriteFast<uint32_t>(0x00200000U, 1U) &&
                        observedWrites.size() == 1U &&
                        observedWrites[0] == std::pair<uint32_t, size_t>{0x00200000U, 4U},
                    "v3 fallback load lost write observer");
            fbProcess.Memory().SetWriteObserver({});
        }
    }

    // Fast Streaming Zstd v4 savestate verification:
    // 1. Sparse 4 KiB page bitset roundtrip across large mostly-zero RAM,
    //    overlay-patched zero pages, and non-4KiB-aligned region sizes.
    // 2. Pass 1 metadata/header/compatibility corruption rejected with ZERO
    //    RAM mutation and ZERO BeforeRestore invocation.
    // 3. Corrupted Frame 2 (sparse RAM Zstd XXH64) rejected cleanly.
    // 4. Single-pass in-place restore zeroes dirty skipped pages back to 0,
    //    restores non-zero pages & overlays bit-exact, reuses heap buffers,
    //    and hydrates via ReadNativeA32StateDocument.
    {
        const auto v4Root = root / "v4_fast_streaming";
        const auto v4SaveDir = v4Root / "savedata";
        const auto v4Path = v4Root / "fast-v4.sm3dlsav";
        std::filesystem::create_directories(v4SaveDir);

        const auto writeBin = [](const std::filesystem::path& p,
                                 const std::vector<uint8_t>& data) {
            std::filesystem::create_directories(p.parent_path());
            std::ofstream out(p, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(data.data()),
                      static_cast<std::streamsize>(data.size()));
            Require(static_cast<bool>(out), "write v4 fixture file");
        };
        const auto readBin = [](const std::filesystem::path& p) {
            std::ifstream in(p, std::ios::binary);
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                        std::istreambuf_iterator<char>());
        };
        const auto readWordLe = [](const std::vector<uint8_t>& buf,
                                   size_t offset, size_t count) {
            uint64_t value = 0U;
            for (size_t i = 0U; i < count; ++i) {
                value |= uint64_t{buf[offset + i]} << (8U * i);
            }
            return value;
        };
        const auto writeWordLe = [](std::vector<uint8_t>& buf, size_t offset,
                                    size_t count, uint64_t value) {
            for (size_t i = 0U; i < count; ++i) {
                buf[offset + i] = static_cast<uint8_t>(value >> (8U * i));
            }
        };

        const std::vector<uint8_t> v4SaveBytes{0x41U, 0x42U, 0x43U, 0x44U};
        writeBin(v4SaveDir / "slot0.bin", v4SaveBytes);

        Sm3dlNativePicaFrontend v4Frontend;
        NativeA32CtrHostConfig v4HostConfig;
        v4HostConfig.LinearHeapBaseAddress = 0x00200000U;
        v4HostConfig.LinearHeapSize = 0x80000U;
        v4HostConfig.HeapBaseAddress = 0x00400000U;
        v4HostConfig.HeapSize = 0x1000U;
        v4HostConfig.PicaFrontend = &v4Frontend;
        v4HostConfig.SaveDataDirectory = v4SaveDir;
        NativeA32CtrHostServices v4Host(v4HostConfig);
        const sm3dl::recomp::a32::Registry v4Registry{};
        NativeA32Process v4Process(v4Registry, v4Host);

        Require(v4Process.MapRegion(
                    {"code", 0x00100000U, 0x2000U, true, true, {}}, &error),
                error);
        Require(v4Process.MapRegion(
                    {"sparse_heap", 0x00200000U, 0x80000U, true, false, {}},
                    &error),
                error);
        Require(v4Process.MapRegion(
                    {"tail", 0x00500000U, 0x1500U, true, false, {}}, &error),
                error);
        NativeA32PrimaryThreadConfig primaryCfg;
        primaryCfg.EntryAddress = 0x00100000U;
        primaryCfg.StackBaseAddress = 0x00300000U;
        primaryCfg.StackSize = 0x2000U;
        primaryCfg.TlsBaseAddress = 0x00304000U;
        primaryCfg.TlsSize = 0x1000U;
        primaryCfg.ThreadPointer = 0x00304000U;
        primaryCfg.Argument0 = 0x11223344U;
        primaryCfg.InitialCpsr = 0x60000010U;
        primaryCfg.InitialFpscr = 0x03000000U;
        primaryCfg.Priority = 0x28U;
        Require(v4Process.CreatePrimaryThread(primaryCfg, &error), error);
        v4Process.PrimaryThreadState().r[5] = 0xFACEB00CU;
        v4Host.AdvanceSystemTicks(0x123456ULL);

        // Populate only a sparse subset of pages across the 512 KiB heap
        // (most 4 KiB pages stay all-zero so sparse skipping triggers heavily).
        std::vector<uint8_t> initialSparseHeap(0x80000U, 0U);
        for (const size_t page : {size_t{0U}, size_t{17U}, size_t{64U}, size_t{127U}}) {
            const size_t base = page * 4096U;
            for (size_t i = 0U; i < 4096U; ++i) {
                initialSparseHeap[base + i] =
                    static_cast<uint8_t>(((page * 19U) ^ (i * 7U) ^ 0x5AU) & 0xFFU);
            }
        }
        Require(v4Process.Memory().WriteBytes(0x00200000U, initialSparseHeap),
                "populate v4 sparse heap");
        std::vector<uint8_t> initialTail(0x1500U, 0U);
        initialTail[0x0020U] = 0x91U;
        initialTail[0x14FFU] = 0x7EU; // inside final partial page (< 4096 bytes)
        Require(v4Process.Memory().WriteBytes(0x00500000U, initialTail),
                "populate v4 non-page-aligned region");
        Require(v4Process.Memory().Write32(0x00100010U, 0xE12FFF1EU),
                "populate v4 code word");

        Sm3dlPicaPhysicalMemoryView v4PicaMemory(
            v4Process.Memory(), {{0x20000000U, 0x00200000U, 0x80000U}});
        Sm3dlNativePicaSubmissionQueue v4Submission(v4PicaMemory, true);
        NativeA32DspHle v4Dsp({{0x20000000U, 0x00200000U, 0x80000U}});

        NativeA32SavestateRuntimeState v4Runtime;
        v4Runtime.FrameCount = 912U;
        v4Runtime.RefreshTickRemainder = 7U;
        v4Runtime.NextVblankTick = 0x44332211ULL;
        v4Runtime.ProcessRunKind =
            static_cast<uint32_t>(NativeA32ProcessRunKind::Yielded);
        v4Runtime.GameplayClockAvailable = true;
        v4Runtime.GameplayTiming = GameplayTimingMode::Native30Interpolated;
        v4Runtime.GameplayClock = {55U, 27.0, 28.0};
        // Overlay straddling page 31 -> page 32 (both originally all-zero in live RAM).
        constexpr uint32_t kV4OverlayAddr = 0x00200000U + 31U * 4096U + 4000U;
        std::vector<uint8_t> v4OverlayBytes(192U);
        for (size_t i = 0U; i < v4OverlayBytes.size(); ++i) {
            v4OverlayBytes[i] = static_cast<uint8_t>(0x3CU + (i & 0x7FU));
        }
        v4Runtime.GuestMemoryOverlays.push_back({kV4OverlayAddr, v4OverlayBytes});
        Require(CaptureCtrSaveDataSnapshot(v4SaveDir, nullptr,
                                           &v4Runtime.SaveDataSnapshot, &error),
                error);

        NativeA32SavestateIoResult v4SaveIo;
        Require(SaveNativeA32StateFastStreaming(
                    v4Path, compatibility, v4Runtime, v4Process, v4Host,
                    v4Frontend, v4Submission, v4Dsp, &v4SaveIo, &error),
                error);
        const auto v4FileBytes = readBin(v4Path);
        const uint64_t expectedTotalRam = 0x2000U + 0x80000U + 0x1500U + 0x2000U + 0x1000U;
        const uint64_t v4MetaRaw = readWordLe(v4FileBytes, 32U, 8U);
        const uint64_t v4MetaComp = readWordLe(v4FileBytes, 40U, 8U);
        const uint64_t v4RamComp = readWordLe(v4FileBytes, 48U, 8U);
        const uint64_t v4TotalRam = readWordLe(v4FileBytes, 56U, 8U);
        Require(v4FileBytes.size() == v4SaveIo.FileBytes &&
                    readWordLe(v4FileBytes, 8U, 4U) == 4U &&
                    readWordLe(v4FileBytes, 12U, 4U) == 64U &&
                    readWordLe(v4FileBytes, 16U, 4U) == 1U &&
                    readWordLe(v4FileBytes, 20U, 4U) == 4096U &&
                    readWordLe(v4FileBytes, 24U, 4U) == 5U &&
                    readWordLe(v4FileBytes, 28U, 4U) == 0U &&
                    v4MetaRaw > 0U && v4MetaComp > 0U && v4RamComp > 0U &&
                    v4TotalRam == expectedTotalRam &&
                    64U + v4MetaComp + v4RamComp == v4FileBytes.size() &&
                    v4RamComp < 0x10000U &&
                    v4SaveIo.SemanticFingerprint != 0U,
                "v4 fast-streaming container header or sparse compression mismatch");

        // Live RAM must stay untouched by GuestMemoryOverlays during v4 save.
        std::vector<uint8_t> liveCheck(v4OverlayBytes.size(), 0xFFU);
        Require(v4Process.Memory().ReadBytes(kV4OverlayAddr, liveCheck) &&
                    std::all_of(liveCheck.begin(), liveCheck.end(),
                                [](uint8_t b) { return b == 0U; }),
                "v4 save mutated live guest RAM with overlay");

        // Redundant write must not perturb v4 SemanticFingerprint.
        Require(v4Process.Memory().Write32(0x00100010U, 0xE12FFF1EU),
                "issue redundant write for v4 fingerprint check");
        NativeA32SavestateIoResult v4RedundantIo;
        Require(SaveNativeA32StateFastStreaming(
                    v4Root / "fast-v4-redundant.sm3dlsav", compatibility,
                    v4Runtime, v4Process, v4Host, v4Frontend, v4Submission,
                    v4Dsp, &v4RedundantIo, &error) &&
                    v4RedundantIo.SemanticFingerprint ==
                        v4SaveIo.SemanticFingerprint,
                "host write generation leaked into v4 semantic fingerprint");

        // Expected restored sparse heap includes overlay across pages 31-32.
        std::vector<uint8_t> expectedV4Heap = initialSparseHeap;
        std::copy(v4OverlayBytes.begin(), v4OverlayBytes.end(),
                  expectedV4Heap.begin() + (kV4OverlayAddr - 0x00200000U));

        // ReadNativeA32StateDocument must hydrate v4 containers cleanly too.
        {
            nlohmann::json v4Doc;
            NativeA32SavestateIoResult docIo;
            Require(ReadNativeA32StateDocument(v4Path, v4Doc, &docIo, &error) &&
                        v4Doc.at("process").at("memory").at("format") ==
                            "sm3dl_native_a32_memory_state_v1" &&
                        v4Doc.at("process").at("memory").at("regions").size() == 5U,
                    "ReadNativeA32StateDocument failed on v4: " + error);
            const auto& regions = v4Doc.at("process").at("memory").at("regions");
            const auto findRegion = [&](uint32_t baseAddr) -> const nlohmann::json& {
                for (const auto& r : regions) {
                    if (r.at("base_address").get<uint32_t>() == baseAddr) return r;
                }
                Require(false, "missing expected region in v4 document");
                return regions.at(0);
            };
            const auto& heapJson = findRegion(0x00200000U);
            const auto& tailJson = findRegion(0x00500000U);
            Require(heapJson.at("bytes").get_binary() == expectedV4Heap &&
                        tailJson.at("bytes").get_binary() == initialTail,
                    "ReadNativeA32StateDocument did not hydrate sparse v4 RAM");
        }

        // Pass 1 rejection BEFORE mutating live memory or invoking BeforeRestore.
        const auto checkV4RejectedBeforeMutation =
            [&](const std::filesystem::path& badPath,
                const NativeA32SavestateCompatibility& compat,
                std::string_view label) {
                Require(v4Process.Memory().Write32(0x00200000U, 0xCAFEBABEU),
                        "plant v4 sentinel word");
                bool beforeCalled = false;
                NativeA32SavestateLoadHooks guardHooks;
                guardHooks.BeforeRestore =
                    [&](const NativeA32SavestateRuntimeState&, std::string*) {
                        beforeCalled = true;
                        return true;
                    };
                NativeA32SavestateRuntimeState rejectedRt;
                std::string rejectErr;
                uint32_t sentinel = 0U;
                Require(!LoadNativeA32State(
                            badPath, compat, rejectedRt, v4Process, v4Host,
                            v4Frontend, v4Submission, v4Dsp, nullptr,
                            &rejectErr, &guardHooks) &&
                            !beforeCalled &&
                            v4Process.Memory().Read32(0x00200000U, &sentinel) &&
                            sentinel == 0xCAFEBABEU,
                        std::string("v4 Pass 1 rejection check failed: ") +
                            std::string(label));
            };

        {
            // Corrupt byte inside Frame 1 (metadata Zstd frame).
            auto badMeta = v4FileBytes;
            badMeta[64U + static_cast<size_t>(v4MetaComp / 2U)] ^= 0x5AU;
            const auto badMetaPath = v4Root / "v4-bad-meta.sm3dlsav";
            writeBin(badMetaPath, badMeta);
            checkV4RejectedBeforeMutation(badMetaPath, compatibility,
                                          "corrupt metadata frame");

            // Incompatible code.bin SHA256 rejected in Pass 1.
            NativeA32SavestateCompatibility wrongCompat = compatibility;
            wrongCompat.CodeBinSha256 = "different-build-sha256";
            checkV4RejectedBeforeMutation(v4Path, wrongCompat,
                                          "incompatible compatibility metadata");

            // Tampered header ramRegionCount rejected in Pass 1.
            auto badRegions = v4FileBytes;
            writeWordLe(badRegions, 24U, 4U, 4U);
            const auto badRegionsPath = v4Root / "v4-bad-regions.sm3dlsav";
            writeBin(badRegionsPath, badRegions);
            checkV4RejectedBeforeMutation(badRegionsPath, compatibility,
                                          "tampered ramRegionCount");

            // Tampered header totalRawRamBytes rejected in Pass 1.
            auto badRamSize = v4FileBytes;
            writeWordLe(badRamSize, 56U, 8U, expectedTotalRam + 4096U);
            const auto badRamSizePath = v4Root / "v4-bad-ram-size.sm3dlsav";
            writeBin(badRamSizePath, badRamSize);
            checkV4RejectedBeforeMutation(badRamSizePath, compatibility,
                                          "tampered totalRawRamBytes");

            // Tampered header metaRawSize rejected in Pass 1.
            auto badMetaSize = v4FileBytes;
            writeWordLe(badMetaSize, 32U, 8U, v4MetaRaw + 16U);
            const auto badMetaSizePath = v4Root / "v4-bad-meta-size.sm3dlsav";
            writeBin(badMetaSizePath, badMetaSize);
            checkV4RejectedBeforeMutation(badMetaSizePath, compatibility,
                                          "tampered metaRawSize");

            // Corrupted Frame 2 (sparse RAM Zstd XXH64 checksum failure).
            auto badRamFrame = v4FileBytes;
            const size_t ramStart = 64U + static_cast<size_t>(v4MetaComp);
            badRamFrame[ramStart + static_cast<size_t>(v4RamComp / 2U)] ^= 0xA5U;
            const auto badRamFramePath = v4Root / "v4-bad-ram-frame.sm3dlsav";
            writeBin(badRamFramePath, badRamFrame);
            NativeA32SavestateRuntimeState dummyRt;
            std::string ramErr;
            Require(!LoadNativeA32State(
                        badRamFramePath, compatibility, dummyRt, v4Process,
                        v4Host, v4Frontend, v4Submission, v4Dsp, nullptr,
                        &ramErr),
                    "v4 corrupted RAM frame must fail XXH64/Zstd check");
        }

        // Single-pass in-place restore: dirty ALL 512 KiB of sparse_heap with
        // 0xCC so skipped zero pages MUST be explicitly zeroed back to 0x00!
        const uint8_t* const v4HeapPtrBefore =
            v4Process.Memory().SynchronousReadView(0x00200000U, 4U).data();
        Require(v4Process.Memory().Fill(0x00200000U, 0x80000U, 0xCCU) &&
                    v4Process.Memory().Fill(0x00500000U, 0x1500U, 0xBBU) &&
                    v4Process.Memory().Write32(0x00100010U, 0x0U),
                "dirty v4 RAM before single-pass load");
        v4Process.PrimaryThreadState().r[5] = 0x0U;
        v4Host.AdvanceSystemTicks(0x99999ULL);

        NativeA32SavestateRuntimeState v4RestoredRt;
        NativeA32SavestateIoResult v4LoadIo;
        Require(LoadNativeA32State(
                    v4Path, compatibility, v4RestoredRt, v4Process, v4Host,
                    v4Frontend, v4Submission, v4Dsp, &v4LoadIo, &error),
                "v4 fast-streaming load failed: " + error);

        const uint8_t* const v4HeapPtrAfter =
            v4Process.Memory().SynchronousReadView(0x00200000U, 4U).data();
        std::vector<uint8_t> restoredV4Heap(0x80000U);
        std::vector<uint8_t> restoredV4Tail(0x1500U);
        uint32_t restoredCodeWord = 0U;
        Require(v4HeapPtrAfter == v4HeapPtrBefore,
                "v4 matching-layout load reallocated guest RAM");
        Require(v4Process.Memory().FlatReadTableConsistent() &&
                    v4Process.Memory().ReadBytes(0x00200000U, restoredV4Heap) &&
                    restoredV4Heap == expectedV4Heap &&
                    v4Process.Memory().ReadBytes(0x00500000U, restoredV4Tail) &&
                    restoredV4Tail == initialTail &&
                    v4Process.Memory().Read32(0x00100010U, &restoredCodeWord) &&
                    restoredCodeWord == 0xE12FFF1EU &&
                    v4Process.PrimaryThreadState().r[5] == 0xFACEB00CU &&
                    v4Host.SystemTicks() == 0x123456ULL &&
                    v4RestoredRt.FrameCount == 912U &&
                    v4RestoredRt.SaveDataSnapshot.Present &&
                    v4LoadIo.FileBytes == v4FileBytes.size(),
                "v4 fast-streaming load did not restore bit-exact sparse RAM & state");

        // v4 fallback load into a mismatched region layout process.
        {
            Sm3dlNativePicaFrontend fbFrontend;
            NativeA32CtrHostConfig fbHostConfig = v4HostConfig;
            fbHostConfig.PicaFrontend = &fbFrontend;
            NativeA32CtrHostServices fbHost(fbHostConfig);
            NativeA32Process fbProcess(v4Registry, fbHost);
            Require(fbProcess.MapRegion(
                        {"other", 0x00900000U, 0x3000U, true, false, {}},
                        &error),
                    error);
            Sm3dlPicaPhysicalMemoryView fbPicaMemory(
                fbProcess.Memory(), {{0x20000000U, 0x00200000U, 0x80000U}});
            Sm3dlNativePicaSubmissionQueue fbSubmission(fbPicaMemory, true);
            NativeA32DspHle fbDsp({{0x20000000U, 0x00200000U, 0x80000U}});
            NativeA32SavestateRuntimeState fbRt;
            Require(LoadNativeA32State(
                        v4Path, compatibility, fbRt, fbProcess, fbHost,
                        fbFrontend, fbSubmission, fbDsp, nullptr, &error),
                    "v4 fallback region-mismatch load failed: " + error);
            std::vector<uint8_t> fbHeap(0x80000U);
            std::vector<uint8_t> fbTail(0x1500U);
            Require(fbProcess.Memory().RegionCount() == 5U &&
                        fbProcess.Memory().ReadBytes(0x00200000U, fbHeap) &&
                        fbHeap == expectedV4Heap &&
                        fbProcess.Memory().ReadBytes(0x00500000U, fbTail) &&
                        fbTail == initialTail &&
                        fbRt.FrameCount == 912U,
                    "v4 fallback load did not restore mismatched region layout");
        }

        // Compact v4: immutable read-only region omission + hash64 verification,
        // async background flush, and 1-slot hot in-memory compressed cache.
        {
            const auto compactRoot = root / "compact_v4";
            std::filesystem::create_directories(compactRoot);
            const auto roPath = compactRoot / "compact-ro.sm3dlsav";
            const auto asyncPath = compactRoot / "async-flush.sm3dlsav";

            // Pseudo-random incompressible 64 KiB read-only .text segment so
            // omitting it produces an unmistakably smaller compressed file.
            std::vector<uint8_t> roBytes(0x10000U);
            uint32_t prng = 0x13579BDFU;
            for (auto& b : roBytes) {
                prng ^= prng << 13U;
                prng ^= prng >> 17U;
                prng ^= prng << 5U;
                b = static_cast<uint8_t>(prng & 0xFFU);
            }

            Sm3dlNativePicaFrontend roFrontend;
            NativeA32CtrHostConfig roHostConfig;
            roHostConfig.LinearHeapBaseAddress = 0x00200000U;
            roHostConfig.LinearHeapSize = 0x10000U;
            roHostConfig.HeapBaseAddress = 0x00400000U;
            roHostConfig.HeapSize = 0x1000U;
            roHostConfig.PicaFrontend = &roFrontend;
            NativeA32CtrHostServices roHost(roHostConfig);
            NativeA32Process roProcess(v4Registry, roHost);
            Require(roProcess.MapRegion(
                        {"ro_text", 0x00100000U, roBytes.size(), false, true,
                         roBytes},
                        &error),
                    error);
            Require(roProcess.MapRegion(
                        {"rw_heap", 0x00200000U, 0x10000U, true, false, {}},
                        &error),
                    error);
            // Host-updated read-only shared memory (like shared_memory:hid) is
            // non-writable to the guest yet mutates on every input sample; it
            // must NEVER be omitted under kStateV4FlagSkipReadOnlyRegions.
            Require(roProcess.MapRegion(
                        {"shared_memory:hid", 0x10000000U, 0x2000U, false,
                         false, {}},
                        &error),
                    error);
            Require(roProcess.CreatePrimaryThread(primaryCfg, &error), error);
            roProcess.PrimaryThreadState().r[4] = 0x1234ABCDU;
            Require(roProcess.Memory().Write32(0x00200100U, 0xA1B2C3D4U),
                    "seed rw_heap word");
            Require(roProcess.Memory().WriteHost<uint32_t>(0x10000040U,
                                                           0x55AA1234U),
                    "seed host-mutable shared_memory:hid word");

            Sm3dlPicaPhysicalMemoryView roPicaMemory(
                roProcess.Memory(), {{0x20000000U, 0x00200000U, 0x10000U}});
            Sm3dlNativePicaSubmissionQueue roSubmission(roPicaMemory, true);
            NativeA32DspHle roDsp({{0x20000000U, 0x00200000U, 0x10000U}});

            NativeA32SavestateRuntimeState roRuntime;
            roRuntime.FrameCount = 321U;
            roRuntime.GameplayClockAvailable = true;
            roRuntime.GameplayTiming = GameplayTimingMode::Native30Interpolated;
            roRuntime.GameplayClock = {10U, 5.0, 6.0};

            // 1. Save with read-only region skipped (Flags == 3, file much
            // smaller than the 64 KiB incompressible ro_text payload).
            NativeA32SavestateIoResult roSaveIo;
            Require(SaveNativeA32StateFastStreaming(
                        roPath, compatibility, roRuntime, roProcess, roHost,
                        roFrontend, roSubmission, roDsp, &roSaveIo, &error),
                    "compact v4 save failed: " + error);
            const auto roFileBytes = readBin(roPath);
            Require(readWordLe(roFileBytes, 8U, 4U) == 4U &&
                        readWordLe(roFileBytes, 16U, 4U) == 3U &&
                        roFileBytes.size() < 0x8000U,
                    "compact v4 must set SkipReadOnlyRegions flag and omit 64 KiB RO bytes");

            // ReadNativeA32StateDocument preserves read_only_omitted + hash64.
            {
                nlohmann::json roDoc;
                Require(ReadNativeA32StateDocument(roPath, roDoc, nullptr,
                                                   &error),
                        "ReadNativeA32StateDocument on compact v4 failed: " +
                            error);
                const auto& regions = roDoc.at("process").at("memory").at("regions");
                bool foundOmitted = false;
                bool hidStored = false;
                for (const auto& r : regions) {
                    if (r.at("base_address").get<uint32_t>() == 0x00100000U) {
                        foundOmitted =
                            r.value("read_only_omitted", false) &&
                            r.at("stored_bytes").get<uint64_t>() == 0U &&
                            r.at("region_hash64").get<uint64_t>() != 0U;
                    }
                    if (r.at("base_address").get<uint32_t>() == 0x10000000U) {
                        hidStored = !r.value("read_only_omitted", false);
                    }
                }
                Require(foundOmitted && hidStored,
                        "compact v4 must omit ro_text with hash64 while keeping shared_memory:hid");
            }

            // 2. Hot-cache hit immediately after Save, cold load after Clear,
            // and hot-cache hit again after cold load, even after host mutates
            // read-only shared_memory:hid between save and load.
            Require(roProcess.Memory().Write32(0x00200100U, 0x0U) &&
                        roProcess.Memory().WriteHost<uint32_t>(0x10000040U,
                                                               0x99887766U),
                    "dirty rw_heap and shared_memory:hid before hot load");
            roProcess.PrimaryThreadState().r[4] = 0U;
            NativeA32SavestateRuntimeState loadedRt;
            NativeA32SavestateIoResult hotLoadIo;
            Require(LoadNativeA32State(
                        roPath, compatibility, loadedRt, roProcess, roHost,
                        roFrontend, roSubmission, roDsp, &hotLoadIo, &error),
                    "compact v4 hot load failed: " + error);
            uint32_t rwWord = 0U;
            uint32_t hidWord = 0U;
            std::vector<uint8_t> roCheck(roBytes.size());
            Require(hotLoadIo.HotCacheHit &&
                        roProcess.Memory().Read32(0x00200100U, &rwWord) &&
                        rwWord == 0xA1B2C3D4U &&
                        roProcess.Memory().Read32(0x10000040U, &hidWord) &&
                        hidWord == 0x55AA1234U &&
                        roProcess.Memory().ReadBytes(0x00100000U, roCheck) &&
                        roCheck == roBytes &&
                        roProcess.PrimaryThreadState().r[4] == 0x1234ABCDU &&
                        loadedRt.FrameCount == 321U,
                    "compact v4 hot-cache load did not restore exact state");

            ClearHotSavestateCache();
            Require(roProcess.Memory().Write32(0x00200100U, 0xDEADBEEFU) &&
                        roProcess.Memory().WriteHost<uint32_t>(0x10000040U,
                                                               0x11223344U),
                    "dirty rw_heap and shared_memory:hid before cold load");
            NativeA32SavestateIoResult coldLoadIo;
            Require(LoadNativeA32State(
                        roPath, compatibility, loadedRt, roProcess, roHost,
                        roFrontend, roSubmission, roDsp, &coldLoadIo, &error) &&
                        !coldLoadIo.HotCacheHit &&
                        roProcess.Memory().Read32(0x00200100U, &rwWord) &&
                        rwWord == 0xA1B2C3D4U &&
                        roProcess.Memory().Read32(0x10000040U, &hidWord) &&
                        hidWord == 0x55AA1234U,
                    "compact v4 cold load after cache clear failed");

            // Next load of same path must hit the cache populated by cold load.
            NativeA32SavestateIoResult secondHotIo;
            Require(LoadNativeA32State(
                        roPath, compatibility, loadedRt, roProcess, roHost,
                        roFrontend, roSubmission, roDsp, &secondHotIo, &error) &&
                        secondHotIo.HotCacheHit,
                    "second load of compact v4 must hit hot cache");

            // Modifying file on disk (size change) must invalidate hot cache.
            {
                auto truncated = roFileBytes;
                truncated.pop_back();
                writeBin(roPath, truncated);
                NativeA32SavestateRuntimeState badRt;
                NativeA32SavestateIoResult badIo;
                std::string badErr;
                Require(!LoadNativeA32State(
                            roPath, compatibility, badRt, roProcess, roHost,
                            roFrontend, roSubmission, roDsp, &badIo, &badErr) &&
                            !badIo.HotCacheHit,
                        "modified savestate file must invalidate hot cache");
                writeBin(roPath, roFileBytes);
            }

            // 3. Mismatched dynamic region layout still preserves matching RO
            // region bytes via PrepareInPlaceRestore.
            {
                Sm3dlNativePicaFrontend extraFrontend;
                NativeA32CtrHostServices extraHost(roHostConfig);
                NativeA32Process extraProcess(v4Registry, extraHost);
                Require(extraProcess.MapRegion(
                            {"ro_text", 0x00100000U, roBytes.size(), false,
                             true, roBytes},
                            &error) &&
                            extraProcess.MapRegion(
                                {"extra_dyn", 0x00800000U, 0x2000U, true, false,
                                 {}},
                                &error),
                        error);
                Sm3dlPicaPhysicalMemoryView extraPicaMem(
                    extraProcess.Memory(),
                    {{0x20000000U, 0x00200000U, 0x10000U}});
                Sm3dlNativePicaSubmissionQueue extraSub(extraPicaMem, true);
                NativeA32DspHle extraDsp(
                    {{0x20000000U, 0x00200000U, 0x10000U}});
                NativeA32SavestateRuntimeState extraRt;
                Require(LoadNativeA32State(
                            roPath, compatibility, extraRt, extraProcess,
                            extraHost, extraFrontend, extraSub, extraDsp,
                            nullptr, &error),
                        "compact v4 mismatched-layout load failed: " + error);
                std::vector<uint8_t> extraRoCheck(roBytes.size());
                uint32_t extraRwWord = 0U;
                Require(extraProcess.Memory().ReadBytes(0x00100000U,
                                                        extraRoCheck) &&
                            extraRoCheck == roBytes &&
                            extraProcess.Memory().Read32(0x00200100U,
                                                         &extraRwWord) &&
                            extraRwWord == 0xA1B2C3D4U,
                        "compact v4 mismatched-layout load lost RO or RW bytes");
            }

            // 4. Tampered read-only region in target process must be rejected
            // in Pass 1 BEFORE mutating writable RAM or calling BeforeRestore.
            {
                auto tamperedRo = roBytes;
                tamperedRo[1234U] ^= 0xFFU;
                Sm3dlNativePicaFrontend badFrontend;
                NativeA32CtrHostServices badHost(roHostConfig);
                NativeA32Process badProcess(v4Registry, badHost);
                Require(badProcess.MapRegion(
                            {"ro_text", 0x00100000U, tamperedRo.size(), false,
                             true, tamperedRo},
                            &error) &&
                            badProcess.MapRegion(
                                {"rw_heap", 0x00200000U, 0x10000U, true, false,
                                 {}},
                                &error) &&
                            badProcess.Memory().Write32(0x00200100U,
                                                        0x55667788U),
                        error);
                Sm3dlPicaPhysicalMemoryView badPicaMem(
                    badProcess.Memory(),
                    {{0x20000000U, 0x00200000U, 0x10000U}});
                Sm3dlNativePicaSubmissionQueue badSub(badPicaMem, true);
                NativeA32DspHle badDsp({{0x20000000U, 0x00200000U, 0x10000U}});
                bool beforeCalled = false;
                NativeA32SavestateLoadHooks guardHooks;
                guardHooks.BeforeRestore =
                    [&](const NativeA32SavestateRuntimeState&, std::string*) {
                        beforeCalled = true;
                        return true;
                    };
                NativeA32SavestateRuntimeState badRt;
                std::string hashErr;
                uint32_t sentinelWord = 0U;
                Require(!LoadNativeA32State(
                            roPath, compatibility, badRt, badProcess, badHost,
                            badFrontend, badSub, badDsp, nullptr, &hashErr,
                            &guardHooks) &&
                            !beforeCalled &&
                            badProcess.Memory().Read32(0x00200100U,
                                                       &sentinelWord) &&
                            sentinelWord == 0x55667788U,
                        "compact v4 tampered read-only region must be rejected before mutation");
            }

            // 5. Async background save flush: mutate live RAM immediately after
            // async capture returns, then load directly (joins worker + hits
            // hot cache) and verify pre-mutation RAM is restored bit-exact.
            Require(roProcess.Memory().Write32(0x00200100U, 0x778899AAU),
                    "seed rw_heap for async save");
            roProcess.PrimaryThreadState().r[4] = 0xFEEDFACEU;
            roRuntime.FrameCount = 777U;
            NativeA32SavestateIoResult asyncSaveIo;
            Require(SaveNativeA32StateFastStreamingAsync(
                        asyncPath, compatibility, roRuntime, roProcess, roHost,
                        roFrontend, roSubmission, roDsp, &asyncSaveIo, &error),
                    "async v4 save start failed: " + error);
            // Immediately overwrite live guest RAM while background worker is
            // compressing and writing to disk.
            Require(roProcess.Memory().Write32(0x00200100U, 0x11111111U),
                    "mutate live RAM right after async save returned");
            roProcess.PrimaryThreadState().r[4] = 0x22222222U;

            std::string joinErr;
            Require(JoinPendingAsyncSavestate(&joinErr),
                    "async savestate worker failed: " + joinErr);
            bool completedOk = false;
            std::string completedErr;
            Require(ConsumeAsyncSavestateCompleted(&completedOk,
                                                   &completedErr) &&
                        completedOk &&
                        !ConsumeAsyncSavestateCompleted(),
                    "ConsumeAsyncSavestateCompleted must report completion once");

            NativeA32SavestateRuntimeState asyncRestoredRt;
            NativeA32SavestateIoResult asyncLoadIo;
            Require(LoadNativeA32State(
                        asyncPath, compatibility, asyncRestoredRt, roProcess,
                        roHost, roFrontend, roSubmission, roDsp, &asyncLoadIo,
                        &error),
                    "async v4 load failed: " + error);
            Require(asyncLoadIo.HotCacheHit &&
                        roProcess.Memory().Read32(0x00200100U, &rwWord) &&
                        rwWord == 0x778899AAU &&
                        roProcess.PrimaryThreadState().r[4] == 0xFEEDFACEU &&
                        asyncRestoredRt.FrameCount == 777U,
                    "async v4 roundtrip did not isolate snapshot or populate hot cache");

            // 6. Immediate raw hot-cache Quick Load while async save is still
            // in flight (no explicit JoinPendingAsyncSavestate beforehand), plus
            // ZeroInPlaceRestoreSlice boundary verification.
            const auto asyncInstantPath = root / "state_v4_async_instant.sm3dlstate";
            Require(roProcess.Memory().Write32(0x00200100U, 0xCAFEBABEU) &&
                        roProcess.Memory().Write32(0x00204000U, 0x0U),
                    "seed rw_heap for immediate raw hot-cache async load");
            roProcess.PrimaryThreadState().r[4] = 0x13579BDFU;
            roRuntime.FrameCount = 888U;
            Require(SaveNativeA32StateFastStreamingAsync(
                        asyncInstantPath, compatibility, roRuntime, roProcess,
                        roHost, roFrontend, roSubmission, roDsp, nullptr, &error),
                    "async instant save start failed: " + error);
            // Dirty both a non-zero page and a previously-zero page, then load
            // immediately without waiting for disk flush.
            Require(roProcess.Memory().Write32(0x00200100U, 0x0U) &&
                        roProcess.Memory().Write32(0x00204000U, 0xDEADBEEFU),
                    "dirty rw_heap before immediate raw hot-cache load");
            roProcess.PrimaryThreadState().r[4] = 0U;
            NativeA32SavestateRuntimeState instantRt;
            NativeA32SavestateIoResult instantIo;
            Require(LoadNativeA32State(
                        asyncInstantPath, compatibility, instantRt, roProcess,
                        roHost, roFrontend, roSubmission, roDsp, &instantIo,
                        &error),
                    "immediate raw hot-cache load failed: " + error);
            uint32_t zeroPageWord = 0xFFFFFFFFU;
            Require(instantIo.HotCacheHit &&
                        roProcess.Memory().Read32(0x00200100U, &rwWord) &&
                        rwWord == 0xCAFEBABEU &&
                        roProcess.Memory().Read32(0x00204000U, &zeroPageWord) &&
                        zeroPageWord == 0x0U &&
                        roProcess.PrimaryThreadState().r[4] == 0x13579BDFU &&
                        instantRt.FrameCount == 888U,
                    "immediate raw hot-cache load did not restore non-zero and zero pages bit-exact");
            Require(JoinPendingAsyncSavestate(&joinErr),
                    "background flush after immediate raw load failed: " + joinErr);
            (void)ConsumeAsyncSavestateCompleted();
            // After flush, truncating the file on disk must invalidate the raw cache.
            {
                auto diskBytes = readBin(asyncInstantPath);
                diskBytes.pop_back();
                writeBin(asyncInstantPath, diskBytes);
                NativeA32SavestateRuntimeState badInstantRt;
                NativeA32SavestateIoResult badInstantIo;
                std::string badInstantErr;
                Require(!LoadNativeA32State(
                            asyncInstantPath, compatibility, badInstantRt,
                            roProcess, roHost, roFrontend, roSubmission, roDsp,
                            &badInstantIo, &badInstantErr) &&
                            !badInstantIo.HotCacheHit,
                        "modified on-disk file must invalidate raw hot savestate cache");
            }

            // 7. Rolling Zero-Stutter Async Auto-Savestate Engine:
            //    - reusable staging buffer (0 re-allocs on captures #2/#3),
            //    - non-blocking busy-skip while worker is flushing,
            //    - low-RAM budget skip without corrupting state,
            //    - safe completion on JoinPendingAsyncSavestate / ReleaseAutoSavestateResources,
            //    - rolling ring rotation (Auto 1..3) + newest-first ordering,
            //    - atomic CopySavestateFileAtomically to manual slots (including Horizon EEXIST rename).
            {
                ReleaseAutoSavestateResources();
                ResetAutoSavestateMetricsForTest();

                const auto autoDir = root / "auto_ring";
                SavestateLibrary autoLib(root / "auto_prefs.json", autoDir);
                std::filesystem::create_directories(autoDir, cleanupError);

                // First auto-save allocates the reusable staging slab once.
                Require(roProcess.Memory().Write32(0x00200100U, 0x10101010U),
                        "seed auto-save #1");
                roProcess.PrimaryThreadState().r[4] = 0xAAA10001U;
                roRuntime.FrameCount = 1001U;
                int ring0 = -1;
                const auto autoPath0 = autoLib.NextAutoSavePath(3, &ring0);
                Require(ring0 == 0 && autoPath0.filename() == "auto1.sm3dlsav",
                        "rolling ring starts at auto1.sm3dlsav");

                // Build a synthetic realistic 240x135 RGBA8 preview gradient for wave #0..#4.
                const auto makeTestThumb = [](uint8_t seed) {
                    std::vector<uint8_t> rgba(kAutoSavestateThumbRgbaBytes);
                    for (uint32_t y = 0U; y < kAutoSavestateThumbHeight; ++y) {
                        for (uint32_t x = 0U; x < kAutoSavestateThumbWidth; ++x) {
                            const size_t off = (static_cast<size_t>(y) * kAutoSavestateThumbWidth + x) * 4U;
                            rgba[off + 0U] = static_cast<uint8_t>((x + seed * 17U) & 0xFFU);
                            rgba[off + 1U] = static_cast<uint8_t>((y * 2U + seed * 9U) & 0xFFU);
                            rgba[off + 2U] = static_cast<uint8_t>(((x ^ y) + seed * 5U) & 0xFFU);
                            rgba[off + 3U] = 0xFFU;
                        }
                    }
                    return rgba;
                };
                const auto thumb0 = makeTestThumb(0U);

                NativeA32SavestateIoResult autoIo0;
                AutoSavestateOptions firstOpts;
                firstOpts.TestWorkerDelayMs = 40U;
                firstOpts.ThumbnailRgba8 = thumb0;
                firstOpts.ThumbnailWidth = kAutoSavestateThumbWidth;
                firstOpts.ThumbnailHeight = kAutoSavestateThumbHeight;
                const auto st0 = TrySaveNativeA32StateAutoAsync(
                    autoPath0, compatibility, roRuntime, roProcess, roHost,
                    roFrontend, roSubmission, roDsp, firstOpts, &autoIo0,
                    &error);
                Require(st0 == AutoSavestateStatus::Started,
                        "auto-save #1 failed to start: " + error);

                // While worker is still flushing (TestWorkerDelayMs=40),
                // a second attempt must immediately return SkippedBusy without blocking!
                Require(IsAutoSavestatePending(),
                        "IsAutoSavestatePending must report true while worker is flushing");
                const auto busyStart = std::chrono::steady_clock::now();
                const auto stBusy = TrySaveNativeA32StateAutoAsync(
                    autoLib.AutoSavePathForRingIndex(1), compatibility,
                    roRuntime, roProcess, roHost, roFrontend, roSubmission,
                    roDsp, {}, nullptr, &error);
                const double busyElapsedMs =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - busyStart)
                        .count();
                Require(stBusy == AutoSavestateStatus::SkippedBusy &&
                            busyElapsedMs < 20.0,
                        "concurrent auto-save must skip immediately without blocking");

                // Mutate live RAM immediately while auto-save #1 flushes in background.
                Require(roProcess.Memory().Write32(0x00200100U, 0x20202020U),
                        "mutate RAM while auto-save #1 flushes");
                roProcess.PrimaryThreadState().r[4] = 0xBBB20002U;

                // Safe join guarantees atomic on-disk completion.
                Require(JoinPendingAsyncSavestate(&joinErr),
                        "JoinPendingAsyncSavestate must flush pending auto-save cleanly: " + joinErr);
                bool autoDoneOk = false;
                std::filesystem::path autoDonePath;
                std::string autoDoneErr;
                Require(ConsumeAutoSavestateCompleted(&autoDoneOk, &autoDonePath, &autoDoneErr) &&
                            autoDoneOk && autoDonePath == autoPath0 &&
                            !ConsumeAutoSavestateCompleted(),
                        "ConsumeAutoSavestateCompleted must fire once with path");
                autoLib.NoteAutoSaveWritten(ring0);

                const auto metricsAfter1 = GetAutoSavestateMetrics();
                const uint64_t allocsAfter1 = metricsAfter1.StagingAllocations;
                const uint64_t thumbAllocsAfter1 = metricsAfter1.ThumbStagingAllocations;
                Require(allocsAfter1 >= 1U &&
                            thumbAllocsAfter1 == 1U &&
                            metricsAfter1.CompletedCount == 1U &&
                            metricsAfter1.SkippedBusyCount >= 1U &&
                            metricsAfter1.LastFileBytes > 0U &&
                            metricsAfter1.LastThumbBytes > 0U,
                        "auto-save #1 metrics must record initial staging alloc, busy skip, thumb size, and file size");

                // Verify paired STTH + Zstd thumbnail sidecar round-trips bit-exact.
                {
                    const auto thumbPath0 = SavestateThumbnailPath(autoPath0);
                    Require(thumbPath0.filename() == "auto1.thumb" &&
                                std::filesystem::is_regular_file(thumbPath0),
                            "auto-save #1 must write paired auto1.thumb sidecar atomically");
                    std::vector<uint8_t> decodedRgba;
                    uint32_t dw = 0U, dh = 0U;
                    std::string thumbErr;
                    Require(LoadSavestateThumbnailRgba8(thumbPath0, decodedRgba, dw, dh, &thumbErr) &&
                                dw == kAutoSavestateThumbWidth &&
                                dh == kAutoSavestateThumbHeight &&
                                decodedRgba == thumb0,
                            "auto1.thumb must round-trip bit-exact 240x135 RGBA8: " + thumbErr);

                    // Corrupted magic, truncated file, tampered payload, and missing file must fail gracefully.
                    std::vector<uint8_t> missingOut;
                    uint32_t mw = 0U, mh = 0U;
                    Require(!LoadSavestateThumbnailRgba8(autoDir / "missing.thumb", missingOut, mw, mh),
                            "missing .thumb must return false gracefully");
                    auto corruptMagic = readBin(thumbPath0);
                    corruptMagic[0] = 'X';
                    const auto corruptMagicPath = autoDir / "corrupt_magic.thumb";
                    writeBin(corruptMagicPath, corruptMagic);
                    Require(!LoadSavestateThumbnailRgba8(corruptMagicPath, missingOut, mw, mh),
                            "corrupted STTH magic must be rejected");
                    auto truncated = readBin(thumbPath0);
                    truncated.resize(truncated.size() / 2U);
                    const auto truncatedPath = autoDir / "truncated.thumb";
                    writeBin(truncatedPath, truncated);
                    Require(!LoadSavestateThumbnailRgba8(truncatedPath, missingOut, mw, mh),
                            "truncated .thumb payload must be rejected");
                    auto tampered = readBin(thumbPath0);
                    tampered.back() ^= 0xFFU;
                    const auto tamperedPath = autoDir / "tampered.thumb";
                    writeBin(tamperedPath, tampered);
                    Require(!LoadSavestateThumbnailRgba8(tamperedPath, missingOut, mw, mh),
                            "tampered Zstd checksum in .thumb must be rejected");
                }

                // Low-RAM headroom cap skip must skip cleanly without corrupting files.
                {
                    AutoSavestateOptions tinyBudget;
                    tinyBudget.MaxStagingBytes = 1024U; // smaller than 64 KiB rw_heap
                    std::string lowRamErr;
                    const auto stLowRam = TrySaveNativeA32StateAutoAsync(
                        autoLib.AutoSavePathForRingIndex(1), compatibility,
                        roRuntime, roProcess, roHost, roFrontend, roSubmission,
                        roDsp, tinyBudget, nullptr, &lowRamErr);
                    Require(stLowRam == AutoSavestateStatus::SkippedLowMemory &&
                                GetAutoSavestateMetrics().SkippedLowMemoryCount >= 1U,
                            "auto-save exceeding MaxStagingBytes must return SkippedLowMemory");
                }

                // Captures #2..#5 rotate across auto1..auto3 with ZERO new slab or thumb staging allocations!
                for (int wave = 1; wave <= 4; ++wave) {
                    const uint32_t wordVal = 0x10101010U + static_cast<uint32_t>(wave) * 0x11111111U;
                    const uint32_t r4Val = 0xAAA10001U + static_cast<uint32_t>(wave);
                    Require(roProcess.Memory().Write32(0x00200100U, wordVal),
                            "seed auto-save wave");
                    roProcess.PrimaryThreadState().r[4] = r4Val;
                    roRuntime.FrameCount = 1001U + static_cast<uint32_t>(wave);

                    int ringIdx = -1;
                    const auto target = autoLib.NextAutoSavePath(3, &ringIdx);
                    const int expectedRing = wave % 3;
                    Require(ringIdx == expectedRing &&
                                target.filename() == AutoSaveFileNameForRingIndex(expectedRing),
                            "rolling ring rotation must cycle auto1 -> auto2 -> auto3 -> auto1 -> auto2");

                    const auto waveThumb = makeTestThumb(static_cast<uint8_t>(wave));
                    AutoSavestateOptions waveOpts;
                    waveOpts.ThumbnailRgba8 = waveThumb;
                    waveOpts.ThumbnailWidth = kAutoSavestateThumbWidth;
                    waveOpts.ThumbnailHeight = kAutoSavestateThumbHeight;
                    NativeA32SavestateIoResult waveIo;
                    Require(TrySaveNativeA32StateAutoAsync(
                                target, compatibility, roRuntime, roProcess,
                                roHost, roFrontend, roSubmission, roDsp, waveOpts,
                                &waveIo, &error) == AutoSavestateStatus::Started,
                            "auto-save wave start failed: " + error);
                    Require(JoinPendingAutoSavestate(&joinErr),
                            "auto-save wave join failed: " + joinErr);
                    bool waveOk = false;
                    Require(ConsumeAutoSavestateCompleted(&waveOk) && waveOk,
                            "auto-save wave completion status failed");
                    autoLib.NoteAutoSaveWritten(ringIdx);
                }

                const auto metricsAfter5 = GetAutoSavestateMetrics();
                Require(metricsAfter5.StagingAllocations == allocsAfter1 &&
                            metricsAfter5.ThumbStagingAllocations == thumbAllocsAfter1 &&
                            metricsAfter5.CompletedCount == 5U &&
                            metricsAfter5.LastThumbBytes > 0U &&
                            metricsAfter5.LastThumbBytes < 32768U,
                        "steady-state auto-saves #2..#5 must reuse RAM & thumb staging buffers with 0 extra allocs and compact <32KB .thumb");
                std::cout << "sm3dl_native_a32_savestate_tests: auto-save host timings "
                          << "capture_ms=" << (metricsAfter5.LastCaptureSeconds * 1000.0)
                          << " encode_ms=" << (metricsAfter5.LastEncodeSeconds * 1000.0)
                          << " io_ms=" << (metricsAfter5.LastIoSeconds * 1000.0)
                          << " thumb_encode_ms=" << (metricsAfter5.LastThumbEncodeSeconds * 1000.0)
                          << " file_bytes=" << metricsAfter5.LastFileBytes
                          << " thumb_bytes=" << metricsAfter5.LastThumbBytes
                          << " staging_allocs=" << metricsAfter5.StagingAllocations
                          << " thumb_allocs=" << metricsAfter5.ThumbStagingAllocations << '\n';

                // Verify newest-first ordering: after 5 writes (0,1,2,0,1),
                // newest is ring 1 (wave 4 -> FrameCount 1005),
                // 2nd is ring 0 (wave 3 -> FrameCount 1004),
                // 3rd is ring 2 (wave 2 -> FrameCount 1003).
                const auto listed = autoLib.ListAutoSavesNewestFirst(3);
                Require(listed.size() == 3U &&
                            listed[0].Occupied && listed[0].HasThumbnail && listed[0].RingIndex == 1 &&
                            listed[1].Occupied && listed[1].HasThumbnail && listed[1].RingIndex == 0 &&
                            listed[2].Occupied && listed[2].HasThumbnail && listed[2].RingIndex == 2,
                        "ListAutoSavesNewestFirst must return Auto 1..3 in strictly newest-first order with thumbs");

                // Overwriting a slot WITHOUT a thumbnail must remove its stale .thumb sidecar.
                {
                    const auto staleTarget = autoLib.AutoSavePathForRingIndex(2);
                    Require(std::filesystem::is_regular_file(SavestateThumbnailPath(staleTarget)),
                            "auto3.thumb must exist before empty-thumb overwrite");
                    Require(TrySaveNativeA32StateAutoAsync(
                                staleTarget, compatibility, roRuntime, roProcess,
                                roHost, roFrontend, roSubmission, roDsp, {},
                                nullptr, &error) == AutoSavestateStatus::Started,
                            "empty-thumb overwrite start failed");
                    Require(JoinPendingAutoSavestate(&joinErr), "empty-thumb overwrite join failed");
                    (void)ConsumeAutoSavestateCompleted();
                    Require(!std::filesystem::exists(SavestateThumbnailPath(staleTarget)),
                            "empty-thumb auto-save must delete stale previous .thumb sidecar");
                }

                // Configurable maxKeep ring (default 10, up to 20) + PruneAutoSaves & DeleteAutoSave paired cleanup.
                {
                    const auto ring10Dir = root / "auto_ring_10";
                    std::filesystem::create_directories(ring10Dir, cleanupError);
                    SavestateLibrary ring10Lib(root / "auto_ring_10_prefs.json", ring10Dir);
                    for (int n = 0; n < 12; ++n) {
                        int idx = -1;
                        const auto p = ring10Lib.NextAutoSavePath(kAutoSavestateDefaultRingSlotCount, &idx);
                        Require(idx == (n % 10) &&
                                    p.filename() == AutoSaveFileNameForRingIndex(n % 10),
                                "default maxKeep=10 ring must rotate auto1..auto10");
                        writeBin(p, {static_cast<uint8_t>(n)});
                        uint64_t tb = 0U;
                        Require(SaveSavestateThumbnailRgba8(
                                    SavestateThumbnailPath(p), thumb0,
                                    kAutoSavestateThumbWidth, kAutoSavestateThumbHeight, &tb),
                                "save paired .thumb for maxKeep=10 test");
                        ring10Lib.NoteAutoSaveWritten(idx);
                    }
                    const auto list10 = ring10Lib.ListAutoSavesNewestFirst(10);
                    Require(list10.size() == 10U && list10[0].RingIndex == 1 && list10[1].RingIndex == 0 &&
                                list10[9].RingIndex == 2,
                            "maxKeep=10 newest-first order must place write #12 (ring 1) first");
                    // Lower maxKeep to 5: PruneAutoSaves(5) deletes 5 oldest .sm3dlsav AND paired .thumb!
                    const size_t pruned = ring10Lib.PruneAutoSaves(5);
                    Require(pruned == 5U, "PruneAutoSaves(5) from 10 must prune 5 oldest snapshots");
                    const auto list5 = ring10Lib.ListAutoSavesNewestFirst(10);
                    Require(list5.size() == 5U && list5[0].RingIndex == 1 && list5[4].RingIndex == 7,
                            "PruneAutoSaves(5) must keep the 5 newest snapshots intact");
                    Require(!std::filesystem::exists(ring10Lib.AutoSavePathForRingIndex(2)) &&
                                !std::filesystem::exists(SavestateThumbnailPath(ring10Lib.AutoSavePathForRingIndex(2))),
                            "PruneAutoSaves must delete both pruned .sm3dlsav and paired .thumb");
                    // DeleteAutoSave deletes both .sm3dlsav and paired .thumb.
                    const auto delPath = list5[0].Path;
                    const auto delThumb = list5[0].ThumbnailPath;
                    Require(std::filesystem::is_regular_file(delThumb) &&
                                ring10Lib.DeleteAutoSave(delPath) &&
                                !std::filesystem::exists(delPath) &&
                                !std::filesystem::exists(delThumb),
                            "DeleteAutoSave must delete both .sm3dlsav and paired .thumb sidecar");
                }

                // Load newest Auto 1 directly and verify bit-exact restore.
                Require(roProcess.Memory().Write32(0x00200100U, 0U), "clear word before Auto 1 load");
                NativeA32SavestateRuntimeState loadedAutoRt;
                Require(LoadNativeA32State(
                            listed[0].Path, compatibility, loadedAutoRt,
                            roProcess, roHost, roFrontend, roSubmission, roDsp,
                            nullptr, &error),
                        "loading Auto 1 failed: " + error);
                Require(loadedAutoRt.FrameCount == 1005U &&
                            roProcess.PrimaryThreadState().r[4] == 0xAAA10005U &&
                            roProcess.Memory().Read32(0x00200100U, &rwWord) &&
                            rwWord == (0x10101010U + 4U * 0x11111111U),
                        "Auto 1 load did not restore bit-exact guest state");

                // Copy Auto 2 (wave 3 -> FrameCount 1004) atomically into manual slot1.sm3dlsav
                // (first creating a pre-existing slot1 and testing Horizon EEXIST rename path!).
                const auto manualSlot1 = autoDir / "slot1.sm3dlsav";
                writeBin(manualSlot1, {1U, 2U, 3U, 4U});
                SetCtrSaveRenameFailsOnExistingForTesting(true);
                std::string copyErr;
                const bool copiedOk = SavestateLibrary::CopySavestateFileAtomically(
                    listed[1].Path, manualSlot1, &copyErr);
                SetCtrSaveRenameFailsOnExistingForTesting(false);
                Require(copiedOk && readBin(manualSlot1) == readBin(listed[1].Path),
                        "CopySavestateFileAtomically must atomically copy Auto 2 into manual Slot 1: " + copyErr);

                // Verify copied manual Slot 1 loads bit-exact even after Auto 2 is later overwritten.
                NativeA32SavestateRuntimeState copiedRt;
                Require(LoadNativeA32State(
                            manualSlot1, compatibility, copiedRt, roProcess,
                            roHost, roFrontend, roSubmission, roDsp, nullptr,
                            &error) &&
                            copiedRt.FrameCount == 1004U &&
                            roProcess.PrimaryThreadState().r[4] == 0xAAA10004U,
                        "copied Auto 2 manual slot did not load bit-exact");

                // Safe shutdown while an auto-save is actively in flight must wait cleanly
                // and leave an intact, loadable file on disk (zero corruption!).
                const auto shutdownPath = autoDir / "auto_shutdown.sm3dlsav";
                roRuntime.FrameCount = 2025U;
                roProcess.PrimaryThreadState().r[4] = 0x55AA55AAU;
                AutoSavestateOptions shutdownOpts;
                shutdownOpts.TestWorkerDelayMs = 30U;
                Require(TrySaveNativeA32StateAutoAsync(
                            shutdownPath, compatibility, roRuntime, roProcess,
                            roHost, roFrontend, roSubmission, roDsp,
                            shutdownOpts, nullptr, &error) ==
                            AutoSavestateStatus::Started,
                        "shutdown auto-save start failed");
                ReleaseAutoSavestateResources();
                Require(!IsAutoSavestatePending(),
                        "ReleaseAutoSavestateResources must drain and stop background worker");
                NativeA32SavestateRuntimeState shutdownRt;
                Require(LoadNativeA32State(
                            shutdownPath, compatibility, shutdownRt, roProcess,
                            roHost, roFrontend, roSubmission, roDsp, nullptr,
                            &error) &&
                            shutdownRt.FrameCount == 2025U &&
                            roProcess.PrimaryThreadState().r[4] == 0x55AA55AAU,
                        "auto-save in flight during ReleaseAutoSavestateResources must finish intact on disk");

                // AutoSavestateScheduler gating tests: seconds support, 5s floor,
                // max 3600s cap, legacy IntervalMinutes fallback, unsafe phases, and backoff.
                AutoSavestateScheduler sched;
                AutoSavestateGateSignals sig;
                sig.IntervalSeconds = 0;
                Require(!sched.Tick(1.0 / 60.0, sig) && sched.ElapsedGameplaySeconds() == 0.0,
                        "disabled auto-save scheduler must not accumulate time");

                // Safe 5-second floor enforcement (1..4s clamped to 5s) and 3600s cap.
                {
                    AutoSavestateGateSignals floorSig;
                    floorSig.IntervalSeconds = 1;
                    Require(floorSig.EffectiveIntervalSeconds() == 5,
                            "AutoSavestateGateSignals must enforce 5s safe floor for 1s");
                    floorSig.IntervalSeconds = 4;
                    Require(floorSig.EffectiveIntervalSeconds() == 5,
                            "AutoSavestateGateSignals must enforce 5s safe floor for 4s");
                    floorSig.IntervalSeconds = 9999;
                    Require(floorSig.EffectiveIntervalSeconds() == 3600,
                            "AutoSavestateGateSignals must cap interval at 3600s");
                    floorSig.IntervalSeconds = 0;
                    floorSig.IntervalMinutes = 2;
                    Require(floorSig.EffectiveIntervalSeconds() == 120,
                            "AutoSavestateGateSignals must preserve IntervalMinutes fallback");

                    AutoSavestateScheduler secSched;
                    AutoSavestateGateSignals secSig;
                    secSig.IntervalSeconds = 2; // clamped to 5s
                    for (int i = 0; i < 9; ++i) {
                        Require(!secSched.Tick(0.5, secSig), "must not fire before 5s floor (4.5s)");
                    }
                    Require(secSched.Tick(0.5, secSig), "must fire right at 5.0s floor");
                    secSched.NoteStarted();
                    secSig.IntervalSeconds = 15;
                    for (int i = 0; i < 29; ++i) {
                        Require(!secSched.Tick(0.5, secSig), "must not fire before 15s (14.5s)");
                    }
                    Require(secSched.Tick(0.5, secSig), "must fire right at 15.0s");
                }

                sig.IntervalSeconds = 60; // 1 minute
                // Unsafe phases must NOT accumulate active gameplay time.
                for (int i = 0; i < 60; ++i) {
                    auto bootSig = sig; bootSig.BootOrTitlePhase = true;
                    Require(!sched.Tick(0.5, bootSig), "must not fire or accumulate during boot");
                    auto loadSig = sig; loadSig.LoadingPhase = true;
                    Require(!sched.Tick(0.5, loadSig), "must not fire or accumulate during loading");
                    auto menuSig = sig; menuSig.MenuOrPaused = true;
                    Require(!sched.Tick(0.5, menuSig), "must not fire or accumulate while paused/menu");
                    auto modalSig = sig; modalSig.AppletOrModalOpen = true;
                    Require(!sched.Tick(0.5, modalSig), "must not fire or accumulate during applet/modal");
                    auto scriptSig = sig; scriptSig.ScriptedSession = true;
                    Require(!sched.Tick(0.5, scriptSig), "must not fire in scripted session");
                }
                Require(sched.ElapsedGameplaySeconds() == 0.0,
                        "unsafe phases must not advance active gameplay timer");

                // Accumulate 59.5s of clean gameplay: not due yet.
                for (int i = 0; i < 119; ++i) {
                    Require(!sched.Tick(0.5, sig), "must not fire before full interval");
                }
                // Cross 60.0s while transient blockers are set: must defer safely!
                {
                    auto s1 = sig; s1.AsyncSaveInFlight = true;
                    Require(!sched.Tick(0.5, s1), "must defer while async save is in flight");
                    auto s2 = sig; s2.ParkedFileReadInFlight = true;
                    Require(!sched.Tick(0.016, s2), "must defer while parked file read is in flight");
                    auto s3 = sig; s3.SaveJournalCommitPending = true;
                    Require(!sched.Tick(0.016, s3), "must defer while save journal commit is pending");
                    auto s4 = sig; s4.PicaQuiescent = false;
                    Require(!sched.Tick(0.016, s4), "must defer while PICA is not quiescent");
                    auto s5 = sig; s5.GuestRefreshInterrupted = true;
                    Require(!sched.Tick(0.016, s5), "must defer while guest refresh is interrupted");
                    auto s6 = sig; s6.FatalOrShuttingDown = true;
                    Require(!sched.Tick(0.016, s6), "must never fire during shutdown/fatal");
                }
                // Next clean quiescent gameplay frame fires immediately!
                Require(sched.Tick(0.016, sig),
                        "armed auto-save must fire on first quiescent gameplay boundary");
                sched.NoteStarted();
                Require(sched.ElapsedGameplaySeconds() == 0.0 && !sched.Tick(0.016, sig),
                        "NoteStarted must reset active gameplay timer");
            }
        }
    }

    // The v4 capture's page packing: the pass large regions take on several
    // threads gives the bitset and the packed bytes of the serial pass, for
    // sizes around the unit of work (256 pages), a short last page, runs of
    // zero pages and any number of helpers (0 = the calling thread alone).
    {
        const size_t page = 4096U;
        const std::array<size_t, 7> sizes = {
            1U, page - 1U, page * 255U + 17U, page * 256U, page * 257U + 1U,
            page * 1024U + 2048U, page * 3000U + 123U};
        uint32_t seed = 0x1234ABCDU;
        const auto next = [&seed]() {
            seed = seed * 1664525U + 1013904223U;
            return seed >> 8U;
        };
        for (const size_t size : sizes) {
            std::vector<uint8_t> region(size, 0U);
            const size_t pages = ((size - 1U) / page) + 1U;
            for (size_t index = 0U; index < pages; ++index) {
                // Runs of zero pages between pages with one or many bytes set.
                const uint32_t kind = next() % 5U;
                if (kind < 2U) continue;
                const size_t start = index * page;
                const size_t length = std::min(page, size - start);
                if (kind == 2U) {
                    region[start + next() % length] = static_cast<uint8_t>(1U + next() % 255U);
                } else {
                    for (size_t byte = 0U; byte < length; ++byte) {
                        region[start + byte] = static_cast<uint8_t>(next());
                    }
                }
            }
            std::vector<uint8_t> serialBits, serialBytes;
            const size_t serialSize = CaptureSavestateNonZeroPagesForTest(
                region, false, 0U, serialBits, serialBytes);
            for (const unsigned helpers : {0U, 1U, 2U, 5U}) {
                std::vector<uint8_t> bits, bytes;
                const size_t packedSize = CaptureSavestateNonZeroPagesForTest(
                    region, true, helpers, bits, bytes);
                Require(packedSize == serialSize && bits == serialBits && bytes == serialBytes,
                        "parallel page capture differs from the serial pass (size " +
                            std::to_string(size) + ", helpers " + std::to_string(helpers) + ")");
            }
        }
        std::vector<uint8_t> emptyBits{1U}, emptyBytes{1U};
        Require(CaptureSavestateNonZeroPagesForTest({}, true, 2U, emptyBits, emptyBytes) == 0U &&
                    emptyBits.empty() && emptyBytes.empty(),
                "parallel page capture of an empty region must be empty");
    }

    // 8. Realistic 64 MiB guest RAM + simulated savedata/ auto-savestate Core-0
    //    fast-path benchmark & correctness verification:
    //    - generation-cached savedata snapshot: 0 FS reads on steady-state
    //      auto-saves, immediate invalidation on guest write/delete/rename or
    //      savestate load;
    //    - NextAutoSavePath uses in-memory ring cache (0 SD directory scans on
    //      Core 0) and PruneAutoSaves runs on Core-2 background worker thread;
    //    - deferred zero-page scan + deferred DSP/savedata JSON encoding on
    //      Core 2 restores 64 MiB guest RAM + savedata bit-exact.
    {
        ReleaseAutoSavestateResources();
        ResetAutoSavestateMetricsForTest();

        const auto benchRoot = root / "autosave_64m_bench";
        const auto benchSaveDir = benchRoot / "savedata";
        const auto benchAutoDir = benchRoot / "savestates";
        std::filesystem::create_directories(benchSaveDir, cleanupError);
        std::filesystem::create_directories(benchAutoDir, cleanupError);
        const auto writeBenchBin = [](const std::filesystem::path& p,
                                      const std::vector<uint8_t>& bytes) {
            std::ofstream out(p, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
            Require(static_cast<bool>(out), "writeBenchBin failed: " + p.string());
        };

        // Seed 4 realistic save files totaling 512 KiB + sibling .format.
        for (int i = 0; i < 4; ++i) {
            std::vector<uint8_t> saveBytes(128U * 1024U, static_cast<uint8_t>(0x30 + i));
            for (size_t j = 0U; j < saveBytes.size(); j += 97U) {
                saveBytes[j] = static_cast<uint8_t>(j ^ static_cast<size_t>(i));
            }
            writeBenchBin(benchSaveDir / ("save0" + std::to_string(i) + ".bin"), saveBytes);
        }
        {
            std::ofstream fmtOut(CtrSaveFormatPath(benchSaveDir));
            fmtOut << "524288 10 10 0\n";
        }

        sm3dl::recomp::a32::Registry benchRegistry;
        Sm3dlNativePicaFrontend benchFrontend;
        NativeA32CtrHostConfig benchHostCfg;
        benchHostCfg.SaveDataDirectory = benchSaveDir;
        benchHostCfg.PicaFrontend = &benchFrontend;
        NativeA32CtrHostServices benchHost(benchHostCfg);
        NativeA32Process benchProcess(benchRegistry, benchHost);
        Require(benchProcess.MapRegion(
                    {"text", 0x00100000U, 4U << 20U, false, true,
                     std::vector<uint8_t>(4U << 20U, 0xE1U)},
                    &error),
                "64 MiB bench map text failed: " + error);
        std::vector<uint8_t> expectedRam64(64U << 20U, 0U);
        for (size_t page = 0U; page < (64U << 20U) / 4096U; page += 2U) {
            uint8_t* p = expectedRam64.data() + page * 4096U;
            for (size_t k = 0U; k < 4096U; k += 64U) {
                p[k] = static_cast<uint8_t>(((page + k) & 0xFFU) | 1U);
            }
        }
        Require(benchProcess.MapRegion(
                    {"fcram", 0x08000000U, expectedRam64.size(), true, false,
                     expectedRam64},
                    &error),
                "64 MiB bench map fcram failed: " + error);
        Sm3dlPicaPhysicalMemoryView benchPhys(
            benchProcess.Memory(), {{0x20000000U, 0x08000000U, 64U << 20U}});
        Sm3dlNativePicaSubmissionQueue benchSubmission(benchPhys, true);
        NativeA32DspHle benchDsp({{0x20000000U, 0x08000000U, 64U << 20U}});
        NativeA32SavestateCompatibility benchCompat;
        benchCompat.CodeBinSha256 =
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        benchCompat.ProcessName = "bench64m";

        auto benchLib = std::make_shared<SavestateLibrary>(
            benchRoot / "prefs.json", benchAutoDir);
        for (int i = 0; i < 10; ++i) {
            const auto p = benchLib->AutoSavePathForRingIndex(i);
            writeBenchBin(p, {static_cast<uint8_t>(i)});
            writeBenchBin(SavestateThumbnailPath(p), {static_cast<uint8_t>(0xA0 + i)});
            benchLib->NoteAutoSaveWritten(i);
        }
        // Warm ring cache once (as WindowSession::Setup does at boot).
        benchLib->WarmAutoSaveRingCache();
        const uint64_t ringScansAfterWarm = benchLib->AutoSaveRingDiskScanCount();
        Require(ringScansAfterWarm == 1U,
                "WarmAutoSaveRingCache must perform exactly 1 initial scan");

        std::vector<uint8_t> benchThumb(kAutoSavestateThumbRgbaBytes, 0x7FU);
        CtrSaveDataSnapshotCache saveCache;
        auto* benchJournal = benchHost.SaveJournal();
        Require(benchJournal != nullptr, "64 MiB bench must have CtrSaveJournal");

        const auto msSince = [](std::chrono::steady_clock::time_point t) {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t)
                .count();
        };

        const uint64_t diskCapturesInitial = CtrSaveDataSnapshotDiskCaptureCount();
        const std::thread::id core0ThreadId = std::this_thread::get_id();
        std::filesystem::path lastAutoPath;
        double sumSaveSnapMs = 0.0;
        double sumNextPathMs = 0.0;
        double sumCaptureMs = 0.0;
        double sumCore0TotalMs = 0.0;

        // Iter 0 warms staging slab & savedata cache; iters 1..5 measure steady state.
        for (int iter = 0; iter < 6; ++iter) {
            NativeA32SavestateRuntimeState rt;
            rt.FrameCount = 500U + static_cast<uint32_t>(iter);
            benchProcess.PrimaryThreadState().r[6] =
                0xC0000000U + static_cast<uint32_t>(iter);

            const uint64_t diskBeforeIter = CtrSaveDataSnapshotDiskCaptureCount();
            const auto tSave = std::chrono::steady_clock::now();
            Require(CaptureCtrSaveDataSnapshotCached(
                        benchSaveDir, benchJournal, &saveCache,
                        &rt.SharedSaveDataSnapshot, &error,
                        benchHost.SaveDataMutationGeneration()),
                    "cached savedata capture failed: " + error);
            const double saveSnapMs = msSince(tSave);
            if (iter == 0) {
                Require(CtrSaveDataSnapshotDiskCaptureCount() == diskBeforeIter + 1U &&
                            saveCache.MissCount == 1U && saveCache.HitCount == 0U,
                        "warmup auto-save must populate savedata snapshot cache once");
            } else {
                Require(CtrSaveDataSnapshotDiskCaptureCount() == diskBeforeIter &&
                            saveCache.MissCount == 1U &&
                            saveCache.HitCount == static_cast<uint64_t>(iter),
                        "steady-state auto-save must hit savedata cache with 0 FS reads");
            }

            const auto tPath = std::chrono::steady_clock::now();
            int ringIdx = -1;
            const auto targetPath = benchLib->NextAutoSavePath(10, &ringIdx);
            const double nextPathMs = msSince(tPath);
            Require(benchLib->AutoSaveRingDiskScanCount() == ringScansAfterWarm,
                    "NextAutoSavePath must perform 0 SD directory scans after warm-up");

            std::atomic<bool> bgPruneRan{false};
            std::atomic<bool> bgPruneOffCore0{false};
            AutoSavestateOptions opts;
            opts.ThumbnailRgba8 = benchThumb;
            opts.ThumbnailWidth = kAutoSavestateThumbWidth;
            opts.ThumbnailHeight = kAutoSavestateThumbHeight;
            opts.OnWriteSucceededBackground =
                [benchLib, ringIdx, core0ThreadId, &bgPruneRan, &bgPruneOffCore0]() {
                    bgPruneOffCore0.store(std::this_thread::get_id() != core0ThreadId,
                                          std::memory_order_release);
                    benchLib->NoteAutoSaveWritten(ringIdx);
                    (void)benchLib->PruneAutoSaves(10);
                    bgPruneRan.store(true, std::memory_order_release);
                };

            NativeA32SavestateIoResult io;
            const auto tCap = std::chrono::steady_clock::now();
            const auto st = TrySaveNativeA32StateAutoAsync(
                targetPath, benchCompat, rt, benchProcess, benchHost,
                benchFrontend, benchSubmission, benchDsp, opts, &io, &error);
            const double captureMs = msSince(tCap);
            Require(st == AutoSavestateStatus::Started,
                    "64 MiB auto-save start failed: " + error);

            std::string joinErr;
            Require(JoinPendingAutoSavestate(&joinErr),
                    "64 MiB auto-save join failed: " + joinErr);
            bool doneOk = false;
            Require(ConsumeAutoSavestateCompleted(&doneOk) && doneOk,
                    "64 MiB auto-save completion failed");
            Require(bgPruneRan.load(std::memory_order_acquire) &&
                        bgPruneOffCore0.load(std::memory_order_acquire),
                    "PruneAutoSaves must execute on the background worker thread, off Core 0");
            lastAutoPath = targetPath;

            if (iter > 0) {
                sumSaveSnapMs += saveSnapMs;
                sumNextPathMs += nextPathMs;
                sumCaptureMs += captureMs;
                sumCore0TotalMs += (saveSnapMs + nextPathMs + captureMs);
            }
        }
        Require(CtrSaveDataSnapshotDiskCaptureCount() == diskCapturesInitial + 1U,
                "6 auto-saves with unchanged savedata must perform exactly 1 disk walk total");
        std::cout << "sm3dl_native_a32_savestate_tests: 64MiB steady-state Core-0 avg "
                  << "save_snap_ms=" << (sumSaveSnapMs / 5.0)
                  << " next_path_ms=" << (sumNextPathMs / 5.0)
                  << " capture_ms=" << (sumCaptureMs / 5.0)
                  << " total_core0_ms=" << (sumCore0TotalMs / 5.0)
                  << " save_cache_hits=" << saveCache.HitCount
                  << " save_disk_walks="
                  << (CtrSaveDataSnapshotDiskCaptureCount() - diskCapturesInitial)
                  << " ring_disk_scans_after_warm="
                  << (benchLib->AutoSaveRingDiskScanCount() - ringScansAfterWarm)
                  << '\n';

        // Verify background PruneAutoSaves lowers 10 -> 5 slots off Core 0.
        {
            int ringIdx = -1;
            const auto targetPath = benchLib->NextAutoSavePath(5, &ringIdx);
            NativeA32SavestateRuntimeState rt;
            rt.FrameCount = 550U;
            Require(CaptureCtrSaveDataSnapshotCached(
                        benchSaveDir, benchJournal, &saveCache,
                        &rt.SharedSaveDataSnapshot, &error,
                        benchHost.SaveDataMutationGeneration()),
                    "savedata cache hit before prune test failed");
            std::atomic<size_t> prunedCount{0U};
            std::atomic<bool> prunedOffCore0{false};
            AutoSavestateOptions opts;
            opts.OnWriteSucceededBackground =
                [benchLib, ringIdx, core0ThreadId, &prunedCount, &prunedOffCore0]() {
                    prunedOffCore0.store(std::this_thread::get_id() != core0ThreadId,
                                         std::memory_order_release);
                    benchLib->NoteAutoSaveWritten(ringIdx);
                    prunedCount.store(benchLib->PruneAutoSaves(5),
                                      std::memory_order_release);
                };
            Require(TrySaveNativeA32StateAutoAsync(
                        targetPath, benchCompat, rt, benchProcess, benchHost,
                        benchFrontend, benchSubmission, benchDsp, opts,
                        nullptr, &error) == AutoSavestateStatus::Started,
                    "prune-check auto-save start failed");
            std::string joinErr;
            Require(JoinPendingAutoSavestate(&joinErr), joinErr);
            (void)ConsumeAutoSavestateCompleted();
            Require(prunedOffCore0.load(std::memory_order_acquire) &&
                        prunedCount.load(std::memory_order_acquire) == 5U &&
                        benchLib->ListAutoSavesNewestFirst(10).size() == 5U,
                    "background PruneAutoSaves(5) must prune 5 excess slots off Core 0");
        }

        // Verify guest save write immediately invalidates cached savedata snapshot!
        {
            const uint64_t genBeforeWrite = benchHost.SaveDataMutationGeneration();
            const uint64_t diskBeforeWrite = CtrSaveDataSnapshotDiskCaptureCount();
            uint64_t writerId = 0U;
            const std::array<uint8_t, 8> marker{
                0xDE, 0xAD, 0xBE, 0xEF, 0x12, 0x34, 0x56, 0x78};
            const auto save0Path = benchSaveDir / "save00.bin";
            Require(benchJournal->WriteFile(save0Path, writerId, 0U, marker, nullptr) &&
                        benchJournal->Close(save0Path, writerId),
                    "guest save write via CtrSaveJournal failed");
            Require(benchHost.SaveDataMutationGeneration() > genBeforeWrite,
                    "guest save write must bump SaveDataMutationGeneration");
            std::shared_ptr<const CtrSaveDataSnapshot> refreshed;
            Require(CaptureCtrSaveDataSnapshotCached(
                        benchSaveDir, benchJournal, &saveCache, &refreshed,
                        &error, benchHost.SaveDataMutationGeneration()),
                    "savedata cache refresh after write failed: " + error);
            Require(CtrSaveDataSnapshotDiskCaptureCount() == diskBeforeWrite + 1U &&
                        refreshed != nullptr && refreshed->Present,
                    "guest save write must invalidate savedata cache and re-read");
            bool foundMarker = false;
            for (const auto& f : refreshed->Files) {
                if (f.RelativePath == "save00.bin" && f.Bytes.size() >= marker.size() &&
                    std::equal(marker.begin(), marker.end(), f.Bytes.begin())) {
                    foundMarker = true;
                }
            }
            Require(foundMarker,
                    "refreshed savedata snapshot must include newly written guest bytes");

            // Steady-state capture right after refresh must hit cache with 0 disk reads.
            const uint64_t diskAfterRefresh = CtrSaveDataSnapshotDiskCaptureCount();
            std::shared_ptr<const CtrSaveDataSnapshot> hitAgain;
            Require(CaptureCtrSaveDataSnapshotCached(
                        benchSaveDir, benchJournal, &saveCache, &hitAgain,
                        &error, benchHost.SaveDataMutationGeneration()) &&
                        CtrSaveDataSnapshotDiskCaptureCount() == diskAfterRefresh &&
                        hitAgain.get() == refreshed.get(),
                    "subsequent capture with no save write must reuse refreshed snapshot");

            // Verify guest rename and delete also invalidate the cache immediately.
            const auto renamedPath = benchSaveDir / "save03_renamed.bin";
            std::filesystem::rename(benchSaveDir / "save03.bin", renamedPath, cleanupError);
            benchJournal->NotifyFileRenamed(benchSaveDir / "save03.bin", renamedPath);
            std::shared_ptr<const CtrSaveDataSnapshot> afterRename;
            Require(CaptureCtrSaveDataSnapshotCached(
                        benchSaveDir, benchJournal, &saveCache, &afterRename,
                        &error, benchHost.SaveDataMutationGeneration()) &&
                        CtrSaveDataSnapshotDiskCaptureCount() == diskAfterRefresh + 1U,
                    "NotifyFileRenamed must invalidate savedata snapshot cache");

            const uint64_t diskBeforeDel = CtrSaveDataSnapshotDiskCaptureCount();
            Require(benchJournal->PrepareDelete(renamedPath), "PrepareDelete failed");
            std::filesystem::remove(renamedPath, cleanupError);
            std::shared_ptr<const CtrSaveDataSnapshot> afterDelete;
            Require(CaptureCtrSaveDataSnapshotCached(
                        benchSaveDir, benchJournal, &saveCache, &afterDelete,
                        &error, benchHost.SaveDataMutationGeneration()) &&
                        CtrSaveDataSnapshotDiskCaptureCount() == diskBeforeDel + 1U,
                    "PrepareDelete must invalidate savedata snapshot cache");
        }

        // Verify 64 MiB deferred-scan auto-savestate restores bit-exact AND
        // invalidates savedata cache generation on load!
        {
            const uint64_t genBeforeLoad = benchHost.SaveDataMutationGeneration();
            Require(benchProcess.Memory().Fill(0x08000000U, 64U << 20U, 0xCCU),
                    "dirty all 64 MiB before auto-savestate restore");
            benchProcess.PrimaryThreadState().r[6] = 0U;
            NativeA32SavestateRuntimeState loadedRt;
            Require(LoadNativeA32State(
                        lastAutoPath, benchCompat, loadedRt, benchProcess,
                        benchHost, benchFrontend, benchSubmission, benchDsp,
                        nullptr, &error),
                    "64 MiB deferred-scan auto-savestate load failed: " + error);
            Require(loadedRt.FrameCount == 505U &&
                        benchProcess.PrimaryThreadState().r[6] == 0xC0000005U &&
                        loadedRt.SaveDataSnapshot.Present &&
                        loadedRt.SaveDataSnapshot.Files.size() == 4U,
                    "64 MiB auto-savestate metadata/savedata restore mismatch");
            const auto restoredView =
                benchProcess.Memory().SynchronousReadView(0x08000000U, 64U << 20U);
            Require(restoredView.size() == expectedRam64.size() &&
                        std::memcmp(restoredView.data(), expectedRam64.data(),
                                    expectedRam64.size()) == 0,
                    "64 MiB deferred-scan auto-savestate did not restore bit-exact RAM");
            Require(benchHost.SaveDataMutationGeneration() > genBeforeLoad,
                    "savestate load must bump SaveDataMutationGeneration to invalidate cache");
            const uint64_t diskBeforePostLoad = CtrSaveDataSnapshotDiskCaptureCount();
            std::shared_ptr<const CtrSaveDataSnapshot> afterLoad;
            Require(CaptureCtrSaveDataSnapshotCached(
                        benchSaveDir, benchJournal, &saveCache, &afterLoad,
                        &error, benchHost.SaveDataMutationGeneration()) &&
                        CtrSaveDataSnapshotDiskCaptureCount() == diskBeforePostLoad + 1U,
                    "savestate load must invalidate savedata snapshot cache and re-read");
        }

        // Fix #6b regression: Switch RAM headroom check must include free
        // capacity inside the pre-reserved libnx newlib heap (heapCap - arena),
        // AND setting 1min (60s) live must trigger and populate a Rewind snapshot.
        {
            constexpr uint64_t kMiB = 1024ULL * 1024ULL;
            constexpr uint64_t kMinHeadroomBytes = 96ULL * kMiB;
            // Real Switch telemetry (SM3DL v0.4.2): total=3189 MiB, used=3185 MiB,
            // heapCap=3159 MiB, heapArena=901 MiB -> ~2262 MiB actually free.
            const uint64_t sm3dlAvail = ComputeSwitchAutoSaveAvailableRamBytes(
                3189ULL * kMiB, 3185ULL * kMiB, 3159ULL * kMiB, 901ULL * kMiB);
            Require(sm3dlAvail == 2262ULL * kMiB &&
                        sm3dlAvail >= (64ULL * kMiB + kMinHeadroomBytes),
                    "Switch headroom calculation must count unused pre-reserved newlib heap");
            // Tight heap exhaustion (heapArena=3100 MiB -> only 63 MiB free): must still reject.
            const uint64_t lowAvail = ComputeSwitchAutoSaveAvailableRamBytes(
                3189ULL * kMiB, 3185ULL * kMiB, 3159ULL * kMiB, 3100ULL * kMiB);
            Require(lowAvail == 63ULL * kMiB &&
                        lowAvail < (64ULL * kMiB + kMinHeadroomBytes),
                    "Switch headroom calculation must still reject genuinely exhausted heap");
            // Underflow safety when used > total or arena > cap.
            Require(ComputeSwitchAutoSaveAvailableRamBytes(100U, 200U, 50U, 90U) == 0U,
                    "Switch headroom calculation must clamp underflows cleanly to 0");

            // End-to-end 1-minute (60s) live interval transition & auto-save trigger.
            const auto oneMinDir = root / "autosave-1min-e2e";
            std::filesystem::create_directories(oneMinDir / "saves", cleanupError);
            std::filesystem::create_directories(oneMinDir / "thumbs", cleanupError);
            auto oneMinLib = std::make_shared<SavestateLibrary>(
                oneMinDir / "prefs.json", oneMinDir / "saves", oneMinDir / "thumbs");
            AutoSavestateScheduler sched;
            AutoSavestateGateSignals sig{};
            sig.IntervalSeconds = 0; // starts Off
            sig.PicaQuiescent = true;
            for (int f = 0; f < 60; ++f) {
                Require(!sched.Tick(1.0 / 60.0, sig), "Off interval must never fire");
            }
            // User switches Auto-save interval to 1m (60s) in Settings.
            sig.IntervalSeconds = 60;
            bool firedBefore60s = false;
            bool firedAt60s = false;
            for (int f = 0; f < 3605; ++f) {
                const bool due = sched.Tick(1.0 / 60.0, sig);
                if (f < 3598 && due) firedBefore60s = true;
                if (due) {
                    firedAt60s = true;
                    break;
                }
            }
            Require(!firedBefore60s && firedAt60s,
                    "switching Auto-save interval live from Off to 1m (60s) must fire at 60s");
            int ringIdx = -1;
            const auto oneMinPath = oneMinLib->NextAutoSavePath(10, &ringIdx);
            NativeA32SavestateRuntimeState rt{};
            rt.FrameCount = 3600U;
            AutoSavestateOptions opts;
            opts.OnWriteSucceededBackground = [oneMinLib, ringIdx]() {
                oneMinLib->NoteAutoSaveWritten(ringIdx);
            };
            Require(TrySaveNativeA32StateAutoAsync(
                        oneMinPath, benchCompat, rt, benchProcess, benchHost,
                        benchFrontend, benchSubmission, benchDsp, opts,
                        nullptr, &error) == AutoSavestateStatus::Started,
                    "1m live auto-save start failed: " + error);
            std::string joinErr;
            Require(JoinPendingAutoSavestate(&joinErr), joinErr);
            (void)ConsumeAutoSavestateCompleted();
            sched.NoteStarted();
            const auto listed = oneMinLib->ListAutoSavesNewestFirst(10);
            Require(listed.size() == 1U && listed[0].RingIndex == ringIdx &&
                        std::filesystem::exists(oneMinPath),
                    "1m live auto-save must persist and appear in Rewind snapshot list");
        }

        // Single-pass work-stealing multi-core segmented sparse non-temporal
        // capture must match serial sparse capture bit-for-bit across sparse,
        // dense, chunk-aligned, and odd-tail sizes with 0/1/2/3 helpers.
        {
            for (const size_t totalBytes : {
                     size_t{4096U},
                     size_t{256U * 1024U},
                     size_t{256U * 1024U + 137U},
                     size_t{2U * 1024U * 1024U + 137U},
                 }) {
                std::vector<uint8_t> raw(totalBytes, 0U);
                for (size_t p = 0U; p * 4096U < totalBytes; ++p) {
                    if ((p % 3U) == 0U || (p % 17U) == 5U) {
                        const size_t off = p * 4096U;
                        const size_t len = std::min<size_t>(4096U, totalBytes - off);
                        for (size_t i = 0U; i < len; i += 64U) {
                            raw[off + i] = static_cast<uint8_t>((p * 37U + i) & 0xFFU);
                        }
                        raw[off + len - 1U] = static_cast<uint8_t>((p ^ 0x5AU) | 1U);
                    }
                }
                std::vector<uint8_t> serialBits, serialPacked;
                const size_t nSerial =
                    CaptureSavestateNonZeroPagesForTest(raw, false, 0U, serialBits, serialPacked);
                for (const unsigned helpers : {0U, 1U, 2U, 3U}) {
                    std::vector<uint8_t> segBits, segPacked;
                    const size_t nSeg =
                        CaptureSavestateNonZeroPagesSegmentedForTest(raw, helpers, segBits, segPacked);
                    Require(nSeg == nSerial && segBits == serialBits && segPacked == serialPacked,
                            "work-stealing parallel non-temporal segmented capture must match serial bit-for-bit");
                }
            }
        }

        // Background raw-state JSON encoding produces byte-identical JSON to
        // synchronous CaptureState() across all four subsystems.
        {
            const auto rawProc = benchProcess.CaptureRawStateSnapshotWithoutMemory();
            Require(NativeA32Process::EncodeRawStateSnapshotWithoutMemory(*rawProc) ==
                        benchProcess.CaptureStateWithoutMemory(),
                    "raw Process snapshot JSON must match CaptureStateWithoutMemory");
            const auto rawHost = benchHost.CaptureRawStateSnapshot();
            Require(NativeA32CtrHostServices::EncodeRawStateSnapshot(*rawHost) ==
                        benchHost.CaptureState(),
                    "raw Host snapshot JSON must match CaptureState");
            const auto rawFrontend = benchFrontend.CaptureRawStateSnapshot();
            Require(Sm3dlNativePicaFrontend::EncodeRawStateSnapshot(*rawFrontend) ==
                        benchFrontend.CaptureState(),
                    "raw PICA frontend snapshot JSON must match CaptureState");
            const auto rawSub = benchSubmission.CaptureRawStateSnapshot(true);
            Require(Sm3dlNativePicaSubmissionQueue::EncodeRawStateSnapshot(*rawSub) ==
                        benchSubmission.CaptureState(true),
                    "raw PICA submission snapshot JSON must match CaptureState");
        }

        // Multi-slot HotSavestateCache keeps multiple auto-save Rewind snapshots
        // resident in RAM simultaneously so Rewind LoadState skips SD reads.
        {
            ClearHotSavestateCache();
            const auto multiDir = root / "rewind_ram_cache";
            std::filesystem::create_directories(multiDir / "saves", cleanupError);
            std::filesystem::create_directories(multiDir / "thumbs", cleanupError);
            auto multiLib = std::make_shared<SavestateLibrary>(
                multiDir / "prefs.json", multiDir / "saves", multiDir / "thumbs");
            std::vector<std::filesystem::path> savedPaths;
            NativeA32SavestateRuntimeState rt{};
            for (int i = 0; i < 4; ++i) {
                rt.FrameCount = static_cast<uint64_t>(4000 + i * 600);
                int ringIdx = -1;
                const auto p = multiLib->NextAutoSavePath(10, &ringIdx);
                AutoSavestateOptions opts{};
                opts.ReuseStagingBuffers = true;
                opts.OnWriteSucceededBackground = [multiLib, ringIdx]() {
                    multiLib->NoteAutoSaveWritten(ringIdx);
                };
                std::string err;
                const auto st = TrySaveNativeA32StateAutoAsync(
                    p, benchCompat, rt, benchProcess, benchHost, benchFrontend,
                    benchSubmission, benchDsp, opts, nullptr, &err);
                Require(st == AutoSavestateStatus::Started,
                        "multi-slot RAM cache auto-save must start: " + err);
                Require(JoinPendingAutoSavestate(&err),
                        "multi-slot RAM cache auto-save must succeed: " + err);
                (void)ConsumeAutoSavestateCompleted();
                savedPaths.push_back(p);
            }
            Require(HotSavestateCacheEntryCountForTest() >= 4U,
                    "HotSavestateCache keeps all 4 recent Rewind snapshots in RAM");
            for (const auto& p : savedPaths) {
                Require(HasHotSavestateCache(p),
                        "each recent Rewind snapshot must be a RAM cache hit");
            }
        }

        // Incremental dirty-page shadow-mirror auto-savestate tests:
        // proves 100% bit-for-bit identical RAM snapshots across incremental
        // 64-page seeding, writes during seeding, Fill, CopyGuestBytes,
        // DeferWrites + ResolveDeferredRead, two-stage pre-sync, back-to-back
        // saves, LoadState invalidation, off-Core-0 savedata pre-warming, and
        // bypassing PersistentParallelCopyPool when dirty bytes < 2 MiB.
        {
            ReleaseAutoSavestateResources();
            ResetAutoSavestateMetricsForTest();
            ClearHotSavestateCache();

            const auto shadowDir = root / "shadow_mirror";
            const auto shadowSaveDir = shadowDir / "savedata";
            std::filesystem::create_directories(shadowSaveDir, cleanupError);
            {
                std::ofstream out(shadowSaveDir / "slot0.bin", std::ios::binary);
                const std::string body = "shadow-mirror-savedata-v1";
                out.write(body.data(), static_cast<std::streamsize>(body.size()));
            }

            Sm3dlNativePicaFrontend shadowFrontend;
            NativeA32CtrHostConfig shadowHostCfg;
            shadowHostCfg.SaveDataDirectory = shadowSaveDir;
            shadowHostCfg.PicaFrontend = &shadowFrontend;
            NativeA32CtrHostServices shadowHost(shadowHostCfg);
            CtrSaveJournal* shadowJournal = shadowHost.SaveJournal();
            Require(shadowJournal != nullptr, "shadow test save journal missing");

            sm3dl::recomp::a32::Registry shadowRegistry;
            NativeA32Process shadowProc(shadowRegistry, shadowHost);
            std::vector<uint8_t> codeRegion(64U * 1024U, 0xE1U);
            codeRegion[0] = 0x11U;
            codeRegion.back() = 0x22U;
            constexpr uint32_t kMainBase = 0x08000000U;
            constexpr size_t kMainBytes = 4U << 20U; // 1024 pages
            constexpr uint32_t kTailBase = 0x14000000U;
            constexpr size_t kTailBytes = 256U * 1024U + 333U; // non-page-multiple tail
            Require(shadowProc.MapRegion({"text", 0x00100000U, codeRegion.size(),
                                          false, true, codeRegion}, &error),
                    "shadow text map failed: " + error);
            Require(shadowProc.MapRegion({"ram", kMainBase, kMainBytes,
                                          true, false, {}}, &error),
                    "shadow ram map failed: " + error);
            Require(shadowProc.MapRegion({"tail", kTailBase, kTailBytes,
                                          true, false, {}}, &error),
                    "shadow tail map failed: " + error);
            Require(shadowProc.CreatePrimaryThread(
                        {0x00100000U, 0x0FFF0000U, 0x4000U,
                         0x1FF80000U, 0x1000U, 0, 0U, 0x10U,
                         0x03C00000U},
                        &error),
                    "shadow primary thread failed: " + error);

            for (size_t p = 0U; p < 1024U; p += 11U) {
                Require(shadowProc.Memory().Write32(
                            kMainBase + static_cast<uint32_t>(p * 4096U + 12U),
                            0xA1000000U + static_cast<uint32_t>(p)),
                        "seed initial shadow ram");
            }
            Require(shadowProc.Memory().Write32(kTailBase + 4096U * 64U + 16U,
                                                0xFACEB00CU),
                    "seed non-page-aligned tail region");

            Sm3dlPicaPhysicalMemoryView shadowPhys(
                shadowProc.Memory(), {{0x20000000U, kMainBase, kMainBytes}});
            Sm3dlNativePicaSubmissionQueue shadowSubmission(shadowPhys, true);
            NativeA32DspHle shadowDsp({{0x20000000U, kMainBase, kMainBytes}});
            NativeA32SavestateCompatibility shadowCompat{};
            shadowCompat.CodeBinSha256 =
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
            shadowCompat.ProcessName = "shadow-mirror-test";

            // Off-Core-0 pre-warm of slabs + .text hash + savedata snapshot.
            const uint64_t saveGen = shadowHost.SaveDataMutationGeneration();
            WarmAutoSavestateStagingAsync(shadowProc, shadowSaveDir,
                                          shadowJournal, saveGen);
            std::string joinErr;
            Require(JoinPendingAutoSavestate(&joinErr), joinErr);

            CtrSaveDataSnapshotCache warmedSaveCache{};
            const uint64_t diskCountBeforeAdopt =
                CtrSaveDataSnapshotDiskCaptureCount();
            Require(TryAdoptWarmedAutoSavestateSaveData(
                        shadowSaveDir, shadowJournal, saveGen, &warmedSaveCache),
                    "off-Core-0 warmed savedata must be adopted without disk I/O");
            std::shared_ptr<const CtrSaveDataSnapshot> adoptedSnap;
            Require(CaptureCtrSaveDataSnapshotCached(
                        shadowSaveDir, shadowJournal, &warmedSaveCache,
                        &adoptedSnap, &error, saveGen) &&
                        adoptedSnap != nullptr && adoptedSnap->Present &&
                        CtrSaveDataSnapshotDiskCaptureCount() == diskCountBeforeAdopt,
                    "adopted warmed savedata must hit cache with 0 Core-0 disk reads");

            // Seed ShadowMirror incrementally in 64-page slices; inject writes
            // to already-seeded page 0, future page 700, and a deferred write
            // on page 10 mid-seeding.
            int seedTicks = 0;
            bool injectedMidSeed = false;
            while (!GetAutoSavestateMetrics().ShadowMirrorValid && seedTicks < 64) {
                TickAutoSavestateShadowMirror(shadowProc, /*inPreSyncWindow=*/false);
                ++seedTicks;
                if (!injectedMidSeed && seedTicks == 3) {
                    injectedMidSeed = true;
                    Require(shadowProc.Memory().Write32(kMainBase + 64U, 0x11223344U),
                            "write already-seeded page during incremental seed");
                    Require(shadowProc.Memory().Write32(kMainBase + 700U * 4096U + 8U,
                                                        0x55667788U),
                            "write unseeded page during incremental seed");
                    const std::array<std::pair<uint32_t, size_t>, 2> defRanges{
                        std::pair<uint32_t, size_t>{kMainBase + 10U * 4096U, 4096U},
                        std::pair<uint32_t, size_t>{kMainBase + 500U * 4096U, 4096U}};
                    Require(shadowProc.Memory().DeferWrites(
                                defRanges,
                                [kMainBase](uint32_t addr, std::span<uint8_t> out) {
                                    const uint32_t pageOff = addr & 0xFFFU;
                                    for (size_t i = 0U; i < out.size(); ++i) {
                                        out[i] = static_cast<uint8_t>(
                                            ((pageOff + i) * 7U + 3U) & 0xFFU);
                                    }
                                    return true;
                                }),
                            "defer writes on pages 10 and 500 during incremental seed");
                }
            }
            const auto afterSeedMetrics = GetAutoSavestateMetrics();
            Require(afterSeedMetrics.ShadowMirrorValid &&
                        afterSeedMetrics.ShadowSeedSlices > 1U,
                    "incremental shadow mirror must finish seeding across multiple slices");

            // Exercise Write32, Fill, CopyGuestBytes, and ResolveDeferredRead.
            Require(shadowProc.Memory().Fill(kMainBase + 40U * 4096U, 8192U, 0x5AU),
                    "Fill two pages");
            uint32_t copyFaultAddr = 0U;
            Require(shadowProc.Memory().CopyGuestBytes(
                        kMainBase + 80U * 4096U, kMainBase + 40U * 4096U,
                        4096U, /*allowOverlap=*/false, &copyFaultAddr),
                    "CopyGuestBytes one page");
            uint8_t resolvedByte = 0U;
            Require(shadowProc.Memory().Read8(kMainBase + 10U * 4096U + 5U, &resolvedByte) &&
                        resolvedByte == static_cast<uint8_t>((5U * 7U + 3U) & 0xFFU),
                    "ResolveDeferredRead on page 10");

            // Two-stage pre-sync sweeps dirty pages ahead of the trigger.
            for (int f = 0; f < 4; ++f) {
                TickAutoSavestateShadowMirror(shadowProc, /*inPreSyncWindow=*/true);
            }
            const auto afterPreSyncMetrics = GetAutoSavestateMetrics();
            Require(afterPreSyncMetrics.ShadowPreSyncSlices >= 4U &&
                        afterPreSyncMetrics.ShadowPreSyncPagesCopied > 0U,
                    "pre-sync sweep must advance shadow mirror before trigger");

            // Final 3 dirty pages written right before auto-save fires.
            Require(shadowProc.Memory().Write32(kMainBase + 5U * 4096U + 100U, 0xCAFEBABEU),
                    "final dirty page 5");
            Require(shadowProc.Memory().Write32(kMainBase + 900U * 4096U + 200U, 0xDEADC0DEU),
                    "final dirty page 900");
            Require(shadowProc.Memory().Write8(kTailBase + kTailBytes - 1U, 0x99U),
                    "final dirty tail byte");

            // Add another deferred write right before final capture to prove
            // materialization + dirty copy catches it bit-exact too.
            const std::array<std::pair<uint32_t, size_t>, 1> finalDefRange{
                std::pair<uint32_t, size_t>{kMainBase + 123U * 4096U, 2048U}};
            Require(shadowProc.Memory().DeferWrites(
                        finalDefRange, [](uint32_t, std::span<uint8_t> out) {
                            std::fill(out.begin(), out.end(), 0x7EU);
                            return true;
                        }),
                    "final deferred write before capture");

            NativeA32SavestateRuntimeState shadowRt{};
            shadowRt.FrameCount = 1234U;
            shadowRt.SharedSaveDataSnapshot = adoptedSnap;

            const auto autoShadowPath = shadowDir / "auto_shadow_1.sm3dlsav";
            const auto fullRefPath = shadowDir / "full_ref_1.sm3dlsav";
            AutoSavestateOptions shadowOpts{};
            shadowOpts.ReuseStagingBuffers = true;
            Require(TrySaveNativeA32StateAutoAsync(
                        autoShadowPath, shadowCompat, shadowRt, shadowProc,
                        shadowHost, shadowFrontend, shadowSubmission, shadowDsp,
                        shadowOpts, nullptr, &error) == AutoSavestateStatus::Started,
                    "incremental shadow auto-save #1 failed: " + error);
            Require(JoinPendingAutoSavestate(&joinErr), joinErr);
            (void)ConsumeAutoSavestateCompleted();

            const auto incMetrics1 = GetAutoSavestateMetrics();
            Require(incMetrics1.ShadowIncrementalCaptures == 1U &&
                        incMetrics1.ShadowFullFallbackCaptures == 0U &&
                        !incMetrics1.LastCaptureUsedParallelPool &&
                        incMetrics1.LastDirtyPagesCopied > 0U &&
                        incMetrics1.LastDirtyPagesCopied <= 16U &&
                        incMetrics1.LastDirtyBytesCopied < (size_t{2U} << 20U),
                    "auto-save #1 must use incremental shadow path and skip parallel pool");

            // Full synchronous reference capture of the exact same state.
            Require(SaveNativeA32StateFastStreaming(
                        fullRefPath, shadowCompat, shadowRt, shadowProc,
                        shadowHost, shadowFrontend, shadowSubmission, shadowDsp,
                        nullptr, &error),
                    "reference full savestate failed: " + error);

            // Capture expected RAM bytes before dirtying.
            std::vector<uint8_t> expectedMain(kMainBytes);
            std::vector<uint8_t> expectedTail(kTailBytes);
            {
                const auto mv = shadowProc.Memory().SynchronousReadView(kMainBase, kMainBytes);
                const auto tv = shadowProc.Memory().SynchronousReadView(kTailBase, kTailBytes);
                std::memcpy(expectedMain.data(), mv.data(), kMainBytes);
                std::memcpy(expectedTail.data(), tv.data(), kTailBytes);
            }

            // Back-to-back second incremental auto-save: dirty 20 pages, run
            // pre-sync to sweep them ahead of time, then dirty just 2 final
            // pages and verify final capture copies ONLY those 2 pages!
            for (uint32_t p = 200U; p < 220U; ++p) {
                Require(shadowProc.Memory().Write32(
                            kMainBase + p * 4096U + 16U, 0x44000000U + p),
                        "dirty 20 pages before pre-sync");
            }
            for (int f = 0; f < 4; ++f) {
                TickAutoSavestateShadowMirror(shadowProc, /*inPreSyncWindow=*/true);
            }
            Require(shadowProc.Memory().Write32(kMainBase + 2U * 4096U + 4U, 0x22222222U) &&
                        shadowProc.Memory().Write32(kMainBase + 50U * 4096U + 8U, 0x33333333U),
                    "dirty 2 pages after pre-sync for back-to-back auto-save #2");
            shadowRt.FrameCount = 1294U;
            const auto autoShadowPath2 = shadowDir / "auto_shadow_2.sm3dlsav";
            Require(TrySaveNativeA32StateAutoAsync(
                        autoShadowPath2, shadowCompat, shadowRt, shadowProc,
                        shadowHost, shadowFrontend, shadowSubmission, shadowDsp,
                        shadowOpts, nullptr, &error) == AutoSavestateStatus::Started,
                    "incremental shadow auto-save #2 failed: " + error);
            Require(JoinPendingAutoSavestate(&joinErr), joinErr);
            (void)ConsumeAutoSavestateCompleted();
            const auto incMetrics2 = GetAutoSavestateMetrics();
            Require(incMetrics2.ShadowIncrementalCaptures == 2U &&
                        incMetrics2.ShadowFullFallbackCaptures == 0U &&
                        !incMetrics2.LastCaptureUsedParallelPool &&
                        incMetrics2.LastDirtyPagesCopied == 2U,
                    "back-to-back auto-save #2 must copy exactly 2 dirty pages without parallel pool");

            // Scrub RAM completely, load autoShadowPath, verify 100% bit-exact RAM
            // against fullRefPath AND verify LoadNativeA32State invalidated ShadowMirror!
            Require(shadowProc.Memory().Fill(kMainBase, kMainBytes, 0xEEU) &&
                        shadowProc.Memory().Fill(kTailBase, kTailBytes, 0xEEU),
                    "scrub ram before shadow load check");
            NativeA32SavestateRuntimeState loadedShadowRt{};
            Require(LoadNativeA32State(
                        autoShadowPath, shadowCompat, loadedShadowRt, shadowProc,
                        shadowHost, shadowFrontend, shadowSubmission, shadowDsp,
                        nullptr, &error),
                    "load incremental shadow auto-save #1 failed: " + error);
            Require(!GetAutoSavestateMetrics().ShadowMirrorValid,
                    "LoadNativeA32State must invalidate incremental shadow mirror");
            {
                const auto mv = shadowProc.Memory().SynchronousReadView(kMainBase, kMainBytes);
                const auto tv = shadowProc.Memory().SynchronousReadView(kTailBase, kTailBytes);
                Require(std::memcmp(mv.data(), expectedMain.data(), kMainBytes) == 0 &&
                            std::memcmp(tv.data(), expectedTail.data(), kTailBytes) == 0,
                        "incremental shadow auto-save RAM must be 100% bit-exact with reference");
            }

            // Immediately after LoadState (without re-seeding), auto-save falls
            // back cleanly to full copy, re-seeds ShadowMirror, and the next save
            // is immediately incremental again!
            Require(shadowProc.Memory().Write32(kMainBase + 7U * 4096U + 16U, 0x77777777U),
                    "write post-load page 7");
            const auto postLoadPath = shadowDir / "auto_post_load.sm3dlsav";
            Require(TrySaveNativeA32StateAutoAsync(
                        postLoadPath, shadowCompat, shadowRt, shadowProc,
                        shadowHost, shadowFrontend, shadowSubmission, shadowDsp,
                        shadowOpts, nullptr, &error) == AutoSavestateStatus::Started,
                    "post-load fallback auto-save failed: " + error);
            Require(JoinPendingAutoSavestate(&joinErr), joinErr);
            (void)ConsumeAutoSavestateCompleted();
            const auto postLoadMetrics = GetAutoSavestateMetrics();
            Require(postLoadMetrics.ShadowFullFallbackCaptures == 1U &&
                        postLoadMetrics.ShadowMirrorValid,
                    "post-load save must fall back once and re-validate shadow mirror");

            Require(shadowProc.Memory().Write32(kMainBase + 9U * 4096U + 32U, 0x99999999U),
                    "write single page after fallback re-seed");
            const auto postFallbackPath = shadowDir / "auto_post_fallback.sm3dlsav";
            Require(TrySaveNativeA32StateAutoAsync(
                        postFallbackPath, shadowCompat, shadowRt, shadowProc,
                        shadowHost, shadowFrontend, shadowSubmission, shadowDsp,
                        shadowOpts, nullptr, &error) == AutoSavestateStatus::Started,
                    "post-fallback incremental auto-save failed: " + error);
            Require(JoinPendingAutoSavestate(&joinErr), joinErr);
            (void)ConsumeAutoSavestateCompleted();
            const auto postFallbackMetrics = GetAutoSavestateMetrics();
            Require(postFallbackMetrics.ShadowIncrementalCaptures == 3U &&
                        postFallbackMetrics.LastDirtyPagesCopied == 1U &&
                        !postFallbackMetrics.LastCaptureUsedParallelPool,
                    "save after fallback re-seed must immediately be 1-page incremental");

            // Scheduler RemainingGameplaySeconds enters the 1.5 s pre-sync window cleanly.
            AutoSavestateScheduler remSched;
            AutoSavestateGateSignals remSig{};
            remSig.IntervalSeconds = 10;
            remSig.PicaQuiescent = true;
            Require(remSched.RemainingGameplaySeconds(remSig) == 10.0,
                    "initial RemainingGameplaySeconds must equal interval");
            for (int f = 0; f < 540; ++f) {
                (void)remSched.Tick(1.0 / 60.0, remSig);
            }
            const double rem = remSched.RemainingGameplaySeconds(remSig);
            Require(rem > 0.5 && rem <= 1.5,
                    "RemainingGameplaySeconds at 9s/10s must be inside 1.5s pre-sync window");

            // Copy-on-Write 4 KiB page rollback journal + direct 5-subsystem
            // in-place RestoreRawStateSnapshot verification & microbenchmark.
            {
                auto& rbMem = shadowProc.Memory();
                // Map a read-only shared-memory-style page to verify WriteHostBytes rollback too.
                constexpr uint32_t kRoSharedBase = 0x10000000U;
                NativeA32MemoryRegionConfig roCfg{};
                roCfg.Name = "ro_shared";
                roCfg.BaseAddress = kRoSharedBase;
                roCfg.Size = 4096U;
                roCfg.Writable = false;
                roCfg.Executable = false;
                std::vector<uint8_t> roInit(4096U, 0x33U);
                roCfg.InitialBytes = roInit;
                Require(rbMem.MapRegion(roCfg, &error), "map ro_shared: " + error);

                // Register one GPU-tracked page to verify WriteGen invalidation on rollback.
                const uint32_t kGpuTrackedAddr = kMainBase + 20U * 4096U;
                Require(rbMem.RegisterGpuPages(kGpuTrackedAddr, 4096U),
                        "register GPU-tracked page for rollback test");
                const uint32_t kUntouchedAddr = kMainBase + 21U * 4096U;
                Require(rbMem.Write32(kUntouchedAddr, 0xCAFEBABEU),
                        "seed untouched page");
                const uint64_t untouchedGenBefore =
                    rbMem.GuestPageWriteGeneration(kUntouchedAddr >> 12U);

                const uint64_t fpBefore = rbMem.ContentFingerprint();
                const auto pSnap = shadowProc.CaptureRawStateSnapshotWithoutMemory();
                const auto hSnap = shadowHost.CaptureRawStateSnapshot();
                const auto fSnap = shadowFrontend.CaptureRawStateSnapshot();
                const auto qSnap = shadowSubmission.CaptureRawStateSnapshot(false);
                const auto dSnap = shadowDsp.CaptureRawStateSnapshot();
                const std::string procJsonBefore = shadowProc.CaptureStateWithoutMemory().dump();
                const std::string hostJsonBefore = shadowHost.CaptureState().dump();
                const std::string feJsonBefore = shadowFrontend.CaptureState().dump();

                const uint64_t gpuCertBefore = rbMem.GpuRegisteredPagesWriteGen();
                Require(rbMem.BeginRollbackCheckpoint(2048U),
                        "BeginRollbackCheckpoint must succeed");

                // Exercise EVERY write path during speculation:
                // 1) WriteFast (32-bit typed store)
                Require(rbMem.WriteFast<uint32_t>(kMainBase + 4U, 0xDEADBEEFU),
                        "WriteFast during rollback");
                // 2) Second write to same page must use restored fast write pointer!
                Require(rbMem.SpanOnFastWritePage(kMainBase + 4U, 4U),
                        "page must untrap to native fast-write speed after first CoW copy");
                Require(rbMem.WriteFast<uint32_t>(kMainBase + 8U, 0x11223344U),
                        "second WriteFast on untrapped page");
                // 3) WriteWordsFast (STM)
                const uint32_t words[4] = {1U, 2U, 3U, 4U};
                Require(rbMem.WriteFast<uint32_t>(kMainBase + 2U * 4096U, 0x55AA55AAU) &&
                            rbMem.WriteWordsFast(kMainBase + 2U * 4096U + 16U, words, 4U),
                        "WriteWordsFast during rollback");
                // 4) WriteBytes & Fill & CopyGuestBytes & SynchronousWriteView
                const std::array<uint8_t, 8> patchBytes{9, 8, 7, 6, 5, 4, 3, 2};
                Require(rbMem.WriteBytes(kMainBase + 3U * 4096U, patchBytes),
                        "WriteBytes during rollback");
                Require(rbMem.Fill(kMainBase + 4U * 4096U, 256U, 0xA5U),
                        "Fill during rollback");
                Require(rbMem.CopyGuestBytes(kMainBase + 5U * 4096U, kMainBase + 4U * 4096U, 512U, false),
                        "CopyGuestBytes during rollback");
                {
                    auto view = rbMem.SynchronousWriteView(kMainBase + 6U * 4096U, 64U);
                    Require(view.size() == 64U, "SynchronousWriteView during rollback");
                    std::memset(view.data(), 0xEE, view.size());
                    rbMem.CommitSynchronousWrite(kMainBase + 6U * 4096U, 64U);
                }
                // 5) WriteHostBytes on read-only shared memory page!
                Require(rbMem.WriteHost<uint32_t>(kRoSharedBase + 16U, 0xFEEDFACEU),
                        "WriteHost on ro_shared during rollback");
                // 6) Write to GPU-tracked page!
                Require(rbMem.Write32(kGpuTrackedAddr + 32U, 0x13579BDFU),
                        "write GPU-tracked page during rollback");
                // 7) Mutate process & PICA frontend state!
                shadowProc.PrimaryThreadState().r[0] ^= 0x12345678U;
                const uint64_t fpSpec = rbMem.ContentFingerprint();
                Require(fpSpec != fpBefore, "speculative mutations must change fingerprint");
                const uint64_t gpuCertDuringSpec = rbMem.GpuRegisteredPagesWriteGen();

                // Roll back everything!
                Require(rbMem.RollbackToCheckpoint(), "RollbackToCheckpoint must succeed");
                Require(shadowProc.RestoreRawStateSnapshotWithoutMemory(*pSnap),
                        "Process RestoreRawStateSnapshotWithoutMemory");
                Require(shadowHost.RestoreRawStateSnapshot(*hSnap, shadowProc),
                        "Host RestoreRawStateSnapshot");
                Require(shadowFrontend.RestoreRawStateSnapshot(*fSnap),
                        "PicaFrontend RestoreRawStateSnapshot");
                Require(shadowSubmission.RestoreRawStateSnapshot(*qSnap),
                        "PicaSubmission RestoreRawStateSnapshot");
                Require(shadowDsp.RestoreRawStateSnapshot(*dSnap),
                        "DspHle RestoreRawStateSnapshot");

                Require(rbMem.ContentFingerprint() == fpBefore,
                        "bit-exact memory fingerprint after CoW rollback (incl. ro_shared!)");
                {
                    auto procJsonAfter = shadowProc.CaptureStateWithoutMemory();
                    auto procJsonExp = nlohmann::json::parse(procJsonBefore);
                    // Memory certificate write_generation advances monotonically on rollback
                    // to invalidate any GPU/PICA caches pointing at rolled-back pages.
                    Require(procJsonAfter.at("memory").at("write_generation").get<uint64_t>() >
                                procJsonExp.at("memory").at("write_generation").get<uint64_t>(),
                            "rollback must monotonically advance memory write_generation");
                    procJsonAfter["memory"]["write_generation"] =
                        procJsonExp["memory"]["write_generation"];
                    Require(procJsonAfter.dump() == procJsonExp.dump(),
                            "bit-exact Process state after direct RestoreRawStateSnapshot");
                }
                Require(shadowHost.CaptureState().dump() == hostJsonBefore,
                        "bit-exact CtrHostServices state after direct RestoreRawStateSnapshot");
                Require(shadowFrontend.CaptureState().dump() == feJsonBefore,
                        "bit-exact PicaFrontend state after direct RestoreRawStateSnapshot");
                // Untouched page keeps its exact WriteGeneration (cache hot!);
                // rolled-back GPU-tracked page strictly advances WriteGen!
                Require(rbMem.GuestPageWriteGeneration(kUntouchedAddr >> 12U) == untouchedGenBefore,
                        "untouched page must preserve exact WriteGeneration");
                Require(rbMem.GpuRegisteredPagesWriteGen() > gpuCertDuringSpec &&
                            rbMem.GpuRegisteredPagesWriteGen() > gpuCertBefore,
                        "rollback must monotonically advance GpuRegisteredPagesWriteGen");

                // Commit test: mutations persist and fast-write pointers are restored.
                Require(rbMem.BeginRollbackCheckpoint(2048U), "BeginRollbackCheckpoint for commit");
                Require(rbMem.Write32(kMainBase + 12U, 0x42424242U), "write before commit");
                rbMem.CommitRollbackCheckpoint();
                uint32_t committedVal = 0U;
                Require(rbMem.Read32(kMainBase + 12U, &committedVal) && committedVal == 0x42424242U,
                        "CommitRollbackCheckpoint must retain written bytes");
                Require(rbMem.SpanOnFastWritePage(kUntouchedAddr, 4U),
                        "CommitRollbackCheckpoint must restore fast-write pointers on untouched pages");

                // Overflow test: exceeding maxPages aborts cleanly.
                Require(rbMem.BeginRollbackCheckpoint(2U), "BeginRollbackCheckpoint small cap");
                Require(rbMem.Write32(kMainBase + 0U * 4096U, 1U) &&
                            rbMem.Write32(kMainBase + 1U * 4096U, 2U) &&
                            rbMem.Write32(kMainBase + 2U * 4096U, 3U),
                        "writes past maxPages still complete without guest fault");
                Require(rbMem.RollbackCheckpointAborted(),
                        "exceeding maxPages must mark rollback checkpoint aborted");
                Require(!rbMem.RollbackToCheckpoint(),
                        "RollbackToCheckpoint must return false after overflow abort");
                Require(rbMem.FlatReadTableConsistent(),
                        "FlatReadTableConsistent after overflow abort");

                // Deferred-write CoW rollback & commit tests (lazy GPU raw-copy pattern):
                // 1) Pre-existing deferred write must stay trapped across Commit and
                //    must NOT be materialized by CaptureRawStateSnapshotWithoutMemory!
                {
                    constexpr uint32_t kDefBase = kMainBase + 0x100000U;
                    constexpr uint32_t kSpecDefBase = kMainBase + 0x104000U;
                    uint32_t preResolveCalls = 0U;
                    Require(rbMem.Write32(kDefBase, 0x11111111U) &&
                                rbMem.Write32(kSpecDefBase, 0x22222222U),
                            "seed deferred test pages");
                    Require(rbMem.DeferWrites(
                                std::array<std::pair<uint32_t, size_t>, 1>{{{kDefBase, 4096U}}},
                                [&](uint32_t, std::span<uint8_t> dst) {
                                    ++preResolveCalls;
                                    std::memset(dst.data(), 0x77, dst.size());
                                    return true;
                                }),
                            "arm pre-existing deferred write");
                    Require(rbMem.BeginRollbackCheckpoint(2048U), "begin with deferred write");
                    const auto snapWithDef = shadowProc.CaptureRawStateSnapshotWithoutMemory(true);
                    Require(snapWithDef != nullptr && preResolveCalls == 0U &&
                                rbMem.HasDeferredWrites(),
                            "CaptureRawStateSnapshotWithoutMemory(forRollback=true) must not materialize deferred writes");
                    // Arm a speculative deferred write AND trigger resolution of the pre-existing one.
                    Require(rbMem.DeferWrites(
                                std::array<std::pair<uint32_t, size_t>, 1>{{{kSpecDefBase, 4096U}}},
                                [](uint32_t, std::span<uint8_t> dst) {
                                    std::memset(dst.data(), 0x88, dst.size());
                                    return true;
                                }),
                            "arm speculative deferred write");
                    uint32_t resolvedVal = 0U;
                    Require(rbMem.Read32(kDefBase, &resolvedVal) &&
                                resolvedVal == 0x77777777U && preResolveCalls == 1U,
                            "speculative read resolves pre-existing deferred write");
                    // Rollback must restore pre-existing deferred write trap AND remove speculative deferred write!
                    Require(rbMem.RollbackToCheckpoint() &&
                                rbMem.FlatReadTableConsistent() &&
                                rbMem.HasDeferredWrites(),
                            "rollback restores deferred traps cleanly");
                    uint32_t specPageVal = 0U;
                    Require(rbMem.Read32(kSpecDefBase, &specPageVal) &&
                                specPageVal == 0x22222222U &&
                                rbMem.SpanOnFastWritePage(kSpecDefBase, 4U),
                            "speculative deferred page must untrap and retain original bytes");
                    // Commit must keep pre-existing deferred write trapped (not cleared!).
                    Require(rbMem.BeginRollbackCheckpoint(2048U), "begin commit deferred");
                    rbMem.CommitRollbackCheckpoint();
                    Require(rbMem.FlatReadTableConsistent() && rbMem.HasDeferredWrites(),
                            "commit preserves pre-existing deferred write traps");
                    // Reading kDefBase now must invoke the pre-existing deferred reader again!
                    uint32_t postRollbackResolved = 0U;
                    Require(rbMem.Read32(kDefBase, &postRollbackResolved) &&
                                postRollbackResolved == 0x77777777U &&
                                preResolveCalls == 2U &&
                                rbMem.HasDeferredWrites() &&
                                rbMem.MaterializeDeferredWrites() &&
                                !rbMem.HasDeferredWrites() &&
                                rbMem.FlatReadTableConsistent(),
                            "pre-existing deferred write still resolves lazily after rollback + commit");
                }

                // Microbenchmark: 600 dirty pages (typical 30 Hz step) + 5-subsystem restore
                // on the 64 MiB region (16,384 writable pages) already mapped at kMainBase.
                constexpr size_t kBenchPages = 600U;
                // Warm arena once.
                Require(rbMem.BeginRollbackCheckpoint(2048U), "warm begin");
                rbMem.CommitRollbackCheckpoint();

                const auto tBegin0 = std::chrono::steady_clock::now();
                Require(rbMem.BeginRollbackCheckpoint(2048U), "bench begin");
                const auto pB = shadowProc.CaptureRawStateSnapshotWithoutMemory();
                const auto hB = shadowHost.CaptureRawStateSnapshot();
                const auto fB = shadowFrontend.CaptureRawStateSnapshot();
                const auto qB = shadowSubmission.CaptureRawStateSnapshot(false);
                const auto dB = shadowDsp.CaptureRawStateSnapshot();
                const auto tBegin1 = std::chrono::steady_clock::now();
                for (size_t i = 0U; i < kBenchPages; ++i) {
                    Require(rbMem.WriteFast<uint32_t>(
                        kMainBase + static_cast<uint32_t>(i * 4096U),
                        static_cast<uint32_t>(0xA0000000U + i)), "bench dirty write");
                }
                const auto tDirty1 = std::chrono::steady_clock::now();
                Require(rbMem.RollbackToCheckpoint(), "bench rollback");
                Require(shadowProc.RestoreRawStateSnapshotWithoutMemory(*pB) &&
                            shadowHost.RestoreRawStateSnapshot(*hB, shadowProc) &&
                            shadowFrontend.RestoreRawStateSnapshot(*fB) &&
                            shadowSubmission.RestoreRawStateSnapshot(*qB) &&
                            shadowDsp.RestoreRawStateSnapshot(*dB),
                        "bench 5-subsystem restore");
                const auto tRb1 = std::chrono::steady_clock::now();
                // Also benchmark O(dirty) CommitAndRearm path (persistent speculation)!
                Require(rbMem.BeginRollbackCheckpoint(2048U), "bench commit begin");
                for (size_t i = 0U; i < kBenchPages; ++i) {
                    Require(rbMem.WriteFast<uint32_t>(
                        kMainBase + static_cast<uint32_t>(i * 4096U),
                        static_cast<uint32_t>(0xB0000000U + i)), "bench commit write");
                }
                const auto tRearm0 = std::chrono::steady_clock::now();
                Require(rbMem.CommitAndRearmRollbackCheckpoint(), "bench commit+rearm");
                const auto tRearm1 = std::chrono::steady_clock::now();
                // Verify re-armed pages still CoW-trap on next write!
                Require(rbMem.WriteFast<uint32_t>(kMainBase, 0xCCCCCCCCU), "post-rearm write");
                Require(rbMem.CanRollback() && rbMem.RollbackToCheckpoint(), "post-rearm rollback");
                uint32_t postRearmVal = 0U;
                Require(rbMem.Read32(kMainBase, &postRearmVal) && postRearmVal == 0xB0000000U,
                        "CommitAndRearm must preserve committed bytes and re-trap dirty pages");
                const auto tCom0 = std::chrono::steady_clock::now();
                Require(rbMem.BeginRollbackCheckpoint(2048U), "bench full commit begin");
                rbMem.CommitRollbackCheckpoint();
                const auto tCom1 = std::chrono::steady_clock::now();
                const auto us = [](auto a, auto b) {
                    return std::chrono::duration<double, std::micro>(b - a).count();
                };
                std::cout << "  [bench] CoW(64MiB,600p): begin+5snap="
                          << us(tBegin0, tBegin1) << "us cow_trap_600p="
                          << us(tBegin1, tDirty1) << "us rollback+5restore="
                          << us(tDirty1, tRb1) << "us commit_rearm_O_dirty="
                          << us(tRearm0, tRearm1) << "us full_begin+commit="
                          << us(tCom0, tCom1) << "us\n";
            }
        }

        ReleaseAutoSavestateResources();
    }

    std::filesystem::remove_all(root, cleanupError);
    std::cout << "sm3dl_native_a32_savestate_tests: ok\n";
    return 0;
}
