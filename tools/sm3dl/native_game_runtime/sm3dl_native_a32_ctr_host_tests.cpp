#include "ctr_aes_ccm.h"
#include "ctr_frame_boundary.h"
#include "ctr_title_profile.h"
#include "ctr_library_natives.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_ctr_host_internal.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "audio_core/hle/shared_memory.h"
#include "sm3dl_native_a32_guest_state_dump.h"
#include "sm3dl_native_hid_edge_capture.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_gx_worker.h"
#include "starboard_title_hooks.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

using namespace Sm3dlNativeGame;

// The host services' side of the GX worker, with the worker replaced by a
// list: what is queued, what the game thread still does itself, and when.
class FakePicaAsync final : public NativeA32CtrPicaAsync {
  public:
    [[nodiscard]] bool Accepts() const noexcept override { return Accept && Hold == 0U; }
    void Submit(NativePicaGxJob job) override { Jobs.push_back(std::move(job)); }
    void WaitIdle() override { ++WaitIdleCalls; }
    [[nodiscard]] bool Busy() const noexcept override { return false; }
    [[nodiscard]] bool FinishedPending() const noexcept override { return !Finished.empty(); }
    void HoldForRefreshes(uint32_t refreshes) noexcept override { Hold = refreshes; }
    void TakeFinished(std::vector<NativePicaGxFinishedJob>& out) override {
        for (auto& finished : Finished) out.push_back(std::move(finished));
        Finished.clear();
    }
    // The worker has run the oldest queued request.
    void FinishOldest(bool deferredToGpu = false) {
        NativePicaGxFinishedJob finished;
        finished.Packet = Jobs.front().Packet;
        finished.CpuFillDone = Jobs.front().CpuFillDone;
        finished.Submitted = true;
        finished.Result.MemoryFillDeferredToGpu = deferredToGpu;
        Finished.push_back(std::move(finished));
        Jobs.erase(Jobs.begin());
    }
    bool Accept = false;
    std::vector<NativePicaGxJob> Jobs;
    std::vector<NativePicaGxFinishedJob> Finished;
    unsigned WaitIdleCalls = 0;
    uint32_t Hold = 0;
};
using sm3dl::recomp::a32::GuestState;

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "sm3dl_native_a32_ctr_host_tests: " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) {
        Fail(message);
    }
}

// What `run` prints to stderr (the first-boot log lines a porter reads);
// empty where stderr cannot be redirected.
template <typename Run>
std::string CaptureStderr(Run&& run) {
#if defined(_WIN32)
    run();
    return {};
#else
    std::fflush(stderr);
    FILE* file = std::tmpfile();
    const int saved = file != nullptr ? dup(fileno(stderr)) : -1;
    if (saved < 0) {
        if (file != nullptr) std::fclose(file);
        run();
        return {};
    }
    dup2(fileno(file), fileno(stderr));
    run();
    std::fflush(stderr);
    dup2(saved, fileno(stderr));
    close(saved);
    std::string text;
    std::rewind(file);
    char buffer[512];
    for (size_t read = 0; (read = std::fread(buffer, 1, sizeof(buffer), file)) > 0;) {
        text.append(buffer, read);
    }
    std::fclose(file);
    return text;
#endif
}

NativeA32CtrHostConfig MakeConfig() {
    NativeA32CtrHostConfig config;
    config.ResourceLimitValues = {
        0x18, 0x04000000, 0x20, 0x20, 0x20,
        0x08, 0x08,       0x10, 0x02, 0,
    };
    config.ResourceCurrentValues[1] = 0x1000;
    config.ResourceCurrentValues[2] = 1;
    config.LinearHeapBaseAddress = 0x14000000;
    config.LinearHeapSize = 0x04000000;
    config.HeapBaseAddress = 0x08000000;
    config.HeapSize = 0x08000000;
    config.HeadphonesConnected = true;
    config.SoundOutputMode = 2;
    config.SystemLanguage = 4;
    config.SystemRegion = 2;
    return config;
}

void PushSvcEvent(detail::NativeA32CtrSvcEventHistory& history,
                  uint32_t immediate, uint32_t threadId, std::string name,
                  uint32_t eventDetail) {
    NativeA32CtrSvcEvent event;
    event.Immediate = immediate;
    event.Pc = eventDetail * 4U;
    event.ThreadId = threadId;
    event.Handled = true;
    event.Name = std::move(name);
    event.Detail = eventDetail;
    history.push_back(std::move(event));
}

void TestBoundedSvcEventHistory() {
    detail::NativeA32CtrSvcEventHistory history(false, true, 3U);
    constexpr std::string_view filesystemName =
        "SendSyncRequest:fs:USER:OpenFile";
    constexpr std::string_view ipcName = "SendSyncRequest:hid:USER";
    constexpr std::string_view romFsReadName =
        "SendSyncRequest:file:romfs:Read";
    constexpr std::string_view flushName =
        "SendSyncRequest:gsp::Gpu:FlushDataCache";

    for (uint32_t index = 0U; index < 80U; ++index) {
        PushSvcEvent(history, 0x32U, 0U, std::string(filesystemName), index);
    }
    for (uint32_t index = 0U; index < 150U; ++index) {
        PushSvcEvent(history, 0x32U, 0U, std::string(ipcName), 1000U + index);
    }
    for (uint32_t index = 0U; index < 5U; ++index) {
        PushSvcEvent(history, 0x32U, 0U, std::string(romFsReadName),
                     4000U + index);
        PushSvcEvent(history, 0x32U, 0U, std::string(flushName),
                     5000U + index);
    }
    PushSvcEvent(history, 0x28U, 1U, "thread-one-last", 3001U);
    PushSvcEvent(history, 0x28U, 2U, "thread-two-last", 3002U);
    for (uint32_t index = 0U; index < 40U; ++index) {
        PushSvcEvent(history, 0x28U, 0U, "GetSystemTick", 2000U + index);
    }

    Require(history.TotalEventCount() == 282U,
            "bounded SVC history lost the exact total event count");
    Require(!history.RetainsFullHistory(),
            "bounded SVC history unexpectedly retained the full trace");
    const auto& events = history.Events();
    constexpr size_t maximumBoundedEvents =
        detail::NativeA32CtrSvcEventHistory::RecentEventCapacity +
        detail::NativeA32CtrSvcEventHistory::FilesystemEventCapacity +
        detail::NativeA32CtrSvcEventHistory::IpcEventCapacity + 3U;
    Require(events.size() <= maximumBoundedEvents,
            "bounded SVC history exceeded its diagnostic capacity");
    Require(events.size() >=
                detail::NativeA32CtrSvcEventHistory::RecentEventCapacity,
            "bounded SVC history omitted recent events");

    const size_t recentStart =
        events.size() -
        detail::NativeA32CtrSvcEventHistory::RecentEventCapacity;
    for (size_t index = 0U;
         index < detail::NativeA32CtrSvcEventHistory::RecentEventCapacity;
         ++index) {
        Require(events[recentStart + index].Detail == 2008U + index,
                "bounded SVC history changed the recent-32 summary");
    }

    std::vector<uint32_t> filesystemDetails;
    std::vector<uint32_t> ipcDetails;
    std::map<uint32_t, uint32_t> lastDetailByThread;
    const auto isFilesystemEvent = [](const NativeA32CtrSvcEvent& event) {
        return event.Name.find("fs:USER") != std::string::npos ||
               event.Name.find("file:romfs") != std::string::npos ||
               event.Name.find("file:savedata") != std::string::npos;
    };
    const auto isIpcSummaryEvent = [](const NativeA32CtrSvcEvent& event) {
        return event.Immediate == 0x32U &&
               event.Name.find("file:romfs:Read") == std::string::npos &&
               event.Name.find("gsp::Gpu:FlushDataCache") ==
                   std::string::npos;
    };
    size_t firstFilesystemEvent = 0U;
    size_t filesystemEventCount = 0U;
    size_t firstIpcEvent = 0U;
    size_t ipcEventCount = 0U;
    for (size_t index = events.size(); index > 0U; --index) {
        const auto& event = events[index - 1U];
        if (filesystemEventCount < 64U && isFilesystemEvent(event)) {
            firstFilesystemEvent = index - 1U;
            ++filesystemEventCount;
        }
        if (ipcEventCount < 128U && isIpcSummaryEvent(event)) {
            firstIpcEvent = index - 1U;
            ++ipcEventCount;
        }
        if (filesystemEventCount == 64U && ipcEventCount == 128U) {
            break;
        }
    }
    for (size_t index = firstFilesystemEvent; index < events.size(); ++index) {
        if (isFilesystemEvent(events[index])) {
            filesystemDetails.push_back(events[index].Detail);
        }
    }
    for (size_t index = firstIpcEvent; index < events.size(); ++index) {
        if (isIpcSummaryEvent(events[index])) {
            ipcDetails.push_back(events[index].Detail);
        }
    }
    for (const auto& event : events) {
        lastDetailByThread[event.ThreadId] = event.Detail;
    }
    Require(filesystemDetails.size() == 64U,
            "bounded SVC history changed the filesystem-64 count");
    for (size_t index = 0U; index < 59U; ++index) {
        Require(filesystemDetails[index] == 21U + index,
                "bounded SVC history changed filesystem event ordering");
    }
    for (size_t index = 0U; index < 5U; ++index) {
        Require(filesystemDetails[59U + index] == 4000U + index,
                "bounded SVC history omitted recent RomFS reads");
    }
    Require(ipcDetails.size() == 128U,
            "bounded SVC history changed the filtered IPC-128 count");
    for (size_t index = 0U; index < ipcDetails.size(); ++index) {
        Require(ipcDetails[index] == 1022U + index,
                "bounded SVC history changed filtered IPC ordering");
    }
    Require(lastDetailByThread.size() == 3U &&
                lastDetailByThread[0U] == 2039U &&
                lastDetailByThread[1U] == 3001U &&
                lastDetailByThread[2U] == 3002U,
            "bounded SVC history changed the last event per thread");

    const auto& ipcCounts = history.IpcNameCounts();
    Require(ipcCounts.size() == 4U &&
                ipcCounts.at(std::string(filesystemName)) == 80U &&
                ipcCounts.at(std::string(ipcName)) == 150U &&
                ipcCounts.at(std::string(romFsReadName)) == 5U &&
                ipcCounts.at(std::string(flushName)) == 5U,
            "bounded SVC history changed exact profiling counters");

    detail::NativeA32CtrSvcEventHistory fullHistory(true, false, 1U);
    for (uint32_t index = 0U; index < 300U; ++index) {
        PushSvcEvent(fullHistory, 0x28U, 0U, "GetSystemTick", index);
    }
    const auto& fullEvents = fullHistory.Events();
    Require(fullHistory.RetainsFullHistory() &&
                fullHistory.TotalEventCount() == 300U &&
                fullEvents.size() == 300U && fullEvents.front().Detail == 0U &&
                fullEvents.back().Detail == 299U,
            "full SVC history opt-in did not retain the complete trace");
}

} // namespace

void TestGuestAccessWatch() {
    // Diagnostic watch: watched pages lose their fast entry so typed accesses
    // take the checked path. Values must be identical, only visibility changes.
    NativeA32Memory memory;
    std::string error;
    Require(memory.MapRegion(
                {"watch", 0x1C000000, 0x8000, true, false, {}}, &error),
            error);
    constexpr uint32_t watchedAddress = 0x1C001000;
    constexpr uint32_t outsideAddress = 0x1C006000;
    const std::array<uint8_t, 4> initial{0x78, 0x56, 0x34, 0x12};
    const std::array<uint8_t, 4> replacement{0xEF, 0xBE, 0xAD, 0xDE};
    Require(memory.WriteBytes(watchedAddress, initial), "seed watched bytes");
    Require(memory.WriteBytes(outsideAddress, initial), "seed outside bytes");

    uint32_t value = 0;
    Require(memory.ReadFast<uint32_t>(watchedAddress, &value) &&
                value == 0x12345678U,
            "fast read before watching");
    Require(memory.WatchCounters().TypedReads == 0U,
            "unwatched memory must not be counted");

    const std::array<std::pair<uint32_t, uint32_t>, 1> ranges{
        {{watchedAddress, watchedAddress + 0x100U}}};
    memory.SetRangeWatch(ranges);
    Require(memory.RangeWatchActive() && memory.WatchedRangeCount() == 1U,
            "watch must be active after SetRangeWatch");

    value = 0;
    Require(memory.ReadFast<uint32_t>(watchedAddress, &value) &&
                value == 0x12345678U,
            "watched typed read must return the same bytes");
    Require(memory.WatchCounters().TypedReads == 1U &&
                memory.WatchCounters().FirstReadAddress == watchedAddress &&
                memory.WatchCounters().FirstReadSize == 4U,
            "watched typed read must be counted once with its identity");

    Require(memory.ReadFast<uint32_t>(outsideAddress, &value) &&
                value == 0x12345678U,
            "read outside the watch still works");
    Require(memory.WatchCounters().TypedReads == 1U,
            "read outside the watch must not be counted");

    Require(memory.WriteFast<uint32_t>(watchedAddress, 0xDEADBEEFU),
            "watched typed write");
    Require(memory.WatchCounters().TypedWrites == 1U,
            "watched typed write must be counted");
    Require(memory.ReadFast<uint32_t>(watchedAddress, &value) &&
                value == 0xDEADBEEFU,
            "watched typed write must land");

    std::array<uint8_t, 4> bytes{};
    Require(memory.ReadBytes(watchedAddress, bytes) &&
                bytes == replacement,
            "watched byte read must return the bytes just written");
    Require(memory.WatchCounters().ByteReads == 1U,
            "watched byte read must be counted");
    Require(memory.GetReadPointer(watchedAddress, 4U) != nullptr &&
                memory.WatchCounters().PointerReads == 1U,
            "handing out a live pointer must be recorded");

    memory.SetRangeWatchSuppressed(true);
    Require(memory.WriteBytes(watchedAddress, initial), "suppressed byte write");
    Require(memory.WatchCounters().ByteWrites == 0U,
            "suppressed byte write must not be counted");
    memory.SetRangeWatchSuppressed(false);
    Require(memory.WriteBytes(watchedAddress, replacement),
            "counted byte write");
    Require(memory.WatchCounters().ByteWrites == 1U,
            "byte write must be counted when not suppressed");

    memory.ClearRangeWatch();
    Require(!memory.RangeWatchActive() && memory.WatchedRangeCount() == 0U,
            "watch must be cleared");
    const auto counters = memory.WatchCounters();
    Require(memory.ReadFast<uint32_t>(watchedAddress, &value) &&
                value == 0xDEADBEEFU,
            "typed read after clearing the watch");
    Require(memory.WatchCounters().TypedReads == counters.TypedReads,
            "cleared watch must stop counting");
}

void TestGpuMemoryWriteOwnership() {
    NativeA32Memory memory;
    std::string error;
    Require(memory.MapRegion({"copy", 0x1000, 0x3000, true, false, {}}, &error), error);
    std::vector<std::pair<uint32_t, size_t>> writes;
    memory.SetWriteObserver([&](uint32_t address, size_t size) {
        writes.emplace_back(address, size);
    });
    Require(memory.ObserveWrites(0x2000, 0x100), "observe GPU copy destination");
    Require(memory.WriteFast<uint32_t>(0x2000, 0U), "same-value typed write");
    Require(writes == std::vector<std::pair<uint32_t, size_t>>{{0x2000, 4}},
            "same-value typed writes must revoke exact GPU byte ownership");
    Require(memory.WriteFast<uint32_t>(0x3000, 1U) &&
                memory.WriteFast<uint16_t>(0x21FF, 1U), "unrelated writes");
    Require(writes.size() == 1, "writes outside GPU-owned range must not revoke it");
    Require(memory.WriteFast<uint32_t>(0x1FFE, 0U), "cross-page partial write");
    Require(writes.back() == std::pair<uint32_t, size_t>{0x1FFE, 4},
            "partial overlap must preserve its actual address and length");
    const std::array<uint8_t, 2> zero{};
    Require(memory.WriteBytes(0x2004, zero) &&
                memory.WriteHostBytes(0x2006, zero) &&
                memory.Fill(0x2008, 2, 0), "bulk writes");
    Require(writes.size() == 5 && writes[2].first == 0x2004 &&
                writes[3].first == 0x2006 && writes[4].first == 0x2008,
            "host and bulk writes must revoke ownership even without byte changes");
    {
        NativeA32Memory::RangeWatchSuppression materialization(memory);
        Require(memory.WriteBytes(0x2000, zero), "GPU materialization");
    }
    Require(writes.size() == 5, "GPU materialization must retain GPU ownership");
    uint64_t value = 0, token = 0;
    uint32_t fault = 0, previous = 0;
    Require(memory.LoadExclusive(0x2000, 4, &value, &token, &fault) &&
                memory.StoreExclusive(0x2000, 4, value, token, &fault) ==
                    sm3dl::recomp::a32::ExclusiveStoreResult::Success &&
                memory.AtomicSwap(0x2000, 4, 0, &previous, &fault),
            "atomic writes");
    Require(writes.size() == 7, "atomic same-value stores must revoke ownership");
    Require(memory.GetWritePointer(0x2010, 4) != nullptr &&
                writes.back() == std::pair<uint32_t, size_t>{0x2010, 4} &&
                !memory.ObserveWrites(0x2010, 4),
            "escaped mutable pointers must prevent future GPU ownership");
    const auto saved = memory.CaptureState();
    Require(memory.RestoreState(saved, &error), error);
    Require(memory.ObserveWrites(0x2010, 4) &&
                memory.WriteFast<uint32_t>(0x2010, 0U),
            "restored memory must retain the observer but not old allocation pointers");
    Require(writes.size() == 9 && writes.back().first == 0x2010,
            "restored page traps must observe writes");
    memory.SetWriteObserver({});
    Require(memory.WriteFast<uint32_t>(0x2010, 0U) && writes.size() == 9,
            "removing observer must detach callbacks");
}

void TestDeferredDeviceMemory() {
    NativeA32Memory memory;
    std::string error;
    Require(memory.MapRegion({"device", 0x1000, 0x4000, true, false, {}}, &error), error);
    size_t materialized = 0;
    const auto publish = [&](uint32_t address, size_t size, uint8_t value) {
        const std::array ranges{std::pair<uint32_t, size_t>{address, size}};
        return memory.DeferWrites(ranges,
            [&, value](uint32_t, std::span<uint8_t> bytes) {
                materialized += bytes.size();
                std::fill(bytes.begin(), bytes.end(), value);
                return true;
            });
    };
    Require(publish(0x1FF0, 64, 0x31), "publish cross-page device write");
    Require(materialized == 0, "device completion must not fetch unobserved bytes");
    uint32_t word = 0;
    Require(memory.ReadFast<uint32_t>(0x1FFE, &word) && word == 0x31313131 &&
                materialized == 4, "unaligned cross-page read must fetch only its bytes");
    Require(memory.WriteFast<uint16_t>(0x2004, 0) &&
                memory.Fill(0x2008, 4, 0x72), "CPU partial overwrites");
    Require(publish(0x2010, 32, 0x54), "new producer partially supersedes old producer");
    std::array<uint8_t, 64> actual{};
    Require(memory.ReadBytes(0x1FF0, actual), "materialize surviving versions");
    std::array<uint8_t, 64> expected;
    expected.fill(0x31);
    expected[20] = expected[21] = 0;
    std::fill(expected.begin() + 24, expected.begin() + 28, 0x72);
    std::fill(expected.begin() + 32, expected.end(), 0x54);
    Require(actual == expected && materialized == 58,
            "CPU writes and newer device writes must replace only their exact bytes");
    Require(publish(0x2000, 8, 0x83), "publish for atomics");
    uint64_t value = 0, token = 0;
    uint32_t fault = 0, previous = 0;
    Require(memory.LoadExclusive(0x2000, 4, &value, &token, &fault) &&
                value == 0x83838383, "exclusive load observes device result");
    Require(publish(0x2000, 4, 0x94) &&
                memory.StoreExclusive(0x2000, 4, 1, token, &fault) ==
                    sm3dl::recomp::a32::ExclusiveStoreResult::ReservationLost,
            "device publication invalidates the exclusive reservation");
    Require(memory.AtomicSwap(0x2000, 4, 0x12345678, &previous, &fault) &&
                previous == 0x94949494 &&
                memory.ReadFast<uint32_t>(0x2000, &word) && word == 0x12345678,
            "atomic swap must read the producer then preserve its replacement");
    Require(publish(0x3000, 16, 0xA5), "publish pointer-backed device result");
    const auto* pointer = memory.GetReadPointer(0x3000, 16);
    Require(pointer && pointer[15] == 0xA5 && !publish(0x3000, 16, 0xB6),
            "escaped read pointer must be coherent and prevent later deferral");
    Require(publish(0x4000, 16, 0xC7), "publish for snapshot");
    const auto snapshot = memory.CaptureState();
    NativeA32Memory restored;
    Require(restored.RestoreState(snapshot, &error), error);
    Require(restored.ReadFast<uint32_t>(0x4000, &word) && word == 0xC7C7C7C7,
            "savestate contains device bytes, not host callbacks or stale RAM");
    Require(publish(0x4010, 8, 0xD8), "publish for memory clone");
    const NativeA32Memory cloned(memory);
    Require(cloned.ReadFast<uint32_t>(0x4010, &word) && word == 0xD8D8D8D8,
            "copied memory owns a materialized independent image");
    Require(memory.RestoreState(snapshot, &error) && publish(0x3000, 16, 0xE9),
            "replacing memory releases pointers to the old allocation");
    Require(memory.GetWritePointer(0x3000, 16)[0] == 0xE9 &&
                !publish(0x3000, 16, 0xFA),
            "escaped writable pointers also materialize and exclude deferral");
}

void TestDeferredDeviceFailureAndOverwrite() {
    NativeA32Memory memory;
    std::string error;
    Require(memory.MapRegion({"device", 0x1000, 0x1000, true, false, {}}, &error), error);
    const std::array ranges{std::pair<uint32_t, size_t>{0x1100, 4}};
    Require(memory.DeferWrites(ranges, [](uint32_t, std::span<uint8_t>) { return false; }),
            "publish a producer that will fail on materialization");
    uint32_t value = 0xFFFFFFFF;
    Require(!memory.ReadFast<uint32_t>(0x1100, &value) && value == 0xFFFFFFFF,
            "failed producer must fault instead of exposing stale bytes");
    bool rejected = false;
    try { (void)memory.CaptureState(); } catch (const std::exception&) { rejected = true; }
    Require(rejected, "state capture must reject unresolved device output");
    Require(memory.WriteFast<uint32_t>(0x1100, 0x10203040) &&
                memory.ReadFast<uint32_t>(0x1100, &value) && value == 0x10203040,
            "a complete overwrite discards obsolete work without reading it");
}

// nn::fnd::DateTime::GetNow (EUR 004538D8) as the title computes it.
uint64_t GuestDateTimeNow(NativeA32Memory& memory, uint64_t tick) {
    uint32_t counter = 0;
    uint64_t date = 0, updateTick = 0, coefficient = 0;
    uint32_t faultAddress = 0;
    Require(memory.Read32(0x1FF81000U, &counter),
            "shared page counter is unreadable");
    const uint32_t base = 0x1FF81020U + (counter & 1U) * 0x20U;
    Require(memory.Read64(base, &date, &faultAddress) &&
                memory.Read64(base + 8U, &updateTick, &faultAddress) &&
                memory.Read64(base + 16U, &coefficient, &faultAddress) &&
                coefficient != 0U,
            "shared page DateTime slot is unreadable");
    return date + (tick - updateTick) * 1000U / coefficient;
}

void TestSharedPageDateTime() {
    constexpr uint64_t kBase = 3517257600000ULL; // 2011-06-16 00:00
    constexpr uint64_t kTicksPerSecond = 268111856ULL;
    NativeA32Memory memory;
    std::string error;
    Require(memory.MapRegion(
                {"tls", 0x1FF82000, 0x1000, true, false, {}}, &error) &&
                memory.MapRegion({"ctr_shared_page", 0x1FF81000, 0x1000,
                                  false, false, {}},
                                 &error),
            error);
    NativeA32CtrHostConfig config = MakeConfig();
    config.FixedDateTimeMilliseconds = kBase;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    NativeA32HostContext context{process, 0};
    GuestState state{};
    state.thread_pointer = 0x1FF82000;

    host.AdvanceSystemTicks(kTicksPerSecond * 90U);
    Require(host.HandleSvc(0x28, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "GetSystemTick did not resume with the shared page mapped");
    uint32_t counter = 0;
    uint64_t coefficient = 0;
    uint32_t faultAddress = 0;
    Require(memory.Read32(0x1FF81000U, &counter) && counter == 1U &&
                memory.Read64(0x1FF81050U, &coefficient, &faultAddress) &&
                coefficient == kTicksPerSecond,
            "GetSystemTick did not publish the RTC in DateTime slot 1");
    Require(GuestDateTimeNow(memory, host.SystemTicks()) == kBase + 90000U,
            "shared page RTC does not match the fixed base");

    // Within an emulated second the guest extrapolates the same slot.
    host.AdvanceSystemTicks(kTicksPerSecond / 2U);
    Require(host.HandleSvc(0x28, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF81000U, &counter) && counter == 1U &&
                GuestDateTimeNow(memory, host.SystemTicks()) ==
                    kBase + 90500U,
            "shared page RTC was not extrapolated from its update tick");
    host.AdvanceSystemTicks(kTicksPerSecond);
    Require(host.HandleSvc(0x28, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF81000U, &counter) && counter == 2U &&
                GuestDateTimeNow(memory, host.SystemTicks()) ==
                    kBase + 91500U,
            "shared page RTC did not flip to slot 0 after a second");

    // Unset, the RTC follows the host's local wall clock.
    NativeA32Memory hostClockMemory;
    Require(hostClockMemory.MapRegion({"ctr_shared_page", 0x1FF81000,
                                       0x1000, false, false, {}},
                                      &error),
            error);
    NativeA32CtrHostServices hostClock(MakeConfig());
    Require(hostClock.RefreshSharedPageDateTime(hostClockMemory, true),
            "host clock RTC was not published");
    const std::time_t utc = std::time(nullptr);
#if defined(__linux__) || defined(__APPLE__)
    std::tm local{};
    Require(localtime_r(&utc, &local) != nullptr, "localtime failed");
    const int64_t zoneMilliseconds = local.tm_gmtoff * 1000LL;
    const int64_t tolerance = 5000;
#else
    // Elsewhere the zone comes from the platform (the Switch time
    // service); bound it by the widest real UTC offsets.
    const int64_t zoneMilliseconds = 0;
    const int64_t tolerance = 15LL * 3600LL * 1000LL;
#endif
    const int64_t expected =
        (static_cast<int64_t>(utc) + 2208988800LL) * 1000 + zoneMilliseconds;
    const int64_t published = static_cast<int64_t>(
        GuestDateTimeNow(hostClockMemory, hostClock.SystemTicks()));
    Require(published > expected - tolerance &&
                published < expected + tolerance,
            "host clock RTC is not the local wall clock");

    // Exact CTR SDK nn::fnd::DateTime::GetNow calendar round-trip regression:
    // DateTime::MIN is initialized at CRT startup (.init_array) to -36524 days
    // (-3155673600000 ms, exact Gregorian 1900-01-01; 1900 is not a leap year).
    // Verify 2026-12-26 12:01 decodes to 2026-12-26 12:01 (not +1 day 12/27),
    // alongside leap-year and century boundary dates.
    struct DateCheck {
        int64_t UnixLocalSec;
        int Year;
        int Month;
        int Day;
        int Hour;
        int Minute;
    };
    constexpr DateCheck kDateChecks[] = {
        {946684800LL, 2000, 1, 1, 0, 0},       // 2000-01-01 00:00 (CTR epoch +36524d)
        {951868740LL, 2000, 2, 29, 23, 59},    // 2000-02-29 23:59 (leap day)
        {1321630200LL, 2011, 11, 18, 15, 30},  // 2011-11-18 15:30
        {1798286460LL, 2026, 12, 26, 12, 1},   // 2026-12-26 12:01 (save-date regression)
        {4102444740LL, 2099, 12, 31, 23, 59},  // 2099-12-31 23:59
    };
    const auto decodeCtrDateTime = [](uint64_t sharedPageMs, int& y, int& m,
                                      int& d, int& hh, int& mm) {
        constexpr int64_t kDateTimeMinMs = -3155673600000LL; // -36524 days
        constexpr int64_t kOffsetFromMinMs = -kDateTimeMinMs;
        constexpr int64_t kSpan2000To2100Ms = 3155760000000LL; // 36525 days
        const int64_t rel =
            static_cast<int64_t>(sharedPageMs) - kOffsetFromMinMs;
        const int64_t wrapped =
            (rel % kSpan2000To2100Ms) + kOffsetFromMinMs;
        const int64_t finalDt = wrapped + kDateTimeMinMs;
        constexpr int64_t kMsPerDay = 86400000LL;
        int64_t daysSince2000 = finalDt / kMsPerDay;
        int64_t remMs = finalDt % kMsPerDay;
        if (remMs < 0) {
            remMs += kMsPerDay;
            --daysSince2000;
        }
        hh = static_cast<int>(remMs / 3600000LL);
        mm = static_cast<int>((remMs % 3600000LL) / 60000LL);
        // Howard Hinnant civil_from_days shifted to 2000-01-01 (Unix day 10957).
        const int64_t z = daysSince2000 + 10957LL + 719468LL;
        const int64_t era = (z >= 0 ? z : z - 146096LL) / 146097LL;
        const uint64_t doe = static_cast<uint64_t>(z - era * 146097LL);
        const uint64_t yoe =
            (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
        const int64_t yr = static_cast<int64_t>(yoe) + era * 400LL;
        const uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
        const uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
        d = static_cast<int>(doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL);
        m = static_cast<int>(mp < 10ULL ? mp + 3ULL : mp - 9ULL);
        y = static_cast<int>(yr + (m <= 2 ? 1 : 0));
    };
    for (const auto& check : kDateChecks) {
        const uint64_t spMs = CtrSharedPageDateTimeFromUnixLocalMilliseconds(
            check.UnixLocalSec * 1000LL);
        int y = 0, m = 0, d = 0, hh = 0, mm = 0;
        decodeCtrDateTime(spMs, y, m, d, hh, mm);
        Require(y == check.Year && m == check.Month && d == check.Day &&
                    hh == check.Hour && mm == check.Minute,
                "CTR shared page RTC epoch must decode exact Gregorian date without +1 day drift");
    }
    Require(CtrSharedPageDateTimeFromUnixLocalMilliseconds(1798286460000LL) ==
                4007275260000ULL,
            "2026-12-26 12:01 shared page timestamp must match exact 1900-01-01 Gregorian epoch");
}


// --- Guest synchronization objects (another title's profile) ---------------
// Boot regression of titles other than SM3DL (Super Mario 3D Land):
// CreateMutex/CreateSemaphore/ReleaseSemaphore/CreateTimer/SetTimer/
// CancelTimer/ClearTimer and WaitSynchronization1/N with a timeout were missing
// from the HLE and stopped the boot with STARBOARD_HOST_REQUEST_UNSERVED.
constexpr uint32_t kTestResultTimeout = 0x09401BFEU;
constexpr uint32_t kTestOutOfRange = 0xD8E007FDU;
constexpr uint32_t kTestInvalidCombination = 0xE0E01BEEU;

struct GuestThreads {
    NativeA32CtrHostServices& Host;
    NativeA32Process& Process;

    GuestState& State(uint32_t thread) {
        auto* state = Process.ThreadState(thread);
        Require(state != nullptr, "guest test thread does not exist");
        return *state;
    }

    NativeA32HostAction Svc(uint32_t thread, uint32_t immediate) {
        NativeA32HostContext context{Process, thread};
        return Host.HandleSvc(immediate, State(thread), Process.Memory(),
                              context)
            .Action;
    }

    // WaitSynchronization1(handle, timeout in ns; negative = infinite).
    NativeA32HostAction Wait1(uint32_t thread, uint32_t handle,
                              int64_t timeout) {
        auto& state = State(thread);
        state.r[0] = handle;
        state.r[2] = static_cast<uint32_t>(static_cast<uint64_t>(timeout));
        state.r[3] =
            static_cast<uint32_t>(static_cast<uint64_t>(timeout) >> 32U);
        return Svc(thread, 0x24);
    }

    NativeA32HostAction WaitN(uint32_t thread, uint32_t handle,
                              int64_t timeout) {
        auto& state = State(thread);
        const uint32_t array = state.thread_pointer + 0x40U;
        Require(Process.Memory().Write32(array, handle),
                "cannot write wait handle array");
        state.r[0] = static_cast<uint32_t>(static_cast<uint64_t>(timeout));
        state.r[1] = array;
        state.r[2] = 1;
        state.r[3] = 0;
        state.r[4] =
            static_cast<uint32_t>(static_cast<uint64_t>(timeout) >> 32U);
        return Svc(thread, 0x25);
    }
};

void MakeGuestThreads(NativeA32Process& process) {
    std::string error;
    Require(process.MapRegion({"text", 0x00100000, 0x1000, false, true, {}},
                              &error) &&
                process.MapRegion(
                    {"stacks", 0x0FF00000, 0x00010000, true, false, {}},
                    &error),
            error);
    NativeA32PrimaryThreadConfig primary;
    primary.EntryAddress = 0x00100000;
    primary.StackBaseAddress = 0x0FF10000;
    primary.StackSize = 0x4000;
    primary.TlsBaseAddress = 0x1FF82000;
    primary.TlsSize = 0x1000;
    primary.ThreadPointer = 0x1FF82000;
    primary.InitialCpsr = 0x10;
    primary.Priority = 0x30;
    Require(process.CreatePrimaryThread(primary, &error), error);
    // Thread 1 has a higher priority (lower number) than thread 2.
    Require(process.CreateThread({0x00100000, 1, 0x0FF08000, 0x10, 0, 0x20},
                                 &error) == 1U &&
                process.CreateThread(
                    {0x00100000, 2, 0x0FF0C000, 0x10, 0, 0x31}, &error) == 2U,
            "cannot create guest test threads: " + error);
}

void TestGuestMutexSemaphoreAndTimeouts() {
    NativeA32CtrHostConfig config = MakeConfig();
    config.KernelWaitTimeouts = true;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};

    // Mutex created locked by thread 0; two infinite waits.
    guest.State(0).r[1] = 1;
    Require(guest.Svc(0, 0x13) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0 && guest.State(0).r[1] != 0,
            "CreateMutex(locked) did not return a handle");
    const uint32_t mutex = guest.State(0).r[1];
    guest.State(1).r[1] = 0xABCD1234U;
    Require(guest.Wait1(1, mutex, -1) == NativeA32HostAction::Wait &&
                guest.Wait1(2, mutex, -1) == NativeA32HostAction::Wait,
            "a locked mutex did not park its waiters");
    Require(host.SvcEvents().back().Name.ends_with("=mutex:guest:owner=0"),
            "the wait on a held mutex does not name its owner: " + host.SvcEvents().back().Name);
    guest.State(0).r[0] = mutex;
    Require(guest.Svc(0, 0x14) == NativeA32HostAction::Resume,
            "ReleaseMutex by the owner failed");
    Require(guest.State(1).r[0] == 0 && guest.State(1).r[1] == 0xABCD1234U &&
                guest.State(2).r[0] == mutex,
            "ReleaseMutex did not hand the mutex to the higher-priority "
            "waiter only (or WaitSynchronization1 wrote r1)");
    guest.State(1).r[0] = mutex;
    Require(guest.Svc(1, 0x14) == NativeA32HostAction::Resume &&
                guest.State(2).r[0] == 0,
            "the second mutex waiter was not woken");
    // Recursive for the owner; a release by a non-owner stops the host (named fault).
    Require(guest.Wait1(2, mutex, -1) == NativeA32HostAction::Resume,
            "the mutex owner could not lock recursively");
    guest.State(2).r[0] = mutex;
    Require(guest.Svc(2, 0x14) == NativeA32HostAction::Resume,
            "recursive ReleaseMutex failed");
    guest.State(2).r[0] = mutex;
    Require(guest.Svc(2, 0x14) == NativeA32HostAction::Resume,
            "final ReleaseMutex failed");
    guest.State(0).r[0] = mutex;
    Require(guest.Svc(0, 0x14) == NativeA32HostAction::Fault,
            "ReleaseMutex by a non-owner was not a named host fault");
    guest.State(0).r[1] = 0;
    Require(guest.Svc(0, 0x13) == NativeA32HostAction::Resume &&
                guest.Wait1(1, guest.State(0).r[1], 0) ==
                    NativeA32HostAction::Resume &&
                guest.State(1).r[0] == 0,
            "an unlocked mutex was not immediately acquired");

    // Semaphore: invalid combination, wait, release, limit and query.
    guest.State(0).r[1] = 3;
    guest.State(0).r[2] = 2;
    Require(guest.Svc(0, 0x15) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == kTestInvalidCombination,
            "CreateSemaphore accepted initial > maximum");
    guest.State(0).r[1] = 0;
    guest.State(0).r[2] = 2;
    Require(guest.Svc(0, 0x15) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0,
            "CreateSemaphore failed");
    const uint32_t semaphore = guest.State(0).r[1];
    Require(guest.WaitN(1, semaphore, -1) == NativeA32HostAction::Wait,
            "an empty semaphore did not park its waiter");
    guest.State(0).r[1] = semaphore;
    guest.State(0).r[2] = 1;
    Require(guest.Svc(0, 0x16) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0 && guest.State(0).r[1] == 0 &&
                guest.State(1).r[0] == 0 && guest.State(1).r[1] == 0,
            "ReleaseSemaphore did not wake the waiter with index 0");
    guest.State(0).r[1] = semaphore;
    guest.State(0).r[2] = 3;
    Require(guest.Svc(0, 0x16) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == kTestOutOfRange,
            "ReleaseSemaphore exceeded the maximum count");
    guest.State(0).r[1] = semaphore;
    guest.State(0).r[2] = 2;
    Require(guest.Svc(0, 0x16) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0 && guest.State(0).r[1] == 0,
            "ReleaseSemaphore to the maximum failed");
    Require(guest.Wait1(0, semaphore, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0 &&
                guest.Wait1(0, semaphore, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0 &&
                guest.Wait1(0, semaphore, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == kTestResultTimeout,
            "semaphore polls did not consume two counts then time out");

    // Wait with a deadline: expires with 0x09401BFE (N also returns r1 = -1).
    guest.State(0).r[1] = 0;
    Require(guest.Svc(0, 0x17) == NativeA32HostAction::Resume,
            "CreateEvent failed");
    const uint32_t event = guest.State(0).r[1];
    const uint64_t start = host.SystemTicks();
    constexpr uint64_t kTwoMillisecondTicks = 536224U; // ceil(2 ms)
    Require(guest.Wait1(1, event, 2'000'000) == NativeA32HostAction::Wait &&
                host.NextSleepWakeTick() == start + kTwoMillisecondTicks,
            "a timed wait did not publish its deadline");
    Require(guest.WaitN(2, event, 1'000'000) == NativeA32HostAction::Wait,
            "a timed WaitSynchronizationN did not park");
    host.AdvanceSystemTicks(268112U);
    Require(guest.State(2).r[0] == kTestResultTimeout &&
                guest.State(2).r[1] == 0xFFFFFFFFU &&
                guest.State(1).r[0] == event,
            "WaitSynchronizationN did not time out at its own deadline");
    host.AdvanceSystemTicks(kTwoMillisecondTicks - 268112U);
    Require(guest.State(1).r[0] == kTestResultTimeout &&
                !host.NextSleepWakeTick().has_value(),
            "WaitSynchronization1 did not time out at its deadline");
    // Signaled before the deadline: the deadline is removed with the wait.
    Require(guest.Wait1(1, event, 5'000'000) == NativeA32HostAction::Wait,
            "second timed wait did not park");
    guest.State(0).r[0] = event;
    Require(guest.Svc(0, 0x18) == NativeA32HostAction::Resume &&
                guest.State(1).r[0] == 0 &&
                !host.NextSleepWakeTick().has_value(),
            "a signaled timed wait kept its deadline");
    guest.State(1).r[0] = 0x5A5A5A5AU;
    host.AdvanceSystemTicks(10U * 268112U);
    Require(guest.State(1).r[0] == 0x5A5A5A5AU,
            "an already satisfied wait timed out later");
}

void TestGuestKernelTimers() {
    NativeA32CtrHostConfig config = MakeConfig();
    config.KernelWaitTimeouts = true;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    constexpr uint64_t kMillisecondTicks = 268112U; // ceil(1 ms)
    const auto createTimer = [&](uint32_t resetType) {
        guest.State(0).r[1] = resetType;
        Require(guest.Svc(0, 0x1A) == NativeA32HostAction::Resume &&
                    guest.State(0).r[0] == 0,
                "CreateTimer failed");
        return guest.State(0).r[1];
    };
    const auto setTimer = [&](uint32_t timer, int64_t initial,
                              int64_t interval) {
        auto& state = guest.State(0);
        state.r[0] = timer;
        state.r[2] = static_cast<uint32_t>(initial);
        state.r[3] = static_cast<uint32_t>(static_cast<uint64_t>(initial) >> 32U);
        state.r[1] = static_cast<uint32_t>(interval);
        state.r[4] =
            static_cast<uint32_t>(static_cast<uint64_t>(interval) >> 32U);
        return guest.Svc(0, 0x1B) == NativeA32HostAction::Resume &&
               state.r[0] == 0;
    };

    // One-shot: fires at the exact deadline and wakes the wait.
    const uint32_t oneShot = createTimer(0);
    Require(guest.Wait1(1, oneShot, -1) == NativeA32HostAction::Wait &&
                setTimer(oneShot, 1'000'000, 0) &&
                host.NextSleepWakeTick() ==
                    host.SystemTicks() + kMillisecondTicks,
            "SetTimer did not schedule the one-shot timer");
    host.AdvanceSystemTicks(kMillisecondTicks - 1U);
    Require(guest.State(1).r[0] == oneShot, "timer fired early");
    host.AdvanceSystemTicks(1U);
    Require(guest.State(1).r[0] == 0 && !host.NextSleepWakeTick().has_value(),
            "one-shot timer did not fire once at its deadline");
    guest.State(0).r[0] = oneShot;
    Require(guest.Wait1(0, oneShot, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == kTestResultTimeout,
            "a consumed one-shot timer stayed signaled");

    // Periodic: signals, re-arms; CancelTimer stops it; a savestate keeps it.
    Require(setTimer(oneShot, 1'000'000, 1'000'000), "periodic SetTimer");
    host.AdvanceSystemTicks(kMillisecondTicks);
    Require(guest.Wait1(0, oneShot, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0 &&
                host.NextSleepWakeTick() ==
                    host.SystemTicks() + kMillisecondTicks,
            "periodic timer did not signal and re-arm");
    const auto saved = host.CaptureState();
    const auto savedWake = host.NextSleepWakeTick();
    std::string error;
    guest.State(0).r[0] = oneShot;
    Require(guest.Svc(0, 0x1C) == NativeA32HostAction::Resume &&
                !host.NextSleepWakeTick().has_value(),
            "CancelTimer did not disarm the timer");
    Require(host.RestoreState(saved, process, &error) &&
                host.NextSleepWakeTick() == savedWake,
            "an armed kernel timer did not survive a savestate: " + error);
    guest.State(0).r[0] = oneShot;
    Require(guest.Svc(0, 0x1C) == NativeA32HostAction::Resume,
            "CancelTimer after restore failed");

    // Pulse: wakes every wait and does not stay signaled.
    const uint32_t pulse = createTimer(2);
    Require(guest.Wait1(1, pulse, -1) == NativeA32HostAction::Wait &&
                guest.Wait1(2, pulse, -1) == NativeA32HostAction::Wait &&
                setTimer(pulse, 0, 0) && guest.State(1).r[0] == 0 &&
                guest.State(2).r[0] == 0,
            "a pulse timer did not wake every waiter");
    Require(guest.Wait1(0, pulse, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == kTestResultTimeout,
            "a pulse timer stayed signaled");

    // Sticky: stays signaled until ClearTimer.
    const uint32_t sticky = createTimer(1);
    Require(setTimer(sticky, 0, 0) &&
                guest.Wait1(0, sticky, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0 &&
                guest.Wait1(0, sticky, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0,
            "a sticky timer was consumed by a wait");
    guest.State(0).r[0] = sticky;
    Require(guest.Svc(0, 0x1D) == NativeA32HostAction::Resume &&
                guest.Wait1(0, sticky, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == kTestResultTimeout,
            "ClearTimer did not reset a sticky timer");
    Require(!setTimer(sticky, -1, 0) &&
                guest.State(0).r[0] == kTestOutOfRange,
            "SetTimer accepted a negative initial delay");

    // Timer without a handle: CloseHandle destroys it (nothing left to wake).
    Require(setTimer(sticky, 1'000'000, 0) &&
                host.NextSleepWakeTick().has_value(),
            "sticky timer did not re-arm");
    guest.State(0).r[0] = sticky;
    Require(guest.Svc(0, 0x23) == NativeA32HostAction::Resume &&
                !host.NextSleepWakeTick().has_value(),
            "a closed kernel timer kept its schedule");
}

void TestSm3dlProfileWaitsStayInfinite() {
    // SM3DL profile (defaults): the timeout is ignored as it always was, and an
    // unknown service is still a named host fault.
    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    guest.State(0).r[1] = 0;
    Require(guest.Svc(0, 0x17) == NativeA32HostAction::Resume,
            "CreateEvent failed");
    const uint32_t event = guest.State(0).r[1];
    Require(guest.Wait1(1, event, 0) == NativeA32HostAction::Wait &&
                guest.WaitN(2, event, 1'000'000) == NativeA32HostAction::Wait &&
                !host.NextSleepWakeTick().has_value(),
            "the SM3DL profile started honoring wait timeouts");
    Require(host.SvcEvents().back().Name.find(":timeout=") ==
                std::string::npos,
            "the SM3DL profile changed the WaitSynchronizationN event name");
}

uint32_t OpenSrv(GuestThreads& guest) {
    constexpr std::array<uint8_t, 5> portName{'s', 'r', 'v', ':', 0};
    Require(guest.Process.Memory().WriteBytes(0x0FF00100, portName),
            "cannot write srv port name");
    guest.State(0).r[1] = 0x0FF00100;
    Require(guest.Svc(0, 0x2D) == NativeA32HostAction::Resume,
            "ConnectToPort(srv:) failed");
    return guest.State(0).r[1];
}

NativeA32HostAction GetServiceHandle(GuestThreads& guest, uint32_t srv,
                                     std::string_view name,
                                     uint32_t* session) {
    auto& memory = guest.Process.Memory();
    std::array<uint8_t, 8> bytes{};
    std::copy(name.begin(), name.end(), bytes.begin());
    uint32_t low = 0;
    uint32_t high = 0;
    for (size_t index = 0; index < 4; ++index) {
        low |= static_cast<uint32_t>(bytes[index]) << (index * 8U);
        high |= static_cast<uint32_t>(bytes[index + 4U]) << (index * 8U);
    }
    Require(memory.Write32(0x1FF82080, 0x00050100) &&
                memory.Write32(0x1FF82084, low) &&
                memory.Write32(0x1FF82088, high) &&
                memory.Write32(0x1FF8208C, static_cast<uint32_t>(name.size())),
            "cannot write srv:GetServiceHandle");
    guest.State(0).r[0] = srv;
    const auto action = guest.Svc(0, 0x32);
    if (session != nullptr) {
        Require(memory.Read32(0x1FF8208C, session), "cannot read session");
    }
    return action;
}

void TestSvcTrace() {
    const auto rules = ParseCtrSvcTraceRules(
        " SendSyncRequest\n# comment\n-SendSyncRequest:srv ,,\r\n-\nGetSystemTick\r\n");
    Require(rules == std::vector<std::string>{"SendSyncRequest", "-SendSyncRequest:srv", "GetSystemTick"},
            "svc trace rules were not parsed one per line or comma");
    Require(CtrSvcTraceMatches(rules, "SendSyncRequest:stub:news:u:stub") &&
                CtrSvcTraceMatches(rules, "GetSystemTick") &&
                !CtrSvcTraceMatches(rules, "SendSyncRequest:srv::GetServiceHandle:news:u") &&
                !CtrSvcTraceMatches(rules, "WaitSynchronization1") &&
                !CtrSvcTraceMatches({}, "SendSyncRequest"),
            "svc trace rules did not match by prefix with '-' exclusions");

    NativeA32CtrHostConfig config = MakeConfig();
    config.StubUnknownServices = true;
    config.SvcTraceRules = ParseCtrSvcTraceRules("SendSyncRequest,-SendSyncRequest:srv");
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    uint32_t srv = 0;
    uint32_t news = 0;
    const std::string openLog = CaptureStderr([&] {
        srv = OpenSrv(guest);
        GetServiceHandle(guest, srv, "news:u", &news);
    });
    Require(openLog.find("[svc-trace]") == std::string::npos,
            "an excluded srv request was traced");
    Require(memory.Write32(0x1FF82080, 0x00050040) && memory.Write32(0x1FF82084, 0x0000ABCDU),
            "cannot write the traced request");
    guest.State(0).r[0] = news;
    const std::string log = CaptureStderr([&] {
        guest.Svc(0, 0x32);
        guest.Svc(0, 0x28);
    });
#if !defined(_WIN32)
    Require(log.find("[svc-trace] thread=0 ") != std::string::npos &&
                log.find(" svc=0x32 SendSyncRequest:stub:news:u:stub:cmd=0x00000005 ") != std::string::npos &&
                log.find("request=[00050040 0000abcd ") != std::string::npos &&
                log.find("response=[00050040 00000000 00000000 ") != std::string::npos &&
                log.find("GetSystemTick") == std::string::npos,
            "the svc trace line lacks the name or the request and response words: " + log);
#endif
}

void TestUnknownServicesAreLoggedStubs() {
    NativeA32CtrHostConfig config = MakeConfig();
    config.StubUnknownServices = true;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t news = 0;
    NativeA32HostAction opened{};
    const std::string openLog = CaptureStderr(
        [&] { opened = GetServiceHandle(guest, srv, "news:u", &news); });
    Require(opened == NativeA32HostAction::Resume &&
                news != 0 &&
                host.SvcEvents().back().Name ==
                    "SendSyncRequest:srv::GetServiceHandle:news:u:stub",
            "an unknown service did not get a logged stub session");
    Require(memory.Write32(0x1FF82080, 0x00050000) &&
                memory.Write32(0x1FF82088, 0xDEADBEEFU),
            "cannot write stub request");
    guest.State(0).r[0] = news;
    uint32_t header = 0;
    uint32_t result = 1;
    uint32_t cleared = 1;
    NativeA32HostAction stubbed{};
    const std::string stubLog =
        CaptureStderr([&] { stubbed = guest.Svc(0, 0x32); });
    Require(stubbed == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0 &&
                memory.Read32(0x1FF82080, &header) && header == 0x00050040 &&
                memory.Read32(0x1FF82084, &result) && result == 0 &&
                memory.Read32(0x1FF82088, &cleared) && cleared == 0 &&
                host.SvcEvents().back().Name.find(":stub:cmd=0x00000005") !=
                    std::string::npos,
            "a stub service request did not answer success with a clean "
            "response");
#if !defined(_WIN32)
    Require(openLog.find("srv:GetServiceHandle(\"news:u\"): service without "
                         "HLE -> stub session 0x") != std::string::npos,
            "the stub session log line is missing: " + openLog);
    Require(stubLog.find("[ctr-host] IPC without HLE: service=\"stub:news:u\" "
                         "command=0x0005 header=0x00050000 normal=0 "
                         "translate=0 pc=0x") != std::string::npos &&
                stubLog.find(" call=1 params=[] -> stub: success\n") !=
                    std::string::npos,
            "the stub request log line is missing: " + stubLog);
#endif
    // A command without HLE on a known service also becomes a logged stub.
    uint32_t apt = 0;
    Require(GetServiceHandle(guest, srv, "APT:U", &apt) ==
                NativeA32HostAction::Resume,
            "APT:U was not opened");
    Require(memory.Write32(0x1FF82080, 0x00FE0000), "cannot write APT stub");
    guest.State(0).r[0] = apt;
    Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &header) && header == 0x00FE0040,
            "an unhandled APT:U command was not stubbed");
    // srv: Subscribe etc. without HLE too.
    Require(memory.Write32(0x1FF82080, 0x00090040) &&
                memory.Write32(0x1FF82084, 0x100),
            "cannot write srv:Subscribe");
    guest.State(0).r[0] = srv;
    Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &header) && header == 0x00090040,
            "srv:Subscribe was not stubbed");

    // cecd:u event-handle getters return an event that is never signaled,
    // not the handle 0 of the zeroed stub reply (some titles wait on it).
    uint32_t cecd = 0;
    CaptureStderr([&] { GetServiceHandle(guest, srv, "cecd:u", &cecd); });
    Require(cecd != 0, "cecd:u was not opened");
    std::vector<uint32_t> cecdEvents;
    for (const uint32_t command : {0x000FU, 0x0010U}) {
        Require(memory.Write32(0x1FF82080, command << 16U) && memory.Write32(0x1FF8208C, 0xDEADBEEFU),
                "cannot write the cecd:u event request");
        guest.State(0).r[0] = cecd;
        uint32_t descriptor = 1;
        uint32_t eventHandle = 0;
        const std::string eventLog = CaptureStderr([&] { stubbed = guest.Svc(0, 0x32); });
        Require(stubbed == NativeA32HostAction::Resume && memory.Read32(0x1FF82080, &header) &&
                    header == ((command << 16U) | 0x42U) && memory.Read32(0x1FF82084, &result) &&
                    result == 0 && memory.Read32(0x1FF82088, &descriptor) && descriptor == 0 &&
                    memory.Read32(0x1FF8208C, &eventHandle) && eventHandle != 0 &&
                    eventHandle != 0xDEADBEEFU &&
                    host.SvcEvents().back().Name.ends_with(":event"),
                "a cecd:u event-handle getter did not return an event handle");
#if !defined(_WIN32)
        Require(eventLog.find("-> stub: success with an event that is never signaled") != std::string::npos,
                "the cecd:u stub line does not say it returned an event: " + eventLog);
#endif
        cecdEvents.push_back(eventHandle);
    }
    // cecd:u GetCecdState answers NdmStatusIdle (1), as Azahar does, not the
    // NdmStatusWorking (0) of the zeroed reply.
    {
        Require(memory.Write32(0x1FF82080, 0x000E0000U) && memory.Write32(0x1FF82088, 0xDEADBEEFU),
                "cannot write the cecd:u GetCecdState request");
        guest.State(0).r[0] = cecd;
        uint32_t state = 0;
        const std::string stateLog = CaptureStderr([&] { stubbed = guest.Svc(0, 0x32); });
        Require(stubbed == NativeA32HostAction::Resume && memory.Read32(0x1FF82080, &header) &&
                    header == 0x000E0080U && memory.Read32(0x1FF82084, &result) && result == 0 &&
                    memory.Read32(0x1FF82088, &state) && state == 1U,
                "cecd:u GetCecdState did not answer NdmStatusIdle");
#if !defined(_WIN32)
        Require(stateLog.find("-> stub: success with the value 1") != std::string::npos,
                "the cecd:u stub line does not name the value: " + stateLog);
#endif
    }
    // ir:USER (Circle Pad Pro / New 3DS ExtraHID): real HLE service -- test event
    // getters and Disconnect without InitializeIrNopShared here; full shared-memory
    // ExtraHID packet / calibration / polling coverage runs below alongside ir:rst.
    uint32_t irUser = 0;
    GetServiceHandle(guest, srv, "ir:USER", &irUser);
    Require(irUser != 0, "ir:USER was not opened");
    for (const uint32_t command : {0x000AU, 0x000BU, 0x000CU, 0x0009U}) {
        Require(memory.Write32(0x1FF82080, command << 16U) && memory.Write32(0x1FF8208C, 0xDEADBEEFU),
                "cannot write the ir:USER request");
        guest.State(0).r[0] = irUser;
        stubbed = guest.Svc(0, 0x32);
        const bool getter = command != 0x0009U;
        uint32_t eventHandle = 0;
        Require(stubbed == NativeA32HostAction::Resume && memory.Read32(0x1FF82080, &header) &&
                    header == ((command << 16U) | (getter ? 0x42U : 0x40U)) &&
                    memory.Read32(0x1FF8208C, &eventHandle) &&
                    (getter ? eventHandle != 0 && eventHandle != 0xDEADBEEFU : true),
                "ir:USER GetReceiveEvent, GetSendEvent, GetConnectionStatusEvent, and Disconnect failed");
    }
    // nfc:u (amiibo): GetActivateEvent and GetDeactivateEvent answer the same way.
    uint32_t nfc = 0;
    CaptureStderr([&] { GetServiceHandle(guest, srv, "nfc:u", &nfc); });
    Require(nfc != 0, "nfc:u was not opened");
    for (const uint32_t command : {0x000BU, 0x000CU, 0x000DU}) {
        Require(memory.Write32(0x1FF82080, command << 16U) && memory.Write32(0x1FF8208C, 0xDEADBEEFU),
                "cannot write the nfc:u request");
        guest.State(0).r[0] = nfc;
        uint32_t eventHandle = 0;
        CaptureStderr([&] { stubbed = guest.Svc(0, 0x32); });
        const bool getter = command != 0x000DU;
        Require(stubbed == NativeA32HostAction::Resume && memory.Read32(0x1FF82080, &header) &&
                    header == ((command << 16U) | (getter ? 0x42U : 0x40U)) &&
                    memory.Read32(0x1FF8208C, &eventHandle) &&
                    (getter ? eventHandle != 0 && eventHandle != 0xDEADBEEFU : eventHandle == 0) &&
                    host.SvcEvents().back().Name.ends_with(":event") == getter,
                "nfc:u GetActivateEvent and GetDeactivateEvent return an event handle, GetStatus "
                "does not");
    }
    // Threads 0 and 2 park on the two events: valid, and never signaled.
    for (const uint32_t thread : {0U, 2U}) {
        Require(guest.Wait1(thread, cecdEvents[thread == 0U ? 0U : 1U], -1) == NativeA32HostAction::Wait &&
                    host.SvcEvents().back().Handled &&
                    host.SvcEvents().back().Name.find("=event:stub:stub:cecd:u") != std::string::npos,
                "the cecd:u event was not a waitable, unsignaled event");
    }
    // A wait on an invalid handle still stops the guest, and its fault line
    // names every handle of the list.
    Require(memory.Write32(0x1FF82100, cecd) && memory.Write32(0x1FF82104, 0U),
            "cannot write the WaitSynchronizationN handle list");
    auto& waiter = guest.State(1);
    waiter.r[1] = 0x1FF82100;
    waiter.r[2] = 2;
    waiter.r[3] = 0;
    waiter.r[0] = 0xFFFFFFFFU;
    waiter.r[4] = 0xFFFFFFFFU;
    char cecdHex[9];
    std::snprintf(cecdHex, sizeof(cecdHex), "%08x", cecd);
    NativeA32HostResult invalidWait{};
    const std::string waitFaultLog = CaptureStderr([&] {
        NativeA32HostContext ctx{process, 1U};
        invalidWait = host.HandleSvc(0x25, guest.State(1), process.Memory(), ctx);
    });
    Require(invalidWait.Action == NativeA32HostAction::Fault &&
                invalidWait.Error.find("STARBOARD_HOST_REQUEST_UNSERVED ") == 0U &&
                invalidWait.Error.find("SM3DL_HOST_REQUEST_UNSERVED") == std::string::npos &&
                waitFaultLog.find("STARBOARD_HOST_REQUEST_UNSERVED ") != std::string::npos &&
                host.SvcEvents().back().Name.find(
                    std::string("WaitSynchronizationN:any:0x") + cecdHex + "=client_session:stub:cecd:u,0x00000000=invalid") !=
                    std::string::npos,
            "the failed wait must report STARBOARD_HOST_REQUEST_UNSERVED and name its handles: " +
                invalidWait.Error + " / " + host.SvcEvents().back().Name);

    // SM3DL profile: an unknown service is still a named fault.
    NativeA32CtrHostServices strictHost(MakeConfig());
    NativeA32Process strictProcess(registry, strictHost);
    MakeGuestThreads(strictProcess);
    GuestThreads strict{strictHost, strictProcess};
    const uint32_t strictSrv = OpenSrv(strict);
    Require(GetServiceHandle(strict, strictSrv, "news:u", nullptr) ==
                NativeA32HostAction::Fault,
            "the SM3DL profile stubbed an unknown service");
}

// --- RVCT library routines found by their bytes (ctr_library_natives.h) ------
// Mario stopped at the window boot in MissingBlock 0x003A0D38: __aeabi_f2ulz
// calls the __fpl_* helper with a literal word after the BL, discovery
// marks the CFG as open and the function stays out of the whole-AOT.
void TestRvctLibraryNatives() {
    struct Case { uint32_t Bits; uint64_t Expected; };
    const Case cases[] = {
        {0x00000000U, 0U},                       // +0
        {0x3F000000U, 0U},                       // 0.5
        {0x3F800000U, 1U},                       // 1.0
        {0x3FC00000U, 1U},                       // 1.5 (truncates)
        {0x4F32D05EU, 3000000000ULL},            // 3e9 (> 2^31)
        {0x5F000000U, 0x8000000000000000ULL},    // 2^63
        {0x5F7FFFFFU, 0xFFFFFF0000000000ULL},    // largest float < 2^64
        {0x5F800000U, ~0ULL},                    // 2^64: saturates (slot 3)
        {0x7F800000U, ~0ULL},                    // +inf
        {0x7FC00000U, 0U},                       // NaN (slot 0)
        {0xBF000000U, 0U},                       // -0.5
        {0xBF800000U, 0U},                       // -1.0 (slot 3: ~(-1))
        {0xFF800000U, 0U},                       // -inf
        {0x00000001U, 0U},                       // subnormal
    };
    for (const auto& item : cases) {
        Require(CtrAeabiF2ulz(item.Bits) == item.Expected,
                "__aeabi_f2ulz native result differs from the RVCT routine");
    }
    // Found by 128-bit digest at any address; one different bit does not match.
    constexpr std::array<uint32_t, 19> kSynthF2ulzWords = {
        0x11000001U, 0x11000002U, 0x11000003U, 0x11000004U, 0x11000005U,
        0x11000006U, 0x11000007U, 0x11000008U, 0x11000009U, 0x1100000AU,
        0x1100000BU, 0x1100000CU, 0x1100000DU, 0x1100000EU, 0x1100000FU,
        0x11000010U, 0x11000011U, 0x11000012U, 0x11000013U,
    };
    constexpr std::array<uint32_t, 26> kSynthF2lzWords = {
        0x11000001U, 0x11000002U, 0x22000003U, 0x22000004U, 0x22000005U,
        0x22000006U, 0x22000007U, 0x22000008U, 0x22000009U, 0x2200000AU,
        0x2200000BU, 0x2200000CU, 0x2200000DU, 0x2200000EU, 0x2200000FU,
        0x22000010U, 0x22000011U, 0x22000012U, 0x22000013U, 0x22000014U,
        0x22000015U, 0x22000016U, 0x22000017U, 0x22000018U, 0x22000019U,
        0x2200001AU,
    };
    const std::array<CtrLibraryNativeSignature, 2> synthSigs{{
        {CtrLibraryNative::AeabiF2ulz, "__aeabi_f2ulz",
         kSynthF2ulzWords[0], kSynthF2ulzWords[1],
         static_cast<uint32_t>(kSynthF2ulzWords.size()),
         ComputeCtrLibraryNativeDigest(kSynthF2ulzWords)},
        {CtrLibraryNative::AeabiF2lz, "__aeabi_f2lz",
         kSynthF2lzWords[0], kSynthF2lzWords[1],
         static_cast<uint32_t>(kSynthF2lzWords.size()),
         ComputeCtrLibraryNativeDigest(kSynthF2lzWords)},
    }};
    Require(kCtrLibraryNativeSignatures[0].Digest != kCtrLibraryNativeSignatures[1].Digest &&
                kCtrLibraryNativeSignatures[0].WordCount == 19U &&
                kCtrLibraryNativeSignatures[1].WordCount == 26U,
            "built-in RVCT library native digests must be distinct and sized");
    std::vector<uint8_t> text(4U * 40U, 0U);
    std::memcpy(text.data() + 8U, kSynthF2ulzWords.data(),
                kSynthF2ulzWords.size() * 4U);
    std::vector<CtrLibraryNativeEntry> found;
    FindCtrLibraryNativesWithSignatures(0x00100000U, text, synthSigs, found);
    Require(found.size() == 1U && found[0].Pc == 0x00100008U &&
                FindCtrLibraryNative(found, 0x00100008U) != nullptr &&
                FindCtrLibraryNative(found, 0x0010000CU) == nullptr,
            "f2ulz digest signature was not found");
    text[8U + 4U * 7U] ^= 1U;
    found.clear();
    FindCtrLibraryNativesWithSignatures(0x00100000U, text, synthSigs, found);
    Require(found.empty(), "a changed routine matched the f2ulz digest signature");
    struct Regs { uint32_t r[16]{}; } regs;
    regs.r[0] = 0x4F32D05EU;
    regs.r[14] = 0x002C6064U;
    Require(ExecuteCtrLibraryNative(CtrLibraryNative::AeabiF2ulz, regs) ==
                    0x002C6064U &&
                regs.r[0] == 3000000000U && regs.r[1] == 0U &&
                regs.r[15] == 0x002C6064U,
            "native f2ulz did not return r0:r1 to lr");

    // __aeabi_f2lz (signed) uses the same helper and the same word 0x806DB6DB.
    // Slot 0 = NaN -> 0; slot 3 = ~(r0 asr 31) and eor 0x80000000 in the high word:
    // saturates at INT64_MAX/INT64_MIN.
    const Case signedCases[] = {
        {0x00000000U, 0U},                       // +0
        {0x80000000U, 0U},                       // -0
        {0x3FC00000U, 1U},                       // 1.5 (truncates)
        {0xBFC00000U, ~0ULL},                    // -1.5 -> -1
        {0xCF32D05EU, 0ULL - 3000000000ULL},     // -3e9
        {0x5EFFFFFFU, 0x7FFFFF8000000000ULL},    // largest float < 2^63
        {0x5F000000U, 0x7FFFFFFFFFFFFFFFULL},    // 2^63: saturates (slot 3)
        {0x7F800000U, 0x7FFFFFFFFFFFFFFFULL},    // +inf
        {0xDF000000U, 0x8000000000000000ULL},    // -2^63 exact (direct)
        {0xDF000001U, 0x8000000000000000ULL},    // < -2^63: saturates
        {0xFF800000U, 0x8000000000000000ULL},    // -inf
        {0x7FC00000U, 0U},                       // NaN (slot 0)
        {0xFFC00000U, 0U},                       // negative NaN
        {0x80000001U, 0U},                       // negative subnormal
    };
    for (const auto& item : signedCases) {
        Require(CtrAeabiF2lz(item.Bits) == item.Expected,
                "__aeabi_f2lz native result differs from the RVCT routine");
    }
    std::vector<uint8_t> both(4U * 80U, 0U);
    std::memcpy(both.data() + 4U, kSynthF2lzWords.data(),
                kSynthF2lzWords.size() * 4U);
    std::memcpy(both.data() + 4U * 40U, kSynthF2ulzWords.data(),
                kSynthF2ulzWords.size() * 4U);
    found.clear();
    FindCtrLibraryNativesWithSignatures(0x00100000U, both, synthSigs, found);
    Require(found.size() == 2U && found[0].Pc == 0x00100004U &&
                found[0].Kind == CtrLibraryNative::AeabiF2lz &&
                found[1].Pc == 0x001000A0U &&
                found[1].Kind == CtrLibraryNative::AeabiF2ulz,
            "f2lz/f2ulz digest signatures were not told apart");
    found.clear();
    FindCtrLibraryNatives(0x00100000U, both, found);
    Require(found.empty(),
            "production RVCT digests must not match synthetic dummy buffers");
    Require(std::string_view(CtrLibraryNativeName(CtrLibraryNative::AeabiF2lz)) == "__aeabi_f2lz" &&
                std::string_view(CtrLibraryNativeName(CtrLibraryNative::AeabiF2ulz)) == "__aeabi_f2ulz",
            "library native log names do not come from the signature table");
    regs.r[0] = 0xCF32D05EU;
    regs.r[14] = 0x00553EE8U;
    const uint64_t minus3e9 = 0ULL - 3000000000ULL;
    Require(ExecuteCtrLibraryNative(CtrLibraryNative::AeabiF2lz, regs) ==
                    0x00553EE8U &&
                regs.r[0] == static_cast<uint32_t>(minus3e9) &&
                regs.r[1] == static_cast<uint32_t>(minus3e9 >> 32U),
            "native f2lz did not return r0:r1 to lr");
}

// --- Title profile in the windowed executable -------------------------------
// sm3dl_native_a32_window_setup.cpp always turned on the SM3DL per-PC hooks
// (projection, PlayState, PICA composition, UI, TopScreen), typed gameplay,
// mass and true AOT and the manual cores: in another code.bin those PCs point
// into the middle of arbitrary functions. The generic profile turns all of that
// off; the SM3DL one (with or without title_id in the manifest) keeps it all on.
void TestWindowProfileGatesSm3dlHooks() {
    for (const std::optional<uint64_t> titleId :
         {std::optional<uint64_t>{}, std::optional<uint64_t>{0x0004000000053F00ULL},
          std::optional<uint64_t>{0x0004000000123400ULL}}) {
        const auto profile = SelectCtrTitleProfile(titleId);
        Require(!profile.LegacyGuestHooks && !profile.TopScreenUi &&
                    !profile.ManualCompiledFunctions && !profile.GuestOverrides &&
                    profile.StubUnknownServices && profile.KernelWaitTimeouts,
                "title window kept legacy guest hooks");
        Require(profile.BottomScreenPictureInPicture,
                "title window must support lower-screen picture-in-picture");
        Require(profile.SubRectDisplayTransfers,
                "title window must transfer from inside a target on the GPU");
        // Another title is not logged (or given SM3DL-specific defaults).
        const bool sm3dl = !titleId.has_value() || IsSm3dlTitleId(*titleId);
        Require(profile.SingleScreen == sm3dl,
                "single-screen composition must be enabled only for SM3DL");
        Require(profile.MapWorldTabShortcut == sm3dl &&
                    profile.RightStickTurnsCamera == sm3dl &&
                    profile.CrouchJumpBuffer == sm3dl &&
                    profile.ForegroundSpinSlices == (sm3dl ? 0U : 64U),
                "SM3DL gameplay shortcuts/spin slices leaked into generic profile");
        Require(profile.Name == (sm3dl ? std::string_view{"sm3dl"} : std::string_view{"generic"}),
                "title profile name does not match the title");
    }

    const auto generic = GenericTitleProfile(std::nullopt);
    Require(generic.Name == "generic" && !generic.SingleScreen &&
                generic.BottomScreenPictureInPicture &&
                generic.ReserveItemShortcut.ButtonMask == 0U &&
                generic.MapCharacterShortcut.ButtonMask == 0U &&
                !generic.MapWorldTabShortcut && !generic.RightStickTurnsCamera &&
                !generic.CrouchJumpBuffer && generic.ForegroundSpinSlices == 64U &&
                !generic.ManualCompiledFunctions,
            "GenericTitleProfile must return clean defaults for new 3DS titles");

    const auto sm3dl = Sm3dlTitleProfile(std::nullopt);
    Require(sm3dl.Name == "sm3dl" && sm3dl.SingleScreen &&
                sm3dl.BottomScreenPictureInPicture &&
                sm3dl.ReserveItemShortcut.ButtonMask != 0U &&
                sm3dl.MapCharacterShortcut.ButtonMask != 0U &&
                sm3dl.MapWorldTabShortcut && sm3dl.RightStickTurnsCamera &&
                sm3dl.CrouchJumpBuffer && sm3dl.ForegroundSpinSlices == 0U &&
                !sm3dl.ManualCompiledFunctions,
            "Sm3dlTitleProfile must preserve SM3DL defaults");

    StarboardCtr::TitleHooks sm3dlHooks{};
    sm3dlHooks.Identity.Slug = "sm3dl";
    Require(StarboardCtr::UsesSm3dlDefaultGrassRules(sm3dlHooks),
            "SM3DL must keep default grass rules when InstallGraphicsDefaults is null");
    sm3dlHooks.InstallGraphicsDefaults = +[] {};
    Require(!StarboardCtr::UsesSm3dlDefaultGrassRules(sm3dlHooks),
            "custom InstallGraphicsDefaults must override SM3DL default grass rules");

    StarboardCtr::TitleHooks genericHooks{};
    genericHooks.Identity.Slug = "mygame";
    Require(!StarboardCtr::UsesSm3dlDefaultGrassRules(genericHooks),
            "generic port must not receive SM3DL default grass rules without opt-in");
    genericHooks.EnableDefaultGrassRules = true;
    Require(StarboardCtr::UsesSm3dlDefaultGrassRules(genericHooks),
            "explicit EnableDefaultGrassRules must opt into default grass rules");
}

// --- Frame boundary (ctr_frame_boundary.h) --------------------------------
// The executable detected the end of a frame only by SM3DL PCs (0x00417014...),
// which do not exist in another code.bin. The generic provider uses the
// framebuffer commit in GSP presented at VBlank; SM3DL stays on the PCs.
void TestFrameBoundaryProviderSelection() {
    for (const std::optional<uint64_t> titleId :
         {std::optional<uint64_t>{}, std::optional<uint64_t>{0x0004000000053F00ULL}}) {
        const auto profile = SelectCtrTitleProfile(titleId);
        Require(profile.FrameBoundary == CtrFrameBoundarySource::GspPresent &&
                    MakeFrameBoundaryProvider(profile)->Source() ==
                        CtrFrameBoundarySource::GspPresent &&
                    MakeFrameBoundaryProvider(profile)->GuestHookPcs().empty(),
                "title profile did not select the GSP frame boundary");
    }
}

void TestGspFrameBoundaryProvider() {
    GspPresentFrameBoundaryProvider gsp;
    // No commit: a VBlank does not close a frame (loading, waiting for VBlank).
    Require(!gsp.ObserveVBlank() && !gsp.ObserveVBlank() &&
                gsp.Stats().Boundaries == 0U && gsp.Stats().VBlanks == 2U,
            "a VBlank without a framebuffer commit closed a frame");
    Require(!gsp.ObserveGuestBlock(0x00417014U),
            "the GSP provider reacted to an SM3DL guest PC");
    // Top and bottom in the same VBlank: a single frame.
    gsp.ObserveFramebufferCommit(0U, FrameBoundaryCommitKind::SharedMemoryInfo);
    gsp.ObserveFramebufferCommit(1U, FrameBoundaryCommitKind::SharedMemoryInfo);
    Require(gsp.ObserveVBlank() && gsp.Stats().Boundaries == 1U &&
                gsp.Stats().FirstBoundaryVBlank == 3U &&
                gsp.Stats().ScreenCommits[0] == 1U &&
                gsp.Stats().ScreenCommits[1] == 1U,
            "top and bottom commits of one VBlank were not one frame");
    // 60 frames/s: one commit per VBlank.
    for (int frame = 0; frame < 4; ++frame) {
        gsp.ObserveFramebufferCommit(0U, FrameBoundaryCommitKind::SharedMemoryInfo);
        Require(gsp.ObserveVBlank(), "a 60 Hz commit did not close a frame");
    }
    // 30 frames/s: one commit every two VBlanks (direct SetBufferSwap).
    for (int frame = 0; frame < 3; ++frame) {
        Require(!gsp.ObserveVBlank(), "an idle VBlank closed a frame");
        gsp.ObserveFramebufferCommit(0U, FrameBoundaryCommitKind::SetBufferSwap);
        Require(gsp.ObserveVBlank(), "a 30 Hz commit did not close a frame");
    }
    const auto& stats = gsp.Stats();
    Require(stats.Boundaries == 8U && stats.VBlanks == 13U &&
                stats.MinimumIntervalVBlanks == 1U &&
                stats.MaximumIntervalVBlanks == 2U &&
                stats.IntervalHistogram[0] == 4U &&
                stats.IntervalHistogram[1] == 3U &&
                stats.SetBufferSwapCommits == 3U &&
                stats.SharedMemoryCommits == 6U &&
                stats.LastBoundaryVBlank == 13U,
            "the GSP frame boundary rhythm statistics are wrong");
    // A long pause (5+ VBlanks without a frame) is counted in the last bucket.
    for (int idle = 0; idle < 6; ++idle) {
        gsp.ObserveVBlank();
    }
    gsp.ObserveFramebufferCommit(0U, FrameBoundaryCommitKind::SetBufferSwap);
    Require(gsp.ObserveVBlank() && gsp.Stats().IntervalHistogram[4] == 1U &&
                gsp.Stats().MaximumIntervalVBlanks == 7U,
            "a long frame did not reach the 5+ interval bucket");
}

// An interrupt before the title registers its GSP relay queue is dropped,
// not a failure (the window loop stopped on "native VBlank could not enter
// the GSP relay queue" when a title's boot outlasted a refresh).
void TestGspInterruptBeforeRelayQueue() {
    GspPresentFrameBoundaryProvider frameBoundary;
    NativeA32CtrHostConfig config = MakeConfig();
    config.FrameBoundary = &frameBoundary;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    auto& memory = process.Memory();
    Require(host.SignalVBlank(memory) && frameBoundary.Stats().VBlanks == 1U &&
                host.SignalPicaInterrupt(memory, Sm3dlPicaInterruptId::P3d),
            "an interrupt before the GSP relay queue failed instead of being dropped");
}

void TestDeferredRawTextureCopyBeforeDisplayTransfer() {
    // Regression test: back-to-back TextureCopy (RT -> FCRAM scratch, deferred
    // to GPU) followed immediately by DisplayTransfer (FCRAM scratch -> linear
    // CPU dst) inside a single TriggerCmdReqQueue burst must fire
    // OnDeferredRawTextureCopy and hold async GX before Cmd 2 reads scratch,
    // so Cmd 2 observes the lazy GPU-materialized bytes instead of zeros.
    constexpr uint32_t kRtAddr = 0x1F000000U;
    constexpr uint32_t kScratchAddr = 0x14040000U;
    constexpr uint32_t kScratch2Addr = 0x14041000U;
    constexpr uint32_t kLinearDstAddr = 0x14050000U;
    constexpr uint32_t kTileBytes = 8U * 8U * 4U; // 8x8 RGBA8 = 256 bytes

    struct FakeRawCopySink final : Sm3dlPicaPacketSink {
        uint32_t RenderTargetAddress = 0U;
        std::vector<Sm3dlPicaDisplayTransfer> SeenTransfers;
        bool SubmitDrawPacket(const Sm3dlPicaDrawPacket&, std::string*) override {
            return true;
        }
        bool SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite&,
                                         std::string*) override {
            return true;
        }
        bool SubmitDisplayTransfer(const Sm3dlPicaDisplayTransfer& transfer,
                                   bool* deferredToGpu, std::string*,
                                   bool* cpuCopySuppressed) override {
            SeenTransfers.push_back(transfer);
            if (cpuCopySuppressed != nullptr) {
                *cpuCopySuppressed = false;
            }
            if (deferredToGpu != nullptr) {
                *deferredToGpu = (transfer.TextureCopyBytes != 0U &&
                                  transfer.InputAddress == RenderTargetAddress);
            }
            return true;
        }
    };

    FakeRawCopySink sink;
    sink.RenderTargetAddress = kRtAddr;
    Sm3dlNativePicaFrontend picaFrontend;
    picaFrontend.SetPacketSink(&sink);

    FakePicaAsync picaAsync;
    picaAsync.Accept = true;

    std::array<uint8_t, kTileBytes> gpuTiledBytes{};
    for (uint32_t i = 0U; i < 64U; ++i) {
        // Unique non-zero RGBA8 pixel per Morton index so detiling is verified.
        gpuTiledBytes[i * 4U + 0U] = static_cast<uint8_t>(0x10U + i);
        gpuTiledBytes[i * 4U + 1U] = static_cast<uint8_t>(0x80U + i);
        gpuTiledBytes[i * 4U + 2U] = static_cast<uint8_t>(0xC0U ^ i);
        gpuTiledBytes[i * 4U + 3U] = 0xFFU;
    }

    NativeA32Memory* memoryPtr = nullptr;
    uint32_t callbackCalls = 0U;
    uint32_t readbackCalls = 0U;
    bool callbackShouldFail = false;
    bool sawCmd2BeforeCallback = false;

    NativeA32CtrHostConfig config = MakeConfig();
    config.PicaFrontend = &picaFrontend;
    config.PicaAsync = &picaAsync;
    config.HoldPicaAsyncOnTextureCopy = true;
    config.OnDeferredRawTextureCopy = [&](std::string* errorOut) -> bool {
        ++callbackCalls;
        if (sink.SeenTransfers.size() != 1U) {
            sawCmd2BeforeCallback = true;
        }
        if (callbackShouldFail) {
            if (errorOut != nullptr) {
                *errorOut = "forced deferred raw texture copy failure";
            }
            return false;
        }
        const uint32_t dstAddr = sink.SeenTransfers.back().OutputAddress;
        const uint32_t bytes = sink.SeenTransfers.back().TextureCopyBytes;
        const std::array<std::pair<uint32_t, size_t>, 1> ranges{{{dstAddr, bytes}}};
        return memoryPtr->DeferWrites(
            ranges, [dstAddr, &readbackCalls, &gpuTiledBytes](uint32_t address,
                                                              std::span<uint8_t> out) -> bool {
                ++readbackCalls;
                if (address < dstAddr) {
                    return false;
                }
                const uint32_t offset = address - dstAddr;
                if (offset + out.size() > gpuTiledBytes.size()) {
                    return false;
                }
                std::memcpy(out.data(), gpuTiledBytes.data() + offset, out.size());
                return true;
            });
    };

    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    memoryPtr = &memory;

    std::string mapError;
    Require(memory.MapRegion({"vram_rt", kRtAddr, 0x1000U, true, false, {}}, &mapError) &&
                memory.MapRegion({"fcram_scratch", kScratchAddr, 0x2000U, true, false, {}}, &mapError) &&
                memory.MapRegion({"fcram_linear", kLinearDstAddr, 0x1000U, true, false, {}}, &mapError),
            mapError);

    const uint32_t srv = OpenSrv(guest);
    uint32_t gsp = 0U;
    Require(GetServiceHandle(guest, srv, "gsp::Gpu", &gsp) == NativeA32HostAction::Resume && gsp != 0U,
            "gsp::Gpu was not opened for deferred raw copy test");
    guest.State(0).r[1] = 0U;
    Require(guest.Svc(0, 0x17) == NativeA32HostAction::Resume, "cannot create GSP event");
    const uint32_t interruptEvent = guest.State(0).r[1];
    Require(memory.Write32(0x1FF82080U, 0x00130042U) &&
                memory.Write32(0x1FF82084U, 1U) &&
                memory.Write32(0x1FF82088U, 0U) &&
                memory.Write32(0x1FF8208CU, interruptEvent),
            "cannot write RegisterInterruptRelayQueue");
    guest.State(0).r[0] = gsp;
    uint32_t sharedMemory = 0U;
    Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82090U, &sharedMemory) && sharedMemory != 0U,
            "RegisterInterruptRelayQueue failed");
    auto& state = guest.State(0);
    state.r[0] = sharedMemory;
    state.r[1] = 0x10000000U;
    state.r[2] = 3U;
    state.r[3] = 0x10000000U;
    Require(guest.Svc(0, 0x1F) == NativeA32HostAction::Resume, "cannot map GSP shared memory");

    constexpr uint32_t kQueueAddr = 0x10000800U;
    const auto writePacket = [&](uint32_t slot, const std::array<uint32_t, 8>& words) {
        const uint32_t addr = kQueueAddr + 0x20U + slot * 0x20U;
        for (size_t i = 0U; i < words.size(); ++i) {
            Require(memory.Write32(addr + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write GSP command packet");
        }
    };
    const auto triggerQueue = [&](uint32_t count) {
        Require(memory.Write32(kQueueAddr, count << 8U) &&
                    memory.Write32(0x1FF82080U, 0x000C0000U),
                "cannot write TriggerCmdReqQueue header");
        state.r[0] = gsp;
        return guest.Svc(0, 0x32);
    };

    // 1. Back-to-back TextureCopy(RT -> scratch) + DisplayTransfer(scratch -> linearDst)
    //    in one TriggerCmdReqQueue burst.
    Require(memory.Fill(kScratchAddr, kTileBytes, 0U) &&
                memory.Fill(kLinearDstAddr, kTileBytes, 0U),
            "cannot zero scratch and linearDst");
    // Cmd 1: TextureCopy (id 4): p0=src, p1=dst, p2=size, p3=inDim(0), p4=outDim(0), p5=flags(8)
    writePacket(0U, {4U, kRtAddr, kScratchAddr, kTileBytes, 0U, 0U, 8U, 0U});
    // Cmd 2: DisplayTransfer (id 3): p0=src, p1=dst, p2=inSize(8x8), p3=outSize(8x8), p4=flags(0=tiled->linear RGBA8)
    writePacket(1U, {3U, kScratchAddr, kLinearDstAddr, (8U << 16U) | 8U, (8U << 16U) | 8U, 0U, 0U, 0U});
    // FakePicaAsync holds once HoldForRefreshes is called (mirroring NativePicaGxWorker).
    picaAsync.Accept = true;
    picaAsync.Hold = 0U;
    // Wrap FakePicaAsync::Accepts behavior by disabling Accept once Hold is triggered?
    // Verify HoldForRefreshes is called on Cmd 1 and Cmd 2 runs synchronously when Accepts() respects Hold.
    Require(triggerQueue(2U) == NativeA32HostAction::Resume,
            "back-to-back TextureCopy + DisplayTransfer burst failed");
    Require(picaAsync.Hold == 240U && picaAsync.Jobs.empty(),
            "TextureCopy must hold async GX so subsequent DisplayTransfer runs synchronously");
    Require(callbackCalls == 1U && !sawCmd2BeforeCallback,
            "OnDeferredRawTextureCopy must fire synchronously before Cmd 2 runs");
    Require(readbackCalls >= 1U,
            "Cmd 2 DisplayTransfer did not trigger lazy deferred readback on scratch");

    std::array<uint8_t, kTileBytes> linearOut{};
    Require(memory.ReadBytes(kLinearDstAddr, linearOut), "cannot read linearDst");
    // Verify exact Morton->linear detiled pixels (Morton 0->(0,0), 1->(1,0), 2->(0,1), 3->(1,1)).
    const auto expectPixel = [&](uint32_t x, uint32_t y, uint32_t mortonIndex) {
        const size_t dstOff = (static_cast<size_t>(y) * 8U + x) * 4U;
        const size_t srcOff = static_cast<size_t>(mortonIndex) * 4U;
        return linearOut[dstOff + 0U] == gpuTiledBytes[srcOff + 0U] &&
               linearOut[dstOff + 1U] == gpuTiledBytes[srcOff + 1U] &&
               linearOut[dstOff + 2U] == gpuTiledBytes[srcOff + 2U] &&
               linearOut[dstOff + 3U] == gpuTiledBytes[srcOff + 3U];
    };
    Require(expectPixel(0U, 0U, 0U) && expectPixel(1U, 0U, 1U) &&
                expectPixel(0U, 1U, 2U) && expectPixel(1U, 1U, 3U),
            "linearDst did not receive GPU-materialized detiled bytes from deferred TextureCopy");

    // 2. GPU-only TextureCopy (no subsequent CPU read): callback arms DeferWrites
    //    with zero GPU readback stall (readbackCalls must not increment).
    sink.SeenTransfers.clear();
    const uint32_t readbacksBeforeGpuOnly = readbackCalls;
    writePacket(0U, {4U, kRtAddr, kScratch2Addr, kTileBytes, 0U, 0U, 8U, 0U});
    Require(triggerQueue(1U) == NativeA32HostAction::Resume,
            "GPU-only deferred TextureCopy failed");
    Require(callbackCalls == 2U && readbackCalls == readbacksBeforeGpuOnly,
            "GPU-only deferred TextureCopy must arm DeferWrites without triggering GPU readback");

    // 3. Failure in OnDeferredRawTextureCopy must abort TriggerCmdReqQueue cleanly
    //    before executing Cmd 2.
    sink.SeenTransfers.clear();
    callbackShouldFail = true;
    writePacket(0U, {4U, kRtAddr, kScratchAddr, kTileBytes, 0U, 0U, 8U, 0U});
    writePacket(1U, {3U, kScratchAddr, kLinearDstAddr, (8U << 16U) | 8U, (8U << 16U) | 8U, 0U, 0U, 0U});
    Require(triggerQueue(2U) == NativeA32HostAction::Fault &&
                sink.SeenTransfers.size() == 1U,
            "failing OnDeferredRawTextureCopy must fault before executing Cmd 2");
}

void TestHostReportsGspFrameBoundaries() {
    GspPresentFrameBoundaryProvider frameBoundary;
    NativeA32CtrHostConfig config = MakeConfig();
    config.FrameBoundary = &frameBoundary;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t gsp = 0;
    Require(GetServiceHandle(guest, srv, "gsp::Gpu", &gsp) ==
                    NativeA32HostAction::Resume &&
                gsp != 0,
            "gsp::Gpu was not opened");
    guest.State(0).r[1] = 0;
    Require(guest.Svc(0, 0x17) == NativeA32HostAction::Resume,
            "cannot create the GSP interrupt event");
    const uint32_t interruptEvent = guest.State(0).r[1];
    Require(memory.Write32(0x1FF82080, 0x00130042) &&
                memory.Write32(0x1FF82084, 1) &&
                memory.Write32(0x1FF82088, 0) &&
                memory.Write32(0x1FF8208C, interruptEvent),
            "cannot write GSP:RegisterInterruptRelayQueue");
    guest.State(0).r[0] = gsp;
    uint32_t sharedMemory = 0;
    Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82090, &sharedMemory) && sharedMemory != 0,
            "GSP:RegisterInterruptRelayQueue failed");
    auto& state = guest.State(0);
    state.r[0] = sharedMemory;
    state.r[1] = 0x10000000;
    state.r[2] = 3;
    state.r[3] = 0x10000000;
    Require(guest.Svc(0, 0x1F) == NativeA32HostAction::Resume &&
                memory.IsWritable(0x10000000, 0x1000),
            "cannot map the GSP shared memory");

    // VBlank without a commit: no boundary.
    Require(host.SignalVBlank(memory) && frameBoundary.Stats().VBlanks == 1U &&
                frameBoundary.Stats().Boundaries == 0U,
            "a VBlank without a framebuffer commit closed a frame");
    // nngx: framebuffer info "dirty" in the shared memory (top and bottom).
    const auto publish = [&](uint32_t screen) {
        const uint32_t update = 0x10000200U + screen * 0x40U;
        const uint32_t info = update + 4U + 0x1CU;
        Require(memory.Write8(update, 1) && memory.Write8(update + 1U, 1) &&
                    memory.Write32(info, 1) &&
                    memory.Write32(info + 4U, 0x14002000) &&
                    memory.Write32(info + 8U, 0x14002000) &&
                    memory.Write32(info + 12U, 720) &&
                    memory.Write32(info + 16U, 2) &&
                    memory.Write32(info + 20U, 1),
                "cannot publish a shared framebuffer update");
    };
    publish(0U);
    publish(1U);
    Require(host.SignalVBlank(memory) && frameBoundary.Stats().Boundaries == 1U &&
                frameBoundary.Stats().SharedMemoryCommits == 2U &&
                frameBoundary.Stats().LastBoundaryVBlank == 2U,
            "the shared-memory framebuffer commit did not close one frame");
    Require(host.SignalVBlank(memory) && frameBoundary.Stats().Boundaries == 1U,
            "an acknowledged framebuffer update closed a second frame");
    // libctru: gsp::Gpu SetBufferSwap, presented at the next VBlank.
    Require(memory.Write32(0x1FF82080, 0x00050200) &&
                memory.Write32(0x1FF82084, 0) &&
                memory.Write32(0x1FF82088, 0) &&
                memory.Write32(0x1FF8208C, 0x14001000) &&
                memory.Write32(0x1FF82090, 0x14001000) &&
                memory.Write32(0x1FF82094, 960) &&
                memory.Write32(0x1FF82098, 0) &&
                memory.Write32(0x1FF8209C, 0) &&
                memory.Write32(0x1FF820A0, 0),
            "cannot write GSP:SetBufferSwap");
    guest.State(0).r[0] = gsp;
    Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume &&
                frameBoundary.Stats().SetBufferSwapCommits == 1U &&
                frameBoundary.Stats().Boundaries == 1U,
            "GSP:SetBufferSwap was not seen as a framebuffer commit");
    Require(host.SignalVBlank(memory) && frameBoundary.Stats().Boundaries == 2U &&
                frameBoundary.Stats().MaximumIntervalVBlanks == 2U,
            "the SetBufferSwap commit did not close a frame at the VBlank");
}

// Library applet transitions: ReleaseRight,
// ImportDisplayCaptureInfo, SaveVramSysArea, then RestoreVramSysArea and
// AcquireRight when the applet has closed.
// Commands that titles send and
// that only the logging stub answered: under SM3DL's strict profile (no stub)
// each is answered by name.
void TestNamedCacheAndDaemonCommands() {
    NativeA32CtrHostConfig config = MakeConfig();
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t gsp = 0, dsp = 0, ndm = 0;
    Require(GetServiceHandle(guest, srv, "gsp::Gpu", &gsp) == NativeA32HostAction::Resume &&
                GetServiceHandle(guest, srv, "dsp::DSP", &dsp) == NativeA32HostAction::Resume &&
                GetServiceHandle(guest, srv, "ndm:u", &ndm) == NativeA32HostAction::Resume,
            "gsp::Gpu, dsp::DSP or ndm:u was not opened");
    constexpr uint32_t command = 0x1FF82080, data = 0x0FF00400;
    const auto call = [&](uint32_t session, std::vector<uint32_t> words, std::string_view name) {
        for (size_t i = 0; i < words.size(); ++i)
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]), "cannot write a command");
        guest.State(0).r[0] = session;
        uint32_t header = 0, result = 1;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume && memory.Read32(command, &header) &&
                    memory.Read32(command + 4U, &result) && result == 0U &&
                    header == ((words[0] & 0xFFFF0000U) | 0x40U) &&
                    host.SvcEvents().back().Name.find(name) != std::string::npos,
                std::string(name) + " was not answered by name");
    };
    call(gsp, {0x001F0082U, data, 0x100U, 0U, 0xFFFF8001U}, ":StoreDataCache");
    call(dsp, {0x00130082U, data, 0x100U, 0U, 0xFFFF8001U}, ":FlushDataCache");
    call(dsp, {0x00140082U, data, 0x100U, 0U, 0xFFFF8001U}, ":InvalidateDataCache");
    call(ndm, {0x00060040U, 6U}, ":SuspendDaemons:mask=6");
    call(ndm, {0x00070040U, 1U}, ":ResumeDaemons:mask=1");
    call(ndm, {0x00140040U, 0xFU}, ":OverrideDefaultDaemons:mask=15");
    call(srv, {0x00090040U, 0x215U}, ":Subscribe:0x00000215");
    call(srv, {0x000A0040U, 0x215U}, ":Unsubscribe:0x00000215");
    // A range the process does not map is not a cache flush.
    Require(memory.Write32(command, 0x00130082U) && memory.Write32(command + 4U, 0x7FF00000U) &&
                memory.Write32(command + 8U, 0x100U) && memory.Write32(command + 12U, 0U) &&
                memory.Write32(command + 16U, 0xFFFF8001U),
            "cannot write the unmapped flush");
    guest.State(0).r[0] = dsp;
    Require(guest.Svc(0, 0x32) != NativeA32HostAction::Resume, "dsp FlushDataCache of unmapped memory resumed");
}

// gsp::Gpu ReadHWRegs, as Azahar: the registers the game wrote with
// WriteHWRegs and WriteHWRegsWithMask, 0 for the others, into static buffer 0.
void TestGspReadHardwareRegisters() {
    Sm3dlNativePicaFrontend picaFrontend;
    NativeA32CtrHostConfig config = MakeConfig();
    config.PicaFrontend = &picaFrontend;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t gsp = 0;
    Require(GetServiceHandle(guest, srv, "gsp::Gpu", &gsp) == NativeA32HostAction::Resume && gsp != 0,
            "gsp::Gpu was not opened");
    constexpr uint32_t values = 0x0FF00400U, masks = 0x0FF00440U, output = 0x0FF00500U;
    const auto call = [&](std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(0x1FF82080U + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write a gsp::Gpu command");
        }
        guest.State(0).r[0] = gsp;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume, "a gsp::Gpu request did not resume");
        std::array<uint32_t, 4> reply{};
        for (size_t i = 0; i < reply.size(); ++i) {
            Require(memory.Read32(0x1FF82080U + static_cast<uint32_t>(i * 4U), &reply[i]),
                    "cannot read the gsp::Gpu reply");
        }
        return reply;
    };
    Require(memory.Write32(values, 0x11111111U) && memory.Write32(values + 4U, 0x22222222U) &&
                call({0x00010082U, 0x400050U, 8U, (8U << 14U) | 2U, values})[1] == 0U,
            "WriteHWRegs failed");
    Require(memory.Write32(values, 0xABCD0000U) && memory.Write32(masks, 0xFFFF0000U) &&
                call({0x00020084U, 0x400054U, 4U, (4U << 14U) | 2U, values, (4U << 14U) | (1U << 10U) | 2U,
                      masks})[1] == 0U,
            "WriteHWRegsWithMask failed");
    // Each read fills static buffer 0 (0x80 bytes at output) over 0xAA bytes.
    const auto read = [&](uint32_t base, uint32_t size) {
        Require(memory.WriteBytes(output, std::vector<uint8_t>(0x90U, 0xAAU)) &&
                    memory.Write32(0x1FF82180U, (0x80U << 14U) | 2U) && memory.Write32(0x1FF82184U, output),
                "cannot set static buffer 0");
        return call({0x00040080U, base, size});
    };
    const auto word = [&](uint32_t offset) {
        uint32_t value = 0;
        Require(memory.Read32(output + offset, &value), "cannot read static buffer 0");
        return value;
    };
    Require(read(0x400050U, 0xCU) == std::array<uint32_t, 4>{0x00040042U, 0U, (0xCU << 14U) | 2U, output} &&
                word(0) == 0x11111111U && word(4) == 0xABCD2222U && word(8) == 0U && word(0xC) == 0xAAAAAAAAU,
            "ReadHWRegs did not return the written registers and 0 for 0x400058");
    Require(read(0x400000U, 0x100U)[2] == ((0x80U << 14U) | 2U) && word(0x50) == 0x11111111U &&
                word(0x7C) == 0U && word(0x80) == 0xAAAAAAAAU,
            "ReadHWRegs did not stop at 0x80 bytes");
    const auto error = [&](uint32_t base, uint32_t size) {
        const auto reply = read(base, size);
        return reply[0] == 0x00040040U && word(0) == 0xAAAAAAAAU ? reply[1] : 0U;
    };
    Require(error(0x400052U, 4U) == 0xE0E02A01U && error(0x420000U, 4U) == 0xE0E02A01U &&
                error(0x400050U, 6U) == 0xE0E02BF2U,
            "ReadHWRegs did not reject a misaligned or out-of-range request as Azahar");
}

// Async WriteHWRegs / WriteHWRegsWithMask while the GX worker is busy: queues
// inline hardware register write jobs without stalling Core 0 on WaitIdle(),
// keeps ReadHWRegs immediately coherent via mGspHardwareRegisters, applies
// exact values to Sm3dlNativePicaFrontend on SynchronizePicaAsync, and keeps
// synchronous error reporting for out-of-range or misaligned writes.
void TestGspAsyncHardwareRegisterWrites() {
    class BusyHwRegPicaAsync final : public NativeA32CtrPicaAsync {
      public:
        explicit BusyHwRegPicaAsync(Sm3dlNativePicaFrontend& frontend)
            : mFrontend(frontend) {}
        [[nodiscard]] bool Accepts() const noexcept override { return Accept; }
        void Submit(NativePicaGxJob job) override { Jobs.push_back(std::move(job)); }
        void WaitIdle() override {
            ++WaitIdleCalls;
            for (const auto& job : Jobs) {
                if (!job.IsHardwareRegisterWrite) {
                    continue;
                }
                NativePicaGxFinishedJob finished;
                finished.IsHardwareRegisterWrite = true;
                const size_t count =
                    std::min<size_t>(job.HwRegWordCount, job.HwRegValues.size());
                const std::span<const uint32_t> vals(job.HwRegValues.data(), count);
                if (job.HwRegHasMasks) {
                    const std::span<const uint32_t> msks(job.HwRegMasks.data(), count);
                    finished.Submitted = mFrontend.WriteHardwareRegistersWithMask(
                        job.HwRegBaseOffset, vals, msks, &finished.Error);
                } else {
                    finished.Submitted = mFrontend.WriteHardwareRegisters(
                        job.HwRegBaseOffset, vals, &finished.Error);
                }
                if (!finished.Submitted) {
                    Finished.push_back(std::move(finished));
                }
            }
            Jobs.clear();
            BusyFlag = false;
        }
        [[nodiscard]] bool Busy() const noexcept override { return BusyFlag; }
        [[nodiscard]] bool FinishedPending() const noexcept override {
            return !Finished.empty();
        }
        void HoldForRefreshes(uint32_t) noexcept override {}
        void TakeFinished(std::vector<NativePicaGxFinishedJob>& out) override {
            for (auto& finished : Finished) {
                out.push_back(std::move(finished));
            }
            Finished.clear();
        }

        Sm3dlNativePicaFrontend& mFrontend;
        bool Accept = true;
        bool BusyFlag = true;
        unsigned WaitIdleCalls = 0U;
        std::vector<NativePicaGxJob> Jobs;
        std::vector<NativePicaGxFinishedJob> Finished;
    };

    Sm3dlNativePicaFrontend picaFrontend;
    BusyHwRegPicaAsync picaAsync(picaFrontend);
    NativeA32CtrHostConfig config = MakeConfig();
    config.PicaFrontend = &picaFrontend;
    config.PicaAsync = &picaAsync;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t gsp = 0U;
    Require(GetServiceHandle(guest, srv, "gsp::Gpu", &gsp) == NativeA32HostAction::Resume &&
                gsp != 0U,
            "gsp::Gpu open failed for async HWRegs test");
    constexpr uint32_t valuesAddr = 0x0FF00400U;
    constexpr uint32_t masksAddr = 0x0FF00440U;
    constexpr uint32_t outputAddr = 0x0FF00500U;
    const auto sendGsp = [&](std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(0x1FF82080U + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write async HWRegs command");
        }
        guest.State(0).r[0] = gsp;
        return guest.Svc(0, 0x32);
    };
    const auto replyWord = [&](uint32_t index) {
        uint32_t v = 0U;
        Require(memory.Read32(0x1FF82080U + index * 4U, &v), "cannot read async HWRegs reply");
        return v;
    };

    // 1. Busy GX worker: WriteHWRegs and WriteHWRegsWithMask queue inline jobs
    //    with 0 WaitIdle() calls while updating mGspHardwareRegisters immediately.
    Require(memory.Write32(valuesAddr, 0x11223344U) &&
                memory.Write32(valuesAddr + 4U, 0x55667788U) &&
                sendGsp({0x00010082U, 0x400050U, 8U, (8U << 14U) | 2U, valuesAddr}) ==
                    NativeA32HostAction::Resume &&
                replyWord(1) == 0U,
            "async WriteHWRegs while busy failed");
    Require(picaAsync.WaitIdleCalls == 0U && picaAsync.Jobs.size() == 1U &&
                picaAsync.Jobs[0].IsHardwareRegisterWrite &&
                !picaAsync.Jobs[0].HwRegHasMasks &&
                picaAsync.Jobs[0].HwRegBaseOffset == 0x400050U &&
                picaAsync.Jobs[0].HwRegWordCount == 2U &&
                !picaFrontend.ReadHardwareRegister(0x400050U).has_value(),
            "WriteHWRegs did not queue asynchronously without WaitIdle");

    Require(memory.Write32(valuesAddr, 0xABCD0000U) &&
                memory.Write32(masksAddr, 0xFFFF0000U) &&
                sendGsp({0x00020084U, 0x400054U, 4U, (4U << 14U) | 2U, valuesAddr,
                         (4U << 14U) | (1U << 10U) | 2U, masksAddr}) ==
                    NativeA32HostAction::Resume &&
                replyWord(1) == 0U,
            "async WriteHWRegsWithMask while busy failed");
    Require(picaAsync.WaitIdleCalls == 0U && picaAsync.Jobs.size() == 2U &&
                picaAsync.Jobs[1].IsHardwareRegisterWrite &&
                picaAsync.Jobs[1].HwRegHasMasks &&
                picaAsync.Jobs[1].HwRegBaseOffset == 0x400054U &&
                picaAsync.Jobs[1].HwRegWordCount == 1U,
            "WriteHWRegsWithMask did not queue asynchronously without WaitIdle");

    // Immediate ReadHWRegs coherence while worker is still busy.
    Require(memory.Write32(0x1FF82180U, (0x80U << 14U) | 2U) &&
                memory.Write32(0x1FF82184U, outputAddr) &&
                sendGsp({0x00040080U, 0x400050U, 8U}) == NativeA32HostAction::Resume &&
                replyWord(1) == 0U,
            "ReadHWRegs while GX worker busy failed");
    uint32_t read0 = 0U, read1 = 0U;
    Require(memory.Read32(outputAddr, &read0) && memory.Read32(outputAddr + 4U, &read1) &&
                read0 == 0x11223344U && read1 == 0xABCD7788U,
            "ReadHWRegs did not immediately observe queued WriteHWRegs/WriteHWRegsWithMask values");
    Require(picaAsync.WaitIdleCalls == 0U, "ReadHWRegs unexpectedly stalled on WaitIdle");

    // SynchronizePicaAsync drains queued register writes into Sm3dlNativePicaFrontend.
    host.SynchronizePicaAsync(memory);
    Require(picaAsync.WaitIdleCalls == 1U &&
                picaFrontend.ReadHardwareRegister(0x400050U) == 0x11223344U &&
                picaFrontend.ReadHardwareRegister(0x400054U) == 0xABCD7788U,
            "SynchronizePicaAsync did not commit exact hardware register values to frontend");

    // 2. Idle GX worker: writes go synchronously directly to frontend without queuing.
    Require(!picaAsync.Busy() &&
                memory.Write32(valuesAddr, 0xCAFEBABEU) &&
                sendGsp({0x00010082U, 0x400060U, 4U, (4U << 14U) | 2U, valuesAddr}) ==
                    NativeA32HostAction::Resume &&
                replyWord(1) == 0U && picaAsync.Jobs.empty() &&
                picaFrontend.ReadHardwareRegister(0x400060U) == 0xCAFEBABEU,
            "idle WriteHWRegs did not execute synchronously onto frontend");

    // 3. Invalid bounds while busy still take the synchronous error path.
    picaAsync.BusyFlag = true;
    const unsigned waitsBeforeInvalid = picaAsync.WaitIdleCalls;
    Require(sendGsp({0x00010082U, 0x420000U, 4U, (4U << 14U) | 2U, valuesAddr}) !=
                    NativeA32HostAction::Resume &&
                picaAsync.WaitIdleCalls == waitsBeforeInvalid + 1U &&
                picaAsync.Jobs.empty(),
            "out-of-range WriteHWRegs while busy did not fall back to synchronous error path");

    // 4. DeliverFinishedPicaJobs skips FinishGspCommandPacket for successful
    //    hardware register writes and throws for failed ones.
    {
        NativePicaGxFinishedJob okJob;
        okJob.IsHardwareRegisterWrite = true;
        okJob.Submitted = true;
        picaAsync.Finished.push_back(okJob);
        Require(host.DeliverFinishedPicaJobs(memory) == 0U &&
                    !picaAsync.FinishedPending(),
                "DeliverFinishedPicaJobs did not skip FinishGspCommandPacket for HwReg write");

        NativePicaGxFinishedJob badJob;
        badJob.IsHardwareRegisterWrite = true;
        badJob.Submitted = false;
        badJob.Error = "simulated hwreg failure";
        picaAsync.Finished.push_back(badJob);
        bool threw = false;
        try {
            (void)host.DeliverFinishedPicaJobs(memory);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        Require(threw, "DeliverFinishedPicaJobs did not throw on failed HwReg write");
    }
}

void TestGspLibraryAppletCommands() {
    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t gsp = 0;
    uint32_t other = 0;
    Require(GetServiceHandle(guest, srv, "gsp::Gpu", &gsp) == NativeA32HostAction::Resume && gsp != 0 &&
                GetServiceHandle(guest, srv, "gsp::Gpu", &other) == NativeA32HostAction::Resume &&
                other != 0 && other != gsp,
            "two gsp::Gpu sessions were not opened");
    const auto call = [&](uint32_t session, std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(0x1FF82080U + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write a GSP command");
        }
        guest.State(0).r[0] = session;
        return guest.Svc(0, 0x32);
    };
    const auto word = [&](uint32_t index) {
        uint32_t value = 0;
        Require(memory.Read32(0x1FF82080U + index * 4U, &value), "cannot read a GSP reply");
        return value;
    };
    const auto acquire = [&](uint32_t session) {
        return call(session, {0x00160042U, 0U, 0U, 0xFFFF8001U}) == NativeA32HostAction::Resume &&
               word(0) == 0x00160040U && word(1) == 0U;
    };
    // Upper screen: buffer 1 shown (RGB565, stride 480); lower screen unset.
    Require(call(gsp, {0x00050200U, 0U, 1U, 0x18300000U, 0x18346500U, 480U, 2U, 1U, 0U}) ==
                    NativeA32HostAction::Resume &&
                word(1) == 0U,
            "SetBufferSwap of the upper screen failed");
    // Screen 2 does not exist: the request is ignored and succeeds (Azahar,
    // as the hardware), and the upper screen keeps its buffer.
    Require(call(gsp, {0x00050200U, 2U, 0U, 0x18400000U, 0x18400000U, 480U, 2U, 0U, 0U}) ==
                    NativeA32HostAction::Resume &&
                word(0) == 0x00050040U && word(1) == 0U && host.TopFramebuffer().has_value() &&
                host.TopFramebuffer()->AddressLeft == 0x18300000U,
            "SetBufferSwap of screen 2 was not ignored with success");
    Require(acquire(gsp), "AcquireRight failed");
    Require(call(gsp, {0x00170000U}) == NativeA32HostAction::Resume && word(0) == 0x00170040U &&
                word(1) == 0U,
            "ReleaseRight failed");
    // Released: another session may take the right.
    Require(acquire(other), "AcquireRight after ReleaseRight failed");
    Require(call(other, {0x00170000U}) == NativeA32HostAction::Resume && word(1) == 0U,
            "ReleaseRight of the second session failed");
    Require(memory.WriteBytes(0x1FF82088U, std::vector<uint8_t>(0x20, 0xAA)) &&
                call(gsp, {0x00180000U}) == NativeA32HostAction::Resume,
            "ImportDisplayCaptureInfo failed");
    const std::array<uint32_t, 10> capture{0x00180240U, 0U, 0x18300000U, 0x18346500U, 2U, 480U, 0U, 0U, 0U, 0U};
    for (uint32_t index = 0; index < capture.size(); ++index) {
        Require(word(index) == capture[index],
                "ImportDisplayCaptureInfo word " + std::to_string(index) + " is " + std::to_string(word(index)));
    }
    Require(call(gsp, {0x00190000U}) == NativeA32HostAction::Resume && word(0) == 0x00190040U &&
                word(1) == 0U,
            "SaveVramSysArea failed");
    Require(call(gsp, {0x001A0000U}) == NativeA32HostAction::Resume && word(0) == 0x001A0040U &&
                word(1) == 0U,
            "RestoreVramSysArea failed");
    Require(call(gsp, {0x00100040U, 0x203U}) == NativeA32HostAction::Resume &&
                word(0) == 0x00100040U && word(1) == 0U,
            "SetAxiConfigQoSMode failed");
    Require(call(gsp, {0x001C0040U, 1U}) == NativeA32HostAction::Resume &&
                word(0) == 0x001C0040U && word(1) == 0U,
            "SetLedForceOff failed");
    Require(acquire(gsp), "AcquireRight after the applet failed");
}

std::string Hex(uint32_t value) {
    char text[9];
    std::snprintf(text, sizeof(text), "%08x", value);
    return text;
}

// Some titles walk svcQueryMemory down from 0x0FFFF000 to the first free
// page below the stack. Blocks: neighbouring regions of one state and
// permission set are one block; an unmapped address is the free gap.
void TestQueryMemory() {
    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    std::string error;
    const bool mapped = process.MapRegion({"rodata", 0x00101000, 0x1000, false, false, {}}, &error) &&
                        process.MapRegion({"data_bss", 0x00102000, 0x1000, true, false, {}}, &error) &&
                        process.MapRegion({"ctr_vram", 0x1F000000, 0x2000, true, false, {}}, &error);
    Require(mapped, "cannot map rodata and data: " + error);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& state = guest.State(0);
    for (const auto& [address, size] : {std::pair{0x08000000U, 0x1000U}, std::pair{0x08001000U, 0x2000U}}) {
        state.r[0] = 3;  // commit
        state.r[1] = address;
        state.r[2] = 0;
        state.r[3] = size;
        state.r[4] = 3;
        Require(guest.Svc(0, 0x01) == NativeA32HostAction::Resume && state.r[0] == 0,
                "ControlMemory of the heap failed");
    }
    struct Expected {
        uint32_t Address, Base, Size, Permissions, State;
    };
    const std::array<Expected, 8> cases{{
        {0x00100800U, 0x00100000U, 0x1000U, 5U, 4U},           // text: code, read and execute
        {0x00101000U, 0x00101000U, 0x1000U, 1U, 4U},           // rodata: code, read
        {0x00102FFCU, 0x00102000U, 0x1000U, 3U, 5U},           // data: private
        {0x08000800U, 0x08000000U, 0x3000U, 3U, 5U},           // two heap commits, one block,
        {0x08002ABCU, 0x08000000U, 0x3000U, 3U, 5U},           // from either of them
        {0x0FF12000U, 0x0FF10000U, 0x4000U, 3U, 11U},          // the primary stack: locked
        {0x1F001000U, 0x1F000000U, 0x2000U, 1U, 3U},           // VRAM: static, read only
        {0x0E000000U, 0x08003000U, 0x0FF00000U - 0x08003000U, 0U, 0U},  // free, up to the stacks
    }};
    for (const auto& expected : cases) {
        state.r[0] = 0xFFFFFFFFU;
        state.r[2] = expected.Address;
        const auto action = guest.Svc(0, 0x02);
        Require(action == NativeA32HostAction::Resume && state.r[0] == 0U &&
                    state.r[1] == expected.Base && state.r[2] == expected.Size &&
                    state.r[3] == expected.Permissions && state.r[4] == expected.State && state.r[5] == 0U,
                "QueryMemory(0x" + Hex(expected.Address) + ") gave base 0x" + Hex(state.r[1]) + " size 0x" +
                    Hex(state.r[2]) + " permissions " + std::to_string(state.r[3]) + " state " +
                    std::to_string(state.r[4]));
    }
    state.r[2] = 0x50000000U;
    Require(guest.Svc(0, 0x02) == NativeA32HostAction::Resume && state.r[0] == 0xE0E01BF5U,
            "QueryMemory past the address space did not fail with an invalid address");
}

// Some SDKs map heap memory to a second address, protect the
// source while the alias is in use, then unmap it; the heap shrinks with
// FREE. Guest regions stay mapped: what is freed or unmapped is listed as free.
void TestControlMemoryMapAndFree() {
    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    auto& state = guest.State(0);
    const auto control = [&](uint32_t operation, uint32_t address0, uint32_t address1, uint32_t size,
                             uint32_t permissions) {
        state.r[0] = operation;
        state.r[1] = address0;
        state.r[2] = address1;
        state.r[3] = size;
        state.r[4] = permissions;
        return guest.Svc(0, 0x01);
    };
    const auto query = [&](uint32_t address) {
        state.r[0] = 0xFFFFFFFFU;
        state.r[2] = address;
        Require(guest.Svc(0, 0x02) == NativeA32HostAction::Resume && state.r[0] == 0U,
                "QueryMemory(0x" + Hex(address) + ") failed");
        return std::array<uint32_t, 4>{state.r[1], state.r[2], state.r[3], state.r[4]};
    };
    const auto expect = [&](uint32_t address, std::array<uint32_t, 4> block, std::string_view what) {
        const auto got = query(address);
        Require(got == block, std::string(what) + ": QueryMemory(0x" + Hex(address) + ") gave base 0x" +
                                  Hex(got[0]) + " size 0x" + Hex(got[1]) + " permissions " +
                                  std::to_string(got[2]) + " state " + std::to_string(got[3]));
    };
    const auto read = [&](uint32_t address) {
        uint32_t value = 0;
        Require(memory.Read32(address, &value), "cannot read 0x" + Hex(address));
        return value;
    };
    Require(control(3, 0x08000000, 0, 0x4000, 3) == NativeA32HostAction::Resume && state.r[0] == 0,
            "the heap commit failed");
    Require(memory.Write32(0x08001000, 0x11111111U) && memory.Write32(0x08002FFC, 0x22222222U) &&
                memory.Write32(0x08003000, 0x33333333U),
            "cannot write the heap");

    // MAP: the alias holds the source's bytes; states Alias and Aliased.
    Require(control(4, 0x10100000, 0x08001000, 0x2000, 3) == NativeA32HostAction::Resume &&
                state.r[0] == 0 && read(0x10100000) == 0x11111111U && read(0x10101FFC) == 0x22222222U,
            "MAP did not give the alias the source's bytes");
    expect(0x10100800, {0x10100000, 0x2000, 3, 9}, "the alias");
    expect(0x08001000, {0x08001000, 0x2000, 3, 8}, "the mapped source");
    Require(control(6, 0x08001000, 0, 0x2000, 0) == NativeA32HostAction::Resume && state.r[0] == 0,
            "PROTECT of the source failed");
    expect(0x08002000, {0x08001000, 0x2000, 0, 8}, "the protected source");
    Require(control(4, 0x10100000, 0x08003000, 0x1000, 3) == NativeA32HostAction::Resume &&
                state.r[0] == 0xE0A01BF5U,
            "MAP over a mapped alias did not fail with an invalid address state");

    // UNMAP copies the alias back; the range becomes free, the source private.
    Require(memory.Write32(0x10100004, 0x44444444U), "cannot write the alias");
    Require(control(5, 0x10100000, 0x08001000, 0x2000, 3) == NativeA32HostAction::Resume &&
                state.r[0] == 0 && read(0x08001004) == 0x44444444U && read(0x08001000) == 0x11111111U,
            "UNMAP did not copy the alias back to its source");
    expect(0x08002000, {0x08000000, 0x4000, 3, 5}, "the source after UNMAP");
    Require(query(0x10100000)[3] == 0U && query(0x10100000)[0] <= 0x10100000U &&
                query(0x10100000)[0] + query(0x10100000)[1] >= 0x10102000U,
            "the unmapped alias is not free");
    Require(control(5, 0x10100000, 0x08001000, 0x2000, 3) == NativeA32HostAction::Resume &&
                state.r[0] == 0xE0A01BF5U,
            "a second UNMAP did not fail with an invalid address state");
    // The same range maps again on its kept backing.
    Require(control(4, 0x10100000, 0x08001000, 0x1000, 1) == NativeA32HostAction::Resume &&
                state.r[0] == 0 && read(0x10100004) == 0x44444444U,
            "MAP on the kept backing of an old alias failed");
    expect(0x10100000, {0x10100000, 0x1000, 1, 9}, "the second alias");

    // FREE: the range turns free; committed again, it reads zero.
    Require(control(1, 0x08001000, 0, 0x1000, 0) == NativeA32HostAction::Resume &&
                state.r[0] == 0xE0A01BF5U,
            "FREE of a mapped source did not fail with an invalid address state");
    Require(control(1, 0x08003000, 0, 0x1000, 0) == NativeA32HostAction::Resume && state.r[0] == 0 &&
                state.r[1] == 0x08003000U,
            "FREE of the heap top failed");
    Require(query(0x08003000)[3] == 0U, "the freed heap is not free");
    Require(control(3, 0x08003000, 0, 0x1000, 3) == NativeA32HostAction::Resume && state.r[0] == 0 &&
                read(0x08003000) == 0U,
            "the heap committed again on freed backing was not zeroed");
    expect(0x08003000, {0x08002000, 0x2000, 3, 5}, "the heap committed again");

    // Argument errors as in Azahar.
    Require(control(1, 0x08000800, 0, 0x1000, 0) == NativeA32HostAction::Resume &&
                state.r[0] == 0xE0E01BF1U,
            "a misaligned FREE did not fail with a misaligned address");
    Require(control(4, 0x10200000, 0x00102000, 0x1000, 3) == NativeA32HostAction::Resume &&
                state.r[0] == 0xE0E01BF5U,
            "MAP of a source outside the heap did not fail with an invalid address");
    Require(control(6, 0x08000000, 0, 0x1000, 4) == NativeA32HostAction::Resume && state.r[0] == 0xE0E01BEEU,
            "PROTECT with execute permission did not fail with an invalid combination");

    // A savestate keeps the free ranges and the mapping.
    const auto saved = host.CaptureState();
    Require(control(5, 0x10100000, 0x08001000, 0x1000, 3) == NativeA32HostAction::Resume && state.r[0] == 0,
            "UNMAP before the restore failed");
    std::string error;
    Require(host.RestoreState(saved, process, &error), "the host state did not restore: " + error);
    expect(0x10100000, {0x10100000, 0x1000, 1, 9}, "the alias after a restore");
    Require(control(5, 0x10100000, 0x08001000, 0x1000, 3) == NativeA32HostAction::Resume && state.r[0] == 0,
            "the mapping did not survive the savestate");

    // An operation the host does not know stops the guest and names its arguments.
    NativeA32HostAction unknown{};
    CaptureStderr([&] { unknown = control(2, 0x08000000, 0, 0x1000, 3); });
    Require(unknown == NativeA32HostAction::Fault &&
                host.SvcEvents().back().Name ==
                    "ControlMemory:op=0x2:addr0=0x8000000:addr1=0x0:size=0x1000:perm=0x3",
            "an unknown ControlMemory operation did not name its arguments: " + host.SvcEvents().back().Name);
}


// Super Mario 3D Land: CreateMemoryBlock of a page of its own .bss
// (after 3365 SVCs).
void TestCreateMemoryBlockOfGuestMemory() {
    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    std::string error;
    Require(process.Memory().MapRegion(
                {"data", 0x00500000U, 0x2000, true, false, {}}, &error),
            error);
    GuestThreads guest{host, process};
    auto& state = guest.State(0);
    state.r[0] = 3;
    state.r[1] = 0x00501000U;
    state.r[2] = 0x1000;
    state.r[3] = 3;
    Require(guest.Svc(0, 0x1E) == NativeA32HostAction::Resume &&
                state.r[0] == 0 && state.r[1] != 0 &&
                host.SvcEvents().back().Handled &&
                host.SvcEvents().back().Detail == 0x00501000U,
            "CreateMemoryBlock did not wrap mapped guest memory");
    state.r[0] = state.r[1];
    Require(guest.Svc(0, 0x23) == NativeA32HostAction::Resume && state.r[0] == 0,
            "the CreateMemoryBlock handle cannot be closed");
    state.r[1] = 0;
    state.r[2] = 0x1000;
    Require(guest.Svc(0, 0x1E) != NativeA32HostAction::Resume,
            "CreateMemoryBlock accepted a kernel-allocated block");
    state.r[1] = 0x00600000U;
    Require(guest.Svc(0, 0x1E) != NativeA32HostAction::Resume,
            "CreateMemoryBlock accepted unmapped memory");
}

void TestThreadQueries() {
    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    guest.State(2).r[1] = 0xFFFF8000U;
    Require(guest.Svc(2, 0x0B) == NativeA32HostAction::Resume &&
                guest.State(2).r[0] == 0 && guest.State(2).r[1] == 0x31,
            "GetThreadPriority(current) is wrong");
    guest.State(1).r[1] = 0xFFFF8000U;
    Require(guest.Svc(1, 0x37) == NativeA32HostAction::Resume &&
                guest.State(1).r[1] == 0x101,
            "GetThreadId(current) is wrong");
    guest.State(0).r[1] = 0xFFFF8001U;
    Require(guest.Svc(0, 0x35) == NativeA32HostAction::Resume &&
                guest.State(0).r[1] == 0x28,
            "GetProcessId(current) is wrong");
    // Super Mario 3D Land stopped here (SVC 0x0C) after 751 SVCs.
    guest.State(1).r[0] = 0xFFFF8000U;
    guest.State(1).r[1] = 0x2C;
    Require(guest.Svc(1, 0x0C) == NativeA32HostAction::Resume &&
                guest.State(1).r[0] == 0 &&
                process.ThreadPriority(1) == std::optional<uint32_t>(0x2C),
            "SetThreadPriority(current) did not change the priority");
    guest.State(1).r[0] = 0xFFFF8000U;
    guest.State(1).r[1] = 0x40;
    Require(guest.Svc(1, 0x0C) == NativeA32HostAction::Resume &&
                guest.State(1).r[0] == 0xE0E01BFDU &&
                process.ThreadPriority(1) == std::optional<uint32_t>(0x2C),
            "SetThreadPriority accepted a priority above 0x3F");
    Require(guest.Svc(0, 0x0D) == NativeA32HostAction::Fault &&
                host.SvcEvents().back().Name ==
                    "unimplemented:GetThreadAffinityMask",
            "an unimplemented SVC is not named in the host fault");
}

// Titles may read the tick their process was created at
// (GetHandleInfo type 0), or read the linear-heap physical
// offset (GetProcessInfo type 20) and halt if the call fails.
void TestProcessAndHandleInfo() {
    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& state = guest.State(0);
    const auto info = [&](uint32_t svc, uint32_t handle, uint32_t type) {
        state.r[0] = 0xFFFFFFFFU;
        state.r[1] = handle;
        state.r[2] = type;
        Require(guest.Svc(0, svc) == NativeA32HostAction::Resume,
                "info SVC 0x" + std::to_string(svc) + " type " + std::to_string(type) + " did not resume");
        return state.r[0];
    };
    Require(info(0x2B, 0xFFFF8001U, 20) == 0U && state.r[1] == 0x0C000000U && state.r[2] == 0U,
            "GetProcessInfo(20) is not FCRAM 0x20000000 minus the linear heap at 0x14000000");
    Require(info(0x2B, 0xFFFF8001U, 0) == 0U && state.r[1] == 0x1000U && state.r[2] == 0U,
            "GetProcessInfo(0) is not the committed memory");
    Require(info(0x2B, 0xFFFF8001U, 4) == 0U && state.r[1] == 0U && state.r[2] == 0U,
            "GetProcessInfo(4) is not a valid zero");
    Require(info(0x2B, 0xFFFF8001U, 21) == 0xE0E01BF4U, "GetProcessInfo(21) is not unimplemented");
    Require(info(0x2B, 0xFFFF8001U, 9) == 0xD8E007EDU, "GetProcessInfo(9) is not an invalid type");
    host.AdvanceSystemTicks(0x123456789ULL);
    Require(info(0x29, 0xFFFF8001U, 0) == 0U && state.r[1] == 0U && state.r[2] == 0U,
            "GetHandleInfo(0) does not give the process creation tick 0");
    Require(info(0x29, 0xFFFF8001U, 1) == 0U && state.r[1] == 1U, "GetHandleInfo(1) is not one reference");
    Require(info(0x29, 0xFFFF8001U, 3) == 0xD8E007EDU, "GetHandleInfo(3) is not an invalid type");
    Require(info(0x29, 0x00012345U, 0) == 0xD8E007F7U, "GetHandleInfo of no handle is not an invalid handle");
}

// APT:GetSharedFont without console files: a 0x332000 block with the replacement
// font (CFNU, pointers relocated to 0x18000000), mapped read-only.
void TestAptGetSharedFont() {
    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t apt = 0;
    Require(GetServiceHandle(guest, srv, "APT:U", &apt) == NativeA32HostAction::Resume && apt != 0,
            "APT:U was not opened");
    const auto getSharedFont = [&](uint32_t* address, uint32_t* handle) {
        uint32_t header = 0, result = 1, descriptor = 1;
        Require(memory.Write32(0x1FF82080, 0x00440000U), "cannot write APT:GetSharedFont");
        guest.State(0).r[0] = apt;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume &&
                    memory.Read32(0x1FF82080, &header) && header == 0x00440082U &&
                    memory.Read32(0x1FF82084, &result) && result == 0U &&
                    memory.Read32(0x1FF82088, address) &&
                    memory.Read32(0x1FF8208C, &descriptor) && descriptor == 0U &&
                    memory.Read32(0x1FF82090, handle) && *handle != 0U,
                "APT:GetSharedFont response is wrong");
    };
    uint32_t address = 0, handle = 0;
    getSharedFont(&address, &handle);
    Require(address == 0x18000000U, "shared font address");
    auto& state = guest.State(0);
    state.r[0] = handle;
    state.r[1] = address;
    state.r[2] = 1U;            // read
    state.r[3] = 0x10000000U;   // DONTCARE
    Require(guest.Svc(0, 0x1F) == NativeA32HostAction::Resume && state.r[0] == 0U,
            "MapMemoryBlock of the shared font failed");
    uint32_t status = 0, region = 0, size = 0, magic = 0, tglp = 0;
    Require(memory.Read32(address, &status) && status == 2U &&
                memory.Read32(address + 4U, &region) && region == 1U &&
                memory.Read32(address + 8U, &size) && size == 0x2FD4E6U &&
                memory.Read32(address + 0x80U, &magic) && magic == 0x554E4643U &&
                memory.IsMapped(address, 0x332000U) && !memory.IsWritable(address, 4U),
            "shared font block contents");
    // FINF right after the CFNT header (0x14); the TGLP pointer is absolute.
    uint32_t tglpMagic = 0;
    Require(memory.Read32(address + 0x80U + 0x14U + 0x10U, &tglp) &&
                tglp > address && tglp < address + 0x332000U &&
                memory.Read32(tglp - 8U, &tglpMagic) && tglpMagic == 0x504C4754U,
            "shared font TGLP pointer is not relocated");
    // Second call: the same block (already mapped), no second copy.
    uint32_t again = 0, secondHandle = 0;
    getSharedFont(&again, &secondHandle);
    state.r[0] = secondHandle;
    state.r[1] = 0x18400000U;
    state.r[2] = 1U;
    state.r[3] = 0x10000000U;
    Require(again == address && guest.Svc(0, 0x1F) != NativeA32HostAction::Resume,
            "a second shared font block was mapped");

    // Address 0 lets the kernel choose: the font goes to the address
    // GetSharedFont returned. Another block has no such address.
    NativeA32CtrHostServices kernelHost(MakeConfig());
    NativeA32Process kernelProcess(registry, kernelHost);
    MakeGuestThreads(kernelProcess);
    GuestThreads kernelGuest{kernelHost, kernelProcess};
    const uint32_t kernelSrv = OpenSrv(kernelGuest);
    uint32_t kernelApt = 0;
    Require(GetServiceHandle(kernelGuest, kernelSrv, "APT:U", &kernelApt) == NativeA32HostAction::Resume,
            "APT:U was not opened in the second process");
    uint32_t fontHandle = 0, header = 0;
    auto& kernelState = kernelGuest.State(0);
    Require(kernelProcess.Memory().Write32(0x1FF82080, 0x00440000U), "cannot write APT:GetSharedFont");
    kernelState.r[0] = kernelApt;
    Require(kernelGuest.Svc(0, 0x32) == NativeA32HostAction::Resume &&
                kernelProcess.Memory().Read32(0x1FF82080, &header) && header == 0x00440082U &&
                kernelProcess.Memory().Read32(0x1FF82090, &fontHandle),
            "APT:GetSharedFont failed in the second process");
    kernelState.r[0] = fontHandle;
    kernelState.r[1] = 0U;
    kernelState.r[2] = 1U;
    kernelState.r[3] = 0x10000000U;
    uint32_t kernelMagic = 0;
    Require(kernelGuest.Svc(0, 0x1F) == NativeA32HostAction::Resume && kernelState.r[0] == 0U &&
                kernelProcess.Memory().Read32(0x18000080U, &kernelMagic) && kernelMagic == 0x554E4643U,
            "MapMemoryBlock of the shared font at address 0 did not map it at 0x18000000");
    kernelState.r[0] = 0xFFFF8001U;  // the current process is not a memory block
    kernelState.r[1] = 0U;
    Require(kernelGuest.Svc(0, 0x1F) != NativeA32HostAction::Resume &&
                kernelHost.SvcEvents().back().Name == "MapMemoryBlock:kernel-chosen-address-unsupported",
            "MapMemoryBlock at address 0 of another object was not named: " +
                kernelHost.SvcEvents().back().Name);

    // Expanded 96 MiB linear heap (0x14000000..0x1A000000) automatically moves
    // the shared font to 0x1B000000 so it never collides with linear allocations.
    NativeA32CtrHostConfig expandedConfig = MakeConfig();
    expandedConfig.LinearHeapSize = 0x06000000U;
    expandedConfig.ResourceLimitValues[1] = 0x06000000U;
    NativeA32CtrHostServices expandedHost(expandedConfig);
    NativeA32Process expandedProcess(registry, expandedHost);
    MakeGuestThreads(expandedProcess);
    GuestThreads expandedGuest{expandedHost, expandedProcess};
    const uint32_t expandedSrv = OpenSrv(expandedGuest);
    uint32_t expandedApt = 0;
    Require(GetServiceHandle(expandedGuest, expandedSrv, "APT:U", &expandedApt) == NativeA32HostAction::Resume,
            "APT:U was not opened in expanded-memory process");
    uint32_t expandedAddr = 0, expandedHandle = 0, expandedHeader = 0;
    auto& expandedState = expandedGuest.State(0);
    Require(expandedProcess.Memory().Write32(0x1FF82080, 0x00440000U), "cannot write expanded APT:GetSharedFont");
    expandedState.r[0] = expandedApt;
    Require(expandedGuest.Svc(0, 0x32) == NativeA32HostAction::Resume &&
                expandedProcess.Memory().Read32(0x1FF82080, &expandedHeader) && expandedHeader == 0x00440082U &&
                expandedProcess.Memory().Read32(0x1FF82088, &expandedAddr) && expandedAddr == 0x1B000000U &&
                expandedProcess.Memory().Read32(0x1FF82090, &expandedHandle) && expandedHandle != 0U,
            "expanded-memory APT:GetSharedFont did not relocate shared font to 0x1B000000");
    expandedState.r[0] = expandedHandle;
    expandedState.r[1] = 0U;
    expandedState.r[2] = 1U;
    expandedState.r[3] = 0x10000000U;
    uint32_t expandedMagic = 0, expandedTglp = 0, expandedTglpMagic = 0;
    Require(expandedGuest.Svc(0, 0x1F) == NativeA32HostAction::Resume && expandedState.r[0] == 0U &&
                expandedProcess.Memory().Read32(0x1B000080U, &expandedMagic) && expandedMagic == 0x554E4643U &&
                expandedProcess.Memory().Read32(0x1B000080U + 0x14U + 0x10U, &expandedTglp) &&
                expandedTglp > 0x1B000000U && expandedTglp < 0x1B332000U &&
                expandedProcess.Memory().Read32(expandedTglp - 8U, &expandedTglpMagic) &&
                expandedTglpMagic == 0x504C4754U,
            "expanded-memory MapMemoryBlock did not map and relocate shared font at 0x1B000000");
}

// --- Library applet in APT (Mii selector, 0x402) --------------------------
// SM3DL preloads the Mii selector and waits for GetAppletInfo to say
// "registered && loaded"; the stub zeroed the reply and the game waited
// forever. Azahar semantics (applet_manager.cpp, applets/mii_selector.cpp):
// Preload registers the HLE, Request receives Response with the capture block and
// StartLibraryApplet returns WakeupByExit with the default Mii.
// SDK calls around a library applet: ReplySleepQuery after each wakeup and
// SendCaptureBufferInfo before the start;
// SetAppCpuTimeLimit and SetScreenCapturePostPermission at boot.
// ReceiveCaptureBufferInfo takes the stored info.
void TestAptSleepCaptureAndCpuLimit() {
    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t apt = 0;
    Require(GetServiceHandle(guest, srv, "APT:U", &apt) == NativeA32HostAction::Resume && apt != 0,
            "APT:U was not opened");
    constexpr uint32_t command = 0x1FF82080;
    constexpr uint32_t input = 0x0FF00400;
    constexpr uint32_t output = 0x0FF00800;
    const auto call = [&](std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write APT command");
        }
        Require(memory.Write32(0x1FF82180, (0x40U << 14U) | 2U) && memory.Write32(0x1FF82184, output),
                "cannot write static buffer table");
        guest.State(0).r[0] = apt;
        return guest.Svc(0, 0x32) == NativeA32HostAction::Resume && guest.State(0).r[0] == 0U;
    };
    const auto word = [&](uint32_t index) {
        uint32_t value = 0;
        Require(memory.Read32(command + index * 4U, &value), "cannot read APT reply");
        return value;
    };
    Require(call({0x003E0080U, 0x300U, 0U}) && word(0) == 0x003E0040U && word(1) == 0U &&
                host.SvcEvents().back().Handled &&
                host.SvcEvents().back().Name.ends_with(":ReplySleepQuery:0x300:reply=0"),
            "ReplySleepQuery was not answered: " + host.SvcEvents().back().Name);

    std::vector<uint8_t> info(0x20);
    for (size_t i = 0; i < info.size(); ++i) info[i] = static_cast<uint8_t>(i + 1U);
    const auto send = [&]() {
        return memory.WriteBytes(input, info) && call({0x00400042U, 0x20U, (0x20U << 14U) | 2U, input}) &&
               word(0) == 0x00400040U && word(1) == 0U;
    };
    const auto receive = [&]() {
        Require(memory.WriteBytes(output, std::vector<uint8_t>(0x40, 0xEE)) && call({0x00410040U, 0x40U}) &&
                    word(0) == 0x00410082U && word(1) == 0U && word(3) == ((0x40U << 14U) | 2U) &&
                    word(4) == output,
                "ReceiveCaptureBufferInfo failed");
        std::vector<uint8_t> bytes(0x40);
        Require(memory.ReadBytes(output, bytes), "cannot read the received capture buffer info");
        return std::make_pair(word(2), bytes);
    };
    Require(send(), "SendCaptureBufferInfo failed");
    const auto [stored, bytes] = receive();
    std::vector<uint8_t> expected = info;
    expected.resize(0x40, 0U);
    Require(stored == 0x20U && bytes == expected,
            "ReceiveCaptureBufferInfo did not return the stored info padded with zeros");
    Require(receive().first == 0U, "ReceiveCaptureBufferInfo did not take the stored info");

    Require(call({0x00500040U, 1U}) && word(0) == 0x00500080U && word(1) == 0U && word(2) == 0U,
            "GetAppCpuTimeLimit before SetAppCpuTimeLimit is not 0");
    Require(call({0x004F0080U, 1U, 30U}) && word(0) == 0x004F0040U && word(1) == 0U,
            "SetAppCpuTimeLimit failed");
    Require(call({0x00500040U, 1U}) && word(2) == 30U, "GetAppCpuTimeLimit did not return the limit");

    // Some titles set the screen capture post permission at boot; 4 bits kept.
    Require(call({0x00560000U}) && word(0) == 0x00560080U && word(2) == 0U &&
                call({0x00550040U, 0x13U}) && word(0) == 0x00550040U && word(1) == 0U &&
                call({0x00560000U}) && word(2) == 3U,
            "the screen capture post permission was not kept");

    // GetTargetPlatform, CheckNew3DS and GetApplicationRunningMode: a New 3DS only
    // for a process with a New 3DS memory type (APPMEMTYPE 6 or 7).
    std::string mapError;
    Require(memory.MapRegion({"ctr_config_page", 0x1FF80000, 0x1000, true, false, {}}, &mapError),
            "cannot map the config page: " + mapError);
    for (const uint32_t type : {0U, 5U, 6U, 7U}) {
        Require(memory.Write32(0x1FF80030U, type), "cannot write APPMEMTYPE");
        const uint32_t expect = type >= 6U ? 1U : 0U;
        Require(call({0x01010000U}) && word(0) == 0x01010080U && word(1) == 0U && word(2) == expect &&
                    call({0x01020000U}) && word(0) == 0x01020080U && word(1) == 0U && word(2) == expect &&
                    call({0x01030000U}) && word(0) == 0x01030080U && word(1) == 0U && word(2) == 1U + expect,
                "GetTargetPlatform, CheckNew3DS and GetApplicationRunningMode do not follow APPMEMTYPE " +
                    std::to_string(type));
    }

    // A savestate keeps the limit, the permission and the stored info.
    Require(send(), "SendCaptureBufferInfo before the savestate failed");
    const auto saved = host.CaptureState();
    Require(call({0x004F0080U, 1U, 80U}) && call({0x00550040U, 1U}) && receive().first == 0x20U,
            "changes before the restore failed");
    std::string error;
    Require(host.RestoreState(saved, process, &error), "the host state did not restore: " + error);
    Require(call({0x00500040U, 1U}) && word(2) == 30U && receive().first == 0x20U &&
                call({0x00560000U}) && word(2) == 3U,
            "the CPU time limit, the permission or the capture buffer info did not survive a savestate");
}

// APT Wrap/Unwrap: AES-128-CCM with a zero key (Azahar without the console
// keys): wraps 0x60 bytes with the nonce at 0xC, nonce size 0xA
// (8 used). The expected bytes come from the Python cryptography package's
// AESCCM; the AES block is the FIPS-197 appendix C.1 example.
void TestAptWrapUnwrap() {
    CtrAesKey fipsKey{};
    CtrAesBlock fipsPlain{};
    for (size_t i = 0; i < 16U; ++i) {
        fipsKey[i] = static_cast<uint8_t>(i);
        fipsPlain[i] = static_cast<uint8_t>(i * 0x11U);
    }
    const CtrAesBlock fipsCipher{0x69, 0xC4, 0xE0, 0xD8, 0x6A, 0x7B, 0x04, 0x30,
                                 0xD8, 0xCD, 0xB7, 0x80, 0x70, 0xB4, 0xC5, 0x5A};
    Require(CtrAes128EncryptBlock(fipsPlain, fipsKey) == fipsCipher, "AES-128 differs from FIPS-197 C.1");

    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t apt = 0;
    Require(GetServiceHandle(guest, srv, "APT:U", &apt) == NativeA32HostAction::Resume && apt != 0,
            "APT:U was not opened");
    constexpr uint32_t command = 0x1FF82080;
    constexpr uint32_t plainAddress = 0x0FF00400;
    constexpr uint32_t wrappedAddress = 0x0FF00800;
    constexpr uint32_t backAddress = 0x0FF00C00;
    const auto call = [&](std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write APT command");
        }
        guest.State(0).r[0] = apt;
        return guest.Svc(0, 0x32) == NativeA32HostAction::Resume && guest.State(0).r[0] == 0U;
    };
    const auto word = [&](uint32_t index) {
        uint32_t value = 0;
        Require(memory.Read32(command + index * 4U, &value), "cannot read APT reply");
        return value;
    };
    // Plaintext 00..57 with the nonce 00..07 inserted at 0xC.
    std::vector<uint8_t> input;
    for (uint32_t i = 0; i < 0xCU; ++i) input.push_back(static_cast<uint8_t>(i));
    for (uint32_t i = 0; i < 8U; ++i) input.push_back(static_cast<uint8_t>(i));
    for (uint32_t i = 0xCU; i < 0x58U; ++i) input.push_back(static_cast<uint8_t>(i));
    Require(memory.WriteBytes(plainAddress, input), "cannot write the plaintext");
    Require(call({0x00460104U, 0x70U, 0x60U, 0xCU, 0xAU, 0x60AU, plainAddress, 0x70CU, wrappedAddress}) &&
                word(0) == 0x00460044U && word(1) == 0U && word(2) == 0x60AU && word(3) == plainAddress &&
                word(4) == 0x70CU && word(5) == wrappedAddress && host.SvcEvents().back().Handled,
            "APT Wrap was not answered: " + host.SvcEvents().back().Name);
    std::vector<uint8_t> wrapped(0x70);
    Require(memory.ReadBytes(wrappedAddress, wrapped), "cannot read the wrapped data");
    const std::vector<uint8_t> nonce{0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<uint8_t> cipherStart{0xBD, 0x8C, 0x25, 0x9E, 0x29, 0x7E, 0x72, 0x7A,
                                           0x46, 0x7A, 0x32, 0x8E, 0x7A, 0x7E, 0x65, 0x31};
    const std::vector<uint8_t> mac{0x31, 0x38, 0x56, 0xD8, 0xB2, 0x39, 0x32, 0xD5,
                                   0x97, 0xF1, 0x56, 0xA4, 0x13, 0x31, 0x92, 0x97};
    Require(std::equal(nonce.begin(), nonce.end(), wrapped.begin()) &&
                std::equal(cipherStart.begin(), cipherStart.end(), wrapped.begin() + 8) &&
                std::equal(mac.begin(), mac.end(), wrapped.end() - 16),
            "APT Wrap is not nonce, AES-CCM ciphertext and MAC");

    Require(memory.WriteBytes(backAddress, std::vector<uint8_t>(0x60, 0xEE)) &&
                call({0x00470104U, 0x60U, 0x70U, 0xCU, 0xAU, 0x70AU, wrappedAddress, 0x60CU, backAddress}) &&
                word(0) == 0x00470044U && word(1) == 0U && word(3) == wrappedAddress && word(5) == backAddress,
            "APT Unwrap was not answered: " + host.SvcEvents().back().Name);
    std::vector<uint8_t> back(0x60);
    Require(memory.ReadBytes(backAddress, back) && back == input, "APT Unwrap did not restore the input");

    // A changed byte fails the MAC: Azahar's PS error, nothing written.
    wrapped[0x20] ^= 1U;
    Require(memory.WriteBytes(wrappedAddress, wrapped) &&
                memory.WriteBytes(backAddress, std::vector<uint8_t>(0x60, 0xEE)) &&
                call({0x00470104U, 0x60U, 0x70U, 0xCU, 0xAU, 0x70AU, wrappedAddress, 0x60CU, backAddress}) &&
                word(0) == 0x00470044U && word(1) == 0xC9010401U,
            "APT Unwrap accepted a changed ciphertext");
    Require(memory.ReadBytes(backAddress, back) && back == std::vector<uint8_t>(0x60, 0xEE),
            "APT Unwrap wrote output after a MAC mismatch");
}

void TestAptLibraryAppletMiiSelector() {
    NativeA32CtrHostConfig config = MakeConfig();
    config.KernelWaitTimeouts = true;  // a wait with timeout 0 = a poll
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t apt = 0;
    Require(GetServiceHandle(guest, srv, "APT:U", &apt) == NativeA32HostAction::Resume && apt != 0,
            "APT:U was not opened");
    constexpr uint32_t command = 0x1FF82080;
    constexpr uint32_t input = 0x0FF00400;
    constexpr uint32_t output = 0x0FF00800;
    const auto call = [&](std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write APT command");
        }
        // The thread's static buffer 0 (output of Receive/GlanceParameter).
        Require(memory.Write32(0x1FF82180, (0x1000U << 14U) | 2U) &&
                    memory.Write32(0x1FF82184, output),
                "cannot write static buffer table");
        guest.State(0).r[0] = apt;
        return guest.Svc(0, 0x32);
    };
    const auto word = [&](uint32_t index) {
        uint32_t value = 0;
        Require(memory.Read32(command + index * 4U, &value), "cannot read APT reply");
        return value;
    };
    // Initialize(0x300) and the initial Wakeup, as the SDK does at boot.
    Require(call({0x00020080U, 0x300U, 0U}) == NativeA32HostAction::Resume &&
                word(0) == 0x00020043U && word(1) == 0U,
            "APT:Initialize failed");
    const uint32_t parameterEvent = word(4);
    Require(guest.Wait1(0, parameterEvent, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0U,
            "the parameter event was not signaled for the initial Wakeup");
    Require(call({0x000D0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume &&
                word(1) == 0U && word(3) == 1U,
            "the initial Wakeup was not received");
    Require(guest.Wait1(0, parameterEvent, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] != 0U,
            "the parameter event stayed signaled after the Wakeup");
    // Without a pending parameter, GlanceParameter is NoData (Azahar).
    Require(call({0x000E0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume &&
                word(0) == 0x000E0040U && word(1) == 0xC8A0CFEFU,
            "GlanceParameter without a parameter is not NoData");

    // Before the Preload the selector does not exist.
    Require(call({0x00060040U, 0x402U}) == NativeA32HostAction::Resume &&
                word(0) == 0x00060040U && word(1) == 0xC880CFFAU,
            "GetAppletInfo(0x402) before the preload is not NotFound");
    Require(call({0x00160040U, 0x402U}) == NativeA32HostAction::Resume &&
                word(0) == 0x00160040U && word(1) == 0U,
            "PreloadLibraryApplet(0x402) failed");
    Require(call({0x00160040U, 0x402U}) == NativeA32HostAction::Resume &&
                word(1) == 0xC8A0CFFCU,
            "a second PreloadLibraryApplet is not AlreadyExists");
    // EUR (SystemRegion 2): Mii selector 0x000400300000D102, NAND,
    // registered, loaded, position Library.
    Require(call({0x00060040U, 0x402U}) == NativeA32HostAction::Resume &&
                word(0) == 0x000601C0U && word(1) == 0U && word(2) == 0x0000D102U &&
                word(3) == 0x00040030U && word(4) == 0U && word(5) == 1U &&
                word(6) == 1U && word(7) == 1U,
            "GetAppletInfo(0x402) after the preload is not registered && loaded");
    // The SDK still calls PrepareToStart (AlreadyExists, as in Azahar) and
    // waits for IsRegistered(0x402) before StartLibraryApplet.
    Require(call({0x00180040U, 0x402U}) == NativeA32HostAction::Resume &&
                word(1) == 0xC8A0CFFCU,
            "PrepareToStartLibraryApplet after the preload is not AlreadyExists");
    const auto isRegistered = [&](uint32_t appletId) {
        Require(call({0x00090040U, appletId}) == NativeA32HostAction::Resume &&
                    word(0) == 0x00090080U && word(1) == 0U,
                "APT:IsRegistered failed");
        return word(2);
    };
    Require(isRegistered(0x402U) == 1U && isRegistered(0x300U) == 1U &&
                isRegistered(0x401U) == 0U && isRegistered(0x406U) == 0U,
            "IsRegistered does not follow the applet slots");

    // Request with the CaptureBufferInfo -> Response with the capture block.
    std::vector<uint8_t> capture(0x20, 0);
    capture[0] = 0x00; capture[1] = 0x80; capture[2] = 0x07;  // 0x78000 bytes
    Require(memory.WriteBytes(input, capture), "cannot write CaptureBufferInfo");
    Require(call({0x000C0104U, 0x300U, 0x402U, 2U, 0x20U, 0U, 0U, (0x20U << 14U) | 2U, input}) ==
                    NativeA32HostAction::Resume &&
                word(0) == 0x000C0040U && word(1) == 0U,
            "SendParameter(Request) to the Mii selector failed");
    Require(guest.Wait1(0, parameterEvent, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0U,
            "the Response did not signal the parameter event");
    // Savestate with the Response pending: consuming it and restoring brings it back.
    const auto saved = host.CaptureState();
    Require(call({0x000D0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume &&
                word(1) == 0U && word(3) == 3U,
            "the Response was not received before the restore");
    std::string error;
    Require(host.RestoreState(saved, process, &error),
            "a savestate with a pending APT parameter did not restore: " + error);
    Require(call({0x000E0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume &&
                word(0) == 0x000E0104U && word(1) == 0U && word(2) == 0x402U &&
                word(3) == 3U && word(4) == 0U && word(5) == 0x10U && word(6) != 0U,
            "GlanceParameter did not see the Response");
    Require(call({0x000D0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume &&
                word(0) == 0x000D0104U && word(1) == 0U && word(2) == 0x402U &&
                word(3) == 3U && word(5) == 0x10U && word(6) != 0U,
            "ReceiveParameter did not return the Response");
    const uint32_t captureBlock = word(6);
    auto& state = guest.State(0);
    state.r[0] = captureBlock;
    state.r[1] = 0x1A000000U;
    state.r[2] = 3U;
    state.r[3] = 3U;  // heap block: other_permissions RW, not DontCare (Azahar)
    Require(guest.Svc(0, 0x1F) == NativeA32HostAction::Resume && state.r[0] == 0U &&
                memory.IsWritable(0x1A000000U, 0x78000U),
            "the capture block from the Mii selector cannot be mapped");
    Require(call({0x000E0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume &&
                word(1) == 0xC8A0CFEFU,
            "ReceiveParameter did not consume the Response");

    // A title unmaps the capture block and maps a new one at the
    // same address for the next launch. The region stays dormant and is reused:
    // the same block keeps its bytes, another block starts from zero.
    const auto unmap = [&](uint32_t block) {
        state.r[0] = block;
        state.r[1] = 0x1A000000U;
        return guest.Svc(0, 0x20) == NativeA32HostAction::Resume && state.r[0] == 0U;
    };
    const auto map = [&](uint32_t block) {
        state.r[0] = block;
        state.r[1] = 0x1A000000U;
        state.r[2] = 3U;
        state.r[3] = 3U;
        return guest.Svc(0, 0x1F) == NativeA32HostAction::Resume && state.r[0] == 0U;
    };
    // QueryMemory state of the capture address: free while dormant, shared when mapped.
    const auto queryState = [&]() {
        state.r[2] = 0x1A000000U;
        return guest.Svc(0, 0x02) == NativeA32HostAction::Resume && state.r[0] == 0U ? state.r[4] : 0xFFU;
    };
    uint32_t captured = 0;
    Require(memory.Write32(0x1A000000U, 0x12345678U) && unmap(captureBlock) && queryState() == 0U,
            "UnmapMemoryBlock of the mapped capture block failed or did not list it as free");
    Require(map(captureBlock) && queryState() == 6U && memory.Read32(0x1A000000U, &captured) &&
                captured == 0x12345678U,
            "mapping the same capture block again lost its bytes or is not listed as shared");
    Require(unmap(captureBlock) && !unmap(captureBlock),
            "unmapping a capture block that is not mapped succeeded");
    Require(memory.WriteBytes(input, capture) &&
                call({0x000C0104U, 0x300U, 0x402U, 2U, 0x20U, 0U, 0U, (0x20U << 14U) | 2U, input}) ==
                    NativeA32HostAction::Resume &&
                call({0x000D0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume && word(1) == 0U &&
                word(6) != 0U && word(6) != captureBlock,
            "a second Request did not give a new capture block");
    const uint32_t secondBlock = word(6);
    Require(map(secondBlock) && memory.Read32(0x1A000000U, &captured) && captured == 0U,
            "a new capture block mapped on the dormant region kept the old bytes");
    Require(unmap(secondBlock), "UnmapMemoryBlock of the second capture block failed");

    // SM3DL asks for no capture: size 0 and formats 0xFFFFFFFF (real bytes from the
    // game). Azahar creates the block of size 0 and answers the same way.
    std::vector<uint8_t> noCapture(0x20, 0);
    std::fill(noCapture.begin() + 0x10, noCapture.begin() + 0x14, uint8_t{0xFF});
    std::fill(noCapture.begin() + 0x1C, noCapture.begin() + 0x20, uint8_t{0xFF});
    Require(memory.WriteBytes(input, noCapture), "cannot write the empty CaptureBufferInfo");
    Require(call({0x000C0104U, 0x300U, 0x402U, 2U, 0x20U, 0U, 0U, (0x20U << 14U) | 2U, input}) ==
                    NativeA32HostAction::Resume &&
                word(0) == 0x000C0040U && word(1) == 0U,
            "SendParameter(Request) without capture was refused");
    Require(call({0x000D0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume &&
                word(1) == 0U && word(2) == 0x402U && word(3) == 3U && word(6) != 0U,
            "the Response without capture did not carry a block");
    // SM3DL maps the empty block at address 0: nothing to map, success.
    state.r[0] = word(6);
    state.r[1] = 0U;
    state.r[2] = 3U;
    state.r[3] = 3U;
    Require(guest.Svc(0, 0x1F) == NativeA32HostAction::Resume && state.r[0] == 0U,
            "MapMemoryBlock of the empty capture block failed");
    // ... and unmaps it after the selector closes (UnmapMemoryBlock, svc 0x20).
    const uint32_t emptyBlock = state.r[0] == 0U ? word(6) : 0U;
    state.r[0] = emptyBlock;
    state.r[1] = 0U;
    Require(guest.Svc(0, 0x20) == NativeA32HostAction::Resume && state.r[0] == 0U,
            "UnmapMemoryBlock of the empty capture block failed");

    // StartLibraryApplet with the MiiConfig (0x104 bytes) -> WakeupByExit with the
    // MiiResult of Azahar's default Mii.
    Require(memory.WriteBytes(input, std::vector<uint8_t>(0x104, 0)), "cannot write MiiConfig");
    Require(call({0x001E0084U, 0x402U, 0x104U, 0U, 0U, (0x104U << 14U) | 2U, input}) ==
                    NativeA32HostAction::Resume &&
                word(0) == 0x001E0040U && word(1) == 0U,
            "StartLibraryApplet(0x402) failed");
    Require(guest.Wait1(0, parameterEvent, 0) == NativeA32HostAction::Resume &&
                guest.State(0).r[0] == 0U,
            "the Mii selector result did not signal the parameter event");
    Require(memory.WriteBytes(output, std::vector<uint8_t>(0x100, 0xAA)), "cannot clear output");
    Require(call({0x000D0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume &&
                word(1) == 0U && word(2) == 0x402U && word(3) == 0xAU && word(4) == 0x84U &&
                word(6) == 0U && word(7) == ((0x1000U << 14U) | 2U) && word(8) == output,
            "ReceiveParameter did not return WakeupByExit with the MiiResult");
    std::vector<uint8_t> result(0x84);
    Require(memory.ReadBytes(output, result), "cannot read MiiResult");
    const std::vector<uint8_t> header{0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF};
    Require(std::equal(header.begin(), header.end(), result.begin()),
            "MiiResult return code / guest index is wrong");
    // MiiData: version 3, system_id/mii_id big-endian, name "Citra" UTF-16LE,
    // CRC-16/XMODEM of the 0x5E bytes at +0x5E (big-endian) = 0x056C.
    Require(result[0x0C] == 3U && result[0x10] == 0xD2U && result[0x18] == 0x98U &&
                result[0x26] == 'C' && result[0x27] == 0U && result[0x28] == 'i' &&
                result[0x0C + 0x5E] == 0x05U && result[0x0C + 0x5F] == 0x6CU &&
                result[0x6C] == 0U && result[0x83] == 0U,
            "MiiResult does not carry Azahar's standard Mii");
    // The selector closed: the library applet slot is free again.
    Require(call({0x00060040U, 0x402U}) == NativeA32HostAction::Resume &&
                word(1) == 0xC880CFFAU,
            "the Mii selector is still registered after closing");
    Require(isRegistered(0x402U) == 0U, "IsRegistered(0x402) is still true after closing");
    Require(call({0x00160040U, 0x402U}) == NativeA32HostAction::Resume && word(1) == 0U,
            "the Mii selector cannot be preloaded again after closing");
}

// --- Software keyboard (0x401) ------------------------------------------------
// Titles that ask for the player's name use the software keyboard (0x201/0x401);
// the host previously mistook 0x401 for the Mii selector (0x402/0x202) and the
// stub StartLibraryApplet left titles waiting forever. Without an interactive
// platform keyboard handler (such as Switch swkbd), the keyboard answers at
// once with the console username and the right-most button; with a filter
// callback it first sends the config as a Message and waits for its verdict.
void TestAptSoftwareKeyboard() {
    NativeA32CtrHostConfig config = MakeConfig();
    config.KernelWaitTimeouts = true;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    std::string error;
    Require(process.Memory().MapRegion({"heap", 0x00500000U, 0x2000, true, false, {}}, &error), error);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t apt = 0;
    Require(GetServiceHandle(guest, srv, "APT:U", &apt) == NativeA32HostAction::Resume && apt != 0,
            "APT:U was not opened");
    constexpr uint32_t command = 0x1FF82080;
    constexpr uint32_t input = 0x0FF00400;
    constexpr uint32_t output = 0x0FF00800;
    const auto call = [&](std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write APT command");
        }
        Require(memory.Write32(0x1FF82180, (0x1000U << 14U) | 2U) &&
                    memory.Write32(0x1FF82184, output),
                "cannot write static buffer table");
        guest.State(0).r[0] = apt;
        return guest.Svc(0, 0x32);
    };
    const auto word = [&](uint32_t index) {
        uint32_t value = 0;
        Require(memory.Read32(command + index * 4U, &value), "cannot read APT reply");
        return value;
    };
    Require(call({0x00020080U, 0x300U, 0U}) == NativeA32HostAction::Resume && word(1) == 0U,
            "APT:Initialize failed");
    Require(call({0x000D0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume && word(3) == 1U,
            "the initial Wakeup was not received");
    // The text memory: a block of the application's own heap.
    auto& state = guest.State(0);
    state.r[0] = 3;
    state.r[1] = 0x00501000U;
    state.r[2] = 0x1000;
    state.r[3] = 3;
    Require(guest.Svc(0, 0x1E) == NativeA32HostAction::Resume && state.r[0] == 0,
            "CreateMemoryBlock of the text memory failed");
    const uint32_t textMemory = state.r[1];
    // A keyboard config: two buttons (num_buttons_m1 = 1), max_text_length 4.
    const auto keyboardConfig = [](uint32_t filterFlags) {
        std::vector<uint8_t> bytes(0x400, 0);
        bytes[0x04] = 1;
        bytes[0x18] = static_cast<uint8_t>(filterFlags);
        bytes[0x20] = 4;
        return bytes;
    };
    const auto start = [&](uint32_t appletId, uint32_t filterFlags) {
        Require(call({0x00180040U, appletId}) == NativeA32HostAction::Resume && word(1) == 0U,
                "PrepareToStartLibraryApplet of the keyboard failed");
        std::vector<uint8_t> capture(0x20, 0);
        Require(memory.WriteBytes(input, capture) &&
                    call({0x000C0104U, 0x300U, appletId, 2U, 0x20U, 0U, 0U, (0x20U << 14U) | 2U, input}) ==
                        NativeA32HostAction::Resume &&
                    word(1) == 0U,
                "SendParameter(Request) to the keyboard failed");
        Require(call({0x000D0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume &&
                    word(1) == 0U && word(2) == appletId && word(3) == 3U && word(6) != 0U,
                "the keyboard did not answer the Request with the capture block");
        Require(memory.WriteBytes(0x00501000U, std::vector<uint8_t>(0x20, 0xAA)) &&
                    memory.WriteBytes(input, keyboardConfig(filterFlags)) &&
                    call({0x001E0084U, appletId, 0x400U, 0U, textMemory, (0x400U << 14U) | 2U, input}) ==
                        NativeA32HostAction::Resume &&
                    word(0) == 0x001E0040U && word(1) == 0U,
                "StartLibraryApplet of the keyboard failed");
    };
    const auto text = [&] {
        std::vector<uint8_t> bytes(10);
        Require(memory.ReadBytes(0x00501000U, bytes), "cannot read the keyboard text");
        return bytes;
    };
    const std::vector<uint8_t> player4{'P', 0, 'l', 0, 'a', 0, 'y', 0, 0, 0};
    const auto receive = [&](uint32_t appletId, uint32_t signal) {
        Require(memory.WriteBytes(output, std::vector<uint8_t>(0x400, 0xAA)) &&
                    call({0x000D0080U, 0x300U, 0x1000U}) == NativeA32HostAction::Resume &&
                    word(1) == 0U && word(2) == appletId && word(3) == signal && word(4) == 0x400U,
                "the application did not receive the keyboard's config");
        std::vector<uint8_t> bytes(0x400);
        Require(memory.ReadBytes(output, bytes), "cannot read the returned config");
        return bytes;
    };
    const auto le32 = [](const std::vector<uint8_t>& bytes, size_t offset) {
        return static_cast<uint32_t>(bytes[offset] | (bytes[offset + 1] << 8U) | (bytes[offset + 2] << 16U) |
                                     (static_cast<uint32_t>(bytes[offset + 3]) << 24U));
    };

    // No callback: WakeupByExit with the text "Play" (cut to 4) and D1Click1.
    Require(call({0x00090040U, 0x401U}) == NativeA32HostAction::Resume && word(2) == 0U,
            "the keyboard is registered before it was started");
    const std::string launchLog = CaptureStderr([&] { start(0x401U, 0U); });
    Require(launchLog.find("software keyboard 0x401: type=0 buttons=2 valid_input=0 filter_flags=0x0 "
                           "save_state_flags=0x0 max_text_length=4 shared_memory=0x00501000+0x1000") !=
                    std::string::npos &&
                launchLog.find("-> return_code=2 text_length=4") != std::string::npos,
            "no keyboard launch line: " + launchLog);
    std::vector<uint8_t> returned = receive(0x401U, 0xAU);
    Require(text() == player4, "the keyboard did not write the username to the text memory");
    Require(le32(returned, 0x138) == 2U && le32(returned, 0x144) == 0U && returned[0x148] == 4U &&
                returned[0x149] == 0U && returned[0x20] == 4U,
            "the returned config has no D1Click1 / text offset 0 / length 4");
    Require(call({0x00090040U, 0x401U}) == NativeA32HostAction::Resume && word(2) == 0U,
            "the keyboard is still registered after closing");

    // Filter callback: Message first; Continue asks again; OK closes.
    start(0x201U, 1U << 5U);
    returned = receive(0x201U, 0x5U);
    Require(text() == player4 && le32(returned, 0x138) == 2U, "the callback Message has no text");
    const auto saved = host.CaptureState();
    const auto verdict = [&](std::vector<uint8_t> config, uint32_t result) {
        config[0x14C] = static_cast<uint8_t>(result);
        Require(memory.WriteBytes(input, config) &&
                    call({0x000C0104U, 0x300U, 0x201U, 5U, 0x400U, 0U, 0U, (0x400U << 14U) | 2U, input}) ==
                        NativeA32HostAction::Resume &&
                    word(1) == 0U,
                "SendParameter(Message) with the callback verdict failed");
    };
    Require(memory.WriteBytes(0x00501000U, std::vector<uint8_t>(0x20, 0xAA)), "cannot clear the text");
    verdict(returned, 2U);
    returned = receive(0x201U, 0x5U);
    Require(text() == player4, "Continue did not ask the keyboard again");
    verdict(returned, 0U);
    returned = receive(0x201U, 0xAU);
    Require(le32(returned, 0x138) == 2U && returned[0x148] == 4U, "OK did not close with the text");
    // A savestate taken while the keyboard waits for the callback: Close then
    // gives BannedInput and no text.
    Require(host.RestoreState(saved, process, &error), "the keyboard savestate did not restore: " + error);
    Require(call({0x00090040U, 0x201U}) == NativeA32HostAction::Resume && word(2) == 1U,
            "the restored keyboard is not registered");
    verdict(returned, 1U);
    returned = receive(0x201U, 0xAU);
    Require(le32(returned, 0x138) == 30U && le32(returned, 0x144) == 0U && returned[0x148] == 0U,
            "Close did not return BannedInput without text");

    // Interactive software keyboard handler (e.g. native Switch swkbd):
    // custom text confirmation and clean cancel button handling.
    bool sawRequest = false;
    host.SetSoftwareKeyboardHandler([&](const CtrSoftwareKeyboardRequest& req) {
        sawRequest = (req.MaxTextLength == 4U && req.ButtonsMinusOne == 1U);
        return CtrSoftwareKeyboardResponse{true, false, u"HeroName"};
    });
    start(0x401U, 0U);
    returned = receive(0x401U, 0xAU);
    const std::vector<uint8_t> hero4{'H', 0, 'e', 0, 'r', 0, 'o', 0, 0, 0};
    Require(sawRequest && text() == hero4 && le32(returned, 0x138) == 2U && returned[0x148] == 4U,
            "custom software keyboard handler text was not truncated and returned with D1Click1");

    host.SetSoftwareKeyboardHandler([](const CtrSoftwareKeyboardRequest&) {
        return CtrSoftwareKeyboardResponse{true, true, {}};
    });
    start(0x401U, 1U << 5U);
    returned = receive(0x401U, 0xAU);
    Require(le32(returned, 0x138) == 1U && returned[0x148] == 0U,
            "cancelled software keyboard handler must return D1Click0 (1) and skip filter callback");

    host.SetSoftwareKeyboardHandler({});
}

// --- fs:USER OpenDirectory and the directory session ----------------------
// After the Mii selector SM3DL opens a directory (0x080B0102) and ended in
// err:f with "unsupported command". Azahar semantics (SaveDataArchive::
// OpenDirectory, DiskDirectory::Read, 0x228-byte entry); the save journal
// files (.sm3dl-*) do not appear and the size is that of the journal's
// active file (the same as GetSize).
// fs:USER CreateDirectory in the save archive on disk (as used when creating
// extdata folders), with Azahar's results for each failure.
void TestFsCreateDirectory() {
    const auto directory = std::filesystem::temp_directory_path() /
                           "sm3dl_native_a32_ctr_host_test_create_directory";
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    const auto save = directory / "save";
    std::filesystem::create_directories(save);
    {
        std::ofstream out(save / "file.bin", std::ios::binary);
        out << "x";
    }
    NativeA32CtrHostConfig config = MakeConfig();
    config.SaveDataDirectory = save;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t fs = 0;
    Require(GetServiceHandle(guest, srv, "fs:USER", &fs) == NativeA32HostAction::Resume && fs != 0,
            "fs:USER was not opened");
    constexpr uint32_t command = 0x1FF82080;
    const auto call = [&](std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write FS command");
        }
        guest.State(0).r[0] = fs;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume, "an FS request did not resume");
    };
    const auto word = [&](uint32_t index) {
        uint32_t value = 0;
        Require(memory.Read32(command + index * 4U, &value), "cannot read FS reply");
        return value;
    };
    call({0x08010002U, 0x20U, 0U});
    constexpr uint32_t pathAddress = 0x0FF00200;
    Require(memory.Write32(pathAddress, 0), "cannot write the empty path");
    call({0x080C00C2U, 4U, 1U, 1U, (1U << 14U) | 2U, pathAddress});
    Require(word(1) == 0U, "OpenArchive(SaveData) failed");
    const uint32_t archiveLow = word(2), archiveHigh = word(3);
    const auto createDirectory = [&](std::string_view path) {
        std::vector<uint8_t> bytes(path.begin(), path.end());
        bytes.push_back(0);
        Require(memory.WriteBytes(pathAddress, bytes), "cannot write an FS path");
        const auto size = static_cast<uint32_t>(bytes.size());
        call({0x08090182U, 0U, archiveLow, archiveHigh, 3U, size, 0U, (size << 14U) | 2U, pathAddress});
        Require(word(0) == 0x08090040U, "CreateDirectory reply header");
        return word(1);
    };
    Require(createDirectory("/data") == 0U && std::filesystem::is_directory(save / "data"),
            "CreateDirectory(/data) did not create the directory");
    Require(createDirectory("/data/ghost") == 0U && std::filesystem::is_directory(save / "data" / "ghost"),
            "CreateDirectory(/data/ghost) did not create the directory");
    Require(createDirectory("/data") == 0xC82044B9U, "an existing directory is not DirectoryAlreadyExists");
    Require(createDirectory("/file.bin") == 0xC82044B9U, "an existing file is not DirectoryAlreadyExists");
    Require(createDirectory("/a/b") == 0xC8804471U, "a missing parent is not PathNotFound");
    Require(createDirectory("/file.bin/x") == 0xE0C04702U,
            "a file in the path is not UnexpectedFileOrDirectory");
    Require(createDirectory("/../escape") != 0U && !std::filesystem::exists(directory / "escape"),
            "CreateDirectory left the archive");
    std::filesystem::remove_all(directory, ignored);
}

void TestFsGetFreeBytes() {
    const auto directory = std::filesystem::temp_directory_path() / "sm3dl_native_a32_ctr_host_test_free_bytes";
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    const auto save = directory / "save";
    std::filesystem::create_directories(save);

    NativeA32CtrHostConfig config = MakeConfig();
    config.SaveDataDirectory = save;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t fs = 0;
    Require(GetServiceHandle(guest, srv, "fs:USER", &fs) == NativeA32HostAction::Resume && fs != 0,
            "fs:USER was not opened");
    constexpr uint32_t command = 0x1FF82080, pathAddress = 0x0FF00200;
    const auto call = [&](std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write FS command");
        }
        guest.State(0).r[0] = fs;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume, "an FS request did not resume");
    };
    const auto word = [&](uint32_t index) {
        uint32_t value = 0;
        Require(memory.Read32(command + index * 4U, &value), "cannot read FS reply");
        return value;
    };
    const auto getFreeBytes = [&](uint32_t handleLo, uint32_t handleHi, uint64_t& outBytes) {
        call({0x08120080U, handleLo, handleHi});
        Require(word(0) == 0x081200C0U, "GetFreeBytes reply header");
        outBytes = static_cast<uint64_t>(word(2)) | (static_cast<uint64_t>(word(3)) << 32U);
        return word(1);
    };

    call({0x08010002U, 0x20U, 0U});
    Require(memory.Write32(pathAddress, 0), "cannot write empty path");

    // 1. SaveData (archive 4): 32 MiB
    call({0x080C00C2U, 4U, 1U, 1U, (1U << 14U) | 2U, pathAddress});
    Require(word(1) == 0U, "OpenArchive(SaveData) failed");
    uint64_t freeBytes = 0;
    Require(getFreeBytes(word(2), word(3), freeBytes) == 0U &&
                freeBytes == 32ULL * 1024ULL * 1024ULL,
            "GetFreeBytes(SaveData) did not return 32 MiB");

    // 2. SDMC (archive 9): 1 GiB
    call({0x080C00C2U, 9U, 1U, 1U, (1U << 14U) | 2U, pathAddress});
    Require(word(1) == 0U, "OpenArchive(SDMC) failed");
    Require(getFreeBytes(word(2), word(3), freeBytes) == 0U &&
                freeBytes == 1024ULL * 1024ULL * 1024ULL,
            "GetFreeBytes(SDMC) did not return 1 GiB");

    // 3. SelfNCCH / RomFS (archive 3): 0 bytes
    call({0x080C00C2U, 3U, 1U, 1U, (1U << 14U) | 2U, pathAddress});
    Require(word(1) == 0U, "OpenArchive(SelfNCCH) failed");
    Require(getFreeBytes(word(2), word(3), freeBytes) == 0U && freeBytes == 0U,
            "GetFreeBytes(SelfNCCH) did not return 0");

    // 4. Invalid archive handle -> kFsInvalidArchiveHandle (0xC8804465) and 0 bytes
    Require(getFreeBytes(0x12345678U, 0x9ABCDEF0U, freeBytes) == 0xC8804465U && freeBytes == 0U,
            "GetFreeBytes(invalid) did not return InvalidArchiveHandle");

    std::filesystem::remove_all(directory, ignored);
}

// fs:USER OpenArchive OtherSaveDataPermitted (0x567890B4) and
// OtherSaveDataGeneral (0x567890B2), as Azahar: the running title's own save
// on the SD is its SaveData archive; some titles open these at boot.
void TestFsOtherSaveData() {
    const auto directory = std::filesystem::temp_directory_path() / "sm3dl_native_a32_ctr_host_test_other_savedata";
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    const auto save = directory / "save";
    std::filesystem::create_directories(save);
    {
        std::ofstream out(save / "own.bin", std::ios::binary);
        out << "own";
    }
    NativeA32CtrHostConfig config = MakeConfig();
    config.SaveDataDirectory = save;
    config.TitleId = 0x0004000000099900ULL;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t fs = 0;
    Require(GetServiceHandle(guest, srv, "fs:USER", &fs) == NativeA32HostAction::Resume && fs != 0,
            "fs:USER was not opened");
    constexpr uint32_t command = 0x1FF82080, pathAddress = 0x0FF00200;
    const auto call = [&](std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]), "cannot write FS command");
        }
        guest.State(0).r[0] = fs;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume, "an FS request did not resume");
    };
    const auto word = [&](uint32_t index) {
        uint32_t value = 0;
        Require(memory.Read32(command + index * 4U, &value), "cannot read FS reply");
        return value;
    };
    call({0x08010002U, 0x20U, 0U});
    // OpenArchive(id, binary path of `size` bytes {media, a, b}): the result and the handle.
    const auto open = [&](uint32_t id, uint32_t media, uint32_t a, uint32_t b, uint32_t size = 12U) {
        Require(memory.Write32(pathAddress, media) && memory.Write32(pathAddress + 4U, a) &&
                    memory.Write32(pathAddress + 8U, b),
                "cannot write the archive path");
        call({0x080C00C2U, id, 2U, size, (size << 14U) | 2U, pathAddress});
        Require(word(0) == 0x080C00C0U, "OpenArchive reply header");
        return std::array<uint32_t, 3>{word(1), word(2), word(3)};
    };
    Require(open(0x567890B4U, 2U, 0x999U, 0U)[0] == 0xC880448DU, "game card media is not GamecardNotInserted");
    Require(open(0x567890B4U, 1U, 0x1111U, 0U) == std::array<uint32_t, 3>{0xC8A04554U, 0U, 0U},
            "another title's save is not NotFormatted");
    Require(open(0x567890B4U, 3U, 0x999U, 0U)[0] == 0xE0C046F8U, "media 3 is not UnsupportedOpenFlags");
    Require(open(0x567890B4U, 1U, 0x999U, 0U, 8U)[0] == 0xE0E046BEU, "an 8-byte path is not InvalidPath");
    Require(open(0x567890B2U, 1U, 0x00099A00U, 0x00040000U)[0] == 0xC8A04554U,
            "OtherSaveDataGeneral of another program id is not NotFormatted");
    // The own save, by unique id and by program id: reads the SaveData files.
    for (const auto& reply : {open(0x567890B4U, 1U, 0x999U, 0U), open(0x567890B2U, 1U, 0x00099900U, 0x00040000U)}) {
        Require(reply[0] == 0U && (reply[1] != 0U || reply[2] != 0U), "the own save did not open");
        constexpr std::string_view file = "/own.bin";
        std::vector<uint8_t> bytes(file.begin(), file.end());
        bytes.push_back(0);
        Require(memory.WriteBytes(pathAddress, bytes), "cannot write the file path");
        const auto size = static_cast<uint32_t>(bytes.size());
        call({0x080201C2U, 0U, reply[1], reply[2], 3U, size, 1U, 0U, (size << 14U) | 2U, pathAddress});
        Require(word(1) == 0U, "own.bin did not open through the OtherSaveData archive");
    }
    std::filesystem::remove_all(directory, ignored);
}

// fs:USER DeleteDirectory, RenameFile, GetArchiveResource, IsSdmcDetected,
// IsSdmcWritable and DeleteExtSaveData.
void TestFsDeleteDirectoryRenameAndExtData() {
    const auto directory = std::filesystem::temp_directory_path() /
                           "sm3dl_native_a32_ctr_host_test_delete_rename";
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    const auto save = directory / "save";
    std::filesystem::create_directories(save / "empty");
    std::filesystem::create_directories(save / "full");
    const auto writeFile = [](const std::filesystem::path& path, std::string_view text) {
        std::ofstream out(path, std::ios::binary);
        out << text;
        Require(out.good(), "cannot write a fixture file");
    };
    writeFile(save / "full" / "a.bin", "a");
    writeFile(save / "old.bin", "old");
    writeFile(save / "taken.bin", "taken");
    NativeA32CtrHostConfig config = MakeConfig();
    config.SaveDataDirectory = save;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t fs = 0;
    Require(GetServiceHandle(guest, srv, "fs:USER", &fs) == NativeA32HostAction::Resume && fs != 0,
            "fs:USER was not opened");
    constexpr uint32_t command = 0x1FF82080;
    const auto call = [&](std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write FS command");
        }
        guest.State(0).r[0] = fs;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume, "an FS request did not resume");
    };
    const auto word = [&](uint32_t index) {
        uint32_t value = 0;
        Require(memory.Read32(command + index * 4U, &value), "cannot read FS reply");
        return value;
    };
    call({0x08010002U, 0x20U, 0U});
    constexpr uint32_t pathAddress = 0x0FF00200, secondPath = 0x0FF00300;
    Require(memory.Write32(pathAddress, 0), "cannot write the empty path");
    call({0x080C00C2U, 4U, 1U, 1U, (1U << 14U) | 2U, pathAddress});
    Require(word(1) == 0U, "OpenArchive(SaveData) failed");
    const uint32_t archiveLow = word(2), archiveHigh = word(3);
    const auto writePath = [&](uint32_t address, std::string_view path) {
        std::vector<uint8_t> bytes(path.begin(), path.end());
        bytes.push_back(0);
        Require(memory.WriteBytes(address, bytes), "cannot write an FS path");
        return static_cast<uint32_t>(bytes.size());
    };
    const auto deleteDirectory = [&](std::string_view path) {
        const uint32_t size = writePath(pathAddress, path);
        call({0x08060142U, 0U, archiveLow, archiveHigh, 3U, size, (size << 14U) | 2U, pathAddress});
        Require(word(0) == 0x08060040U, "DeleteDirectory reply header");
        return word(1);
    };
    Require(deleteDirectory("/empty") == 0U && !std::filesystem::exists(save / "empty"),
            "DeleteDirectory(/empty) did not delete the empty directory");
    Require(deleteDirectory("/full") == 0xC92044F0U && std::filesystem::exists(save / "full" / "a.bin"),
            "a directory with a file is not DirectoryNotEmpty");
    Require(deleteDirectory("/") == 0xC92044F0U, "the archive root is not DirectoryNotEmpty");
    Require(deleteDirectory("/nope") == 0xC8804471U, "a missing directory is not PathNotFound");
    Require(deleteDirectory("/old.bin") == 0xE0C04702U, "a file is not UnexpectedFileOrDirectory");
    const auto renameFile = [&](std::string_view from, std::string_view to) {
        const uint32_t fromSize = writePath(pathAddress, from), toSize = writePath(secondPath, to);
        call({0x08050244U, 0U, archiveLow, archiveHigh, 3U, fromSize, archiveLow, archiveHigh, 3U, toSize,
              (fromSize << 14U) | 2U, pathAddress, (toSize << 14U) | (1U << 10U) | 2U, secondPath});
        Require(word(0) == 0x08050040U, "RenameFile reply header");
        return word(1);
    };
    Require(renameFile("/old.bin", "/full/new.bin") == 0U && !std::filesystem::exists(save / "old.bin") &&
                std::filesystem::file_size(save / "full" / "new.bin") == 3U,
            "RenameFile(/old.bin, /full/new.bin) did not move the file");
    Require(renameFile("/full/new.bin", "/taken.bin") == 0xC82044B4U &&
                std::filesystem::file_size(save / "taken.bin") == 5U,
            "renaming onto an existing file is not FileAlreadyExists or replaced it");
    Require(renameFile("/gone.bin", "/x.bin") == 0xC8804470U, "a missing source is not FileNotFound");
    Require(renameFile("/full/new.bin", "/nodir/x.bin") == 0xC8804471U,
            "a missing destination folder is not PathNotFound");
    Require(renameFile("/full", "/x.bin") == 0xE0C04702U, "renaming a directory is not UnexpectedFileOrDirectory");
    Require(renameFile("/taken.bin", "/../escape.bin") != 0U && !std::filesystem::exists(directory / "escape.bin"),
            "RenameFile left the archive");
    call({0x08490040U, 1U});
    Require(word(0) == 0x08490140U && word(1) == 0U && word(2) == 512U && word(3) == 0x4000U &&
                word(4) == 0x80000U && word(5) == 0x80000U,
            "GetArchiveResource did not give Azahar's sizes");
    call({0x08170000U});
    Require(word(0) == 0x08170080U && word(1) == 0U && word(2) == 1U, "IsSdmcDetected is not true");
    call({0x08180000U});
    Require(word(0) == 0x08180080U && word(1) == 0U && word(2) == 1U, "IsSdmcWritable is not true");
    // DeleteExtSaveData moves the folder and its .format/.icon to extdata-backups.
    constexpr uint32_t icon = 0x0FF00400;
    Require(memory.WriteBytes(icon, std::vector<uint8_t>(0x10U, 0x11U)), "cannot write the extdata icon");
    call({0x08510242U, 1U, 0x00099900U, 0U, 0U, 10U, 10U, 0x100000U, 0U, 0x10U, (0x10U << 4U) | 0xAU, icon});
    Require(word(1) == 0U, "CreateExtSaveData failed");
    const auto extdata = directory / "extdata" / "1" / "00000000" / "00099900";
    std::filesystem::create_directories(extdata / "user");
    writeFile(extdata / "user" / "ghost.dat", "ghost");
    call({0x08520100U, 1U, 0x00099900U, 0U, 0U});
    Require(word(0) == 0x08520040U && word(1) == 0U && !std::filesystem::exists(extdata) &&
                !std::filesystem::exists(extdata.string() + ".format") &&
                !std::filesystem::exists(extdata.string() + ".icon"),
            "DeleteExtSaveData did not remove the extdata");
    size_t kept = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(directory / "extdata-backups")) {
        const auto name = entry.path().filename().string();
        kept += name == "ghost.dat" || name.ends_with(".format") || name.ends_with(".icon");
    }
    Require(kept == 3U, "DeleteExtSaveData did not keep the files in extdata-backups");
    call({0x08520100U, 1U, 0x00099900U, 0U, 0U});
    Require(word(1) == 0U, "DeleteExtSaveData of missing extdata is not success");
    // Only a leftover .format: it moves too, twice in the same second without
    // the second move landing on the first.
    for (int round = 0; round < 2; ++round) {
        writeFile(extdata.string() + ".format", "format");
        call({0x08520100U, 1U, 0x00099900U, 0U, 0U});
        Require(word(1) == 0U && !std::filesystem::exists(extdata.string() + ".format"),
                "DeleteExtSaveData did not move a leftover .format");
    }
    size_t formats = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory / "extdata-backups"))
        formats += entry.path().extension() == ".format";
    Require(formats == 3U, "a moved .format landed on an earlier one");
    std::filesystem::remove_all(directory, ignored);
}

void TestFsOpenDirectory() {
    const auto directory = std::filesystem::temp_directory_path() /
                           "sm3dl_native_a32_ctr_host_test_directory";
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    const auto save = directory / "save";
    std::filesystem::create_directories(save / "zz");
    const auto writeFile = [](const std::filesystem::path& path, size_t size) {
        std::ofstream out(path, std::ios::binary);
        out << std::string(size, 'x');
        Require(out.good(), "cannot write a directory fixture");
    };
    writeFile(save / "b.bin", 5);
    writeFile(save / "LongFileName.dat", 3);
    writeFile(save / "c.sav", 7);
    NativeA32CtrHostConfig config = MakeConfig();
    config.SaveDataDirectory = save;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t fs = 0;
    Require(GetServiceHandle(guest, srv, "fs:USER", &fs) == NativeA32HostAction::Resume && fs != 0,
            "fs:USER was not opened");
    constexpr uint32_t command = 0x1FF82080;
    const auto call = [&](uint32_t session, std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write FS command");
        }
        guest.State(0).r[0] = session;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume, "an FS request did not resume");
    };
    const auto word = [&](uint32_t index) {
        uint32_t value = 0;
        Require(memory.Read32(command + index * 4U, &value), "cannot read FS reply");
        return value;
    };
    call(fs, {0x08010002U, 0x20U, 0U});
    Require(word(1) == 0U, "FS:Initialize failed");
    constexpr uint32_t pathAddress = 0x0FF00200;
    Require(memory.Write32(pathAddress, 0), "cannot write the empty path");
    call(fs, {0x080C00C2U, 4U, 1U, 1U, (1U << 14U) | 2U, pathAddress});
    Require(word(1) == 0U, "OpenArchive(SaveData) failed");
    const uint32_t archiveLow = word(2), archiveHigh = word(3);
    const auto writePath = [&](std::string_view path) {
        std::vector<uint8_t> bytes(path.begin(), path.end());
        bytes.push_back(0);
        Require(memory.WriteBytes(pathAddress, bytes), "cannot write an FS path");
        return static_cast<uint32_t>(bytes.size());
    };
    const auto openDirectory = [&](std::string_view path) {
        const uint32_t size = writePath(path);
        call(fs, {0x080B0102U, archiveLow, archiveHigh, 3U, size, (size << 14U) | 2U, pathAddress});
        return word(1);
    };
    // Journal in the middle of a run (the recovery already ran in OpenArchive): a
    // leftover .sm3dl-old and a write without a flush in b.bin.sm3dl-tmp.
    writeFile(save / "b.bin.sm3dl-old", 2);
    const uint32_t pathSize = writePath("/b.bin");
    call(fs, {0x080201C2U, 0U, archiveLow, archiveHigh, 3U, pathSize, 3U, 0U, (pathSize << 14U) | 2U,
              pathAddress});
    Require(word(0) == 0x08020042U && word(1) == 0U && word(3) != 0U, "OpenFile(/b.bin) failed");
    const uint32_t file = word(3);
    constexpr uint32_t data = 0x0FF00400;
    Require(memory.WriteBytes(data, std::vector<uint8_t>(4U, 0x55U)), "cannot write the file data");
    call(file, {0x08030102U, 5U, 0U, 4U, 0U, (4U << 4U) | 0xAU, data});
    Require(word(0) == 0x08030082U && word(1) == 0U && word(2) == 4U, "File:Write failed");
    Require(!std::filesystem::exists(save / "b.bin.sm3dl-tmp") &&
                std::filesystem::file_size(save / "b.bin") == 5U,
            "the pending write touched disk before Flush/Close");
    Require(openDirectory("/nope") == 0xC8804471U, "OpenDirectory of a missing path is not PathNotFound");
    Require(openDirectory("/b.bin") == 0xE0C04702U,
            "OpenDirectory of a file is not UnexpectedFileOrDirectory");
    Require(openDirectory("/") == 0U && word(0) == 0x080B0042U && word(2) == 0x10U && word(3) != 0U,
            "OpenDirectory(/) of the save archive failed");
    const uint32_t session = word(3);

    constexpr uint32_t entries = 0x0FF00800;
    struct Entry {
        std::u16string Name;
        std::string ShortName;
        std::string Extension;
        bool Directory = false;
        bool Archive = false;
        uint64_t Size = 0;
    };
    const auto read = [&](uint32_t count) {
        Require(memory.WriteBytes(entries, std::vector<uint8_t>(count * 0x228U, 0xAAU)),
                "cannot clear the entry buffer");
        call(session, {0x08010042U, count, ((count * 0x228U) << 4U) | 0xCU, entries});
        Require(word(0) == 0x08010082U && word(1) == 0U, "Directory:Read failed");
        std::vector<Entry> result;
        for (uint32_t i = 0; i < word(2); ++i) {
            std::vector<uint8_t> raw(0x228U);
            Require(memory.ReadBytes(entries + i * 0x228U, raw), "cannot read an entry");
            Entry entry;
            for (size_t c = 0; c < 0x20CU; c += 2U) {
                const char16_t value = static_cast<char16_t>(raw[c] | (raw[c + 1U] << 8U));
                if (value == 0) break;
                entry.Name.push_back(value);
            }
            entry.ShortName.assign(reinterpret_cast<const char*>(&raw[0x20C]), 8);
            entry.Extension.assign(reinterpret_cast<const char*>(&raw[0x216]), 3);
            Require(raw[0x214] == 0U && raw[0x219] == 0U, "8.3 names are not NUL-terminated");
            entry.Directory = raw[0x21C] != 0U;
            entry.Archive = raw[0x21E] != 0U;
            std::memcpy(&entry.Size, &raw[0x220], sizeof(entry.Size));
            result.push_back(entry);
        }
        return result;
    };
    auto first = read(2);
    Require(first.size() == 2 && first[0].Name == u"LongFileName.dat" &&
                first[0].ShortName == "LONGFI~1" && first[0].Extension == "DAT" &&
                !first[0].Directory && first[0].Archive && first[0].Size == 3 &&
                first[1].Name == u"b.bin" && first[1].ShortName == "B       " &&
                first[1].Extension == "BIN" && first[1].Size == 9,
            "the first directory entries are wrong (b.bin has the size the game sees)");
    // Savestate in the middle of the listing: resumes from the same point.
    const auto saved = host.CaptureState();
    // Adding a file on disk after OpenDirectory must not alter the cached
    // snapshot of the already-open directory handle during subsequent Read batches.
    writeFile(save / "z_added_later.bin", 11);
    auto second = read(4);
    Require(second.size() == 2 && second[0].Name == u"c.sav" && second[0].Size == 7 &&
                second[1].Name == u"zz" && second[1].Directory && !second[1].Archive &&
                second[1].Extension == "   " && second[1].Size == 0,
            "the remaining directory entries are wrong (snapshot must stay cached and hide journal files)");
    Require(read(4).empty(), "a finished directory listing returned more entries");
    std::filesystem::remove(save / "z_added_later.bin", ignored);
    std::string error;
    Require(host.RestoreState(saved, process, &error),
            "a savestate with an open directory did not restore: " + error);
    auto again = read(4);
    Require(again.size() == 2 && again[0].Name == u"c.sav",
            "the restored directory listing did not resume at its cursor");
    call(session, {0x08020000U});
    Require(word(0) == 0x08020040U && word(1) == 0U, "Directory:Close failed");
    std::filesystem::remove_all(directory, ignored);
}

void TestRomFsCoalescedBlockReadsAndZeroCopy() {
    const auto directory = std::filesystem::temp_directory_path() /
                           "sm3dl_native_a32_ctr_host_test_romfs_coalesce";
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    std::filesystem::create_directories(directory, ignored);

    // 9 full 64 KiB blocks + a 12345-byte partial final block.
    constexpr size_t kTotalSize = 9U * CtrRomFsBlockCache::kBlockBytes + 12345U;
    std::vector<uint8_t> image(kTotalSize);
    for (size_t i = 0U; i < image.size(); ++i) {
        image[i] = static_cast<uint8_t>((i * 73U + (i >> 9U) + 19U) & 0xFFU);
    }
    const auto romfsPath = directory / "coalesce.romfs";
    {
        std::ofstream out(romfsPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(image.data()),
                  static_cast<std::streamsize>(image.size()));
        Require(out.good(), "failed to write RomFS coalesce test image");
    }

    // 1. Direct CtrRomFsBlockCache coalesced multi-block read + sequential read-ahead + EOF clamping.
    {
        CtrRomFsBlockCache cache(romfsPath);
        constexpr uint64_t kFirstOff = 5000U;
        constexpr size_t kFirstLen = 150U * 1024U; // spans blocks 0, 1, 2
        std::vector<uint8_t> got(kFirstLen, 0xEEU);
        bool opened = false;
        Require(cache.Read(kFirstOff, got, &opened) && opened,
                "first multi-block coalesced RomFS read failed");
        Require(std::equal(got.begin(), got.end(), image.begin() + kFirstOff),
                "first multi-block coalesced RomFS bytes mismatch");
        Require(cache.StreamReadCallCount() == 1U && cache.CachedBlockCount() == 3U,
                "3-block missing read was not coalesced into a single stream read");

        // Re-reading overlapping subranges across cached blocks via ReadWithSink issues 0 reads.
        constexpr uint64_t kSubOff = 60000U;
        constexpr size_t kSubLen = 80000U;
        std::vector<uint8_t> sinkOut(kSubLen, 0xCCU);
        size_t sinkChunks = 0U;
        bool openedAgain = true;
        Require(cache.ReadWithSink(
                    kSubOff, kSubLen,
                    [&](size_t dstOffset, std::span<const uint8_t> chunk) {
                        ++sinkChunks;
                        std::memcpy(sinkOut.data() + dstOffset, chunk.data(), chunk.size());
                        return true;
                    },
                    &openedAgain) &&
                    !openedAgain,
                "cached ReadWithSink failed");
        Require(sinkChunks >= 2U && cache.StreamReadCallCount() == 1U &&
                    std::equal(sinkOut.begin(), sinkOut.end(), image.begin() + kSubOff),
                "cached ReadWithSink did not deliver exact block spans without extra I/O");

        // Restore sequential cursor by reading right where kFirstOff + kFirstLen ended:
        // first establish LastReadEnd at kFirstOff + kFirstLen via a hit inside block 2,
        // then issue a sequential read crossing into blocks 3..4 to trigger read-ahead.
        constexpr uint64_t kSeqStart = kFirstOff + kFirstLen; // inside block 2
        std::array<uint8_t, 16> prime{};
        Require(cache.Read(kSeqStart - prime.size(), prime) &&
                    cache.StreamReadCallCount() == 1U,
                "priming sequential cursor hit disk unexpectedly");
        constexpr size_t kSeqLen = 70U * 1024U; // finishes block 2 + reads blocks 3..4 + read-ahead 5..8
        std::vector<uint8_t> seqBuf(kSeqLen, 0xDDU);
        Require(cache.Read(kSeqStart, seqBuf) &&
                    std::equal(seqBuf.begin(), seqBuf.end(), image.begin() + kSeqStart),
                "sequential coalesced read failed or mismatched");
        Require(cache.StreamReadCallCount() == 2U && cache.CachedBlockCount() >= 6U,
                "sequential read did not coalesce missing run + read-ahead into one stream read");

        // Reading sequentially into blocks 5..7 should be served from read-ahead with 0 extra reads.
        constexpr uint64_t kAheadOff = 5U * CtrRomFsBlockCache::kBlockBytes + 123U;
        constexpr size_t kAheadLen = 2U * CtrRomFsBlockCache::kBlockBytes;
        std::vector<uint8_t> aheadBuf(kAheadLen, 0xBBU);
        Require(cache.Read(kAheadOff, aheadBuf) &&
                    std::equal(aheadBuf.begin(), aheadBuf.end(), image.begin() + kAheadOff) &&
                    cache.StreamReadCallCount() == 2U,
                "read-ahead blocks were not served from RAM cache");

        // Read straddling into the final partial block right up to exact EOF.
        constexpr size_t kTailLen = 20000U;
        const uint64_t tailOff = kTotalSize - kTailLen;
        std::vector<uint8_t> tailBuf(kTailLen, 0xAAU);
        Require(cache.Read(tailOff, tailBuf) &&
                    std::equal(tailBuf.begin(), tailBuf.end(), image.begin() + tailOff),
                "read up to exact partial-block EOF failed");

        // Multi-stream sequential tracking + proactive sequential prefetch:
        // interleaving a second stream must not break stream 1's sequential
        // detection, and approaching the uncached frontier must plan one
        // deduplicated prefetch range ahead of the miss.
        CtrRomFsBlockCache prefetchCache(romfsPath);
        std::vector<uint8_t> s1a(32U * 1024U), s1b(32U * 1024U), s2(8U * 1024U);
        Require(prefetchCache.Read(0U, s1a), "stream 1 initial read failed");
        Require(prefetchCache.Read(7U * CtrRomFsBlockCache::kBlockBytes, s2),
                "interleaved stream 2 read failed");
        Require(prefetchCache.Read(32U * 1024U, s1b),
                "stream 1 sequential continuation after interleaved stream 2 failed");
        uint64_t pfOff = 0U;
        size_t pfSize = 0U;
        Require(prefetchCache.PlanSequentialPrefetch(64U * 1024U, pfOff, pfSize) &&
                    pfOff == CtrRomFsBlockCache::kBlockBytes &&
                    pfSize == CtrRomFsBlockCache::kPrefetchRunBlocks * CtrRomFsBlockCache::kBlockBytes,
                "proactive sequential prefetch did not plan next uncached blocks");
        Require(!prefetchCache.PlanSequentialPrefetch(64U * 1024U, pfOff, pfSize),
                "duplicate sequential prefetch for same start block was not deduplicated");
        auto pfCachePtr = std::make_shared<CtrRomFsBlockCache>(romfsPath);
        Require(pfCachePtr->Read(0U, s1a) && pfCachePtr->Read(32U * 1024U, s1b),
                "worker prefetch fixture reads failed");
        Require(pfCachePtr->PlanSequentialPrefetch(64U * 1024U, pfOff, pfSize),
                "worker prefetch fixture did not plan prefetch");
        {
            CtrRomFsWarmWorker warmWorker;
            warmWorker.SubmitPrefetch(pfCachePtr, pfOff, pfSize);
            warmWorker.Drain();
        }
        Require(!pfCachePtr->NeedsWarm(pfOff, pfSize),
                "SubmitPrefetch did not populate upcoming sequential blocks in RAM");

        // Latency-sensitive sync cold miss (skipSyncReadAhead=true) must read only the
        // requested block(s) without synchronous read-ahead, then PlanPostMissPrefetch
        // queues the trailing blocks for background warming.
        auto syncColdCache = std::make_shared<CtrRomFsBlockCache>(romfsPath);
        std::vector<uint8_t> smallRead(16U * 1024U, 0U);
        bool hitDisk = false;
        Require(syncColdCache->ReadWithSink(
                    0U, smallRead.size(),
                    [&](size_t dstOff, std::span<const uint8_t> chunk) {
                        std::memcpy(smallRead.data() + dstOff, chunk.data(), chunk.size());
                        return true;
                    },
                    nullptr, nullptr, &hitDisk, /*skipSyncReadAhead=*/true),
                "skipSyncReadAhead cold read failed");
        Require(hitDisk && syncColdCache->CachedBlockCount() == 1U &&
                    std::equal(smallRead.begin(), smallRead.end(), image.begin()),
                "skipSyncReadAhead did not restrict sync miss to the single requested block");
        uint64_t postOff = 0U;
        size_t postSize = 0U;
        Require(syncColdCache->PlanPostMissPrefetch(smallRead.size(), postOff, postSize) &&
                    postOff == CtrRomFsBlockCache::kBlockBytes &&
                    postSize == CtrRomFsBlockCache::kPrefetchRunBlocks * CtrRomFsBlockCache::kBlockBytes,
                "PlanPostMissPrefetch did not queue trailing blocks after sync cold miss");
        {
            CtrRomFsWarmWorker warmWorker;
            warmWorker.SubmitPrefetch(syncColdCache, postOff, postSize);
            warmWorker.Drain();
        }
        Require(!syncColdCache->NeedsWarm(postOff, postSize),
                "background warm worker did not populate post-miss prefetch range");
        Require(!syncColdCache->PlanPostMissPrefetch(smallRead.size(), postOff, postSize),
                "PlanPostMissPrefetch should return false once next block is already cached");

        // Background Warm() must cap each individual card read to kMaxWarmChunkBlocks
        // (2 blocks = 128 KiB) so live synchronous reads never stall behind a 1 MiB warm read.
        static_assert(CtrRomFsBlockCache::kMaxWarmChunkBlocks == 2U,
                      "Warm chunk cap must be 2 blocks (128 KiB)");
        CtrRomFsBlockCache warmChunkCache(romfsPath);
        constexpr size_t kWarmSpan = 8U * CtrRomFsBlockCache::kBlockBytes; // 512 KiB
        Require(warmChunkCache.Warm(0U, kWarmSpan), "512 KiB chunked Warm() failed");
        Require(warmChunkCache.CachedBlockCount() == 8U &&
                    warmChunkCache.StreamReadCallCount() == 4U,
                "512 KiB Warm() must split into 4 <= 128 KiB reads");
        std::vector<uint8_t> warmVerify(kWarmSpan, 0U);
        Require(warmChunkCache.Read(0U, warmVerify) &&
                    std::equal(warmVerify.begin(), warmVerify.end(), image.begin()) &&
                    warmChunkCache.StreamReadCallCount() == 4U,
                "chunked Warm() cached bytes mismatch or missed RAM cache");

        // Warm() cancellation token must abort immediately before issuing card I/O.
        {
            CtrRomFsBlockCache cancelCache(romfsPath);
            std::atomic<bool> cancelFlag{true};
            Require(!cancelCache.Warm(0U, kWarmSpan, &cancelFlag),
                    "Warm() must return false when cancel token is already set");
            Require(cancelCache.CachedBlockCount() == 0U &&
                        cancelCache.StreamReadCallCount() == 0U,
                    "cancelled Warm() must perform zero disk reads");
        }

        // CtrRomFsWarmWorker::SubmitBackgroundWarmRanges: coalescing, priority
        // preemption by high-priority Submit(), non-blocking Drain(), cap
        // enforcement, and clean destructor cancellation mid-batch.
        {
            auto bgCache = std::make_shared<CtrRomFsBlockCache>(romfsPath);
            constexpr uint64_t kBlk = CtrRomFsBlockCache::kBlockBytes;
            const std::array<CtrRomFsWarmRange, 3> ranges{{
                {0U, kBlk},
                {kBlk + 4096U, kBlk},      // within 1 block gap -> coalesces with range 0
                {6U * kBlk, 2U * kBlk},    // separate range within 9-block test image
            }};
            CtrRomFsWarmWorker bgWorker;
            bgWorker.SubmitBackgroundWarmRanges(bgCache, ranges, /*maxCachedBlocksCap=*/6U);
            bgWorker.DrainAll();
            Require(!bgCache->NeedsWarm(0U, 2U * kBlk) &&
                        !bgCache->NeedsWarm(6U * kBlk, 2U * kBlk),
                    "SubmitBackgroundWarmRanges did not warm all planned ranges into RAM");
            const uint64_t readsAfterWarm = bgCache->StreamReadCallCount();
            std::vector<uint8_t> checkA(2U * kBlk, 0U);
            std::vector<uint8_t> checkB(2U * kBlk, 0U);
            Require(bgCache->Read(0U, checkA) &&
                        bgCache->Read(6U * kBlk, checkB) &&
                        bgCache->StreamReadCallCount() == readsAfterWarm &&
                        std::equal(checkA.begin(), checkA.end(), image.begin()) &&
                        std::equal(checkB.begin(), checkB.end(), image.begin() + 6 * kBlk),
                    "background-warmed RomFS ranges missed RAM cache or returned wrong bytes");

            // Cap enforcement: maxCachedBlocksCap=2 stops background warm at 2 blocks.
            auto capCache = std::make_shared<CtrRomFsBlockCache>(romfsPath);
            const std::array<CtrRomFsWarmRange, 1> bigRange{{{0U, 8U * kBlk}}};
            bgWorker.SubmitBackgroundWarmRanges(capCache, bigRange, /*maxCachedBlocksCap=*/2U);
            bgWorker.DrainAll();
            Require(capCache->CachedBlockCount() == 2U,
                    "SubmitBackgroundWarmRanges did not honor maxCachedBlocksCap");

            // High-priority Submit() preemption, fast Drain(), and mid-batch destructor cancel.
            auto slowBgCache = std::make_shared<CtrRomFsBlockCache>(romfsPath);
            slowBgCache->SetCardReadDelay(std::chrono::milliseconds(10));
            auto hiCache = std::make_shared<CtrRomFsBlockCache>(romfsPath);
            {
                CtrRomFsWarmWorker cancelWorker;
                const std::array<CtrRomFsWarmRange, 1> slowRange{{{0U, 9U * kBlk}}};
                cancelWorker.SubmitBackgroundWarmRanges(slowBgCache, slowRange, /*maxCachedBlocksCap=*/16U);
                auto hiJob = cancelWorker.Submit(hiCache, 0U, kBlk);
                cancelWorker.Drain();
                Require(hiJob->Done.load(std::memory_order_acquire) &&
                            !hiCache->NeedsWarm(0U, kBlk),
                        "high-priority Submit() / Drain() failed to preempt background warm");
                // Destructor cancels remaining queued slices cleanly without finishing all 9 blocks.
            }
            Require(slowBgCache->CachedBlockCount() < 9U,
                    "CtrRomFsWarmWorker destructor did not cancel remaining background warm slices");
        }

        // NativeA32CtrHostServices::StartBootRomFsBackgroundWarm: sync prefix +
        // async streaming shared with SharedRomFsBackingFile.
        {
            NativeA32CtrHostConfig warmCfg = MakeConfig();
            warmCfg.RomFsImagePath = romfsPath;
            NativeA32CtrHostServices warmHost(std::move(warmCfg));
            auto sharedFile = warmHost.SharedRomFsBackingFile(romfsPath);
            Require(sharedFile != nullptr, "SharedRomFsBackingFile returned null");
            constexpr uint64_t kBlk = CtrRomFsBlockCache::kBlockBytes;
            const std::array<CtrRomFsWarmRange, 2> bootRanges{{
                {0U, 2U * kBlk},
                {4U * kBlk, 2U * kBlk},
            }};
            const auto summary = warmHost.StartBootRomFsBackgroundWarm(
                romfsPath, bootRanges, /*syncPrefixBytes=*/kBlk, /*maxCachedBlocksCap=*/8U);
            Require(summary.SyncRanges == 1U && summary.SyncBytes == kBlk &&
                        summary.AsyncRanges == 2U && summary.AsyncBytes == 3U * kBlk,
                    "StartBootRomFsBackgroundWarm sync/async prefix split mismatch");
            Require(!sharedFile->NeedsAsyncWarm(0U, kBlk, 1U),
                    "StartBootRomFsBackgroundWarm sync prefix was not immediately hot in shared cache");
            warmHost.WaitForBootRomFsWarmForTesting();
            Require(!warmHost.IsBootRomFsWarmPending() &&
                        !sharedFile->NeedsAsyncWarm(0U, 2U * kBlk, 1U) &&
                        !sharedFile->NeedsAsyncWarm(4U * kBlk, 2U * kBlk, 1U),
                    "StartBootRomFsBackgroundWarm async ranges did not populate SharedRomFsBackingFile");
        }

        // Past-EOF non-zero read must fail cleanly; zero-length reads at/past EOF succeed.
        std::array<uint8_t, 16> oobBuf{};
        Require(!cache.Read(kTotalSize - 4U, oobBuf),
                "read past EOF succeeded unexpectedly");
        Require(cache.Read(kTotalSize, std::span<uint8_t>{}) &&
                    cache.Read(kTotalSize + 1024U, std::span<uint8_t>{}),
                "zero-length EOF/past-EOF read failed");
    }

    // 2. End-to-end FSFILE_Read zero-copy path into NativeA32Memory across block boundaries.
    {
        NativeA32CtrHostConfig config = MakeConfig();
        config.RomFsImagePath = romfsPath;
        config.RomFsImageOffset = 100U;
        config.RomFsImageSize = kTotalSize - 100U;
        config.ProfileRuntime = true;
        NativeA32CtrHostServices host(std::move(config));
        const sm3dl::recomp::a32::Registry registry{};
        NativeA32Process process(registry, host);
        std::string memError;
        constexpr uint32_t kGuestBuf = 0x10000000U;
        constexpr size_t kGuestBufSize = 256U * 1024U;
        Require(process.MapRegion({"romfs_buf", kGuestBuf, kGuestBufSize, true, false, {}}, &memError),
                memError);
        MakeGuestThreads(process);
        GuestThreads guest{host, process};
        auto& memory = process.Memory();
        const uint32_t srv = OpenSrv(guest);
        uint32_t fs = 0U;
        Require(GetServiceHandle(guest, srv, "fs:USER", &fs) == NativeA32HostAction::Resume && fs != 0U,
                "fs:USER open failed");
        constexpr uint32_t cmd = 0x1FF82080U;
        constexpr uint32_t pathBuf = 0x0FF00200U;
        const auto call = [&](uint32_t session, std::initializer_list<uint32_t> words) {
            uint32_t addr = cmd;
            for (const uint32_t w : words) {
                Require(memory.Write32(addr, w), "write cmd word");
                addr += 4U;
            }
            guest.State(0).r[0] = session;
            Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume, "FS SVC failed");
        };
        const auto word = [&](uint32_t idx) {
            uint32_t v = 0U;
            Require(memory.Read32(cmd + idx * 4U, &v), "read reply word");
            return v;
        };
        Require(memory.Fill(pathBuf, 16U, 0U), "zero path");
        call(fs, {0x08030204U, 0U, 3U, 1U, 1U, 2U, 12U, 1U, 0U,
                  (1U << 14U) | 2U, pathBuf, (12U << 14U) | 2U, pathBuf});
        const uint32_t rom = word(3);
        Require(word(1) == 0U && rom != 0U, "OpenFileDirectly(RomFS) failed");

        constexpr uint64_t kIpcOff = 4900U;
        constexpr uint32_t kIpcLen = 150U * 1024U;
        call(rom, {0x080200C2U, static_cast<uint32_t>(kIpcOff), 0U, kIpcLen,
                   (kIpcLen << 4U) | 0xCU, kGuestBuf});
        Require(word(0) == 0x08020082U && word(1) == 0U && word(2) == kIpcLen,
                "zero-copy multi-block FSFILE_Read failed");
        std::vector<uint8_t> guestBytes(kIpcLen);
        Require(memory.ReadBytes(kGuestBuf, guestBytes) &&
                    std::equal(guestBytes.begin(), guestBytes.end(),
                               image.begin() + 100U + kIpcOff),
                "zero-copy FSFILE_Read bytes in guest memory mismatch");

        // EOF-clamped short read must preserve untouched sentinel bytes past EOF.
        constexpr uint32_t kSentinelLen = 1024U;
        Require(memory.Fill(kGuestBuf, kSentinelLen, 0x5AU), "fill sentinel");
        const uint64_t shortOff = (kTotalSize - 100U) - 333U;
        call(rom, {0x080200C2U, static_cast<uint32_t>(shortOff),
                   static_cast<uint32_t>(shortOff >> 32U), kSentinelLen,
                   (kSentinelLen << 4U) | 0xCU, kGuestBuf});
        Require(word(1) == 0U && word(2) == 333U, "EOF-clamped short FSFILE_Read returned wrong size");
        std::vector<uint8_t> shortBytes(kSentinelLen);
        Require(memory.ReadBytes(kGuestBuf, shortBytes) &&
                    std::equal(shortBytes.begin(), shortBytes.begin() + 333,
                               image.begin() + 100U + shortOff) &&
                    std::all_of(shortBytes.begin() + 333, shortBytes.end(),
                                [](uint8_t b) { return b == 0x5AU; }),
                "EOF-clamped short FSFILE_Read corrupted bytes or overwrote tail");
        const auto prof = host.RuntimeProfile();
        Require(prof.RomFsStreamOpenCalls == 1U && prof.RomFsReadCalls == 2U &&
                    prof.RomFsReadBytes == kIpcLen + 333U,
                "zero-copy RomFS read profile counters mismatch");
    }

    std::filesystem::remove_all(directory, ignored);
}

// --- Periodic dump of the guest state (SM3DL_GUEST_STATE_DUMP) -----------
// Mario stopped at the logo with no error; to find what each thread waits on,
// the dump shows PC/LR, the last SVC of each thread and the IPCs that changed.
void TestGuestStateDump() {
    Require(!ParseGuestStateDumpInterval(nullptr) &&
                !ParseGuestStateDumpInterval("") &&
                !ParseGuestStateDumpInterval("0") &&
                !ParseGuestStateDumpInterval("30x") &&
                !ParseGuestStateDumpInterval("-5") &&
                ParseGuestStateDumpInterval("60") == std::optional<uint32_t>(60),
            "SM3DL_GUEST_STATE_DUMP interval parsing is wrong");
    // config/guest_state_dump on the Switch: lines from any editor.
    for (const auto& [raw, trimmed] : std::array<std::pair<std::string, std::string>, 4>{{
             {"60\r", "60"}, {"  30 \t", "30"}, {"\r\n", ""}, {"41cfa0:40,41d218:4\r", "41cfa0:40,41d218:4"}}}) {
        std::string line = raw;
        TrimGuestStateDumpLine(line);
        Require(line == trimmed, "config/guest_state_dump line trimmed to \"" + line + "\"");
    }
    {
        std::string line = "60\r";
        TrimGuestStateDumpLine(line);
        Require(ParseGuestStateDumpInterval(line.c_str()) == std::optional<uint32_t>(60),
                "a Windows line end turned the guest state dump off");
    }
    GuestStateDumper off(0);
    GuestStateDumper every30(30);
    Require(!off.Due(30) && !every30.Due(0) && !every30.Due(29) &&
                every30.Due(30) && every30.Due(60),
            "the guest state dump is due at the wrong VBlanks");

    NativeA32CtrHostConfig config = MakeConfig();
    config.StubUnknownServices = true;
    config.CollectIpcNameCounts = true;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    // Thread 1 blocks on a mutex locked by thread 0.
    guest.State(0).r[1] = 1;
    Require(guest.Svc(0, 0x13) == NativeA32HostAction::Resume,
            "CreateMutex failed");
    const uint32_t mutex = guest.State(0).r[1];
    guest.State(1).r[15] = 0x00123456U;
    guest.State(1).r[14] = 0x00ABCDEFU;
    Require(guest.Wait1(1, mutex, -1) == NativeA32HostAction::Wait,
            "the locked mutex did not park thread 1");
    // Thread 0 makes two identical IPCs to a stub service.
    const uint32_t srv = OpenSrv(guest);
    uint32_t news = 0;
    Require(GetServiceHandle(guest, srv, "news:u", &news) ==
                NativeA32HostAction::Resume,
            "news:u stub was not opened");
    for (int i = 0; i < 2; ++i) {
        Require(memory.Write32(0x1FF82080, 0x00050000), "cannot write IPC");
        guest.State(0).r[0] = news;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume,
                "stub IPC failed");
    }

    GuestStateDumper dumper(30);
    const std::string first = dumper.Format(process, host, 30, 0x00000001U);
    const auto has = [](const std::string& text, std::string_view needle) {
        return text.find(needle) != std::string::npos;
    };
    Require(has(first, "SM3DL_GUEST_STATE vblank=30 ") &&
                has(first, " pad=0x00000001 threads=3 ipc_counts=on gsp_shared=0x00000000\n"),
            "the dump header is missing VBlank, pad or thread count:\n" + first);
    Require(has(first, "SM3DL_GUEST_THREAD vblank=30 id=1 ") &&
                has(first, "pc=0x00123456 lr=0x00abcdef") &&
                has(first, "last_svc=\"WaitSynchronization1"),
            "the dump does not show where thread 1 waits:\n" + first);
    Require(has(first, "id=2 ") && has(first, "prio=0x31"),
            "the dump skips a thread or its priority:\n" + first);
    Require(has(first, "SM3DL_GUEST_IPC vblank=30 delta=2 total=2 name=\""),
            "the dump does not count the repeated IPC:\n" + first);
    // Without new IPC, the next dump does not repeat the IPC lines and the SVC
    // delta is zero.
    const std::string second = dumper.Format(process, host, 60, 0U);
    Require(!has(second, "SM3DL_GUEST_IPC") && has(second, "svc_delta=0 "),
            "the second dump repeated unchanged IPC counts:\n" + second);
    Require(memory.Write32(0x1FF82080, 0x00050000), "cannot write IPC");
    guest.State(0).r[0] = news;
    Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume, "stub IPC failed");
    const std::string third = dumper.Format(process, host, 90, 0U);
    Require(has(third, "SM3DL_GUEST_IPC vblank=90 delta=1 total=3 "),
            "the third dump did not report the IPC delta:\n" + third);

    // Memory ranges: little-endian words; an address with no mapping = unmapped.
    Require(ParseGuestMemoryRanges("1ff82080:8,0:4").size() == 2U &&
                ParseGuestMemoryRanges("1ff82080").empty() &&
                ParseGuestMemoryRanges("1ff82080:0").empty() &&
                ParseGuestMemoryRanges("1ff82080:101").empty() &&
                ParseGuestMemoryRanges("zz:4").empty() &&
                ParseGuestMemoryRanges(nullptr).empty(),
            "SM3DL_GUEST_STATE_MEM parsing is wrong");
    Require(memory.Write32(0x1FF82080, 0x11223344U) &&
                memory.Write32(0x1FF82084, 0xA0B0C0D0U),
            "cannot write the watched words");
    dumper.SetMemoryRanges(ParseGuestMemoryRanges("1ff82080:8,4:4"));
    const std::string fourth = dumper.Format(process, host, 120, 0U);
    Require(has(fourth, "SM3DL_GUEST_MEM vblank=120 addr=0x1ff82080 "
                        "words=0x11223344 0xa0b0c0d0\n") &&
                has(fourth, "addr=0x00000004 words=unmapped\n"),
            "the dump does not show the watched guest memory:\n" + fourth);

    // Without the per-name count the header says so.
    NativeA32CtrHostServices plain(MakeConfig());
    NativeA32Process plainProcess(registry, plain);
    MakeGuestThreads(plainProcess);
    GuestStateDumper plainDumper(1);
    Require(has(plainDumper.Format(plainProcess, plain, 1, 0U), "ipc_counts=off"),
            "the dump did not say IPC counts are off");
}

// --- Archive SelfNCCH (id 3): RomFS and ExeFS sections of the title itself --
// Mario, after A on the title screen, opens archive 3 with an empty path and
// reads the ExeFS "icon" (SMDH, 0x36C0 bytes) for the StreetPass box. The host
// answered 0xE0E046BE (unsupported-archive-path) and the game stopped in err:f.
// Behavior checked against Azahar (file_sys/archive_selfncch.cpp).
// err:f: a title's fatal error report stops the run with the report decoded.
void TestErrfFatalErrorIsReported() {
    NativeA32CtrHostConfig config = MakeConfig();
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    constexpr std::array<uint8_t, 6> portName{'e', 'r', 'r', ':', 'f', 0};
    Require(memory.WriteBytes(0x0FF00100, portName), "cannot write the err:f port name");
    guest.State(0).r[1] = 0x0FF00100;
    Require(guest.Svc(0, 0x2D) == NativeA32HostAction::Resume && guest.State(0).r[0] == 0U,
            "ConnectToPort(err:f) failed");
    const uint32_t errf = guest.State(0).r[1];
    const auto send = [&](std::array<uint32_t, 33> words) {
        for (size_t i = 0; i < words.size(); ++i) {
            Require(memory.Write32(0x1FF82080U + static_cast<uint32_t>(i * 4U), words[i]),
                    "cannot write the err:f request");
        }
        guest.State(0).r[0] = errf;
        NativeA32HostContext context{process, 0U};
        return host.HandleSvc(0x32, guest.State(0), memory, context);
    };
    std::array<uint32_t, 33> failure{0x00010800U, 4U, 0xD8C047F4U, 0x003C9A40U, 0x21U,
                                     0x00099900U, 0x00040000U};
    const char message[] = "fs open failed";
    for (size_t i = 0; i < sizeof(message); ++i) {
        failure[9U + i / 4U] |= static_cast<uint32_t>(static_cast<uint8_t>(message[i])) << ((i % 4U) * 8U);
    }
    const auto stop = send(failure);
    Require(stop.Action == NativeA32HostAction::Fault && stop.Detail == 0xD8C047F4U &&
                stop.Error.find("type=failure result=0xD8C047F4 (level 27 summary 6 module 17 description 1012)") !=
                    std::string::npos &&
                stop.Error.find("pc=0x003C9A40") != std::string::npos &&
                stop.Error.find("title=0004000000099900") != std::string::npos &&
                stop.Error.find("message=\"fs open failed\"") != std::string::npos,
            "err:f failure report: " + stop.Error);
    std::array<uint32_t, 33> exception{0x00010800U, 3U, 0xF8A01FFFU, 0x00123456U};
    exception[9] = 1U;          // data abort
    exception[10] = 0x00000805U;
    exception[11] = 0xDEADBEEFU;
    exception[29] = 0x00100ABCU;  // lr
    exception[31] = 0x60000030U;  // cpsr: Thumb
    const auto abort = send(exception);
    Require(abort.Action == NativeA32HostAction::Fault &&
                abort.Error.find("type=exception") != std::string::npos &&
                abort.Error.find("exception=data-abort fsr=0x00000805 far=0xDEADBEEF") != std::string::npos &&
                abort.Error.find("lr=0x00100ABC") != std::string::npos &&
                abort.Error.find("cpsr=0x60000030") != std::string::npos,
            "err:f exception report: " + abort.Error);
    // Any other err:f command is an unserved request, as before.
    std::array<uint32_t, 33> other{0x00020000U};
    const auto unserved = send(other);
    Require(unserved.Action != NativeA32HostAction::Resume &&
                unserved.Error.find("SendSyncRequest:err:f") != std::string::npos &&
                unserved.Error.find("ThrowFatalError") == std::string::npos,
            "an unknown err:f command was served: " + unserved.Error);
}

void TestSelfNcchArchive() {
    const auto directory = std::filesystem::temp_directory_path() /
                           "sm3dl_native_a32_ctr_host_test_selfncch";
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    std::filesystem::create_directories(directory / "exefs");
    std::vector<uint8_t> icon(0x36C0U);
    for (size_t i = 0; i < icon.size(); ++i) icon[i] = static_cast<uint8_t>(i * 7U + 3U);
    {
        std::ofstream out(directory / "exefs" / "icon", std::ios::binary);
        out.write(reinterpret_cast<const char*>(icon.data()),
                  static_cast<std::streamsize>(icon.size()));
        Require(out.good(), "cannot write the ExeFS icon fixture");
    }
    constexpr std::array<uint8_t, 12> romFsBytes{0x49, 0x56, 0x46, 0x43, 0xA0, 0xA1,
                                                 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7};
    {
        std::ofstream out(directory / "romfs.bin", std::ios::binary);
        out.write(reinterpret_cast<const char*>(romFsBytes.data()),
                  static_cast<std::streamsize>(romFsBytes.size()));
        Require(out.good(), "cannot write the RomFS fixture");
    }
    NativeA32CtrHostConfig config = MakeConfig();
    config.StubUnknownServices = true;
    config.ExeFsDirectory = directory / "exefs";
    // As in the window: with a save folder, the empty SelfNCCH root does not match
    // the SaveData root in the savestate.
    config.SaveDataDirectory = directory / "save";
    config.RomFsImagePath = directory / "romfs.bin";
    config.RomFsImageOffset = 4;
    config.RomFsImageSize = romFsBytes.size() - 4U;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t fs = 0;
    Require(GetServiceHandle(guest, srv, "fs:USER", &fs) == NativeA32HostAction::Resume &&
                fs != 0,
            "fs:USER was not opened");
    const auto call = [&](uint32_t session) {
        guest.State(0).r[0] = session;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume,
                "an FS request did not resume");
        uint32_t result = 0xFFFFFFFFU;
        Require(memory.Read32(0x1FF82084, &result), "cannot read the FS result");
        return result;
    };
    Require(memory.Write32(0x1FF82080, 0x08010002) && memory.Write32(0x1FF82084, 0x20) &&
                memory.Write32(0x1FF82088, 0) && call(fs) == 0,
            "FS:Initialize failed");

    // OpenArchive(3, empty path) as Mario does it (pc 0x23E468).
    constexpr uint32_t pathAddress = 0x0FF00200;
    uint32_t faultAddress = 0;
    Require(memory.Write32(pathAddress, 0) && memory.Write32(0x1FF82080, 0x080C00C2) &&
                memory.Write32(0x1FF82084, 3) && memory.Write32(0x1FF82088, 1) &&
                memory.Write32(0x1FF8208C, 1) && memory.Write32(0x1FF82090, (1U << 14U) | 2U) &&
                memory.Write32(0x1FF82094, pathAddress),
            "cannot write FS:OpenArchive(SelfNCCH)");
    const uint32_t openArchiveResult = call(fs);
    uint32_t header = 0;
    uint64_t archive = 0;
    Require(openArchiveResult == 0 && memory.Read32(0x1FF82080, &header) &&
                header == 0x080C00C0 &&
                memory.Read64(0x1FF82088, &archive, &faultAddress) && archive != 0,
            "FS:OpenArchive(SelfNCCH, empty path) did not open the archive (result 0x" +
                [&] { std::ostringstream o; o << std::hex << openArchiveResult; return o.str(); }() + ")");

    // OpenFile(archive, 12-byte binary path {type, name[8]}).
    const auto openFile = [&](uint32_t pathType, uint32_t type, std::string_view name,
                              uint32_t pathSize, uint32_t* session) {
        std::array<uint8_t, 12> path{};
        std::memcpy(path.data(), &type, 4);
        std::copy(name.begin(), name.end(), path.begin() + 4);
        Require(memory.WriteBytes(pathAddress, path) && memory.Write32(0x1FF82080, 0x080201C2) &&
                    memory.Write32(0x1FF82084, 0) &&
                    memory.Write64(0x1FF82088, archive, &faultAddress) &&
                    memory.Write32(0x1FF82090, pathType) && memory.Write32(0x1FF82094, pathSize) &&
                    memory.Write32(0x1FF82098, 1) && memory.Write32(0x1FF8209C, 0) &&
                    memory.Write32(0x1FF820A0, (pathSize << 14U) | 2U) &&
                    memory.Write32(0x1FF820A4, pathAddress),
                "cannot write FS:OpenFile(SelfNCCH)");
        const uint32_t result = call(fs);
        *session = 0;
        if (result == 0) Require(memory.Read32(0x1FF8208C, session), "cannot read file session");
        return result;
    };
    constexpr uint32_t readAddress = 0x0FF04000;
    const auto read = [&](uint32_t session, uint64_t offset, uint32_t length, uint32_t* returned) {
        Require(memory.Write32(0x1FF82080, 0x080200C2) &&
                    memory.Write64(0x1FF82084, offset, &faultAddress) &&
                    memory.Write32(0x1FF8208C, length) &&
                    memory.Write32(0x1FF82090, (length << 4U) | 0xCU) &&
                    memory.Write32(0x1FF82094, readAddress),
                "cannot write File:Read");
        const uint32_t result = call(session);
        if (returned != nullptr) Require(memory.Read32(0x1FF82088, returned), "cannot read count");
        return result;
    };
    uint32_t iconFile = 0;
    Require(openFile(2, 2, "icon", 12, &iconFile) == 0 && iconFile != 0,
            "SelfNCCH OpenFile(ExeFS icon) failed");
    Require(memory.Write32(0x1FF82080, 0x08040000) && call(iconFile) == 0,
            "ExeFS icon GetSize failed");
    uint64_t iconSize = 0;
    Require(memory.Read64(0x1FF82088, &iconSize, &faultAddress) && iconSize == icon.size(),
            "ExeFS icon GetSize is not the section size");
    uint32_t returned = 0;
    std::vector<uint8_t> readBack(icon.size());
    Require(read(iconFile, 0, static_cast<uint32_t>(icon.size()), &returned) == 0 &&
                returned == icon.size() && memory.ReadBytes(readAddress, readBack) &&
                readBack == icon,
            "ExeFS icon Read did not return the section bytes");
    // Azahar ExeFSSectionFile: the whole section in one read, from offset 0.
    Require(read(iconFile, 0, 0x100, nullptr) == 0xE0C046F9U,
            "a partial ExeFS read was not IncorrectExeFSReadSize");
    Require(read(iconFile, 4, static_cast<uint32_t>(icon.size()), nullptr) == 0xE0C046F8U,
            "an ExeFS read at a non-zero offset was not UnsupportedOpenFlags");

    uint32_t other = 0;
    Require(openFile(2, 2, "banner", 12, &other) == 0xC8804637U,
            "a missing ExeFS section was not ExeFSSectionNotFound");
    Require(openFile(2, 2, "bogus", 12, &other) == 0xE0E046BEU,
            "an unknown ExeFS section was not InvalidPath");
    Require(openFile(2, 1, "", 12, &other) == 0xD9004676U,
            "the .code section was not CommandNotAllowed");
    Require(openFile(2, 7, "", 12, &other) == 0xE0E046BEU,
            "an unknown SelfNCCH file type was not InvalidPath");
    Require(openFile(2, 2, "icon", 8, &other) == 0xE0E046BEU,
            "a short SelfNCCH binary path was not InvalidPath");
    Require(openFile(3, 2, "icon", 12, &other) == 0xE0E046BEU,
            "a non-binary SelfNCCH path was not InvalidPath");
    // Update RomFS with no update installed: the title's own RomFS, as Azahar's
    // AppLoader_NCCH::ReadUpdateRomFS (avoiding err:f on RomFSNotFound).
    uint32_t updateRomFsFile = 0;
    std::array<uint8_t, 4> updateRomFsRead{};
    Require(openFile(2, 5, "", 12, &updateRomFsFile) == 0 && updateRomFsFile != 0 &&
                read(updateRomFsFile, 2, 4, &returned) == 0 && returned == 4 &&
                memory.ReadBytes(readAddress, updateRomFsRead) &&
                updateRomFsRead == std::array<uint8_t, 4>{0xA2, 0xA3, 0xA4, 0xA5},
            "SelfNCCH OpenFile(update RomFS) did not open the title RomFS view");
    uint32_t romFsFile = 0;
    std::array<uint8_t, 4> romFsRead{};
    Require(openFile(2, 0, "", 12, &romFsFile) == 0 && romFsFile != 0 &&
                read(romFsFile, 2, 4, &returned) == 0 && returned == 4 &&
                memory.ReadBytes(readAddress, romFsRead) &&
                romFsRead == std::array<uint8_t, 4>{0xA2, 0xA3, 0xA4, 0xA5},
            "SelfNCCH OpenFile(RomFS) did not open the title RomFS view");

    // Savestate with the archive and section open: the restore reads the same bytes.
    const auto saved = host.CaptureState();
    std::string error;
    Require(host.RestoreState(saved, process, &error),
            "a savestate with the SelfNCCH archive and ExeFS icon open did not restore: " +
                error);
    std::fill(readBack.begin(), readBack.end(), uint8_t{0});
    Require(memory.WriteBytes(readAddress, readBack) &&
                read(iconFile, 0, static_cast<uint32_t>(icon.size()), &returned) == 0 &&
                memory.ReadBytes(readAddress, readBack) && readBack == icon,
            "the restored ExeFS icon did not read the section bytes");
    uint32_t afterRestore = 0;
    Require(openFile(2, 2, "icon", 12, &afterRestore) == 0 && afterRestore != 0,
            "the restored SelfNCCH archive handle no longer opens files");
    std::filesystem::remove_all(directory, ignored);
}

// --- cfg:u GetConfig of Azahar's default blocks (cfg_defaults.cpp) ----------
// After A on the title screen Mario reads block 0x000D0000 (accepted EULA
// version) and compares it with the SMDH's (1.0 = 0x100, 0x2523CC). The stub
// answered success without writing the buffer: version < 0x100, so the game
// preloaded EULA applet 0x406 and waited for it forever. Azahar: EULA 0x7F.0x7F.
// frd:u (friend key, profile, screen name, Mii and
// friend list): Azahar's answers instead of the logging stub, whose 16 zeroed
// words left most of the 0x60-byte Mii as request bytes.
void TestFrdUser() {
    NativeA32CtrHostConfig config = MakeConfig();
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t frd = 0;
    Require(GetServiceHandle(guest, srv, "frd:u", &frd) == NativeA32HostAction::Resume && frd != 0,
            "frd:u was not opened");
    constexpr uint32_t command = 0x1FF82080, receive = 0x0FF00800;
    const auto call = [&](std::vector<uint32_t> words) {
        std::vector<uint8_t> garbage(0x80U, 0xAAU);
        Require(memory.WriteBytes(command, garbage), "cannot fill the command buffer");
        for (size_t i = 0; i < words.size(); ++i)
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]), "cannot write frd command");
        guest.State(0).r[0] = frd;
        return guest.Svc(0, 0x32);
    };
    const auto word = [&](uint32_t index) {
        uint32_t value = 0;
        Require(memory.Read32(command + index * 4U, &value), "cannot read frd reply");
        return value;
    };
    Require(call({0x00010000U}) == NativeA32HostAction::Resume && word(0) == 0x00010080U && word(1) == 0U &&
                word(2) == 0U,
            "HasLoggedIn is not false");
    Require(call({0x00050000U}) == NativeA32HostAction::Resume && word(0) == 0x00050140U && word(1) == 0U &&
                word(2) == 0U && word(5) == 0U,
            "GetMyFriendKey is not a zero key");
    Require(call({0x00070000U}) == NativeA32HostAction::Resume && word(0) == 0x000700C0U &&
                word(2) == (2U | (49U << 8U) | (2U << 16U) | (4U << 24U)) && word(3) == 1U,
            "GetMyProfile does not follow cfg:u (Europe, United States, Washington DC, Italian)");
    Require(call({0x00090000U}) == NativeA32HostAction::Resume && word(0) == 0x000901C0U &&
                word(2) == ('P' | ('l' << 16U)) && word(4) == ('e' | ('r' << 16U)) && word(5) == 0U &&
                word(6) == 0U,
            "GetMyScreenName is not the console user name");
    Require(call({0x000A0000U}) == NativeA32HostAction::Resume && word(0) == 0x000A0640U && word(1) == 0U,
            "GetMyMii reply header");
    std::vector<uint8_t> mii(0x60U);
    Require(memory.ReadBytes(command + 8U, mii), "cannot read the Mii");
    uint16_t crc = 0;
    for (size_t i = 0; i < 0x5EU; ++i) {
        crc ^= static_cast<uint16_t>(mii[i] << 8U);
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc & 0x8000U) != 0U ? static_cast<uint16_t>((crc << 1U) ^ 0x1021U) : static_cast<uint16_t>(crc << 1U);
    }
    Require(mii[0] == 3U && mii[0x1A] == 'C' && mii[0x5E] == (crc >> 8U) && mii[0x5F] == (crc & 0xFFU),
            "GetMyMii is not Azahar's standard Mii with a valid checksum");
    // Static buffer replies go to the receive buffer at TLS+0x180.
    Require(memory.Write32(0x1FF82180, (0x200U << 14U) | 2U) && memory.Write32(0x1FF82184, receive) &&
                memory.WriteBytes(receive, std::vector<uint8_t>(0x200U, 0xAAU)),
            "cannot set up the receive buffer");
    Require(call({0x00080000U}) == NativeA32HostAction::Resume && word(0) == 0x00080042U && word(1) == 0U &&
                word(2) == ((0x12CU << 14U) | 2U) && word(3) == receive,
            "GetMyPresence did not answer with static buffer 0");
    std::vector<uint8_t> presence(0x12DU);
    Require(memory.ReadBytes(receive, presence) &&
                std::all_of(presence.begin(), presence.end() - 1, [](uint8_t b) { return b == 0U; }) &&
                presence.back() == 0xAAU,
            "GetMyPresence did not zero exactly 0x12C bytes");
    Require(call({0x00110080U, 0U, 4U}) == NativeA32HostAction::Resume && word(0) == 0x00110082U &&
                word(1) == 0U && word(2) == 0U && word(3) == ((0x40U << 14U) | 2U),
            "GetFriendKeyList is not an empty list");
    Require(call({0x001D0002U, (0x100U << 14U) | 8U, receive}) == NativeA32HostAction::Resume &&
                word(0) == 0x001D0040U && word(1) == 0U,
            "UpdateGameModeDescription failed");
    Require(call({0x00200002U, 0U, 0U}) == NativeA32HostAction::Resume &&
                word(0) == 0x00200040U && word(1) == 0U,
            "AttachToEventNotification failed");
    Require(call({0x00210040U, 0xFFU}) == NativeA32HostAction::Resume &&
                word(0) == 0x00210040U && word(1) == 0U,
            "SetNotificationMask failed");
    Require(call({0x00320042U, 0x70000C8U, 0x20U, 0U}) == NativeA32HostAction::Resume &&
                word(0) == 0x00320040U && word(1) == 0U,
            "SetClientSdkVersion failed");
    // A command without HLE: a named stop here (SM3DL's profile), the logging
    // stub when the title profile stubs unknown services.
    Require(call({0x00030002U, 0U, 0U}) != NativeA32HostAction::Resume, "frd Login without HLE resumed");
}

// ptm:u: some titles read step history and total; others check
// the shell and the battery, which the logging stub answered as closed and empty.
void TestPtmUser() {
    NativeA32CtrHostConfig config = MakeConfig();
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t ptm = 0;
    Require(GetServiceHandle(guest, srv, "ptm:u", &ptm) == NativeA32HostAction::Resume && ptm != 0,
            "ptm:u was not opened");
    constexpr uint32_t command = 0x1FF82080, steps = 0x0FF00800;
    const auto call = [&](std::vector<uint32_t> words) {
        for (size_t i = 0; i < words.size(); ++i)
            Require(memory.Write32(command + static_cast<uint32_t>(i * 4U), words[i]), "cannot write ptm command");
        guest.State(0).r[0] = ptm;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume, "a ptm:u request did not resume");
        uint32_t header = 0, result = 1, value = 0xFFFFFFFFU;
        Require(memory.Read32(command, &header) && memory.Read32(command + 4U, &result) &&
                    memory.Read32(command + 8U, &value) && result == 0U,
                "cannot read the ptm:u reply");
        return std::make_pair(header, value);
    };
    Require(call({0x00060000U}) == std::make_pair(0x00060080U, 1U), "GetShellState is not open");
    Require(call({0x00070000U}) == std::make_pair(0x00070080U, 5U), "GetBatteryLevel is not full");
    Require(call({0x00050000U}).second == 0U && call({0x00080000U}).second == 0U, "the battery is charging");
    Require(call({0x000C0000U}) == std::make_pair(0x000C0080U, 0U), "GetTotalStepCount is not 0");
    Require(memory.WriteBytes(steps, std::vector<uint8_t>(0x32U, 0xAAU)), "cannot fill the step buffer");
    Require(call({0x000B00C2U, 24U, 0U, 0U, (48U << 4U) | 0xCU, steps}) ==
                std::make_pair(0x000B0042U, (48U << 4U) | 0xCU),
            "GetStepHistory reply");
    std::vector<uint8_t> history(0x32U);
    Require(memory.ReadBytes(steps, history) &&
                std::all_of(history.begin(), history.begin() + 48, [](uint8_t b) { return b == 0U; }) &&
                history[48] == 0xAAU,
            "GetStepHistory did not write 24 hours of zero steps");
}

void TestCfgAzaharDefaultBlocks() {
    NativeA32CtrHostConfig config = MakeConfig();
    config.StubUnknownServices = true;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    auto& memory = process.Memory();
    const uint32_t srv = OpenSrv(guest);
    uint32_t cfg = 0;
    Require(GetServiceHandle(guest, srv, "cfg:u", &cfg) == NativeA32HostAction::Resume &&
                cfg != 0,
            "cfg:u was not opened");
    constexpr uint32_t output = 0x0FF00400;
    const auto getConfig = [&](uint32_t block, uint32_t size, std::vector<uint8_t>* bytes) {
        std::vector<uint8_t> garbage(size, 0xAAU);
        Require(memory.WriteBytes(output, garbage) &&
                    memory.Write32(0x1FF82080, 0x00010082) &&
                    memory.Write32(0x1FF82084, size) && memory.Write32(0x1FF82088, block) &&
                    memory.Write32(0x1FF8208C, (size << 4U) | 0xCU) &&
                    memory.Write32(0x1FF82090, output),
                "cannot write cfg:u GetConfig");
        guest.State(0).r[0] = cfg;
        Require(guest.Svc(0, 0x32) == NativeA32HostAction::Resume, "GetConfig did not resume");
        uint32_t header = 0, result = 1;
        bytes->assign(size, 0);
        Require(memory.Read32(0x1FF82080, &header) && memory.Read32(0x1FF82084, &result) &&
                    memory.ReadBytes(output, *bytes),
                "cannot read GetConfig reply");
        return header == 0x00010042U && result == 0U;
    };
    std::vector<uint8_t> bytes;
    Require(getConfig(0x000D0000U, 4, &bytes) &&
                bytes == std::vector<uint8_t>{0x7F, 0x7F, 0x00, 0x00},
            "cfg block 0x000D0000 (agreed EULA version) is not Azahar's 0x7F.0x7F");
    Require(getConfig(0x000C0000U, 0xC0, &bytes) &&
                bytes == std::vector<uint8_t>(0xC0, 0x00),
            "cfg block 0x000C0000 (parental restrictions) is not all zero");
    Require(getConfig(0x000C0001U, 0x14, &bytes) &&
                bytes == std::vector<uint8_t>(0x14, 0x00),
            "cfg block 0x000C0001 (COPPACS) is not all zero");
    Require(getConfig(0x00150002U, 4, &bytes) &&
                bytes == std::vector<uint8_t>{'L', '1', 0, 0},
            "cfg block 0x00150002 (server type) is not L1");
    // The location config blocks read at boot.
    Require(getConfig(0x000B0000U, 4, &bytes) &&
                bytes == std::vector<uint8_t>{0, 0, 2, 49},
            "cfg block 0x000B0000 (country info) is not Washington DC, United States");
    const auto utf16At = [&](size_t slot, size_t length) {
        std::u16string text;
        for (size_t index = 0; index < length; ++index) {
            const size_t offset = (slot * 0x40U + index) * 2U;
            text.push_back(static_cast<char16_t>(bytes[offset] | (bytes[offset + 1U] << 8U)));
        }
        return text;
    };
    Require(getConfig(0x000B0001U, 0x800, &bytes) && utf16At(0, 14) == std::u16string(u"United States\0", 14) &&
                utf16At(15, 14) == std::u16string(u"United States\0", 14),
            "cfg block 0x000B0001 (country names) is not United States in every language");
    Require(getConfig(0x000B0002U, 0x800, &bytes) && utf16At(7, 14) == std::u16string(u"Washington DC\0", 14),
            "cfg block 0x000B0002 (state names) is not Washington DC");
    Require(getConfig(0x000A0000U, 0x1C, &bytes) && utf16At(0, 7) == std::u16string(u"Player\0", 7) &&
                std::all_of(bytes.begin() + 12, bytes.end(), [](uint8_t b) { return b == 0U; }),
            "cfg block 0x000A0000 (username) is not Player");
    Require(getConfig(0x000A0001U, 2, &bytes) && bytes == std::vector<uint8_t>{11, 7},
            "cfg block 0x000A0001 (birthday) is not Azahar's November 7");
    Require(getConfig(0x00030001U, 8, &bytes) && bytes == std::vector<uint8_t>(8, 0x00),
            "cfg block 0x00030001 (user time offset) is not zero");
    Require(getConfig(0x000B0003U, 4, &bytes) && bytes == std::vector<uint8_t>(4, 0x00),
            "cfg block 0x000B0003 (latitude/longitude) is not zero");
    // A wrong size is not served (Azahar: InvalidSize); the logging stub answers.
    Require(!getConfig(0x000B0000U, 8, &bytes) || bytes != std::vector<uint8_t>{0, 0, 2, 49, 0, 0, 0, 0},
            "cfg block 0x000B0000 was served with the wrong size");
}

// Closing the last handle of an event, mutex, semaphore or timer gives its
// resource limit count back.
void TestClosedObjectsGiveBackTheirResource() {
    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    const auto create = [&](uint32_t svc, uint32_t r1, uint32_t r2) -> std::optional<uint32_t> {
        guest.State(0).r[1] = r1;
        guest.State(0).r[2] = r2;
        if (guest.Svc(0, svc) != NativeA32HostAction::Resume || guest.State(0).r[0] != 0U) {
            return std::nullopt;
        }
        return guest.State(0).r[1];
    };
    const auto close = [&](uint32_t handle) {
        guest.State(0).r[0] = handle;
        return guest.Svc(0, 0x23) == NativeA32HostAction::Resume && guest.State(0).r[0] == 0U;
    };
    struct Kind {
        uint32_t Svc;
        uint32_t R1;
        uint32_t R2;
        uint32_t Limit;
        const char* Name;
    };
    // MakeConfig limits: 0x20 events, 0x20 mutexes, 8 semaphores, 8 timers.
    for (const Kind kind : {Kind{0x17, 0, 0, 0x20, "event"}, Kind{0x13, 0, 0, 0x20, "mutex"},
                            Kind{0x15, 0, 1, 8, "semaphore"}, Kind{0x1A, 0, 0, 8, "timer"}}) {
        const std::string name = kind.Name;
        std::vector<uint32_t> handles;
        for (uint32_t i = 0; i < kind.Limit; ++i) {
            const auto handle = create(kind.Svc, kind.R1, kind.R2);
            Require(handle.has_value(), "cannot create " + name + " " + std::to_string(i));
            handles.push_back(*handle);
        }
        Require(!create(kind.Svc, kind.R1, kind.R2), name + " past the resource limit was created");
        Require(close(handles.back()), "cannot close the " + name);
        handles.pop_back();
        const auto again = create(kind.Svc, kind.R1, kind.R2);
        Require(again.has_value(), "closing the last " + name + " handle did not give its count back");
        handles.push_back(*again);
        for (const uint32_t handle : handles) {
            Require(close(handle), "cannot close the " + name);
        }
        for (uint32_t i = 0; i < kind.Limit; ++i) {
            const auto handle = create(kind.Svc, kind.R1, kind.R2);
            Require(handle.has_value(), "the " + name + " count did not come back to 0");
            Require(close(*handle), "cannot close the " + name);
        }
    }
}

// A thread that exits holding a mutex gives it up, even when it locked it more
// than once: a waiter takes it (Azahar's ReleaseThreadMutexes).
void TestExitedThreadReleasesItsMutexes() {
    NativeA32CtrHostServices host(MakeConfig());
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    MakeGuestThreads(process);
    GuestThreads guest{host, process};
    guest.State(1).r[1] = 1;
    Require(guest.Svc(1, 0x13) == NativeA32HostAction::Resume && guest.State(1).r[0] == 0U,
            "CreateMutex(locked) by thread 1 failed");
    const uint32_t mutex = guest.State(1).r[1];
    Require(guest.Wait1(1, mutex, -1) == NativeA32HostAction::Resume, "thread 1 could not lock its mutex again");
    Require(guest.Wait1(2, mutex, -1) == NativeA32HostAction::Wait, "a held mutex did not park its waiter");
    Require(guest.Svc(1, 0x09) == NativeA32HostAction::Terminate, "ExitThread did not end thread 1");
    Require(guest.State(2).r[0] == 0U, "the waiter did not get the mutex of the exited thread");
    guest.State(2).r[0] = mutex;
    Require(guest.Svc(2, 0x14) == NativeA32HostAction::Resume && guest.State(2).r[0] == 0U,
            "the new owner could not release the mutex");
    guest.State(2).r[0] = mutex;
    Require(guest.Svc(2, 0x14) == NativeA32HostAction::Fault,
            "the mutex kept a lock count of the exited thread");
}

// AsyncBackgroundFileReads: a large read of data still on the card by a
// thread other than the main one parks that thread only; a host worker reads
// the card and the reply is completed when the guest clock next advances.
void TestAsyncBackgroundFileReads() {
    const auto directory = std::filesystem::temp_directory_path() /
                           "sm3dl_native_a32_ctr_host_test_async_file_reads";
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    std::filesystem::create_directories(directory, ignored);
    constexpr size_t kTotalSize = 24U * CtrRomFsBlockCache::kBlockBytes + 777U;
    std::vector<uint8_t> image(kTotalSize);
    for (size_t i = 0U; i < image.size(); ++i) {
        image[i] = static_cast<uint8_t>((i * 131U + (i >> 7U) + 5U) & 0xFFU);
    }
    const auto romfsPath = directory / "async.romfs";
    {
        std::ofstream out(romfsPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(image.data()),
                  static_cast<std::streamsize>(image.size()));
        Require(out.good(), "failed to write async file read test image");
    }
    constexpr uint32_t kDelayMicroseconds = 60'000U; // a slow card: 60 ms per read
    constexpr double kDelayMs = 60.0;
    constexpr uint32_t kGuestBuf = 0x10000000U;
    constexpr size_t kGuestBufSize = 1024U * 1024U;
    constexpr uint32_t kReadLen = 300U * 1024U;
    constexpr uint64_t kRefreshTicks = kCtrArm11TicksPerSecond / 60U;
    const auto elapsedMs = [](std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
            .count();
    };

    struct Fixture {
        NativeA32CtrHostServices Host;
        sm3dl::recomp::a32::Registry Registry{};
        NativeA32Process Process;
        GuestThreads Guest;
        uint32_t Rom = 0U;
        explicit Fixture(NativeA32CtrHostConfig config)
            : Host(std::move(config)), Process(Registry, Host), Guest{Host, Process} {}
    };
    const auto makeFixture = [&](bool async) {
        NativeA32CtrHostConfig config = MakeConfig();
        config.RomFsImagePath = romfsPath;
        config.RomFsImageOffset = 0U;
        config.RomFsImageSize = kTotalSize;
        config.AsyncBackgroundFileReads = async;
        config.FileReadDelayMicroseconds = kDelayMicroseconds;
        auto fixture = std::make_unique<Fixture>(std::move(config));
        std::string memError;
        Require(fixture->Process.MapRegion({"romfs_buf", kGuestBuf, kGuestBufSize, true, false, {}},
                                           &memError),
                memError);
        MakeGuestThreads(fixture->Process);
        auto& memory = fixture->Process.Memory();
        const uint32_t srv = OpenSrv(fixture->Guest);
        uint32_t fs = 0U;
        Require(GetServiceHandle(fixture->Guest, srv, "fs:USER", &fs) ==
                        NativeA32HostAction::Resume &&
                    fs != 0U,
                "fs:USER open failed");
        constexpr uint32_t cmd = 0x1FF82080U;
        constexpr uint32_t pathBuf = 0x0FF00200U;
        Require(memory.Fill(pathBuf, 16U, 0U), "zero path");
        uint32_t addr = cmd;
        for (const uint32_t w : {0x08030204U, 0U, 3U, 1U, 1U, 2U, 12U, 1U, 0U, (1U << 14U) | 2U,
                                 pathBuf, (12U << 14U) | 2U, pathBuf}) {
            Require(memory.Write32(addr, w), "write open word");
            addr += 4U;
        }
        fixture->Guest.State(0).r[0] = fs;
        Require(fixture->Guest.Svc(0, 0x32) == NativeA32HostAction::Resume, "open SVC failed");
        uint32_t result = 1U;
        Require(memory.Read32(cmd + 4U, &result) && result == 0U &&
                    memory.Read32(cmd + 12U, &fixture->Rom) && fixture->Rom != 0U,
                "OpenFileDirectly(RomFS) failed");
        return fixture;
    };
    // FSFILE_Read(offset, length) into guestAddress by `thread`; canPark as the scheduler passes it.
    const auto read = [&](Fixture& f, uint32_t thread, bool canPark, uint64_t offset, uint32_t length,
                          uint32_t guestAddress) {
        auto& memory = f.Process.Memory();
        const uint32_t cmd = f.Guest.State(thread).thread_pointer + 0x80U;
        uint32_t addr = cmd;
        for (const uint32_t w : {0x080200C2U, static_cast<uint32_t>(offset),
                                 static_cast<uint32_t>(offset >> 32U), length,
                                 (length << 4U) | 0xCU, guestAddress}) {
            Require(memory.Write32(addr, w), "write read word");
            addr += 4U;
        }
        f.Guest.State(thread).r[0] = f.Rom;
        NativeA32HostContext context{f.Process, thread, canPark};
        return f.Host.HandleSvc(0x32, f.Guest.State(thread), memory, context).Action;
    };
    const auto replied = [&](Fixture& f, uint32_t thread, uint32_t length, uint64_t offset,
                             uint32_t guestAddress) {
        auto& memory = f.Process.Memory();
        const uint32_t cmd = f.Guest.State(thread).thread_pointer + 0x80U;
        uint32_t header = 0U, result = 1U, size = 0U;
        std::vector<uint8_t> bytes(length);
        return memory.Read32(cmd, &header) && memory.Read32(cmd + 4U, &result) &&
               memory.Read32(cmd + 8U, &size) && header == 0x08020082U && result == 0U &&
               size == length && f.Guest.State(thread).r[0] == 0U &&
               memory.ReadBytes(guestAddress, bytes) &&
               std::equal(bytes.begin(), bytes.end(), image.begin() + static_cast<size_t>(offset));
    };

    // 1. Off (the default): the read is made in place and takes the card's time.
    {
        auto f = makeFixture(false);
        const auto start = std::chrono::steady_clock::now();
        Require(read(*f, 1U, true, 70'000U, kReadLen, kGuestBuf) == NativeA32HostAction::Resume &&
                    elapsedMs(start) >= kDelayMs * 0.8 && f->Host.ParkedFileReadCount() == 0U &&
                    replied(*f, 1U, kReadLen, 70'000U, kGuestBuf),
                "a file read with the option off did not complete in place");
    }

    // 2. On: the background thread parks at once, the main thread's cached
    //    reads and the clock keep going with no wait, and the reply arrives
    //    with the exact bytes.
    {
        auto f = makeFixture(true);
        auto& memory = f->Process.Memory();
        const uint64_t backgroundBefore =
            GetHitchFileReadCounters().BackgroundCalls.load(std::memory_order_relaxed);
        // The main thread reads in place (and warms block 0 for its later reads).
        auto start = std::chrono::steady_clock::now();
        Require(read(*f, 0U, true, 100U, 4096U, kGuestBuf + 0x80000U) == NativeA32HostAction::Resume &&
                    elapsedMs(start) >= kDelayMs * 0.8 && f->Host.ParkedFileReadCount() == 0U,
                "the main thread's read was parked");
        Require(memory.Fill(kGuestBuf, kReadLen, 0x5AU), "fill sentinel");
        const uint32_t cmd1 = f->Guest.State(1).thread_pointer + 0x80U;
        start = std::chrono::steady_clock::now();
        Require(read(*f, 1U, true, 70'000U, kReadLen, kGuestBuf) == NativeA32HostAction::Wait,
                "a large cold background read was not parked");
        const double parkMs = elapsedMs(start);
        uint32_t header = 0U;
        std::vector<uint8_t> untouched(kReadLen);
        Require(parkMs < kDelayMs * 0.5 && f->Host.ParkedFileReadCount() == 1U &&
                    memory.Read32(cmd1, &header) && header == 0x080200C2U &&
                    f->Guest.State(1).r[0] == f->Rom && memory.ReadBytes(kGuestBuf, untouched) &&
                    std::all_of(untouched.begin(), untouched.end(),
                                [](uint8_t b) { return b == 0x5AU; }),
                "parking a file read waited for the card or changed the guest");
        // "Frames": the main thread reads cached data and the clock advances
        // while the worker is at the card.
        uint32_t frames = 0U;
        double worstFrameMs = 0.0;
        while (f->Host.ParkedFileReadCount() != 0U && frames < 5000U) {
            const auto frameStart = std::chrono::steady_clock::now();
            Require(read(*f, 0U, true, 200U, 2048U, kGuestBuf + 0x80000U) ==
                        NativeA32HostAction::Resume,
                    "the main thread's cached read failed while a read was parked");
            f->Host.AdvanceSystemTicks(kRefreshTicks);
            worstFrameMs = std::max(worstFrameMs, elapsedMs(frameStart));
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            ++frames;
        }
        Require(frames >= 3U && worstFrameMs < kDelayMs * 0.5,
                "the main thread waited for the card while a background read was parked");
        Require(f->Host.ParkedFileReadCount() == 0U && replied(*f, 1U, kReadLen, 70'000U, kGuestBuf),
                "a parked file read was not completed with the exact bytes");
        Require(GetHitchFileReadCounters().BackgroundCalls.load(std::memory_order_relaxed) >
                    backgroundBefore,
                "the worker's card read was not counted");
        // The same range again is in memory: no park, no card.
        start = std::chrono::steady_clock::now();
        Require(read(*f, 1U, true, 70'000U, kReadLen, kGuestBuf) == NativeA32HostAction::Resume &&
                    elapsedMs(start) < kDelayMs * 0.5 && replied(*f, 1U, kReadLen, 70'000U, kGuestBuf),
                "a cached background read was parked or went to the card");
        // Default threshold (1 byte) also offloads small cold background reads
        // so streaming bursts of 1-32 KiB reads never block the game loop, while
        // a follow-up read in the warmed block completes synchronously.
        Require(read(*f, 1U, true, 900'000U, 4096U, kGuestBuf) == NativeA32HostAction::Wait &&
                    f->Host.ParkedFileReadCount() == 1U,
                "a small cold background read was not parked");
        f->Host.DrainParkedFileReads();
        Require(f->Host.ParkedFileReadCount() == 0U && replied(*f, 1U, 4096U, 900'000U, kGuestBuf),
                "a small parked background read did not complete with exact bytes");
        start = std::chrono::steady_clock::now();
        Require(read(*f, 1U, true, 904'096U, 4096U, kGuestBuf) == NativeA32HostAction::Resume &&
                    elapsedMs(start) < kDelayMs * 0.5 &&
                    replied(*f, 1U, 4096U, 904'096U, kGuestBuf),
                "a follow-up small read in the warmed block was parked or went to the card");
        // In place: a caller that cannot wait (native stack).
        Require(read(*f, 1U, false, 1'000'000U, kReadLen, kGuestBuf) ==
                        NativeA32HostAction::Resume &&
                    replied(*f, 1U, kReadLen, 1'000'000U, kGuestBuf) &&
                    f->Host.ParkedFileReadCount() == 0U,
                "a caller that cannot wait was parked");
        // A read across the end of the file parks and returns the short size.
        const uint64_t tailOffset = kTotalSize - 100'000U;
        Require(read(*f, 2U, true, tailOffset, kReadLen, kGuestBuf) == NativeA32HostAction::Wait,
                "a cold read across the end of the file was not parked");
        f->Host.DrainParkedFileReads();
        Require(f->Host.ParkedFileReadCount() == 0U && replied(*f, 2U, 100'000U, tailOffset, kGuestBuf),
                "a parked read across the end of the file returned the wrong bytes");
    }

    // 3. Save states: the drain finishes a read that is still at the card, so
    //    a captured state has no thread waiting on the host; loading a state
    //    drops the reads of the threads it replaces.
    {
        auto f = makeFixture(true);
        const auto cleanState = f->Host.CaptureState();
        Require(read(*f, 2U, true, 400'000U, kReadLen, kGuestBuf) == NativeA32HostAction::Wait &&
                    f->Host.ParkedFileReadCount() == 1U,
                "a background read was not parked before the drain");
        const auto start = std::chrono::steady_clock::now();
        f->Host.DrainParkedFileReads();
        Require(elapsedMs(start) >= kDelayMs * 0.5 && f->Host.ParkedFileReadCount() == 0U &&
                    replied(*f, 2U, kReadLen, 400'000U, kGuestBuf),
                "the drain did not finish the read that was at the card");
        const auto drainedState = f->Host.CaptureState();
        Require(drainedState.is_object(), "capture after the drain failed");

        Require(read(*f, 1U, true, 800'000U, kReadLen, kGuestBuf) == NativeA32HostAction::Wait &&
                    f->Host.ParkedFileReadCount() == 1U,
                "a background read was not parked before the state load");
        std::string error;
        Require(f->Host.RestoreState(cleanState, f->Process, &error), error);
        Require(f->Host.ParkedFileReadCount() == 0U,
                "a state load kept a parked read of the replaced threads");
        f->Host.AdvanceSystemTicks(kRefreshTicks);
    }
    std::filesystem::remove_all(directory, ignored);
}

int main() {
    TestCfgAzaharDefaultBlocks();
    TestFrdUser();
    TestPtmUser();
    TestSelfNcchArchive();
    TestErrfFatalErrorIsReported();
    TestGuestStateDump();
    TestRvctLibraryNatives();
    TestWindowProfileGatesSm3dlHooks();
    TestFrameBoundaryProviderSelection();
    TestGspFrameBoundaryProvider();
    TestHostReportsGspFrameBoundaries();
    TestDeferredRawTextureCopyBeforeDisplayTransfer();
    TestGspInterruptBeforeRelayQueue();
    TestGspLibraryAppletCommands();
    TestGspReadHardwareRegisters();
    TestGspAsyncHardwareRegisterWrites();
    TestNamedCacheAndDaemonCommands();
    TestQueryMemory();
    TestControlMemoryMapAndFree();
    TestSharedPageDateTime();
    TestGuestMutexSemaphoreAndTimeouts();
    TestGuestKernelTimers();
    TestSm3dlProfileWaitsStayInfinite();
    TestUnknownServicesAreLoggedStubs();
    TestThreadQueries();
    TestProcessAndHandleInfo();
    TestSvcTrace();
    TestCreateMemoryBlockOfGuestMemory();
    TestAptGetSharedFont();
    TestAptSleepCaptureAndCpuLimit();
    TestClosedObjectsGiveBackTheirResource();
    TestExitedThreadReleasesItsMutexes();
    TestAptWrapUnwrap();
    TestAptLibraryAppletMiiSelector();
    TestAptSoftwareKeyboard();
    TestFsOpenDirectory();
    TestRomFsCoalescedBlockReadsAndZeroCopy();
    TestAsyncBackgroundFileReads();
    TestFsCreateDirectory();
    TestFsGetFreeBytes();
    TestFsOtherSaveData();
    TestFsDeleteDirectoryRenameAndExtData();
    TestDeferredDeviceMemory();
    TestDeferredDeviceFailureAndOverwrite();
    TestGpuMemoryWriteOwnership();
    TestGuestAccessWatch();
    TestBoundedSvcEventHistory();
    const std::filesystem::path romFsPath =
        std::filesystem::temp_directory_path() /
        "sm3dl_native_a32_ctr_host_test.romfs";
    const std::filesystem::path saveDataPath =
        std::filesystem::temp_directory_path() /
        "sm3dl_native_a32_ctr_host_test_savedata";
    std::error_code cleanupError;
    std::filesystem::remove_all(saveDataPath, cleanupError);
    // Save journal backups (<save>-backups, next to the folder).
    std::filesystem::remove_all(saveDataPath.string() + "-backups", cleanupError);
    constexpr std::array<uint8_t, 16> romFsBytes{
        0x49, 0x56, 0x46, 0x43, 0x00, 0x01, 0x02, 0x03,
        0x10, 0x11, 0x12, 0x13, 0x20, 0x21, 0x22, 0x23,
    };
    {
        std::ofstream output(romFsPath, std::ios::binary | std::ios::trunc);
        Require(output.good(), "cannot create temporary RomFS image");
        output.write(reinterpret_cast<const char*>(romFsBytes.data()),
                     static_cast<std::streamsize>(romFsBytes.size()));
        Require(output.good(), "cannot write temporary RomFS image");
    }
    NativeA32Memory memory;
    std::string error;
    Require(memory.MapRegion(
                {"tls", 0x1FF82000, 0x1000, true, false, {}}, &error),
            error);
    Sm3dlNativePicaFrontend picaFrontend;
    NativeA32CtrHostConfig config = MakeConfig();
    config.RomFsImagePath = romFsPath;
    config.RomFsImageOffset = 4;
    config.RomFsImageSize = romFsBytes.size() - config.RomFsImageOffset;
    config.PicaFrontend = &picaFrontend;
    // Refuses requests until the GX worker part of this test turns it on.
    FakePicaAsync picaAsync;
    config.PicaAsync = &picaAsync;
    config.SaveDataDirectory = saveDataPath;
    config.ProfileRuntime = true;
    NativeA32CtrHostServices host(std::move(config));
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    NativeA32HostContext context{process, 0};
    GuestState state{};
    state.thread_pointer = 0x1FF82000;

    Require(host.HandleSvc(0x21, state, memory, context).Action ==
                NativeA32HostAction::Resume &&
                state.r[0] == 0 && state.r[1] == 1,
            "CreateAddressArbiter did not return the first typed handle");

    state.r[1] = 0xFFFF8001;
    Require(host.HandleSvc(0x38, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "GetResourceLimit rejected the current process");
    const uint32_t resourceLimit = state.r[1];
    Require(memory.Write32(0x1FF82000, 1), "cannot write resource name");
    state.r[0] = 0x1FF82008;
    state.r[1] = resourceLimit;
    state.r[2] = 0x1FF82000;
    state.r[3] = 1;
    Require(host.HandleSvc(0x3A, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "GetResourceLimitCurrentValues failed");
    uint64_t currentCommit = 0;
    uint32_t faultAddress = 0;
    Require(memory.Read64(0x1FF82008, &currentCommit, &faultAddress) &&
                currentCommit == 0x1000,
            "resource current value was not written as a 64-bit value");

    state.r[0] = 0x10003;
    state.r[1] = 0;
    state.r[2] = 0;
    state.r[3] = 0x2000;
    state.r[4] = 3;
    Require(host.HandleSvc(0x01, state, memory, context).Action ==
                NativeA32HostAction::Resume &&
                state.r[1] == 0x14000000 &&
                memory.IsMapped(0x14000000, 0x2000),
            "linear ControlMemory commit was not mapped");

    constexpr std::array<uint8_t, 5> portName{'s', 'r', 'v', ':', 0};
    Require(memory.WriteBytes(0x1FF82100, portName),
            "cannot write named port");
    state.r[1] = 0x1FF82100;
    Require(host.HandleSvc(0x2D, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "ConnectToPort did not open srv:");
    const uint32_t srvSession = state.r[1];
    Require(memory.Write32(0x1FF82080, 0x00010002),
            "cannot write srv request");
    state.r[0] = srvSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "srv:RegisterClient did not resume");
    uint32_t response = 0;
    Require(memory.Read32(0x1FF82080, &response) && response == 0x00010040,
            "srv:RegisterClient response header is wrong");

    Require(memory.Write32(0x1FF82080, 0x00050100) &&
                memory.Write32(0x1FF82084, 0x3A545041) &&
                memory.Write32(0x1FF82088, 0x00000055) &&
                memory.Write32(0x1FF8208C, 5),
            "cannot write srv:GetServiceHandle request");
    state.r[0] = srvSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "srv:GetServiceHandle did not open APT:U");
    uint32_t aptSession = 0;
    Require(memory.Read32(0x1FF82080, &response) &&
                response == 0x00050042 &&
                memory.Read32(0x1FF8208C, &aptSession),
            "srv:GetServiceHandle APT:U response is wrong");

    Require(memory.Write32(0x1FF82080, 0x00050100) &&
                memory.Write32(0x1FF82084, 0x553A7366) &&
                memory.Write32(0x1FF82088, 0x00524553) &&
                memory.Write32(0x1FF8208C, 7),
            "cannot write srv:GetServiceHandle fs:USER request");
    state.r[0] = srvSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "srv:GetServiceHandle did not open fs:USER");
    uint32_t fsSession = 0;
    Require(memory.Read32(0x1FF8208C, &fsSession) && fsSession != 0,
            "srv:GetServiceHandle fs:USER response has no session");
    Require(memory.Write32(0x1FF82080, 0x08010002) &&
                memory.Write32(0x1FF82084, 0x20) &&
                memory.Write32(0x1FF82088, 0),
            "cannot write FS:Initialize request");
    state.r[0] = fsSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x08010040,
            "FS:Initialize response is wrong");

    Require(memory.Fill(0x1FF82120, 1, 0) &&
                memory.Write32(0x1FF82080, 0x080C00C2) &&
                memory.Write32(0x1FF82084, 4) &&
                memory.Write32(0x1FF82088, 1) &&
                memory.Write32(0x1FF8208C, 1) &&
                memory.Write32(0x1FF82090, 0x4002) &&
                memory.Write32(0x1FF82094, 0x1FF82120),
            "cannot write FS:OpenArchive SaveData request");
    state.r[0] = fsSession;
    uint64_t saveArchive = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x080C00C0 &&
                memory.Read64(0x1FF82088, &saveArchive, &faultAddress) &&
                saveArchive != 0 &&
                std::filesystem::is_directory(saveDataPath),
            "FS:OpenArchive did not mount persistent SM3DL SaveData");

    constexpr std::array<uint8_t, 20> saveFilePath{
        '/', 0, 't', 0, 'e', 0, 's', 0, 't', 0,
        '.', 0, 'd', 0, 'a', 0, 't', 0, 0, 0,
    };
    constexpr std::array<uint8_t, 4> saveFileBytes{1, 2, 3, 4};
    {
        std::ofstream saveFile(saveDataPath / "test.dat",
                               std::ios::binary | std::ios::trunc);
        saveFile.write(
            reinterpret_cast<const char*>(saveFileBytes.data()),
            static_cast<std::streamsize>(saveFileBytes.size()));
        Require(saveFile.good(), "cannot create SaveData file fixture");
    }
    Require(memory.WriteBytes(0x1FF82140, saveFilePath) &&
                memory.Write32(0x1FF82080, 0x080201C2) &&
                memory.Write32(0x1FF82084, 0) &&
                memory.Write64(0x1FF82088, saveArchive, &faultAddress) &&
                memory.Write32(0x1FF82090, 4) &&
                memory.Write32(0x1FF82094, saveFilePath.size()) &&
                memory.Write32(0x1FF82098, 3) &&
                memory.Write32(0x1FF8209C, 0) &&
                memory.Write32(0x1FF820A0,
                               (saveFilePath.size() << 14U) | 2U) &&
                memory.Write32(0x1FF820A4, 0x1FF82140),
            "cannot write FS:OpenFile SaveData request");
    state.r[0] = fsSession;
    uint32_t saveFileSession = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x08020042 &&
                memory.Read32(0x1FF82084, &response) && response == 0 &&
                memory.Read32(0x1FF8208C, &saveFileSession) &&
                saveFileSession != 0,
            "FS:OpenFile did not open a confined SaveData path");
    Require(memory.Write32(0x1FF82080, 0x08040000),
            "cannot write SaveData File:GetSize request");
    state.r[0] = saveFileSession;
    uint64_t saveFileSize = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read64(0x1FF82088, &saveFileSize, &faultAddress) &&
                saveFileSize == saveFileBytes.size(),
            "SaveData File:GetSize did not return the host file size");
    constexpr uint32_t writeAddress = 0x1FF82240;
    constexpr std::array<uint8_t, 3> writeBytes{9, 8, 7};
    Require(memory.WriteBytes(writeAddress, writeBytes) &&
                memory.Write32(0x1FF82080, 0x08030102) &&
                memory.Write32(0x1FF82084, 1) &&
                memory.Write32(0x1FF82088, 0) &&
                memory.Write32(0x1FF8208C, writeBytes.size()) &&
                memory.Write32(0x1FF82090, 1) &&
                memory.Write32(0x1FF82094,
                               (writeBytes.size() << 4U) | 0xAU) &&
                memory.Write32(0x1FF82098, writeAddress),
            "cannot write SaveData File:Write request");
    state.r[0] = saveFileSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x08030082 &&
                memory.Read32(0x1FF82088, &response) &&
                response == writeBytes.size(),
            "SaveData File:Write did not persist the mapped payload");
    // B35: the save write above went through the journal and was timed; taking
    // the totals starts them again from zero.
    {
        const auto saveIo = TakeCtrSaveIoTotals();
        Require(saveIo.Writes >= 1U && saveIo.WriteMaxNanoseconds <= saveIo.WriteNanoseconds,
                "SaveData File:Write was not counted in the save I/O totals");
        const auto again = TakeCtrSaveIoTotals();
        Require(again.Writes == 0U && again.WriteNanoseconds == 0U && again.Commits == 0U,
                "save I/O totals did not start again from zero");
    }
    // 05/11 (loss-proof saves): the folder backend is no longer
    // write-through. Write and SetSize go to <file>.sm3dl-tmp and only
    // replace the file on Flush/Close/ControlArchive, like the transactional save
    // of the 3DS; a crash in the middle no longer leaves the save partly new. The same
    // byte and size assertions hold at the commit point (Flush).
    const auto persisted = [&]() {
        std::ifstream input(saveDataPath / "test.dat", std::ios::binary);
        return std::vector<uint8_t>((std::istreambuf_iterator<char>(input)),
                                    std::istreambuf_iterator<char>());
    };
    const auto beforeCommit = persisted();
    Require(memory.Write32(0x1FF82080, 0x08050080) &&
                memory.Write64(0x1FF82084, 6, &faultAddress),
            "cannot write SaveData File:SetSize request");
    state.r[0] = saveFileSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x08050040,
            "SaveData File:SetSize did not resume");
    Require(persisted() == beforeCommit,
            "SaveData File:Write/SetSize reached the host file before Flush");
    Require(memory.Write32(0x1FF82080, 0x08090000),
            "cannot write SaveData File:Flush request");
    state.r[0] = saveFileSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x08090040,
            "SaveData File:Flush did not resume");
    {
        const auto saveIo = TakeCtrSaveIoTotals();
        Require(saveIo.Commits == 1U && saveIo.CommitMaxNanoseconds == saveIo.CommitNanoseconds,
                "SaveData File:Flush was not counted as one save commit");
    }
    const auto committed = persisted();
    Require(committed.size() >= 4U &&
                std::equal(committed.begin(), committed.begin() + 4,
                           std::array<uint8_t, 4>{1, 9, 8, 7}.begin()),
            "SaveData File:Write changed the wrong host byte range");
    Require(std::filesystem::file_size(saveDataPath / "test.dat") == 6,
            "SaveData File:SetSize did not resize the host file");
    Require(memory.Write32(0x1FF82080, 0x08080000),
            "cannot write SaveData File:Close request");
    state.r[0] = saveFileSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "SaveData File:Close did not resume");

    constexpr std::array<uint8_t, 18> newSaveFilePath{
        '/', 0, 'n', 0, 'e', 0, 'w', 0, '.', 0,
        'd', 0, 'a', 0, 't', 0, 0, 0,
    };
    Require(memory.WriteBytes(0x1FF82170, newSaveFilePath) &&
                memory.Write32(0x1FF82080, 0x080201C2) &&
                memory.Write32(0x1FF82084, 0) &&
                memory.Write64(0x1FF82088, saveArchive, &faultAddress) &&
                memory.Write32(0x1FF82090, 4) &&
                memory.Write32(0x1FF82094, newSaveFilePath.size()) &&
                memory.Write32(0x1FF82098, 2) &&
                memory.Write32(0x1FF8209C, 0) &&
                memory.Write32(0x1FF820A0,
                               (newSaveFilePath.size() << 14U) | 2U) &&
                memory.Write32(0x1FF820A4, 0x1FF82170),
            "cannot write writable missing SaveData OpenFile request");
    state.r[0] = fsSession;
    uint32_t newSaveFileSession = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82084, &response) && response == 0 &&
                memory.Read32(0x1FF8208C, &newSaveFileSession) &&
                newSaveFileSession != 0 &&
                std::filesystem::is_regular_file(saveDataPath / "new.dat"),
            "writable SaveData open did not establish its persistent file");
    Require(memory.Write32(0x1FF82080, 0x08080000),
            "cannot close newly established SaveData file");
    state.r[0] = newSaveFileSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "newly established SaveData file did not close");

    const auto deleteSave = [&](uint64_t archive, uint32_t descriptor) {
        Require(memory.WriteBytes(0x1FF82170, newSaveFilePath) &&
                    memory.Write32(0x1FF82080, 0x08040142) &&
                    memory.Write32(0x1FF82084, 0) &&
                    memory.Write64(0x1FF82088, archive, &faultAddress) &&
                    memory.Write32(0x1FF82090, 4) &&
                    memory.Write32(0x1FF82094, newSaveFilePath.size()) &&
                    memory.Write32(0x1FF82098, descriptor) &&
                    memory.Write32(0x1FF8209C, 0x1FF82170),
                "cannot write DeleteFile request");
        state.r[0] = fsSession;
        Require(host.HandleSvc(0x32, state, memory, context).Action == NativeA32HostAction::Resume &&
                    memory.Read32(0x1FF82080, &response) && response == 0x08040040 &&
                    memory.Read32(0x1FF82084, &response),
                "DeleteFile left its client waiting instead of replying");
        return response;
    };
    const uint32_t deleteDescriptor = (newSaveFilePath.size() << 14U) | 2U;
    Require(deleteSave(saveArchive + 1U, deleteDescriptor) == 0xC8804465U &&
                std::filesystem::exists(saveDataPath / "new.dat"), "invalid archive deleted a save");
    Require(deleteSave(saveArchive, 2U) == 0xE0E046BEU &&
                std::filesystem::exists(saveDataPath / "new.dat"), "malformed deletion changed a save");
    Require(deleteSave(saveArchive, deleteDescriptor) == 0U &&
                !std::filesystem::exists(saveDataPath / "new.dat") &&
                std::filesystem::exists(saveDataPath / "test.dat"), "DeleteFile removed the wrong file");
    Require(deleteSave(saveArchive, deleteDescriptor) == 0xC8804470U,
            "repeated DeleteFile did not report missing file");

    Require(memory.Write8(0x1FF82190, 0x5A) &&
                memory.Write8(0x1FF82194, 0xFF) &&
                memory.Write32(0x1FF82080, 0x080D0144) &&
                memory.Write64(0x1FF82084, saveArchive, &faultAddress) &&
                memory.Write32(0x1FF8208C, 0) &&
                memory.Write32(0x1FF82090, 1) &&
                memory.Write32(0x1FF82094, 1) &&
                memory.Write32(0x1FF82098, 0x1A) &&
                memory.Write32(0x1FF8209C, 0x1FF82190) &&
                memory.Write32(0x1FF820A0, 0x1C) &&
                memory.Write32(0x1FF820A4, 0x1FF82194),
            "cannot write FS:ControlArchive request");
    state.r[0] = fsSession;
    uint8_t controlOutput = 0xFF;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x080D0040 &&
                memory.Read32(0x1FF82084, &response) && response == 0 &&
                memory.Read8(0x1FF82194, &controlOutput) &&
                controlOutput == 0,
            "FS:ControlArchive did not complete the mapped-buffer action");

    Require(memory.Write32(0x1FF82080, 0x080E0080) &&
                memory.Write64(0x1FF82084, saveArchive, &faultAddress),
            "cannot write FS:CloseArchive request");
    state.r[0] = fsSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x080E0040 &&
                memory.Read32(0x1FF82084, &response) && response == 0,
            "FS:CloseArchive did not close the SaveData handle");
    Require(memory.Write32(0x1FF82080, 0x080E0080) &&
                memory.Write64(0x1FF82084, saveArchive, &faultAddress),
            "cannot rewrite FS:CloseArchive request");
    state.r[0] = fsSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82084, &response) &&
                response == 0xC8804465,
            "FS:CloseArchive did not reject a stale archive handle");

    Require(memory.Fill(0x1FF82140, 1, 0) &&
                memory.Fill(0x1FF82150, 12, 0) &&
                memory.Write32(0x1FF82080, 0x08030204) &&
                memory.Write32(0x1FF82084, 0) &&
                memory.Write32(0x1FF82088, 3) &&
                memory.Write32(0x1FF8208C, 1) &&
                memory.Write32(0x1FF82090, 1) &&
                memory.Write32(0x1FF82094, 2) &&
                memory.Write32(0x1FF82098, 12) &&
                memory.Write32(0x1FF8209C, 1) &&
                memory.Write32(0x1FF820A0, 0) &&
                memory.Write32(0x1FF820A4, 0x4802) &&
                memory.Write32(0x1FF820A8, 0x1FF82140) &&
                memory.Write32(0x1FF820AC, 0x30002) &&
                memory.Write32(0x1FF820B0, 0x1FF82150),
            "cannot write FS:OpenFileDirectly request");
    state.r[0] = fsSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "FS:OpenFileDirectly did not open the original RomFS image");
    uint32_t romFsFile = 0;
    Require(memory.Read32(0x1FF82080, &response) &&
                response == 0x08030042 &&
                memory.Read32(0x1FF8208C, &romFsFile) && romFsFile != 0,
            "FS:OpenFileDirectly response is wrong");

    constexpr uint32_t readAddress = 0x1FF82200;
    constexpr uint32_t readOffset = 3;
    constexpr uint32_t readSize = 7;
    Require(memory.Fill(readAddress, readSize, 0xFF) &&
                memory.Write32(0x1FF82080, 0x080200C2) &&
                memory.Write32(0x1FF82084, readOffset) &&
                memory.Write32(0x1FF82088, 0) &&
                memory.Write32(0x1FF8208C, readSize) &&
                memory.Write32(0x1FF82090, (readSize << 4U) | 0xCU) &&
                memory.Write32(0x1FF82094, readAddress),
            "cannot write File:Read request");
    state.r[0] = romFsFile;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "File:Read did not resume");
    std::array<uint8_t, readSize> readBytes{};
    Require(memory.Read32(0x1FF82080, &response) &&
                response == 0x08020082 &&
                memory.ReadBytes(readAddress, readBytes) &&
                std::equal(readBytes.begin(), readBytes.end(),
                           romFsBytes.begin() + config.RomFsImageOffset +
                               readOffset),
            "File:Read did not copy the requested RomFS range");

    auto romFsProfile = host.RuntimeProfile();
    Require(romFsProfile.RomFsStreamOpenCalls == 1U &&
                romFsProfile.RomFsReadCalls == 1U &&
                romFsProfile.RomFsReadBytes == readSize,
            "the first RomFS read did not establish one persistent stream");

    constexpr uint32_t secondReadOffset = 1;
    constexpr uint32_t secondReadSize = 3;
    Require(memory.Fill(readAddress, secondReadSize, 0xFF) &&
                memory.Write32(0x1FF82080, 0x080200C2) &&
                memory.Write64(0x1FF82084, secondReadOffset,
                               &faultAddress) &&
                memory.Write32(0x1FF8208C, secondReadSize) &&
                memory.Write32(0x1FF82090,
                               (secondReadSize << 4U) | 0xCU) &&
                memory.Write32(0x1FF82094, readAddress),
            "cannot write the second File:Read request");
    state.r[0] = romFsFile;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "the second File:Read did not resume");
    std::array<uint8_t, secondReadSize> secondReadBytes{};
    Require(memory.Read32(0x1FF82088, &response) &&
                response == secondReadSize &&
                memory.ReadBytes(readAddress, secondReadBytes) &&
                std::equal(
                    secondReadBytes.begin(), secondReadBytes.end(),
                    romFsBytes.begin() + config.RomFsImageOffset +
                        secondReadOffset),
            "the persistent RomFS stream did not honor a backward offset");
    romFsProfile = host.RuntimeProfile();
    Require(romFsProfile.RomFsStreamOpenCalls == 1U &&
                romFsProfile.RomFsReadCalls == 2U &&
                romFsProfile.RomFsReadBytes ==
                    readSize + secondReadSize,
            "the second RomFS read reopened its host stream");

    Require(memory.Write32(0x1FF82080, 0x080200C2) &&
                memory.Write64(0x1FF82084, config.RomFsImageSize,
                               &faultAddress) &&
                memory.Write32(0x1FF8208C, 0) &&
                memory.Write32(0x1FF82090, 0xCU) &&
                memory.Write32(0x1FF82094, readAddress),
            "cannot write the zero-length EOF File:Read request");
    state.r[0] = romFsFile;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82088, &response) && response == 0,
            "zero-length RomFS read at EOF changed behavior");
    romFsProfile = host.RuntimeProfile();
    Require(romFsProfile.RomFsStreamOpenCalls == 1U &&
                romFsProfile.RomFsReadCalls == 3U &&
                romFsProfile.RomFsReadBytes ==
                    readSize + secondReadSize,
            "zero-length EOF read did not reuse the persistent stream");

    constexpr std::array<uint8_t, 2> invalidReadSentinel{0xA5, 0x5A};
    Require(memory.WriteBytes(readAddress, invalidReadSentinel) &&
                memory.Write32(0x1FF82080, 0x080200C2) &&
                memory.Write64(0x1FF82084,
                               config.RomFsImageSize - 1U,
                               &faultAddress) &&
                memory.Write32(0x1FF8208C,
                               invalidReadSentinel.size()) &&
                memory.Write32(
                    0x1FF82090,
                    (invalidReadSentinel.size() << 4U) | 0xCU) &&
                memory.Write32(0x1FF82094, readAddress),
            "cannot write the over-EOF File:Read request");
    state.r[0] = romFsFile;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "over-EOF RomFS read did not return a short read");
    std::array<uint8_t, invalidReadSentinel.size()> invalidReadBytes{};
    Require(memory.ReadBytes(readAddress, invalidReadBytes) &&
                invalidReadBytes[0] == romFsBytes.back() && invalidReadBytes[1] == invalidReadSentinel[1] &&
                memory.Read32(0x1FF82088, &response) && response == 1U &&
                host.RuntimeProfile().RomFsReadCalls == 4U,
            "short read changed bytes past EOF");

    Require(memory.Write32(0x1FF82080, 0x08080000),
            "cannot write File:Close request");
    state.r[0] = romFsFile;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x08080040,
            "File:Close response is wrong");

    constexpr uint32_t appletAttributes = 0x300U;
    Require(memory.Write32(0x1FF82080, 0x00010040) &&
                memory.Write32(0x1FF82084, appletAttributes),
            "cannot write APT:GetLockHandle request");
    state.r[0] = aptSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "APT:GetLockHandle did not resume");
    uint32_t correctedAttributes = 0;
    uint32_t appletState = 1;
    uint32_t descriptor = 0;
    uint32_t lockHandle = 0;
    Require(memory.Read32(0x1FF82080, &response) &&
                response == 0x000100C2 &&
                memory.Read32(0x1FF82088, &correctedAttributes) &&
                correctedAttributes == appletAttributes &&
                memory.Read32(0x1FF8208C, &appletState) &&
                appletState == 0 &&
                memory.Read32(0x1FF82090, &descriptor) &&
                descriptor == 0 &&
                memory.Read32(0x1FF82094, &lockHandle) && lockHandle != 0,
            "APT:GetLockHandle response payload is wrong");
    Require(memory.Write32(0x1FF82100, lockHandle),
            "cannot write APT lock wait array");
    state.r[1] = 0x1FF82100;
    state.r[2] = 1;
    state.r[3] = 0;
    state.r[4] = 0xFFFFFFFFU;
    state.r[5] = 0x7FFFFFFFU;
    Require(host.HandleSvc(0x25, state, memory, context).Action ==
                NativeA32HostAction::Resume &&
                state.r[0] == 0 && state.r[1] == 0,
            "WaitSynchronizationN did not acquire the available APT lock");
    {
        // Event names are built without streams; they must keep the text
        // the stream formatting produced.
        std::ostringstream expected;
        expected << "WaitSynchronizationN:any:0x" << std::hex << std::setw(8)
                 << std::setfill('0') << lockHandle << "=";
        const std::string& name = host.SvcEvents().back().Name;
        Require(name.rfind(expected.str(), 0) == 0 &&
                    name.size() > expected.str().size(),
                "WaitSynchronizationN event name changed format");
        const std::array<uint32_t, 4> saved{
            state.r[0], state.r[1], state.r[2], state.r[3]};
        state.r[0] = 0xFFFFFFF0U;  // no such arbiter: report a host fault
        state.r[1] = 0x0000ABCDU;
        state.r[2] = 3U;
        state.r[3] = static_cast<uint32_t>(-5);
        Require(host.HandleSvc(0x22, state, memory, context).Action ==
                    NativeA32HostAction::Fault,
                "ArbitrateAddress on an invalid handle did not fault");
        std::ostringstream arbitrate;
        arbitrate << "ArbitrateAddress:address=0x" << std::hex << std::setw(8)
                  << std::setfill('0') << 0x0000ABCDU << ":type=" << std::dec
                  << 3U << ":value=" << -5;
        Require(host.SvcEvents().back().Name == arbitrate.str(),
                "ArbitrateAddress event name changed format");
        std::copy(saved.begin(), saved.end(), state.r.begin());
    }

    Require(memory.Write32(0x1FF82080, 0x00020080) &&
                memory.Write32(0x1FF82084, 0x300) &&
                memory.Write32(0x1FF82088, 0),
            "cannot write APT:Initialize request");
    state.r[0] = aptSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "APT:Initialize did not resume");
    uint32_t notificationEvent = 0;
    uint32_t parameterEvent = 0;
    Require(memory.Read32(0x1FF82080, &response) &&
                response == 0x00020043 &&
                memory.Read32(0x1FF82088, &descriptor) &&
                descriptor == 0x04000000 &&
                memory.Read32(0x1FF8208C, &notificationEvent) &&
                memory.Read32(0x1FF82090, &parameterEvent) &&
                notificationEvent != 0 && parameterEvent != 0,
            "APT:Initialize event response is wrong");
    Require(memory.Write32(0x1FF82100, notificationEvent) &&
                memory.Write32(0x1FF82104, parameterEvent),
            "cannot write APT event wait array");
    state.r[1] = 0x1FF82100;
    state.r[2] = 2;
    state.r[3] = 0;
    Require(host.HandleSvc(0x25, state, memory, context).Action ==
                NativeA32HostAction::Resume && state.r[1] == 1,
            "APT wakeup parameter event was not initially signaled");

    constexpr uint32_t transition = 0x62;
    Require(memory.Write32(0x1FF82140, transition) &&
                memory.Fill(0x1FF82150, 1, 0xFF) &&
                memory.Write32(0x1FF82000 + 0x180, 0x4002) &&
                memory.Write32(0x1FF82000 + 0x184, 0x1FF82150) &&
                memory.Write32(0x1FF82080, 0x004B00C2) &&
                memory.Write32(0x1FF82084, 7) &&
                memory.Write32(0x1FF82088, 4) &&
                memory.Write32(0x1FF8208C, 1) &&
                memory.Write32(0x1FF82090, 0x10402) &&
                memory.Write32(0x1FF82094, 0x1FF82140),
            "cannot write APT:UnlockTransition request");
    state.r[0] = aptSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "APT:UnlockTransition did not resume");
    uint8_t transitionOutput = 0xFF;
    Require(memory.Read32(0x1FF82080, &response) &&
                response == 0x004B0082 &&
                memory.Read8(0x1FF82150, &transitionOutput) &&
                transitionOutput == 0,
            "APT:UnlockTransition response is wrong");

    Require(memory.Write32(0x1FF82080, 0x00050100) &&
                memory.Write32(0x1FF82084, 0x3A707367) &&
                memory.Write32(0x1FF82088, 0x7570473A) &&
                memory.Write32(0x1FF8208C, 8),
            "cannot write srv:GetServiceHandle gsp::Gpu request");
    state.r[0] = srvSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "srv:GetServiceHandle did not open gsp::Gpu");
    uint32_t gspSession = 0;
    Require(memory.Read32(0x1FF8208C, &gspSession) && gspSession != 0,
            "srv:GetServiceHandle gsp::Gpu response has no session");

    Require(memory.Write32(0x1FF82080, 0x00080082) &&
                memory.Write32(0x1FF82084, 0x14000100) &&
                memory.Write32(0x1FF82088, 0x100) &&
                memory.Write32(0x1FF8208C, 0) &&
                memory.Write32(0x1FF82090, 0xFFFF8001),
            "cannot write GSP:FlushDataCache request");
    state.r[0] = gspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00080040,
            "GSP:FlushDataCache rejected coherent guest memory");

    Require(memory.Write32(0x1FF82080, 0x001E0080) &&
                memory.Write32(0x1FF82084, 0x19) &&
                memory.Write32(0x1FF82088, 0x1A),
            "cannot write GSP:SetInternalPriorities request");
    state.r[0] = gspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x001E0040 && host.GspPriority() == 0x19 &&
                host.GspPriorityWithRights() == 0x1A,
            "GSP:SetInternalPriorities did not preserve the native values");

    Require(memory.Write32(0x1FF82080, 0x00050200) &&
                memory.Write32(0x1FF82084, 0) &&
                memory.Write32(0x1FF82088, 0) &&
                memory.Write32(0x1FF8208C, 0x14001000) &&
                memory.Write32(0x1FF82090, 0x14001000) &&
                memory.Write32(0x1FF82094, 960) &&
                memory.Write32(0x1FF82098, 0) &&
                memory.Write32(0x1FF8209C, 0) &&
                memory.Write32(0x1FF820A0, 0),
            "cannot write GSP:SetBufferSwap request");
    state.r[0] = gspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00050040 &&
                host.TopFramebuffer().has_value() &&
                host.TopFramebuffer()->AddressLeft == 0x14001000 &&
                host.TopFramebuffer()->Stride == 960,
            "GSP:SetBufferSwap did not select the native top framebuffer");
    Require(memory.Write32(0x1FF82080, 0x00050200) &&
                memory.Write32(0x1FF82084, 1) &&
                memory.Write32(0x1FF82088, 0) &&
                memory.Write32(0x1FF8208C, 0x14003000) &&
                memory.Write32(0x1FF82090, 0x14003000) &&
                memory.Write32(0x1FF82094, 720) &&
                memory.Write32(0x1FF82098, 0) &&
                memory.Write32(0x1FF8209C, 0) &&
                memory.Write32(0x1FF820A0, 0),
            "cannot write bottom GSP:SetBufferSwap request");
    state.r[0] = gspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                host.BottomFramebuffer().has_value() &&
                host.BottomFramebuffer()->AddressLeft == 0x14003000 &&
                host.BottomFramebuffer()->Stride == 720,
            "GSP:SetBufferSwap did not preserve the native bottom framebuffer");

    Require(memory.Write32(0x1FF82080, 0x00050100) &&
                memory.Write32(0x1FF82084, 0x3A707364) &&
                memory.Write32(0x1FF82088, 0x5053443A) &&
                memory.Write32(0x1FF8208C, 8),
            "cannot write srv:GetServiceHandle dsp::DSP request");
    state.r[0] = srvSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "srv:GetServiceHandle did not open dsp::DSP");
    uint32_t dspSession = 0;
    Require(memory.Read32(0x1FF8208C, &dspSession) && dspSession != 0,
            "srv:GetServiceHandle dsp::DSP response has no session");

    Require(memory.Write32(0x1FF82080, 0x00050100) &&
                memory.Write32(0x1FF82084, 0x3A723279) &&
                memory.Write32(0x1FF82088, 0x75) &&
                memory.Write32(0x1FF8208C, 5),
            "cannot write Y2R service request");
    state.r[0] = srvSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action == NativeA32HostAction::Resume,
            "Y2R service missing");
    uint32_t y2rSession = 0;
    Require(memory.Read32(0x1FF8208C, &y2rSession) && y2rSession,
            "Y2R handle missing");
    const auto y2rRequest = [&](uint16_t command, std::initializer_list<uint32_t> args) {
        Require(memory.Write32(0x1FF82080, uint32_t(command) << 16 | uint32_t(args.size()) << 6),
                "Y2R request header");
        uint32_t address = 0x1FF82084;
        for (const auto argument : args) {
            Require(memory.Write32(address, argument), "Y2R request argument");
            address += 4;
        }
        state.r[0] = y2rSession;
        Require(host.HandleSvc(0x32, state, memory, context).Action == NativeA32HostAction::Resume,
                "Y2R request did not resume");
        uint32_t result = ~0U;
        Require(memory.Read32(0x1FF82084, &result), "Y2R result absent");
        return result;
    };
    Require(y2rRequest(0x2B, {}) == 0, "Y2R initialize failed");
    Require(y2rRequest(0x0F, {}) == 0, "Y2R completion event failed");
    uint32_t y2rEvent = 0;
    Require(memory.Read32(0x1FF82080, &response) && response == 0x000F0042 &&
                memory.Read32(0x1FF8208C, &y2rEvent) && y2rEvent,
            "Y2R event IPC shape incorrect");
    Require(y2rRequest(0x1A, {8}) == 0 && y2rRequest(0x1C, {8}) == 0 &&
                y2rRequest(0x20, {0}) == 0 && y2rRequest(0x22, {255}) == 0,
            "Y2R configuration failed");
    std::array<uint8_t, 128> neutralYuv;
    neutralYuv.fill(128);
    Require(memory.WriteBytes(0x14001000, neutralYuv), "Y2R source memory");
    Require(y2rRequest(0x10, {0x14001000, 64, 8, 0}) == 0 &&
                y2rRequest(0x11, {0x14001040, 32, 4, 0}) == 0 &&
                y2rRequest(0x12, {0x14001060, 32, 4, 0}) == 0 &&
                y2rRequest(0x18, {0x14001100, 256, 32, 0}) == 0 &&
                y2rRequest(0x26, {}) == 0,
            "Y2R native conversion failed");
    uint32_t pixel = 0;
    Require(memory.Read32(0x14001100, &pixel) && pixel == 0x808180FF,
            "Y2R fixed-point conversion or output byte order incorrect");
    Require(memory.Write32(0x14001200, y2rEvent), "Y2R wait handle");
    state.r[1] = 0x14001200; state.r[2] = 1; state.r[3] = 0;
    Require(host.HandleSvc(0x25, state, memory, context).Action == NativeA32HostAction::Resume &&
                state.r[0] == 0,
            "Y2R completed transfer did not signal event");
    Require(y2rRequest(0x1A, {7}) != 0, "Y2R accepted malformed width");
    Require(y2rRequest(0x18, {0, 256, 32, 0}) == 0 && y2rRequest(0x26, {}) != 0,
            "Y2R silently completed invalid output DMA");

    constexpr uint32_t dspComponentAddress = 0x14000100;
    constexpr std::array<uint8_t, 12> dspComponent{
        0x44, 0x53, 0x50, 0x31, 0x02, 0x03,
        0x05, 0x07, 0x0B, 0x0D, 0x11, 0x13,
    };
    constexpr uint16_t dspProgramMask = 0x00FF;
    constexpr uint16_t dspDataMask = 0x0003;
    constexpr uint32_t dspComponentDescriptor =
        (static_cast<uint32_t>(dspComponent.size()) << 4U) | 0xAU;
    Require(memory.WriteBytes(dspComponentAddress, dspComponent) &&
                memory.Write32(0x1FF82080, 0x001100C2) &&
                memory.Write32(0x1FF82084,
                               static_cast<uint32_t>(dspComponent.size())) &&
                memory.Write32(0x1FF82088, dspProgramMask) &&
                memory.Write32(0x1FF8208C, dspDataMask) &&
                memory.Write32(0x1FF82090, dspComponentDescriptor) &&
                memory.Write32(0x1FF82094, dspComponentAddress),
            "cannot write DSP:LoadComponent request");
    state.r[0] = dspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "DSP:LoadComponent did not resume");
    uint32_t dspLoaded = 0;
    uint32_t returnedDspDescriptor = 0;
    uint32_t returnedDspAddress = 0;
    Require(memory.Read32(0x1FF82080, &response) &&
                response == 0x00110082 &&
                memory.Read32(0x1FF82088, &dspLoaded) && dspLoaded == 1 &&
                memory.Read32(0x1FF8208C, &returnedDspDescriptor) &&
                returnedDspDescriptor == dspComponentDescriptor &&
                memory.Read32(0x1FF82090, &returnedDspAddress) &&
                returnedDspAddress == dspComponentAddress &&
                host.DspComponent() == std::vector<uint8_t>(
                                           dspComponent.begin(),
                                           dspComponent.end()) &&
                host.DspProgramMask() == dspProgramMask &&
                host.DspDataMask() == dspDataMask,
            "DSP:LoadComponent did not preserve or return its native payload");

    state.r[1] = 1;
    Require(host.HandleSvc(0x17, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "cannot create DSP pipe interrupt event");
    const uint32_t dspPipeEvent = state.r[1];
    Require(memory.Write32(0x1FF82080, 0x00150082) &&
                memory.Write32(0x1FF82084, 2) &&
                memory.Write32(0x1FF82088, 2) &&
                memory.Write32(0x1FF8208C, 0) &&
                memory.Write32(0x1FF82090, dspPipeEvent),
            "cannot write DSP:RegisterInterruptEvents request");
    state.r[0] = dspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00150040,
            "DSP:RegisterInterruptEvents did not preserve the guest event");
    Require(host.SignalDspInterrupt(2, 2),
            "registered DSP pipe interrupt could not be signaled");
    Require(memory.Write32(0x1FF82100, dspPipeEvent),
            "cannot write DSP event wait array");
    state.r[1] = 0x1FF82100;
    state.r[2] = 1;
    state.r[3] = 0;
    Require(host.HandleSvc(0x25, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                state.r[0] == 0 && state.r[1] == 0,
            "signaled DSP pipe event was not observable by the guest");

    Require(memory.Write32(0x1FF82080, 0x00160000),
            "cannot write DSP:GetSemaphoreEventHandle request");
    state.r[0] = dspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00160042 &&
                memory.Read32(0x1FF82088, &descriptor) && descriptor == 0,
            "DSP:GetSemaphoreEventHandle response is wrong");
    uint32_t dspSemaphoreEvent = 0;
    Require(memory.Read32(0x1FF8208C, &dspSemaphoreEvent) &&
                dspSemaphoreEvent != 0,
            "DSP:GetSemaphoreEventHandle returned no event");

    constexpr uint16_t dspSemaphoreMask = 0x2000;
    Require(memory.Write32(0x1FF82080, 0x00170040) &&
                memory.Write32(0x1FF82084, dspSemaphoreMask),
            "cannot write DSP:SetSemaphoreMask request");
    state.r[0] = dspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00170040 &&
                host.DspSemaphoreMask() == dspSemaphoreMask,
            "DSP:SetSemaphoreMask did not preserve the native mask");

    constexpr uint32_t dspPipeCommandAddress = 0x1FF82180;
    constexpr std::array<uint8_t, 4> dspInitializeCommand{0, 0, 0xA5,
                                                         0x5A};
    Require(memory.WriteBytes(dspPipeCommandAddress, dspInitializeCommand) &&
                memory.Write32(0x1FF82080, 0x000D0082) &&
                memory.Write32(0x1FF82084, 2) &&
                memory.Write32(0x1FF82088, 4) &&
                memory.Write32(0x1FF8208C, 0x00010402) &&
                memory.Write32(0x1FF82090, dspPipeCommandAddress),
            "cannot write DSP:WriteProcessPipe request");
    state.r[0] = dspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x000D0040,
            "DSP:WriteProcessPipe did not initialize the audio pipe");
    Require(memory.Write32(0x1FF82100, dspPipeEvent),
            "cannot rewrite DSP pipe event wait array");
    state.r[1] = 0x1FF82100;
    state.r[2] = 1;
    state.r[3] = 0;
    Require(host.HandleSvc(0x25, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                state.r[0] == 0 && state.r[1] == 0,
            "DSP audio initialization did not signal its pipe event");

    host.AdvanceSystemTicks(
        NativeA32CtrHostServices::DspAudioFrameTicks - 1U);
    Require(host.TakePendingDspAudioFrames() == 0U,
            "DSP audio tick fired before one native frame elapsed");
    host.AdvanceSystemTicks(1U);
    Require(host.TakePendingDspAudioFrames() == 1U &&
                host.SignalDspAudioFrame(),
            "DSP audio tick did not follow the native frame cadence");
    Require(memory.Write32(0x1FF82100, dspPipeEvent),
            "cannot rewrite periodic DSP event wait array");
    state.r[1] = 0x1FF82100;
    state.r[2] = 1;
    state.r[3] = 0;
    Require(host.HandleSvc(0x25, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                state.r[0] == 0 && state.r[1] == 0,
            "periodic DSP audio frame did not signal its pipe event");
    host.AdvanceSystemTicks(
        NativeA32CtrHostServices::DspAudioFrameTicks * 2U);
    Require(host.TakePendingDspAudioFrames() == 2U,
            "DSP audio cadence did not preserve multiple elapsed frames");

    constexpr uint16_t dspSemaphoreValue = 0x4000;
    Require(memory.Write32(0x1FF82080, 0x00070040) &&
                memory.Write32(0x1FF82084, dspSemaphoreValue),
            "cannot write DSP:SetSemaphore request");
    state.r[0] = dspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00070040 &&
                host.DspSemaphoreValue() == dspSemaphoreValue,
            "DSP:SetSemaphore did not preserve the native value");

    constexpr uint32_t dspPipeReadAddress = 0x1FF82200;
    constexpr uint32_t dspPipeReadCapacity = 0x40;
    Require(memory.Fill(dspPipeReadAddress, dspPipeReadCapacity, 0xFF) &&
                memory.Write32(0x1FF82000 + 0x180,
                               (dspPipeReadCapacity << 14U) | 2U) &&
                memory.Write32(0x1FF82000 + 0x184,
                               dspPipeReadAddress) &&
                memory.Write32(0x1FF82080, 0x001000C0) &&
                memory.Write32(0x1FF82084, 2) &&
                memory.Write32(0x1FF82088, 0) &&
                memory.Write32(0x1FF8208C, 2),
            "cannot write DSP:ReadPipeIfPossible request");
    state.r[0] = dspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "DSP:ReadPipeIfPossible did not resume");
    uint32_t dspPipeReturnedSize = 0;
    uint16_t dspStructCount = 0;
    Require(memory.Read32(0x1FF82080, &response) &&
                response == 0x00100082 &&
                memory.Read32(0x1FF82088, &dspPipeReturnedSize) &&
                dspPipeReturnedSize == 2 &&
                memory.Read16(dspPipeReadAddress, &dspStructCount) &&
                dspStructCount == 15,
            "DSP audio pipe did not return its native structure count");

    Require(memory.MapRegion({"dsp_ram", 0x1FF00000, 0x80000, true,
                              false, {}},
                             &error),
            error);
    Require(memory.Write32(0x1FF82080, 0x000C0040) &&
                memory.Write32(0x1FF82084, 0xBFFF),
            "cannot write DSP:ConvertProcessAddress request");
    state.r[0] = dspSession;
    uint32_t convertedDspAddress = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x000C0080 &&
                memory.Read32(0x1FF82088, &convertedDspAddress) &&
                convertedDspAddress == 0x1FF57FFE,
            "DSP:ConvertProcessAddress did not expose the DSP RAM view");

    Require(memory.Write32(0x1FF82080, 0x001F0000),
            "cannot write DSP:GetHeadphoneStatus request");
    state.r[0] = dspSession;
    uint32_t headphonesConnected = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x001F0080 &&
                memory.Read32(0x1FF82088, &headphonesConnected) &&
                headphonesConnected == 1,
            "DSP:GetHeadphoneStatus ignored the host audio route");

    Require(memory.Write32(0x1FF82080, 0x00050100) &&
                memory.Write32(0x1FF82084, 0x3A676663) &&
                memory.Write32(0x1FF82088, 0x00000075) &&
                memory.Write32(0x1FF8208C, 5),
            "cannot write srv:GetServiceHandle cfg:u request");
    state.r[0] = srvSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "srv:GetServiceHandle did not open cfg:u");
    uint32_t cfgSession = 0;
    Require(memory.Read32(0x1FF8208C, &cfgSession) && cfgSession != 0,
            "srv:GetServiceHandle cfg:u response has no session");
    constexpr uint32_t configValueAddress = 0x1FF821F0;
    const auto readConfigByte = [&](uint32_t blockId, uint8_t expected) {
        Require(memory.Write8(configValueAddress, 0xFF) &&
                    memory.Write32(0x1FF82080, 0x00010082) &&
                    memory.Write32(0x1FF82084, 1) &&
                    memory.Write32(0x1FF82088, blockId) &&
                    memory.Write32(0x1FF8208C, 0x1C) &&
                    memory.Write32(0x1FF82090, configValueAddress),
                "cannot write CFG:GetConfig request");
        state.r[0] = cfgSession;
        Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume,
                "CFG:GetConfig did not resume");
        uint8_t value = 0xFF;
        Require(memory.Read32(0x1FF82080, &response) &&
                    response == 0x00010042 &&
                    memory.Read8(configValueAddress, &value) &&
                    value == expected,
                "CFG:GetConfig returned the wrong host setting");
    };
    readConfigByte(0x00070001, 2);
    readConfigByte(0x000A0002, 4);
    Require(memory.Write32(0x1FF82080, 0x00020000),
            "cannot write CFG:GetRegion request");
    state.r[0] = cfgSession;
    uint32_t systemRegion = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00020080 &&
                memory.Read32(0x1FF82088, &systemRegion) &&
                systemRegion == 2,
            "CFG:GetRegion ignored the host region");
    Require(memory.Write32(0x1FF82080, 0x00010082) &&
                memory.Write32(0x1FF82084, 32) &&
                memory.Write32(0x1FF82088, 0x00050005) &&
                memory.Write32(0x1FF8208C, 0x20C) &&
                memory.Write32(0x1FF82090, 0x14000500),
            "cannot write CFG stereo camera request");
    state.r[0] = cfgSession;
    uint32_t stereoCameraFirstValue = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x14000500, &stereoCameraFirstValue) &&
                stereoCameraFirstValue == 0x42780000,
            "CFG stereo camera calibration was not exposed structurally");
    // GetTransferableId: Azahar's SHA-256 of the default console ID (8 zero
    // bytes) and the salt's low 20 bits; the bits above them are ignored.
    Require(memory.Write32(0x1FF82080, 0x00030040) &&
                memory.Write32(0x1FF82084, 0xFFF00999),
            "cannot write CFG:GetTransferableId request");
    state.r[0] = cfgSession;
    uint32_t transferableResult = 1;
    uint32_t transferableLow = 0;
    uint32_t transferableHigh = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x000300C0 &&
                memory.Read32(0x1FF82084, &transferableResult) && transferableResult == 0 &&
                memory.Read32(0x1FF82088, &transferableLow) &&
                memory.Read32(0x1FF8208C, &transferableHigh) &&
                transferableLow == 0xC9EF799FU &&
                transferableHigh == 0xA1EA1A34U,
            "CFG:GetTransferableId is not Azahar's hash of the console ID and salt");
    Require(memory.Write32(0x1FF82080, 0x00010082) &&
                memory.Write32(0x1FF82084, 8) &&
                memory.Write32(0x1FF82088, 0x00090001) &&
                memory.Write32(0x1FF8208C, 0x8C) &&
                memory.Write32(0x1FF82090, 0x14000500) &&
                memory.Write32(0x14000500, 0xFFFFFFFFU) &&
                memory.Write32(0x14000504, 0xFFFFFFFFU),
            "cannot write CFG console ID request");
    state.r[0] = cfgSession;
    uint32_t consoleIdLow = 1;
    uint32_t consoleIdHigh = 1;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) && response == 0x00010042 &&
                memory.Read32(0x14000500, &consoleIdLow) && consoleIdLow == 0 &&
                memory.Read32(0x14000504, &consoleIdHigh) && consoleIdHigh == 0,
            "CFG console ID block is not the one GetTransferableId hashes");
    // IsCoppacsSupported: only the USA region (1) has COPPACS; the test
    // configuration is Europe (2).
    Require(memory.Write32(0x1FF82080, 0x00040000) &&
                memory.Write32(0x1FF82088, 0xFFFFFFFFU),
            "cannot write CFG:IsCoppacsSupported request");
    state.r[0] = cfgSession;
    uint32_t coppacs = 1;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00040080 &&
                memory.Read32(0x1FF82088, &coppacs) && coppacs == 0,
            "CFG:IsCoppacsSupported is not false outside the USA region");

    Require(memory.Write32(0x1FF82080, 0x00050100) &&
                memory.Write32(0x1FF82084, 0x3A646968) &&
                memory.Write32(0x1FF82088, 0x52455355) &&
                memory.Write32(0x1FF8208C, 8),
            "cannot write srv:GetServiceHandle hid:USER request");
    state.r[0] = srvSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "srv:GetServiceHandle did not open hid:USER");
    uint32_t hidSession = 0;
    Require(memory.Read32(0x1FF8208C, &hidSession) && hidSession != 0,
            "srv:GetServiceHandle hid:USER response has no session");
    Require(memory.Write32(0x1FF82080, 0x000A0000),
            "cannot write HID:GetIPCHandles request");
    state.r[0] = hidSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "HID:GetIPCHandles did not resume");
    std::array<uint32_t, 6> hidHandles{};
    bool hidHandlesReadable = true;
    for (size_t index = 0; index < hidHandles.size(); ++index) {
        hidHandlesReadable =
            hidHandlesReadable &&
            memory.Read32(0x1FF8208C +
                              static_cast<uint32_t>(index * 4U),
                          &hidHandles[index]);
    }
    Require(memory.Read32(0x1FF82080, &response) &&
                response == 0x000A0047 &&
                memory.Read32(0x1FF82088, &descriptor) &&
                descriptor == 0x14000000 && hidHandlesReadable &&
                std::all_of(hidHandles.begin(), hidHandles.end(),
                            [](uint32_t handle) { return handle != 0; }),
            "HID:GetIPCHandles response is incomplete");
    state.r[0] = hidHandles[0];
    state.r[1] = 0x10002000;
    state.r[2] = 1;
    state.r[3] = 0x10000000;
    Require(host.HandleSvc(0x1F, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.IsMapped(0x10002000, 0x1000),
            "HID shared memory could not be mapped read-only");

    NativeA32HidState hidState;
    hidState.Buttons =
        NativeA32HidButtonMask(NativeA32HidButton::A) |
        NativeA32HidButtonMask(NativeA32HidButton::Start);
    hidState.CirclePadX = 154;
    hidState.CirclePadY = -154;
    hidState.TouchX = 319;
    hidState.TouchY = 239;
    hidState.TouchPressed = true;
    Require(!host.HasDueHidPadSample(),
            "HasDueHidPadSample must be false before initial HID schedule setup");
    const auto firstHidUpdate =
        host.AdvanceHidToCurrentTick(memory, hidState);
    Require(!host.HasDueHidPadSample(),
            "HasDueHidPadSample must be false immediately after writing a HID pad sample");
    constexpr uint32_t hidExpectedButtons =
        (1U << 0U) | (1U << 3U) | (1U << 28U) | (1U << 31U);
    uint32_t hidPadIndex = UINT32_MAX;
    uint32_t hidCurrentButtons = 0;
    uint32_t hidEntryButtons = 0;
    uint32_t hidAdditions = 0;
    uint32_t hidRemovals = UINT32_MAX;
    uint16_t hidCircleX = 0;
    uint16_t hidCircleY = 0;
    uint32_t hidTouchPressed = 0;
    Require(firstHidUpdate.Status ==
                    NativeA32CtrHidUpdateStatus::Updated &&
                firstHidUpdate.SamplesWritten == 1U &&
                firstHidUpdate.EventsSignaled &&
                memory.Read32(0x10002010, &hidPadIndex) &&
                hidPadIndex == 0U &&
                memory.Read32(0x1000201C, &hidCurrentButtons) &&
                hidCurrentButtons == hidExpectedButtons &&
                memory.Read32(0x10002028, &hidEntryButtons) &&
                hidEntryButtons == hidExpectedButtons &&
                memory.Read32(0x1000202C, &hidAdditions) &&
                hidAdditions == hidExpectedButtons &&
                memory.Read32(0x10002030, &hidRemovals) &&
                hidRemovals == 0U &&
                memory.Read16(0x10002034, &hidCircleX) &&
                static_cast<int16_t>(hidCircleX) == 154 &&
                memory.Read16(0x10002036, &hidCircleY) &&
                static_cast<int16_t>(hidCircleY) == -154 &&
                memory.Read32(0x100020CC, &hidTouchPressed) &&
                hidTouchPressed == 1U,
            "native HID producer did not populate the CTR pad/touch ABI");
    Require(memory.Write32(0x1FF82100, hidHandles[1]),
            "cannot write HID pad event wait array");
    state.r[1] = 0x1FF82100;
    state.r[2] = 1;
    state.r[3] = 0;
    Require(host.HandleSvc(0x25, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                state.r[0] == 0U && state.r[1] == 0U,
            "native HID producer did not signal the guest pad event");

    host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks - 1U);
    Require(!host.HasDueHidPadSample(),
            "HasDueHidPadSample must stay false one tick before next HID pad period");
    host.AdvanceSystemTicks(1U);
    Require(host.HasDueHidPadSample(),
            "HasDueHidPadSample must become true once the next HID pad tick arrives");
    const auto secondHidUpdate =
        host.AdvanceHidToCurrentTick(memory, NativeA32HidState{});
    Require(!host.HasDueHidPadSample(),
            "HasDueHidPadSample must reset to false after AdvanceHidToCurrentTick drains due samples");
    Require(secondHidUpdate.Status ==
                    NativeA32CtrHidUpdateStatus::Updated &&
                secondHidUpdate.SamplesWritten == 1U &&
                memory.Read32(0x10002010, &hidPadIndex) &&
                hidPadIndex == 1U &&
                memory.Read32(0x10002038, &hidEntryButtons) &&
                hidEntryButtons == 0U &&
                memory.Read32(0x1000203C, &hidAdditions) &&
                hidAdditions == 0U &&
                memory.Read32(0x10002040, &hidRemovals) &&
                hidRemovals == hidExpectedButtons,
            "native HID producer did not preserve cadence or release edges");
    const auto hidProfile = host.HidRuntimeProfile();
    Require(hidProfile.SharedMemoryMapped &&
                hidProfile.SamplesWritten == 2U &&
                hidProfile.EventBatchesSignaled == 2U &&
                hidProfile.LastRemovals == hidExpectedButtons &&
                hidProfile.NextPadIndex == 2U,
            "native HID runtime profile lost producer state");

    // 200 Hz sub-frame button history: distributing {0, Y, Y, 0} across a
    // 4-sample VBlank populates authentic additions and removals in the
    // shared_memory:hid pad ring while guaranteeing the final entry and
    // kHidPadCurrentStateOffset match state.Buttons verbatim.
    {
        const uint32_t yButton =
            NativeA32HidButtonMask(NativeA32HidButton::Y);
        const std::array<uint32_t, 4> subFrameTap{0U, yButton, yButton, 0U};
        const uint32_t startIndex = host.HidRuntimeProfile().NextPadIndex;
        host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks * 4U);
        NativeA32HidState releasedFinal{};
        const auto subUpdate = host.AdvanceHidToCurrentTick(
            memory, releasedFinal, {}, subFrameTap);
        Require(subUpdate.Status == NativeA32CtrHidUpdateStatus::Updated &&
                    subUpdate.SamplesWritten == 4U,
                "sub-frame HID update did not write all 4 pad ring samples");
        const auto readPadEntry = [&](uint32_t ringIdx, uint32_t& btns,
                                      uint32_t& adds, uint32_t& rems) {
            const uint32_t addr = 0x10002028U + (ringIdx % 8U) * 0x10U;
            return memory.Read32(addr + 0x00U, &btns) &&
                   memory.Read32(addr + 0x04U, &adds) &&
                   memory.Read32(addr + 0x08U, &rems);
        };
        uint32_t b0 = 0, a0 = 0, r0 = 0;
        uint32_t b1 = 0, a1 = 0, r1 = 0;
        uint32_t b2 = 0, a2 = 0, r2 = 0;
        uint32_t b3 = 0, a3 = 0, r3 = 0;
        uint32_t curState = UINT32_MAX;
        Require(readPadEntry(startIndex + 0U, b0, a0, r0) &&
                    readPadEntry(startIndex + 1U, b1, a1, r1) &&
                    readPadEntry(startIndex + 2U, b2, a2, r2) &&
                    readPadEntry(startIndex + 3U, b3, a3, r3) &&
                    memory.Read32(0x1000201CU, &curState),
                "cannot read sub-frame HID pad ring entries");
        Require(b0 == 0U && a0 == 0U && r0 == 0U &&
                    b1 == yButton && a1 == yButton && r1 == 0U &&
                    b2 == yButton && a2 == 0U && r2 == 0U &&
                    b3 == 0U && a3 == 0U && r3 == yButton &&
                    curState == 0U,
                "sub-frame HID history {0, Y, Y, 0} did not produce authentic additions/removals");

        // When StepButtonEdgeLatch holds state.Buttons == Y even though the
        // raw sub-frame FIFO ended at 0, the final entry and current state MUST
        // match state.Buttons (Y).
        const uint32_t latchStartIndex = host.HidRuntimeProfile().NextPadIndex;
        host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks * 4U);
        NativeA32HidState latchedFinal{};
        latchedFinal.Buttons = yButton;
        const auto latchedUpdate = host.AdvanceHidToCurrentTick(
            memory, latchedFinal, {}, subFrameTap);
        Require(latchedUpdate.Status == NativeA32CtrHidUpdateStatus::Updated &&
                    latchedUpdate.SamplesWritten == 4U &&
                    readPadEntry(latchStartIndex + 3U, b3, a3, r3) &&
                    memory.Read32(0x1000201CU, &curState) &&
                    b3 == yButton && curState == yButton,
                "final sub-frame HID entry and current state must match latched state.Buttons");

        // Empty sub-frame span preserves exact legacy single-state behavior.
        const uint32_t legacyStartIndex = host.HidRuntimeProfile().NextPadIndex;
        host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks * 4U);
        const auto legacyUpdate = host.AdvanceHidToCurrentTick(
            memory, NativeA32HidState{});
        Require(legacyUpdate.Status == NativeA32CtrHidUpdateStatus::Updated &&
                    legacyUpdate.SamplesWritten == 4U &&
                    readPadEntry(legacyStartIndex + 0U, b0, a0, r0) &&
                    readPadEntry(legacyStartIndex + 1U, b1, a1, r1) &&
                    readPadEntry(legacyStartIndex + 2U, b2, a2, r2) &&
                    readPadEntry(legacyStartIndex + 3U, b3, a3, r3) &&
                    b0 == 0U && r0 == yButton &&
                    b1 == 0U && a1 == 0U && r1 == 0U &&
                    b2 == 0U && a2 == 0U && r2 == 0U &&
                    b3 == 0U && a3 == 0U && r3 == 0U,
                "empty sub-frame history did not preserve exact legacy HID ring cadence");

        // 60 Hz sub-step HID ring rapid-mash injection: doubles rapid-mash
        // throughput on 30 Hz titles from 15 Hz (66.7 ms) to 30 Hz (33.3 ms)
        // by injecting 0 on earlier ring entries and 1 on the final entry
        // whenever pendingPadSamples >= 2U, while preserving the 2-step
        // fallback when pendingPadSamples < 2U.
        const uint32_t aButton =
            NativeA32HidButtonMask(NativeA32HidButton::A);
        const uint32_t bButton =
            NativeA32HidButtonMask(NativeA32HidButton::B);
        const uint32_t eligibleButtons =
            ThreeDsRecomp::Input::kStandardHidButtonMask &
            ~NativeA32HidButtonMask(NativeA32HidButton::Start);
        StepButtonEdgeLatch mashLatch;

        // Step 1: initial Y press across 2 HID ring samples -> final entry = Y,
        // additions = Y, committed as 1.
        mashLatch.ObservePoll(yButton, yButton, 0U);
        const uint32_t step1Resolved =
            mashLatch.ResolveForRefresh(yButton, eligibleButtons);
        Require(step1Resolved == yButton &&
                    mashLatch.PendingRePressMask(yButton, eligibleButtons) == 0U,
                "step 1 initial press should resolve Y with zero re-press mask");
        const uint32_t step1Start = host.HidRuntimeProfile().NextPadIndex;
        host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks * 2U);
        NativeA32HidState step1Hid{};
        step1Hid.Buttons = step1Resolved;
        const auto step1Update = host.AdvanceHidToCurrentTick(memory, step1Hid);
        Require(step1Update.Status == NativeA32CtrHidUpdateStatus::Updated &&
                    step1Update.SamplesWritten == 2U &&
                    readPadEntry(step1Start + 0U, b0, a0, r0) &&
                    readPadEntry(step1Start + 1U, b1, a1, r1) &&
                    memory.Read32(0x1000201CU, &curState) &&
                    b0 == yButton && a0 == yButton && r0 == 0U &&
                    b1 == yButton && a1 == 0U && r1 == 0U &&
                    curState == yButton,
                "step 1 initial press did not populate HID ring cleanly");
        mashLatch.CommitStep(step1Resolved, eligibleButtons);

        // Step 2: rapid 1 -> 0 -> 1 mash between steps with 2 ring samples ->
        // entry 0 carries 0 release (removals = Y), entry 1 carries Y re-press
        // (additions = Y, curState = Y), and CommitStep commits 1!
        mashLatch.ObservePoll(yButton, yButton, yButton);
        const uint32_t step2Repress =
            mashLatch.PendingRePressMask(yButton, eligibleButtons);
        const uint32_t step2Early =
            mashLatch.ResolveForRefresh(yButton, eligibleButtons);
        const uint32_t step2Final = step2Early | step2Repress;
        Require(step2Repress == yButton && step2Early == 0U && step2Final == yButton,
                "step 2 rapid mash must report Y pending re-press");
        const uint32_t step2Start = host.HidRuntimeProfile().NextPadIndex;
        host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks * 2U);
        NativeA32HidState step2Hid{};
        step2Hid.Buttons = step2Final;
        const std::array<uint32_t, 1> step2SubHistory{step2Final & ~step2Repress};
        const auto step2Update = host.AdvanceHidToCurrentTick(
            memory, step2Hid, {}, step2SubHistory);
        Require(step2Update.Status == NativeA32CtrHidUpdateStatus::Updated &&
                    step2Update.SamplesWritten == 2U &&
                    readPadEntry(step2Start + 0U, b0, a0, r0) &&
                    readPadEntry(step2Start + 1U, b1, a1, r1) &&
                    memory.Read32(0x1000201CU, &curState) &&
                    b0 == 0U && a0 == 0U && r0 == yButton &&
                    b1 == yButton && a1 == yButton && r1 == 0U &&
                    curState == yButton,
                "step 2 rapid mash did not inject 0 then Y rising edge in 60 Hz ring");
        mashLatch.CommitStep(step2Final, eligibleButtons);

        // Step 3: immediate consecutive 1 -> 0 -> 1 mash on the very next 30 Hz
        // step, even with a multi-button 200 Hz history where A changes first:
        // entry 0 MUST still clear Y (removals = Y) and entry 1 MUST emit a
        // fresh Y rising edge (additions = Y)!
        mashLatch.ObservePoll(yButton, yButton, yButton);
        const uint32_t step3Repress =
            mashLatch.PendingRePressMask(yButton, eligibleButtons);
        const uint32_t step3Final =
            mashLatch.ResolveForRefresh(yButton, eligibleButtons) | step3Repress;
        Require(step3Repress == yButton && step3Final == yButton,
                "step 3 consecutive rapid mash must again report Y pending re-press");
        const uint32_t step3Start = host.HidRuntimeProfile().NextPadIndex;
        host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks * 2U);
        NativeA32HidState step3Hid{};
        step3Hid.Buttons = step3Final;
        const std::array<uint32_t, 4> step3MultiButtonHistory{
            yButton | aButton, yButton, 0U, yButton};
        const auto step3Update = host.AdvanceHidToCurrentTick(
            memory, step3Hid, {}, step3MultiButtonHistory);
        Require(step3Update.Status == NativeA32CtrHidUpdateStatus::Updated &&
                    step3Update.SamplesWritten == 2U &&
                    readPadEntry(step3Start + 0U, b0, a0, r0) &&
                    readPadEntry(step3Start + 1U, b1, a1, r1) &&
                    memory.Read32(0x1000201CU, &curState) &&
                    (b0 & yButton) == 0U && (r0 & yButton) == yButton &&
                    b1 == yButton && (a1 & yButton) == yButton &&
                    curState == yButton,
                "step 3 consecutive rapid mash did not emit fresh 0 -> Y rising edge");
        mashLatch.CommitStep(step3Final, eligibleButtons);

        // Step 4: 4-sample ring burst while holding B continuously and mashing Y:
        // B stays 1 across all 4 ring entries while Y drops to 0 on entries 0..2
        // and rises back to 1 with additions = Y on final entry 3.
        mashLatch.ObservePoll(yButton | bButton, bButton, 0U);
        const uint32_t step4Init =
            mashLatch.ResolveForRefresh(yButton | bButton, eligibleButtons);
        host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks);
        NativeA32HidState holdBState{};
        holdBState.Buttons = step4Init;
        (void)host.AdvanceHidToCurrentTick(memory, holdBState);
        mashLatch.CommitStep(step4Init, eligibleButtons);

        mashLatch.ObservePoll(yButton | bButton, yButton, yButton);
        const uint32_t step4Repress =
            mashLatch.PendingRePressMask(yButton | bButton, eligibleButtons);
        const uint32_t step4Final =
            mashLatch.ResolveForRefresh(yButton | bButton, eligibleButtons) | step4Repress;
        Require(step4Repress == yButton && step4Final == (yButton | bButton),
                "mashing Y while holding B must only mark Y for sub-step re-press");
        const uint32_t step4Start = host.HidRuntimeProfile().NextPadIndex;
        host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks * 4U);
        NativeA32HidState step4Hid{};
        step4Hid.Buttons = step4Final;
        const std::array<uint32_t, 3> step4History{
            yButton | bButton, bButton, yButton | bButton};
        const auto step4Update = host.AdvanceHidToCurrentTick(
            memory, step4Hid, {}, step4History);
        Require(step4Update.Status == NativeA32CtrHidUpdateStatus::Updated &&
                    step4Update.SamplesWritten == 4U &&
                    readPadEntry(step4Start + 0U, b0, a0, r0) &&
                    readPadEntry(step4Start + 1U, b1, a1, r1) &&
                    readPadEntry(step4Start + 2U, b2, a2, r2) &&
                    readPadEntry(step4Start + 3U, b3, a3, r3) &&
                    memory.Read32(0x1000201CU, &curState) &&
                    b0 == bButton && a0 == 0U && r0 == yButton &&
                    b1 == bButton && a1 == 0U && r1 == 0U &&
                    b2 == bButton && a2 == 0U && r2 == 0U &&
                    b3 == (yButton | bButton) && a3 == yButton && r3 == 0U &&
                    curState == (yButton | bButton),
                "4-sample rapid mash of Y while holding B disturbed B or missed Y edge");
        mashLatch.CommitStep(step4Final, eligibleButtons);

        // Step 5-6: single-sample fallback (pendingPadSamples == 1U < 2U) keeps
        // the 2-step 0 then 1 behavior cleanly without dropping the mash.
        mashLatch.ObservePoll(yButton | bButton, yButton, yButton);
        const uint32_t step5Fallback =
            mashLatch.ResolveForRefresh(yButton | bButton, eligibleButtons);
        Require(step5Fallback == bButton,
                "single-sample fallback must emit 0 for mashed Y while keeping B held");
        const uint32_t step5Start = host.HidRuntimeProfile().NextPadIndex;
        host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks);
        NativeA32HidState step5Hid{};
        step5Hid.Buttons = step5Fallback;
        const auto step5Update = host.AdvanceHidToCurrentTick(
            memory, step5Hid, {}, step4History);
        Require(step5Update.Status == NativeA32CtrHidUpdateStatus::Updated &&
                    step5Update.SamplesWritten == 1U &&
                    readPadEntry(step5Start + 0U, b0, a0, r0) &&
                    b0 == bButton && a0 == 0U && r0 == yButton,
                "single-sample fallback did not write clean Y release");
        mashLatch.CommitStep(step5Fallback, eligibleButtons);

        mashLatch.ObservePoll(yButton | bButton, 0U, 0U);
        const uint32_t step6Recovery =
            mashLatch.ResolveForRefresh(yButton | bButton, eligibleButtons);
        Require(step6Recovery == (yButton | bButton),
                "step after single-sample fallback must immediately restore Y");
        const uint32_t step6Start = host.HidRuntimeProfile().NextPadIndex;
        host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks);
        NativeA32HidState step6Hid{};
        step6Hid.Buttons = step6Recovery;
        const auto step6Update = host.AdvanceHidToCurrentTick(memory, step6Hid);
        Require(step6Update.Status == NativeA32CtrHidUpdateStatus::Updated &&
                    step6Update.SamplesWritten == 1U &&
                    readPadEntry(step6Start + 0U, b0, a0, r0) &&
                    b0 == (yButton | bButton) && a0 == yButton && r0 == 0U,
                "step after single-sample fallback did not emit Y rising edge");
        mashLatch.CommitStep(step6Recovery, eligibleButtons);

        // Return HID ring to 0 before subsequent motion/sensor tests.
        host.AdvanceSystemTicks(NativeA32CtrHostServices::HidPadUpdateTicks);
        (void)host.AdvanceHidToCurrentTick(memory, NativeA32HidState{});
    }

    // Switch L-stick vertical menu direction filter:
    // - slightly off-vertical Down (~30 deg) must emit PURE kHidCircleDown (no Right/Left)
    // - Schmitt-trigger release hysteresis holds between 32 and 60
    // - mechanical spring snap-back (+85 after releasing from -150) must NOT emit kHidCircleUp
    // - rapid same-direction Down-Down taps have zero suppression latency
    // - deliberate Up after the ~85 ms snap-back window asserts cleanly
    // - true 45-deg diagonals still assert both directions
    {
        constexpr uint32_t kCircleRight = 1U << 28U;
        constexpr uint32_t kCircleLeft = 1U << 29U;
        constexpr uint32_t kCircleUp = 1U << 30U;
        constexpr uint32_t kCircleDown = 1U << 31U;
        constexpr uint64_t kFrameTicks = 268111856ULL / 60ULL; // ~16.67 ms

        const auto stepStick = [&](int16_t cpX, int16_t cpY, uint64_t dtTicks) -> uint32_t {
            host.AdvanceSystemTicks(dtTicks);
            NativeA32HidState st{};
            st.CirclePadX = cpX;
            st.CirclePadY = cpY;
            const auto upd = host.AdvanceHidToCurrentTick(memory, st);
            Require(upd.Status == NativeA32CtrHidUpdateStatus::Updated,
                    "stick filter HID step failed");
            uint32_t cur = UINT32_MAX;
            Require(memory.Read32(0x1000201CU, &cur),
                    "stick filter could not read HID current state");
            return cur;
        };

        // 1. Slightly off-vertical Down push (x=+82, y=-140 -> 30.4 deg off vertical)
        //    must emit PURE kHidCircleDown without kHidCircleRight so games like
        //    NSMB2 ButtonGroup::update do not swallow Down on a null Right neighbor.
        Require(stepStick(82, -140, kFrameTicks) == kCircleDown,
                "slightly off-vertical Down push must not assert kHidCircleRight");
        Require(host.HidRuntimeProfile().LastCirclePadX == 82 &&
                    host.HidRuntimeProfile().LastCirclePadY == -140,
                "analog CirclePadX/Y must remain unfiltered");

        // 2. Schmitt-trigger release hysteresis: easing to -45 (between 32 and 60)
        //    holds kHidCircleDown; releasing to -20 (< 32) clears it; light tremor
        //    to -45 (< 60) does not re-assert.
        Require(stepStick(0, -45, kFrameTicks) == kCircleDown,
                "hysteresis must keep kHidCircleDown asserted at y=-45");
        Require(stepStick(0, -20, kFrameTicks) == 0U,
                "kHidCircleDown must release once |y| drops below 32");
        Require(stepStick(0, -45, kFrameTicks) == 0U,
                "kHidCircleDown must not re-assert until |y| reaches 60");

        // 3. Mechanical spring snap-back suppression: full Down (-150 -> arms
        //    +Y suppression for ~85 ms), release through center (0), then spring
        //    rebound to +85 and +70 across next 2 frames must NOT trigger kHidCircleUp.
        Require(stepStick(0, -150, kFrameTicks) == kCircleDown,
                "full Down push must assert kHidCircleDown");
        Require(stepStick(0, 0, kFrameTicks) == 0U,
                "releasing stick to center must clear kHidCircleDown");
        Require(stepStick(0, 85, kFrameTicks) == 0U,
                "Switch spring snap-back to +85 must not bounce focus Up");
        Require(stepStick(0, 70, kFrameTicks) == 0U,
                "continued snap-back oscillation at +70 must stay suppressed");

        // 4. Rapid same-direction Down tap during the +Y suppression window
        //    must assert immediately with zero delay.
        Require(stepStick(0, -145, kFrameTicks) == kCircleDown,
                "same-direction Down tap must never be delayed by opposite suppression");
        Require(stepStick(0, 0, kFrameTicks) == 0U,
                "second Down release must clear kHidCircleDown");

        // 5. Intentional Up push after ~100 ms (past the ~85 ms snap-back window)
        //    must assert kHidCircleUp cleanly.
        Require(stepStick(0, 120, kFrameTicks * 6U) == kCircleUp,
                "intentional Up push after snap-back window must assert kHidCircleUp");

        // 6. True 45-deg diagonal still asserts both directions (Left + Up, Right + Down).
        Require(stepStick(-120, 120, kFrameTicks) == (kCircleLeft | kCircleUp),
                "45-deg Up-Left diagonal must assert Left | Up");
        Require(stepStick(120, -120, kFrameTicks * 6U) == (kCircleRight | kCircleDown),
                "45-deg Down-Right diagonal must assert Right | Down");

        // Return HID ring cleanly to 0 before subsequent tests.
        Require(stepStick(0, 0, kFrameTicks * 6U) == 0U,
                "stick filter cleanup must return HID state to 0");
    }

    Require(memory.Write32(0x1FF82080, 0x00110000),
            "cannot write HID:EnableAccelerometer request");
    state.r[0] = hidSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                host.HidAccelerometerEnabled(),
            "HID accelerometer was not enabled");
    Require(memory.Write32(0x1FF82080, 0x00130000),
            "cannot write HID:EnableGyroscopeLow request");
    state.r[0] = hidSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                host.HidGyroscopeEnabled(),
            "HID gyroscope was not enabled");
    NativeA32HidState motionState;
    motionState.Accelerometer = {0.5F, -1.0F, 0.25F};
    motionState.AccelerometerValid = true;
    motionState.GyroscopeDegreesPerSecond = {10.0F, -20.0F, 30.0F};
    motionState.GyroscopeValid = true;
    const auto motionUpdate =
        host.AdvanceHidToCurrentTick(memory, motionState);
    uint32_t accelerometerIndex = UINT32_MAX;
    uint32_t gyroscopeIndex = UINT32_MAX;
    std::array<uint16_t, 3> accelerometerEntry{};
    std::array<uint16_t, 3> accelerometerRaw{};
    std::array<uint16_t, 3> gyroscopeEntry{};
    std::array<uint16_t, 3> gyroscopeRaw{};
    const auto readVector = [&](uint32_t address,
                                std::array<uint16_t, 3>& output) {
        return memory.Read16(address, &output[0]) &&
               memory.Read16(address + 2U, &output[1]) &&
               memory.Read16(address + 4U, &output[2]);
    };
    Require(
        motionUpdate.Status == NativeA32CtrHidUpdateStatus::Updated &&
            motionUpdate.SamplesWritten == 0U &&
            motionUpdate.AccelerometerSamplesWritten == 1U &&
            motionUpdate.GyroscopeSamplesWritten == 1U &&
            memory.Read32(0x10002118, &accelerometerIndex) &&
            accelerometerIndex == 0U &&
            memory.Read32(0x10002168, &gyroscopeIndex) &&
            gyroscopeIndex == 0U &&
            readVector(0x10002120, accelerometerRaw) &&
            static_cast<int16_t>(accelerometerRaw[0]) == -512 &&
            static_cast<int16_t>(accelerometerRaw[1]) == -256 &&
            static_cast<int16_t>(accelerometerRaw[2]) == -1024 &&
            readVector(0x10002128, accelerometerEntry) &&
            static_cast<int16_t>(accelerometerEntry[0]) == 256 &&
            static_cast<int16_t>(accelerometerEntry[1]) == -512 &&
            static_cast<int16_t>(accelerometerEntry[2]) == 128 &&
            readVector(0x10002170, gyroscopeRaw) &&
            static_cast<int16_t>(gyroscopeRaw[0]) == 144 &&
            static_cast<int16_t>(gyroscopeRaw[1]) == 431 &&
            static_cast<int16_t>(gyroscopeRaw[2]) == 288 &&
            readVector(0x10002178, gyroscopeEntry) &&
            static_cast<int16_t>(gyroscopeEntry[0]) == 144 &&
            static_cast<int16_t>(gyroscopeEntry[1]) == -288 &&
            static_cast<int16_t>(gyroscopeEntry[2]) == 431,
        "native HID producer did not populate CTR motion rings");
    const auto motionProfile = host.HidRuntimeProfile();
    Require(motionProfile.AccelerometerSamplesWritten == 1U &&
                motionProfile.GyroscopeSamplesWritten == 1U &&
                motionProfile.NextAccelerometerIndex == 1U &&
                motionProfile.NextGyroscopeIndex == 1U,
            "native HID motion profile lost producer state");
    // Consumer locations from libctru hidScanInput (word 86 + header 8),
    // independent of producer constants. Exercise both rings through wrap.
    host.AdvanceSystemTicks(NativeA32CtrHostServices::HidGyroscopeUpdateTicks * 40U);
    Require(host.AdvanceHidToCurrentTick(memory, motionState).Status ==
                NativeA32CtrHidUpdateStatus::Updated,
            "motion rings did not advance");
    for (uint32_t index = 0; index < 8U; ++index) {
        Require(readVector(0x10002128U + index * 6U, accelerometerEntry) &&
                    static_cast<int16_t>(accelerometerEntry[0]) == 256 &&
                    static_cast<int16_t>(accelerometerEntry[1]) == -512 &&
                    static_cast<int16_t>(accelerometerEntry[2]) == 128,
                "gyro timestamps overwrote the accelerometer tail");
    }
    for (uint32_t index = 0; index < 32U; ++index) {
        Require(readVector(0x10002178U + index * 6U, gyroscopeEntry) &&
                    static_cast<int16_t>(gyroscopeEntry[0]) == 144 &&
                    static_cast<int16_t>(gyroscopeEntry[1]) == -288 &&
                    static_cast<int16_t>(gyroscopeEntry[2]) == 431,
                "libctru-compatible consumer read shifted gyro data");
    }
    Require(memory.Write32(0x1FF82080, 0x00160000),
            "cannot write HID gyro calibration request");
    state.r[0] = hidSession;
    uint16_t gyroPositiveUnit = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00160180 &&
                memory.Read16(0x1FF8208A, &gyroPositiveUnit) &&
                gyroPositiveUnit == 6700,
            "HID gyro calibration response is wrong");
    // Disabling gyroscope resets its tick schedule so re-enabling it later
    // writes a single fresh sample rather than catching up missed intervals;
    // redundant DisableGyroscopeLow at count 0 succeeds cleanly without stall.
    Require(memory.Write32(0x1FF82080, 0x00140000),
            "cannot write HID:DisableGyroscopeLow request");
    state.r[0] = hidSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                !host.HidGyroscopeEnabled(),
            "HID gyroscope was not disabled");
    Require(memory.Write32(0x1FF82080, 0x00140000),
            "cannot write redundant HID:DisableGyroscopeLow request");
    state.r[0] = hidSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                !host.HidGyroscopeEnabled(),
            "redundant HID:DisableGyroscopeLow stalled or underflowed");
    host.AdvanceSystemTicks(NativeA32CtrHostServices::HidGyroscopeUpdateTicks * 500U);
    const auto whileDisabled = host.AdvanceHidToCurrentTick(memory, motionState);
    Require(whileDisabled.GyroscopeSamplesWritten == 0U,
            "disabled HID gyroscope still wrote samples");
    Require(memory.Write32(0x1FF82080, 0x00130000),
            "cannot write HID:EnableGyroscopeLow re-enable request");
    state.r[0] = hidSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                host.HidGyroscopeEnabled(),
            "HID gyroscope was not re-enabled");
    const auto reenabledUpdate = host.AdvanceHidToCurrentTick(memory, motionState);
    Require(reenabledUpdate.GyroscopeSamplesWritten == 1U,
            "re-enabled HID gyroscope burst catch-up samples instead of resetting schedule");

    // ir:rst (New 3DS C-Stick and ZL/ZR): GetHandles, MapMemoryBlock, Initialize,
    // ring sample updates with ZL/ZR + C-Stick digital bits and delta transitions,
    // index wrap-around timestamp update, Shutdown, and clean re-Initialize.
    // "ir:rst" = 'i','r',':','r' (0x723A7269), 's','t',0,0 (0x00007473), len=6.
    Require(memory.Write32(0x1FF82080, 0x00050100) &&
                memory.Write32(0x1FF82084, 0x723A7269) &&
                memory.Write32(0x1FF82088, 0x00007473) &&
                memory.Write32(0x1FF8208C, 6),
            "cannot write srv:GetServiceHandle ir:rst request");
    state.r[0] = srvSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "srv:GetServiceHandle did not open ir:rst");
    uint32_t irRstSession = 0;
    Require(memory.Read32(0x1FF8208C, &irRstSession) && irRstSession != 0,
            "srv:GetServiceHandle ir:rst response has no session");
    Require(memory.Write32(0x1FF82080, 0x00010000),
            "cannot write IRRST:GetHandles request");
    state.r[0] = irRstSession;
    uint32_t irRstDesc = 0;
    uint32_t irRstSharedMemory = 0;
    uint32_t irRstEvent = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00010043 &&
                memory.Read32(0x1FF82088, &irRstDesc) &&
                irRstDesc == 0x04000010 &&
                memory.Read32(0x1FF8208C, &irRstSharedMemory) &&
                memory.Read32(0x1FF82090, &irRstEvent) &&
                irRstSharedMemory != 0 && irRstEvent != 0,
            "IRRST:GetHandles response is wrong");
    state.r[0] = irRstSharedMemory;
    state.r[1] = 0x10022000;
    state.r[2] = 1;
    state.r[3] = 0x10000000;
    Require(host.HandleSvc(0x1F, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                state.r[0] == 0,
            "MapMemoryBlock did not map ir:rst shared memory");
    Require(memory.Write32(0x1FF82080, 0x00020080) &&
                memory.Write32(0x1FF82084, 10) &&
                memory.Write32(0x1FF82088, 0),
            "cannot write IRRST:Initialize request");
    state.r[0] = irRstSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00020040 && host.IrRstEnabled(),
            "IRRST:Initialize failed");
    ThreeDsRecomp::Input::ExtraHidState extraState;
    extraState.Buttons =
        NativeA32HidButtonMask(NativeA32HidButton::Zl) |
        NativeA32HidButtonMask(NativeA32HidButton::A); // non-extra bit must be masked out
    extraState.CStickX = 120;
    extraState.CStickY = -10;
    const auto irRstFirst =
        host.AdvanceHidToCurrentTick(memory, motionState, extraState);
    uint32_t irRstIndex = 0;
    uint32_t irRstButtons = 0;
    uint32_t irRstAdditions = 0;
    uint32_t irRstRemovals = 0;
    uint16_t irRstXRaw = 0;
    uint16_t irRstYRaw = 0;
    uint64_t irRstTick0 = 0;
    uint64_t irRstTick1 = 0;
    constexpr uint32_t kExpectedIrRstFirst =
        (1U << 14U) | (1U << 24U); // ZL + c_stick_right
    Require(irRstFirst.IrRstSamplesWritten == 1U && irRstFirst.EventsSignaled &&
                memory.Read32(0x10022010, &irRstIndex) && irRstIndex == 0U &&
                memory.Read32(0x10022018, &irRstButtons) &&
                irRstButtons == kExpectedIrRstFirst &&
                memory.Read32(0x1002201C, &irRstAdditions) &&
                irRstAdditions == kExpectedIrRstFirst &&
                memory.Read32(0x10022020, &irRstRemovals) &&
                irRstRemovals == 0U &&
                memory.Read16(0x10022024, &irRstXRaw) &&
                static_cast<int16_t>(irRstXRaw) == 120 &&
                memory.Read16(0x10022026, &irRstYRaw) &&
                static_cast<int16_t>(irRstYRaw) == -10 &&
                memory.Read64(0x10022000, &irRstTick0, nullptr) &&
                memory.Read64(0x10022008, &irRstTick1, nullptr) &&
                irRstTick0 != irRstTick1,
            "ir:rst first sample fields or reset timestamp are wrong");
    // Wait on ir:rst event succeeds because the update signaled it.
    state.r[0] = irRstEvent;
    state.r[1] = 0;
    state.r[2] = 0;
    Require(host.HandleSvc(0x24, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                state.r[0] == 0,
            "ir:rst update event was not signaled");
    // Advance 10 ms and switch from ZL+Right to ZR+Up to verify deltas and index advance.
    host.AdvanceSystemTicks(268111856ULL / 100ULL);
    extraState.Buttons = NativeA32HidButtonMask(NativeA32HidButton::Zr);
    extraState.CStickX = 0;
    extraState.CStickY = 140;
    const auto irRstSecond =
        host.AdvanceHidToCurrentTick(memory, motionState, extraState);
    constexpr uint32_t kExpectedIrRstSecond =
        (1U << 15U) | (1U << 26U); // ZR + c_stick_up
    Require(irRstSecond.IrRstSamplesWritten == 1U &&
                memory.Read32(0x10022010, &irRstIndex) && irRstIndex == 1U &&
                memory.Read32(0x10022028, &irRstButtons) &&
                irRstButtons == kExpectedIrRstSecond &&
                memory.Read32(0x1002202C, &irRstAdditions) &&
                irRstAdditions == kExpectedIrRstSecond &&
                memory.Read32(0x10022030, &irRstRemovals) &&
                irRstRemovals == kExpectedIrRstFirst,
            "ir:rst second sample deltas or index advance are wrong");
    // Shutdown stops updates and resets schedule so a later Initialize does not burst.
    Require(memory.Write32(0x1FF82080, 0x00030000),
            "cannot write IRRST:Shutdown request");
    state.r[0] = irRstSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00030040 && !host.IrRstEnabled(),
            "IRRST:Shutdown failed");
    host.AdvanceSystemTicks(268111856ULL * 2ULL);
    const auto irRstStopped =
        host.AdvanceHidToCurrentTick(memory, motionState, extraState);
    Require(irRstStopped.IrRstSamplesWritten == 0U,
            "ir:rst still wrote samples after Shutdown");
    Require(memory.Write32(0x1FF82080, 0x00020080) &&
                memory.Write32(0x1FF82084, 10) &&
                memory.Write32(0x1FF82088, 0),
            "cannot write IRRST:Initialize re-enable request");
    state.r[0] = irRstSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                host.IrRstEnabled(),
            "IRRST:Initialize re-enable failed");
    const auto irRstReenabled =
        host.AdvanceHidToCurrentTick(memory, motionState, extraState);
    Require(irRstReenabled.IrRstSamplesWritten == 1U,
            "re-enabled ir:rst burst catch-up samples instead of resetting schedule");
    // Shut down ir:rst again so the remainder of the test runs with standard HID only.
    Require(memory.Write32(0x1FF82080, 0x00030000),
            "cannot write final IRRST:Shutdown request");
    state.r[0] = irRstSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                !host.IrRstEnabled(),
            "final IRRST:Shutdown failed");

    // ir:USER (Circle Pad Pro / ExtraHID): InitializeIrNopShared, RequireConnection(1),
    // ReadCalibrationData, ConfigureHIDPolling, live C-Stick + ZL/ZR packet with CRC-8,
    // ReleaseReceivedData, Disconnect, and FinalizeIrNop.
    // "ir:USER" = 'i','r',':','U' (0x553A7269), 'S','E','R',0 (0x00524553), len=7.
    Require(memory.Write32(0x1FF82080, 0x00050100) &&
                memory.Write32(0x1FF82084, 0x553A7269) &&
                memory.Write32(0x1FF82088, 0x00524553) &&
                memory.Write32(0x1FF8208C, 7),
            "cannot write srv:GetServiceHandle ir:USER request");
    state.r[0] = srvSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "srv:GetServiceHandle did not open ir:USER");
    uint32_t irUserSession = 0;
    Require(memory.Read32(0x1FF8208C, &irUserSession) && irUserSession != 0,
            "srv:GetServiceHandle ir:USER response has no session");
    // Wrap a guest page at 0x10023000 via CreateMemoryBlock for ir:USER shared memory.
    Require(memory.MapRegion({"ir_user_shm", 0x10023000, 0x1000, true, false, {}}),
            "cannot map ir:USER test shared memory page");
    state.r[0] = 3;
    state.r[1] = 0x10023000;
    state.r[2] = 0x1000;
    state.r[3] = 3;
    Require(host.HandleSvc(0x1E, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                state.r[0] == 0 && state.r[1] != 0,
            "CreateMemoryBlock for ir:USER shared memory failed");
    const uint32_t irUserShmHandle = state.r[1];
    // Negative bounds tests (Fable audit): 32-bit recvPktCount * 8 overflow and
    // recvBuffSize exceeding shared memory must be rejected (Wait) before mutating state.
    Require(memory.Write32(0x1FF82080, 0x00180182) &&
                memory.Write32(0x1FF82084, 0x1000) &&
                memory.Write32(0x1FF82088, 0x52) &&
                memory.Write32(0x1FF8208C, 0x20000001U) &&
                memory.Write32(0x1FF82090, 0x12) &&
                memory.Write32(0x1FF82094, 1) &&
                memory.Write32(0x1FF82098, 4) &&
                memory.Write32(0x1FF8209C, 0) &&
                memory.Write32(0x1FF820A0, irUserShmHandle),
            "cannot write overflowing IRUSER:InitializeIrNopShared request");
    state.r[0] = irUserSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action !=
                NativeA32HostAction::Resume,
            "IRUSER:InitializeIrNopShared accepted overflowing recvPktCount");
    Require(memory.Write32(0x1FF82080, 0x00180182) &&
                memory.Write32(0x1FF82084, 0x1000) &&
                memory.Write32(0x1FF82088, 0x1000) &&
                memory.Write32(0x1FF8208C, 1) &&
                memory.Write32(0x1FF82090, 0x12) &&
                memory.Write32(0x1FF82094, 1) &&
                memory.Write32(0x1FF82098, 4) &&
                memory.Write32(0x1FF8209C, 0) &&
                memory.Write32(0x1FF820A0, irUserShmHandle),
            "cannot write oversized IRUSER:InitializeIrNopShared request");
    state.r[0] = irUserSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action !=
                NativeA32HostAction::Resume,
            "IRUSER:InitializeIrNopShared accepted recvBuffSize past shared memory end");
    // InitializeIrNopShared(0x1000, 0x52, 1, 0x12, 1, 4, shmHandle) -- standard ExtraHID params.
    Require(memory.Write32(0x1FF82080, 0x00180182) &&
                memory.Write32(0x1FF82084, 0x1000) &&
                memory.Write32(0x1FF82088, 0x52) &&
                memory.Write32(0x1FF8208C, 1) &&
                memory.Write32(0x1FF82090, 0x12) &&
                memory.Write32(0x1FF82094, 1) &&
                memory.Write32(0x1FF82098, 4) &&
                memory.Write32(0x1FF8209C, 0) &&
                memory.Write32(0x1FF820A0, irUserShmHandle),
            "cannot write IRUSER:InitializeIrNopShared request");
    state.r[0] = irUserSession;
    uint8_t irInitFlag = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) && response == 0x00180040 &&
                memory.Read8(0x1002300E, &irInitFlag) && irInitFlag == 1U,
            "IRUSER:InitializeIrNopShared failed");
    // RequireConnection(1 = Circle Pad Pro).
    Require(memory.Write32(0x1FF82080, 0x00060040) &&
                memory.Write32(0x1FF82084, 1),
            "cannot write IRUSER:RequireConnection request");
    state.r[0] = irUserSession;
    uint8_t irConnStatus = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                host.IrUserConnected() &&
                memory.Read8(0x10023008, &irConnStatus) && irConnStatus == 2U,
            "IRUSER:RequireConnection(1) did not connect");
    // SendIrNop: ReadCalibrationData(offset=0, size=0x10).
    const std::array<uint8_t, 6> calReq{{0x02U, 0x00U, 0x00U, 0x00U, 0x10U, 0x00U}};
    Require(memory.WriteBytes(0x10023800, calReq) &&
                memory.Write32(0x1FF82080, 0x000D0042) &&
                memory.Write32(0x1FF82084, 6) &&
                memory.Write32(0x1FF82088, (6U << 14U) | 2U) &&
                memory.Write32(0x1FF8208C, 0x10023800),
            "cannot write IRUSER:SendIrNop calibration request");
    state.r[0] = irUserSession;
    uint32_t irPktCount = 0;
    uint8_t irHdrMagic = 0;
    uint8_t irRespId = 0;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x10023018, &irPktCount) && irPktCount == 1U &&
                memory.Read8(0x10023028, &irHdrMagic) && irHdrMagic == 0xA5U &&
                memory.Read8(0x1002302B, &irRespId) && irRespId == 0x11U,
            "IRUSER calibration response packet is wrong");
    // ReleaseReceivedData(1).
    Require(memory.Write32(0x1FF82080, 0x00190040) &&
                memory.Write32(0x1FF82084, 1),
            "cannot write IRUSER:ReleaseReceivedData request");
    state.r[0] = irUserSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x10023018, &irPktCount) && irPktCount == 0U,
            "IRUSER:ReleaseReceivedData did not clear packet count");
    // SendIrNop: ConfigureHIDPolling(period=10ms).
    const std::array<uint8_t, 3> pollReq{{0x01U, 0x0AU, 0x00U}};
    Require(memory.WriteBytes(0x10023800, pollReq) &&
                memory.Write32(0x1FF82080, 0x000D0042) &&
                memory.Write32(0x1FF82084, 3) &&
                memory.Write32(0x1FF82088, (3U << 14U) | 2U) &&
                memory.Write32(0x1FF8208C, 0x10023800),
            "cannot write IRUSER:SendIrNop polling request");
    state.r[0] = irUserSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                host.IrUserPollingEnabled(),
            "IRUSER:ConfigureHIDPolling failed");
    // Advance HID with C-Stick (+154, -154) and ZL held, verify 6-byte ExtraHID packet.
    extraState.Buttons = NativeA32HidButtonMask(NativeA32HidButton::Zl);
    extraState.CStickX = 154;
    extraState.CStickY = -154;
    const auto irUserSample =
        host.AdvanceHidToCurrentTick(memory, motionState, extraState);
    uint8_t irBtnByte = 0;
    uint32_t irCstickWord = 0;
    Require(irUserSample.IrUserSamplesWritten == 1U && irUserSample.EventsSignaled &&
                memory.Read32(0x10023018, &irPktCount) && irPktCount == 1U &&
                memory.Read32(0x1002302B, &irCstickWord) &&
                (irCstickWord & 0xFFU) == 0x10U &&
                ((irCstickWord >> 8U) & 0xFFFU) == 0xFFFU &&
                ((irCstickWord >> 20U) & 0xFFFU) == 0x001U &&
                memory.Read8(0x1002302F, &irBtnByte) &&
                (irBtnByte & (1U << 5U)) == 0U && // ZL held (active-low)
                (irBtnByte & (1U << 6U)) != 0U && // ZR released
                (irBtnByte & (1U << 7U)) != 0U,   // R stays released
            "IRUSER ExtraHID C-Stick / ZL packet payload is wrong");
    // Corrupt ir_user ring indices in savestate must be rejected on restore.
    {
        auto badIrState = host.CaptureState();
        badIrState["ir_user"]["recv_end"] = 99U;
        std::string badIrErr;
        Require(!host.RestoreState(badIrState, process, &badIrErr) && !badIrErr.empty(),
                "RestoreState accepted out-of-bounds ir_user.recv_end");
    }
    // Disconnect and FinalizeIrNop cleanly shut down ir:USER.
    Require(memory.Write32(0x1FF82080, 0x00090000), "cannot write IRUSER:Disconnect");
    state.r[0] = irUserSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                !host.IrUserConnected() && !host.IrUserPollingEnabled(),
            "IRUSER:Disconnect failed");
    Require(memory.Write32(0x1FF82080, 0x00020000), "cannot write IRUSER:FinalizeIrNop");
    state.r[0] = irUserSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "IRUSER:FinalizeIrNop failed");

    Require(memory.Write32(0x1FF82080, 0x00050100) &&
                memory.Write32(0x1FF82084, 0x3A6D646E) &&
                memory.Write32(0x1FF82088, 0x00000075) &&
                memory.Write32(0x1FF8208C, 5),
            "cannot write srv:GetServiceHandle ndm:u request");
    state.r[0] = srvSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "srv:GetServiceHandle did not open ndm:u");
    uint32_t ndmSession = 0;
    Require(memory.Read32(0x1FF8208C, &ndmSession) && ndmSession != 0,
            "srv:GetServiceHandle ndm:u response has no session");
    Require(memory.Write32(0x1FF82080, 0x00080040) &&
                memory.Write32(0x1FF82084, 1),
            "cannot write NDM:SuspendScheduler request");
    state.r[0] = ndmSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00080040 && host.NdmSchedulerSuspended() &&
                host.NdmSchedulerRunsInBackground(),
            "NDM:SuspendScheduler did not preserve its native state");
    Require(memory.Write32(0x1FF82080, 0x00090000),
            "cannot write NDM:ResumeScheduler request");
    state.r[0] = ndmSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                !host.NdmSchedulerSuspended() &&
                !host.NdmSchedulerRunsInBackground(),
            "NDM:ResumeScheduler did not restore its native state");

    Require(memory.Write32(0x1FF82080, 0x00160042) &&
                memory.Write32(0x1FF82084, 0) &&
                memory.Write32(0x1FF82088, 0) &&
                memory.Write32(0x1FF8208C, 0xFFFF8001),
            "cannot write GSP:AcquireRight request");
    state.r[0] = gspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x00160040,
            "GSP:AcquireRight response is wrong");

    state.r[1] = 0;
    Require(host.HandleSvc(0x17, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "cannot create GSP interrupt event");
    const uint32_t gspInterruptEvent = state.r[1];
    Require(memory.Write32(0x1FF82080, 0x00130042) &&
                memory.Write32(0x1FF82084, 1) &&
                memory.Write32(0x1FF82088, 0) &&
                memory.Write32(0x1FF8208C, gspInterruptEvent),
            "cannot write GSP:RegisterInterruptRelayQueue request");
    state.r[0] = gspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "GSP:RegisterInterruptRelayQueue did not resume");
    uint32_t gspSharedMemory = 0;
    Require(memory.Read32(0x1FF82080, &response) &&
                response == 0x00130082 &&
                memory.Read32(0x1FF82084, &descriptor) &&
                descriptor == 0x2A07 &&
                memory.Read32(0x1FF82090, &gspSharedMemory) &&
                gspSharedMemory != 0,
            "GSP:RegisterInterruptRelayQueue response is wrong");

    Require(memory.Write32(0x1FF82080, 0x000B0040) &&
                memory.Write32(0x1FF82084, 0),
            "cannot write GSP:SetLcdForceBlack request");
    state.r[0] = gspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.Read32(0x1FF82080, &response) &&
                response == 0x000B0040 && !host.LcdForceBlack(),
            "GSP:SetLcdForceBlack did not expose native LCD state");

    state.r[0] = gspSharedMemory;
    state.r[1] = 0x10000000;
    state.r[2] = 3;
    state.r[3] = 0x10000000;
    Require(host.HandleSvc(0x1F, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                memory.IsMapped(0x10000000, 0x1000) &&
                memory.IsWritable(0x10000000, 0x1000),
            "MapMemoryBlock did not map writable GSP shared memory");
    constexpr uint32_t topFramebufferUpdate = 0x10000200;
    constexpr uint32_t topFramebufferInfo1 = topFramebufferUpdate + 0x20;
    Require(memory.Write8(topFramebufferUpdate, 1) &&
                memory.Write8(topFramebufferUpdate + 1U, 1) &&
                memory.Write32(topFramebufferInfo1, 1) &&
                memory.Write32(topFramebufferInfo1 + 4U, 0x14002000) &&
                memory.Write32(topFramebufferInfo1 + 8U, 0x14002000) &&
                memory.Write32(topFramebufferInfo1 + 12U, 720) &&
                memory.Write32(topFramebufferInfo1 + 16U, 2) &&
                memory.Write32(topFramebufferInfo1 + 20U, 1) &&
                memory.Write32(topFramebufferInfo1 + 24U, 0),
            "cannot write native GSP shared framebuffer update");
    uint8_t gspInterruptCount = 0;
    uint8_t topVBlankInterrupt = 0;
    uint8_t bottomVBlankInterrupt = 0;
    Require(host.SignalVBlank(memory) &&
                memory.Read8(0x10000001, &gspInterruptCount) &&
                memory.Read8(0x1000000C, &topVBlankInterrupt) &&
                memory.Read8(0x1000000D, &bottomVBlankInterrupt) &&
                gspInterruptCount == 2 && topVBlankInterrupt == 2 &&
                bottomVBlankInterrupt == 3 &&
                host.TopFramebuffer().has_value() &&
                host.TopFramebuffer()->AddressLeft == 0x14002000 &&
                host.TopFramebuffer()->BufferIndex == 1,
            "VBlank did not apply the framebuffer update and enter the relay queue");
    uint8_t framebufferDirty = 1;
    Require(memory.Read8(topFramebufferUpdate + 1U, &framebufferDirty) &&
                framebufferDirty == 0,
            "VBlank did not acknowledge the shared framebuffer update");
    uint8_t p3dInterrupt = 0;
    Require(host.SignalPicaInterrupt(
                memory, Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d) &&
                memory.Read8(0x1000000E, &p3dInterrupt) &&
                memory.Read8(0x10000001, &gspInterruptCount) &&
                gspInterruptCount == 3 && p3dInterrupt == 5,
            "P3D completion did not enter the native GSP relay queue");

    Require(memory.Write8(0x10000001, 0x20) &&
                memory.Write32(0x10000004, 0) &&
                memory.Write32(0x10000008, 0) &&
                host.SignalVBlank(memory),
            "cannot exercise the native PDC relay threshold");
    uint32_t missedPdc0 = 0;
    uint32_t missedPdc1 = 0;
    Require(memory.Read8(0x10000001, &gspInterruptCount) &&
                memory.Read32(0x10000004, &missedPdc0) &&
                memory.Read32(0x10000008, &missedPdc1) &&
                gspInterruptCount == 0x20 && missedPdc0 == 1 &&
                missedPdc1 == 1,
            "PDC interrupts did not use the native missed-event counters");
    Require(memory.Write8(0x10000001, 0) &&
                memory.Write8(0x10000003, 1) &&
                memory.Write32(0x10000004, 0) &&
                memory.Write32(0x10000008, 0) &&
                host.SignalVBlank(memory) &&
                memory.Read8(0x10000001, &gspInterruptCount) &&
                memory.Read32(0x10000004, &missedPdc0) &&
                memory.Read32(0x10000008, &missedPdc1) &&
                gspInterruptCount == 0 && missedPdc0 == 0 &&
                missedPdc1 == 0 && memory.Write8(0x10000003, 0) &&
                memory.Write8(0x10000001, 3),
            "GSP ignore-PDC configuration was not honored");
    // The index byte counts up in some games: bit 0 picks the entry, so 2
    // selects entry 0 (Azahar reads index & 1).
    constexpr uint32_t topFramebufferInfo0 = topFramebufferUpdate + 4U;
    Require(memory.Write8(topFramebufferUpdate, 2) &&
                memory.Write8(topFramebufferUpdate + 1U, 1) &&
                memory.Write32(topFramebufferInfo0, 0) &&
                memory.Write32(topFramebufferInfo0 + 4U, 0x14004000) &&
                memory.Write32(topFramebufferInfo0 + 8U, 0x14004000) &&
                memory.Write32(topFramebufferInfo0 + 12U, 720) &&
                memory.Write32(topFramebufferInfo0 + 16U, 2) &&
                memory.Write32(topFramebufferInfo0 + 20U, 0) &&
                memory.Write32(topFramebufferInfo0 + 24U, 0) &&
                host.SignalVBlank(memory) && host.TopFramebuffer().has_value() &&
                host.TopFramebuffer()->AddressLeft == 0x14004000 &&
                host.TopFramebuffer()->BufferIndex == 0 &&
                memory.Read8(topFramebufferUpdate + 1U, &framebufferDirty) &&
                framebufferDirty == 0 && memory.Write8(0x10000001, 3) &&
                memory.Write32(0x10000004, 0) && memory.Write32(0x10000008, 0),
            "a framebuffer update with index byte 2 did not apply entry 0");
    // active_fb: 0 writes the first address pair, any other value the second;
    // a nonzero shown_fb & 0xFF shows the second pair (Azahar). 2 and 3 are
    // not rejected: they mean pair 1, shown 1.
    Require(memory.Write8(topFramebufferUpdate, 0) &&
                memory.Write8(topFramebufferUpdate + 1U, 1) &&
                memory.Write32(topFramebufferInfo0, 2) &&
                memory.Write32(topFramebufferInfo0 + 4U, 0x14008000) &&
                memory.Write32(topFramebufferInfo0 + 8U, 0x14008000) &&
                memory.Write32(topFramebufferInfo0 + 12U, 720) &&
                memory.Write32(topFramebufferInfo0 + 16U, 2) &&
                memory.Write32(topFramebufferInfo0 + 20U, 3) &&
                memory.Write32(topFramebufferInfo0 + 24U, 0) &&
                host.SignalVBlank(memory) && host.TopFramebuffer().has_value() &&
                host.TopFramebuffer()->AddressLeft == 0x14008000 &&
                host.TopFramebuffer()->BufferIndex == 1 &&
                memory.Read8(topFramebufferUpdate + 1U, &framebufferDirty) &&
                framebufferDirty == 0 && memory.Write8(0x10000001, 3) &&
                memory.Write32(0x10000004, 0) && memory.Write32(0x10000008, 0),
            "a framebuffer update with active_fb 2 and shown_fb 3 was not applied as pair 1, shown 1");

    constexpr uint32_t dmaSource = 0x14000100;
    constexpr uint32_t dmaDestination = 0x14000200;
    constexpr std::array<uint8_t, 8> dmaSourceBytes{
        0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE};
    constexpr uint32_t gspCommandQueue = 0x10000800;
    constexpr uint32_t gspCommand = gspCommandQueue + 0x20;
    Require(memory.WriteBytes(dmaSource, dmaSourceBytes) &&
                memory.Fill(dmaDestination, dmaSourceBytes.size(), 0) &&
                memory.Write32(gspCommandQueue, 0x00000100) &&
                memory.Write32(gspCommand, 0x01000100) &&
                memory.Write32(gspCommand + 4U, dmaSource) &&
                memory.Write32(gspCommand + 8U, dmaDestination) &&
                memory.Write32(gspCommand + 12U,
                               static_cast<uint32_t>(dmaSourceBytes.size())) &&
                memory.Write32(0x1FF82080, 0x000C0000),
            "cannot prepare native GSP DMA command");
    state.r[0] = gspSession;
    Require(host.HandleSvc(0x32, state, memory, context).Action ==
                NativeA32HostAction::Resume,
            "GSP DMA command did not resume");
    // The profile counts the DMA packet in the RequestDma slot, and the
    // per-command frontend submit times add up to the total.
    {
        const auto gspProfile = host.RuntimeProfile();
        uint64_t submitById = 0;
        for (const uint64_t value : gspProfile.FrontendSubmitNanosecondsById) {
            submitById += value;
        }
        Require(gspProfile.CommandPacketsById[0] == 1U &&
                    gspProfile.CommandPacketsById[6] == 0U &&
                    NativeA32CtrRuntimeProfile::GspCommandSlot(5U) == 5U &&
                    NativeA32CtrRuntimeProfile::GspCommandSlot(6U) == 6U &&
                    NativeA32CtrRuntimeProfile::GspCommandSlot(0xFFU) == 6U &&
                    submitById == gspProfile.PicaFrontendSubmitNanoseconds,
                "GSP profile did not count the DMA packet by command id");
    }
    std::array<uint8_t, dmaSourceBytes.size()> dmaDestinationBytes{};
    uint32_t processedQueueHeader = 0;
    uint8_t dmaInterrupt = 0;
    Require(memory.ReadBytes(dmaDestination, dmaDestinationBytes) &&
                dmaDestinationBytes == dmaSourceBytes &&
                memory.Read32(gspCommandQueue, &processedQueueHeader) &&
                processedQueueHeader == 1 &&
                memory.Read8(0x1000000F, &dmaInterrupt) &&
                memory.Read8(0x10000001, &gspInterruptCount) &&
                gspInterruptCount == 4 && dmaInterrupt == 6,
            "GSP DMA did not copy memory and signal native completion");

    // Oversized or unmapped GSP DMA must fail bounds checking before any host
    // allocation instead of attempting a multi-gigabyte temporary buffer.
    {
        constexpr uint32_t hugeUnmappedSize = 0xFFFF0000U;
        Require(memory.Write32(gspCommandQueue, 0x00000100) &&
                    memory.Write32(gspCommand, 0x01000100) &&
                    memory.Write32(gspCommand + 4U, dmaSource) &&
                    memory.Write32(gspCommand + 8U, dmaDestination) &&
                    memory.Write32(gspCommand + 12U, hugeUnmappedSize) &&
                    memory.Write32(0x1FF82080, 0x000C0000),
                "cannot prepare oversized GSP DMA command");
        state.r[0] = gspSession;
        const auto hugeDmaResult = host.HandleSvc(0x32, state, memory, context);
        uint8_t interruptCountAfterReject = 0;
        Require(hugeDmaResult.Action == NativeA32HostAction::Fault &&
                    memory.Read8(0x10000001, &interruptCountAfterReject) &&
                    interruptCountAfterReject == gspInterruptCount,
                "oversized unmapped GSP DMA was not cleanly rejected");
    }
    // Zero-length GSP DMA must still succeed and advance the queue.
    {
        Require(memory.Write32(gspCommandQueue, 0x00000100) &&
                    memory.Write32(gspCommand, 0x01000100) &&
                    memory.Write32(gspCommand + 4U, 0U) &&
                    memory.Write32(gspCommand + 8U, 0U) &&
                    memory.Write32(gspCommand + 12U, 0U) &&
                    memory.Write32(0x1FF82080, 0x000C0000),
                "cannot prepare zero-length GSP DMA command");
        state.r[0] = gspSession;
        Require(host.HandleSvc(0x32, state, memory, context).Action ==
                    NativeA32HostAction::Resume,
                "zero-length GSP DMA did not resume");
        uint8_t interruptCountAfterZero = 0;
        Require(memory.Read8(0x10000001, &interruptCountAfterZero) &&
                    interruptCountAfterZero == gspInterruptCount + 1U,
                "zero-length GSP DMA did not queue completion interrupt");
        // Restore gspInterruptCount to match subsequent assertions.
        Require(memory.Write8(0x10000001, gspInterruptCount),
                "cannot restore GSP interrupt count after zero-length DMA test");
    }
    // Large (> 4 KiB) disjoint FCRAM <-> VRAM RequestDma zero-copy fast path
    // must transfer bytes accurately in both directions and advance generation.
    {
        constexpr uint32_t kLargeDmaSize = 8192U;
        constexpr uint32_t kFcramSrc = 0x14080000U;
        constexpr uint32_t kFcramDst = 0x14082000U;
        constexpr uint32_t kVramBuf = 0x1F000000U;
        if (!memory.IsMapped(kFcramSrc, kLargeDmaSize * 2U)) {
            Require(memory.MapRegion({"fcram_dma_test", kFcramSrc, kLargeDmaSize * 2U, true, false}),
                    "cannot map test FCRAM region for large GSP DMA");
        }
        if (!memory.IsMapped(kVramBuf, kLargeDmaSize)) {
            Require(memory.MapRegion({"vram_dma_test", kVramBuf, kLargeDmaSize, true, false}),
                    "cannot map test VRAM region for large GSP DMA");
        }
        std::vector<uint8_t> pattern(kLargeDmaSize);
        for (size_t i = 0; i < pattern.size(); ++i) {
            pattern[i] = static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
        }
        std::vector<uint8_t> roundTrip(kLargeDmaSize, 0U);
        const auto runLargeDma = [&](uint32_t src, uint32_t dst) {
            Require(memory.Write32(gspCommandQueue, 0x00000100) &&
                        memory.Write32(gspCommand, 0x01000100) &&
                        memory.Write32(gspCommand + 4U, src) &&
                        memory.Write32(gspCommand + 8U, dst) &&
                        memory.Write32(gspCommand + 12U, kLargeDmaSize) &&
                        memory.Write32(0x1FF82080, 0x000C0000),
                    "cannot prepare large FCRAM<->VRAM GSP DMA command");
            state.r[0] = gspSession;
            Require(host.HandleSvc(0x32, state, memory, context).Action ==
                        NativeA32HostAction::Resume,
                    "large FCRAM<->VRAM GSP DMA did not resume");
        };
        Require(memory.WriteBytes(kFcramSrc, pattern) &&
                    memory.Fill(kVramBuf, kLargeDmaSize, 0U) &&
                    memory.Fill(kFcramDst, kLargeDmaSize, 0U),
                "cannot seed large GSP DMA buffers");
        const auto genBeforeVram = memory.RangeWriteGeneration(kVramBuf, kLargeDmaSize);
        runLargeDma(kFcramSrc, kVramBuf);
        const auto genAfterVram = memory.RangeWriteGeneration(kVramBuf, kLargeDmaSize);
        runLargeDma(kVramBuf, kFcramDst);
        Require(genBeforeVram.has_value() && genAfterVram.has_value() &&
                    *genAfterVram != *genBeforeVram &&
                    memory.ReadBytes(kFcramDst, roundTrip) &&
                    roundTrip == pattern,
                "large FCRAM<->VRAM zero-copy GSP DMA corrupted data or missed range stamp");
        Require(memory.Write8(0x10000001, gspInterruptCount),
                "cannot restore GSP interrupt count after large FCRAM<->VRAM DMA test");
    }

    // GX worker (sm3dl_native_pica_gx_worker.h), host side. A memory fill is
    // queued; its guest memory is written at once, in the guest's order; its
    // interrupt comes when the game thread takes the finished request.
    {
        Require(picaAsync.Jobs.empty() && picaAsync.Finished.empty(),
                "a request reached the worker while it refused requests");
        constexpr uint32_t fillStart = 0x14000300;   // linear heap; the packet names guest addresses
        constexpr uint32_t fillBytes = 0x40;
        constexpr uint32_t fillValue = 0xA1B2C3D4U;
        const auto sendFill = [&] {
            Require(memory.Fill(fillStart, fillBytes, 0) &&
                        memory.Write32(gspCommandQueue, 0x00000100) &&
                        memory.Write32(gspCommand, 0x00000002) &&
                        memory.Write32(gspCommand + 4U, fillStart) &&
                        memory.Write32(gspCommand + 8U, fillValue) &&
                        memory.Write32(gspCommand + 12U, fillStart + fillBytes) &&
                        memory.Write32(gspCommand + 16U, 0) &&
                        memory.Write32(gspCommand + 20U, 0) &&
                        memory.Write32(gspCommand + 24U, 0) &&
                        memory.Write32(gspCommand + 28U, 0x00000201) &&
                        memory.Write32(0x1FF82080, 0x000C0000),
                    "cannot prepare a GSP memory fill command");
            state.r[0] = gspSession;
            Require(host.HandleSvc(0x32, state, memory, context).Action == NativeA32HostAction::Resume,
                    "GSP memory fill command did not resume");
        };
        const auto filled = [&] {
            uint32_t first = 0;
            uint32_t last = 0;
            return memory.Read32(fillStart, &first) && memory.Read32(fillStart + fillBytes - 4U, &last) &&
                   first == fillValue && last == fillValue;
        };
        uint8_t countBefore = 0;
        Require(memory.Read8(0x10000001, &countBefore), "cannot read the GSP interrupt count");

        picaAsync.Accept = true;
        sendFill();
        uint8_t countAfter = 0;
        Require(picaAsync.Jobs.size() == 1U &&
                    (picaAsync.Jobs[0].Packet.Control & 0xFFU) == 2U &&
                    picaAsync.Jobs[0].Packet.Parameters[1] == fillValue && picaAsync.Jobs[0].CpuFillDone,
                "the memory fill was not queued for the worker");
        Require(filled(), "a queued memory fill did not write guest memory at once");
        Require(memory.Read8(0x10000001, &countAfter) && countAfter == countBefore,
                "a queued memory fill raised its interrupt before the worker ran it");
        Require(host.DeliverFinishedPicaJobs(memory) == 0U, "a request was delivered before the worker finished it");

        // The worker finishes it; the guest writes the range meanwhile. The
        // delivery raises PSC0 and does not write the fill a second time.
        Require(memory.Write32(fillStart, 0x11111111U), "cannot write the filled range");
        picaAsync.FinishOldest();
        uint8_t pscInterrupt = 0xFF;
        uint32_t firstWord = 0;
        Require(host.DeliverFinishedPicaJobs(memory) == 1U &&
                    memory.Read8(0x10000001, &countAfter) && countAfter == countBefore + 1U &&
                    memory.Read8(0x1000000CU + countBefore, &pscInterrupt) && pscInterrupt == 0U,
                "the finished memory fill did not raise PSC0");
        Require(memory.Read32(fillStart, &firstWord) && firstWord == 0x11111111U,
                "the delivery wrote the memory fill again");
        Require(host.DeliverFinishedPicaJobs(memory) == 0U, "a finished request was delivered twice");

        // A fill the queue defers to the GPU raises nothing here (its
        // interrupt comes with the queue's completion).
        sendFill();
        picaAsync.FinishOldest(true);
        Require(host.DeliverFinishedPicaJobs(memory) == 1U &&
                    memory.Read8(0x10000001, &countAfter) && countAfter == countBefore + 1U,
                "a fill deferred to the GPU raised an interrupt at delivery");

        // A kind that stays with the game thread (DMA) waits for the worker
        // and takes what it finished first.
        sendFill();
        picaAsync.FinishOldest();
        const unsigned waitsBefore = picaAsync.WaitIdleCalls;
        Require(memory.Write32(gspCommandQueue, 0x00000100) && memory.Write32(gspCommand, 0x01000100) &&
                    memory.Write32(gspCommand + 4U, dmaSource) && memory.Write32(gspCommand + 8U, dmaDestination) &&
                    memory.Write32(gspCommand + 12U, static_cast<uint32_t>(dmaSourceBytes.size())) &&
                    memory.Write32(0x1FF82080, 0x000C0000),
                "cannot prepare a GSP DMA command");
        state.r[0] = gspSession;
        Require(host.HandleSvc(0x32, state, memory, context).Action == NativeA32HostAction::Resume,
                "GSP DMA command did not resume");
        Require(picaAsync.WaitIdleCalls > waitsBefore && picaAsync.Finished.empty() && picaAsync.Jobs.empty(),
                "a synchronous request did not wait for the worker and take its results");
        Require(memory.Read8(0x10000001, &countAfter) && countAfter == countBefore + 3U,
                "the fill's and the DMA's interrupts were not both raised");

        // Refusing again: the fill is handled inside the call.
        picaAsync.Accept = false;
        sendFill();
        Require(picaAsync.Jobs.empty() && filled() && memory.Read8(0x10000001, &countAfter) &&
                    countAfter == countBefore + 4U,
                "a memory fill was not handled synchronously while the worker refuses requests");
        // Leave the relay queue as the rest of this test expects it.
        Require(memory.Write8(0x10000001, countBefore), "cannot restore the GSP interrupt count");
    }

    const uint64_t ticksBeforeClockAdvance = host.SystemTicks();
    constexpr uint64_t clockAdvance = 0x123456789ABCDEF0ULL;
    const uint64_t expectedSystemTicks = ticksBeforeClockAdvance + clockAdvance;
    host.AdvanceSystemTicks(clockAdvance);
    Require(host.HandleSvc(0x28, state, memory, context).Action ==
                NativeA32HostAction::Resume &&
                state.r[0] == static_cast<uint32_t>(expectedSystemTicks) &&
                state.r[1] ==
                    static_cast<uint32_t>(expectedSystemTicks >> 32U) &&
                host.SystemTicks() == expectedSystemTicks,
            "GetSystemTick did not expose the host-controlled CTR clock");

    const uint64_t ticksBeforeSleep = host.SystemTicks();
    state.r[0] = 100000;
    state.r[1] = 0;
    constexpr uint64_t sleepTicks = 26812;
    Require(host.HandleSvc(0x0A, state, memory, context).Action ==
                    NativeA32HostAction::Wait &&
                host.SystemTicks() == ticksBeforeSleep &&
                host.NextSleepWakeTick() == ticksBeforeSleep + sleepTicks &&
                host.PendingSleepCount() == 1,
            "SleepThread did not schedule an independent CTR timer");
    host.AdvanceSystemTicks(sleepTicks - 1U);
    Require(host.PendingSleepCount() == 1 &&
                host.NextSleepWakeTick() == ticksBeforeSleep + sleepTicks,
            "SleepThread woke before its CTR timer deadline");
    host.AdvanceSystemTicks(1U);
    Require(host.PendingSleepCount() == 0 &&
                !host.NextSleepWakeTick().has_value() &&
                host.SystemTicks() == ticksBeforeSleep + sleepTicks,
            "SleepThread timer did not expire at its CTR deadline");
    state.r[0] = 0;
    state.r[1] = 0;
    Require(host.HandleSvc(0x0A, state, memory, context).Action ==
                    NativeA32HostAction::Resume &&
                host.SystemTicks() == ticksBeforeSleep + sleepTicks,
            "zero-duration SleepThread changed the CTR clock");

    const uint64_t ticksBeforeSynchronousSleep = host.SystemTicks();
    state.r[0] = 100000;
    state.r[1] = 0;
    const auto synchronousSleep =
        host.HandleSvc(0x0A, state, memory, context);
    error.clear();
    Require(
        synchronousSleep.Action == NativeA32HostAction::Wait &&
            host.CompleteSynchronousWait(
                0x0A, synchronousSleep, state, memory, context, &error) &&
            error.empty() &&
            host.SystemTicks() ==
                ticksBeforeSynchronousSleep + sleepTicks &&
            host.PendingSleepCount() == 0U,
        "finite synchronous SleepThread did not advance to its deadline");

    const uint64_t ticksBeforeInfiniteSleep = host.SystemTicks();
    state.r[0] = 0xFFFFFFFFU;
    state.r[1] = 0xFFFFFFFFU;
    const auto infiniteSleep =
        host.HandleSvc(0x0A, state, memory, context);
    error.clear();
    Require(
        infiniteSleep.Action == NativeA32HostAction::Wait &&
            !host.CompleteSynchronousWait(
                0x0A, infiniteSleep, state, memory, context, &error) &&
            !error.empty() &&
            host.SystemTicks() == ticksBeforeInfiniteSleep &&
            host.PendingSleepCount() == 0U,
        "infinite synchronous SleepThread did not remain scheduler-owned");

    const uint64_t savedSystemTicks = host.SystemTicks();
    const auto savedTopFramebuffer = host.TopFramebuffer();
    const auto hostStateBytes =
        nlohmann::json::to_msgpack(host.CaptureState());
    host.AdvanceSystemTicks(777U);
    Require(host.RestoreState(
                nlohmann::json::from_msgpack(hostStateBytes), process,
                &error) &&
                host.SystemTicks() == savedSystemTicks &&
                host.TopFramebuffer().has_value() ==
                    savedTopFramebuffer.has_value() &&
                (!savedTopFramebuffer.has_value() ||
                 host.TopFramebuffer()->AddressLeft ==
                     savedTopFramebuffer->AddressLeft),
            "CTR host state did not survive binary round-trip");
    Require(host.CaptureState().at("y2r") ==
                nlohmann::json::from_msgpack(hostStateBytes).at("y2r"),
            "Y2R configuration did not survive binary round-trip");

    auto crossPlatformHostState = host.CaptureState();
    bool foundRomFsObject = false;
    for (auto& object : crossPlatformHostState["kernel_objects"]) {
        if (object.at("type").get<std::string>() ==
            "client_session:file:romfs") {
            object["file_path"] =
                R"(Z:\foreign-host\extracted-game\romfs.bin)";
            foundRomFsObject = true;
        }
    }
    error.clear();
    Require(foundRomFsObject &&
                host.RestoreState(crossPlatformHostState, process, &error),
            "CTR host state did not safely rebind a foreign RomFS path");
    bool reboundRomFsObject = false;
    const auto reboundHostState = host.CaptureState();
    for (const auto& object : reboundHostState["kernel_objects"]) {
        if (object.at("type").get<std::string>() ==
            "client_session:file:romfs") {
            reboundRomFsObject =
                object.at("file_path").get<std::string>() ==
                romFsPath.string();
        }
    }
    Require(reboundRomFsObject,
            "restored RomFS object retained its foreign host path");

    auto incompatibleHostState = host.CaptureState();
    bool foundSaveDataObject = false;
    for (auto& object : incompatibleHostState["kernel_objects"]) {
        if (object.at("type").get<std::string>() ==
            "client_session:file:savedata") {
            object["file_path"] =
                (std::filesystem::temp_directory_path() /
                 "sm3dl_native_a32_ctr_host_outside_savedata.dat")
                    .string();
            foundSaveDataObject = true;
            break;
        }
    }
    error.clear();
    Require(foundSaveDataObject &&
                !host.RestoreState(incompatibleHostState, process, &error) &&
                !error.empty(),
            "RomFS path rebinding weakened SaveData path confinement");

    NativeA32DspHle dspHle({});
    const auto dspStateBytes =
        nlohmann::json::to_msgpack(dspHle.CaptureState());
    Require(dspHle.RestoreState(
                nlohmann::json::from_msgpack(dspStateBytes), &error),
            "DSP HLE state did not survive binary round-trip");
    auto incompatibleDspState =
        nlohmann::json::from_msgpack(dspStateBytes);
    incompatibleDspState["sources"][0]["source_id"] = 1;
    Require(!dspHle.RestoreState(incompatibleDspState, &error),
            "DSP HLE state accepted an incompatible source identity");

    std::error_code removeError;
    std::filesystem::remove(romFsPath, removeError);
    std::filesystem::remove_all(saveDataPath, removeError);
    std::filesystem::remove_all(saveDataPath.string() + "-backups", removeError);

    // OpenProcess (0x33) + ControlProcessMemory (0x70) protect path used by
    // Luma3DS/Magikoopa code patches.
    {
        NativeA32CtrHostServices procHost(MakeConfig());
        const sm3dl::recomp::a32::Registry procRegistry{};
        NativeA32Process procProcess(procRegistry, procHost);
        MakeGuestThreads(procProcess);
        GuestThreads procGuest{procHost, procProcess};
        constexpr uint32_t kPatchAddr = 0x007CF000U;
        constexpr uint32_t kPatchSize = 0x00004000U;
        std::vector<uint8_t> patchBytes(kPatchSize, 0U);
        Require(procProcess.Memory().MapRegion(
                    {"patch_data", kPatchAddr, kPatchSize, true, false, patchBytes}),
                "cannot map patch data region for ControlProcessMemory test");

        // GetProcessId(CUR_PROCESS) -> OpenProcess(pid) -> ControlProcessMemory(RWX) -> QueryMemory -> CloseHandle.
        procGuest.State(0).r[1] = 0xFFFF8001U;
        Require(procGuest.Svc(0, 0x35) == NativeA32HostAction::Resume &&
                    procGuest.State(0).r[0] == 0U && procGuest.State(0).r[1] != 0U,
                "GetProcessId(CUR_PROCESS) failed");
        const uint32_t pid = procGuest.State(0).r[1];

        procGuest.State(0).r[1] = pid + 1U;
        Require(procGuest.Svc(0, 0x33) == NativeA32HostAction::Resume &&
                    procGuest.State(0).r[0] != 0U && procGuest.State(0).r[1] == 0U,
                "OpenProcess accepted an unknown pid");

        procGuest.State(0).r[1] = pid;
        Require(procGuest.Svc(0, 0x33) == NativeA32HostAction::Resume &&
                    procGuest.State(0).r[0] == 0U && procGuest.State(0).r[1] != 0U,
                "OpenProcess(self) failed");
        const uint32_t procHandle = procGuest.State(0).r[1];

        procGuest.State(0).r[1] = procHandle;
        Require(procGuest.Svc(0, 0x35) == NativeA32HostAction::Resume &&
                    procGuest.State(0).r[0] == 0U && procGuest.State(0).r[1] == pid,
                "GetProcessId(opened process handle) failed");

        auto callControlProcMem = [&](uint32_t handle, uint32_t addr, uint32_t sz,
                                      uint32_t op, uint32_t perm) {
            auto& s = procGuest.State(0);
            s.r[0] = handle;
            s.r[1] = addr;
            s.r[2] = 0U;
            s.r[3] = sz;
            s.r[4] = op;
            s.r[5] = perm;
            Require(procGuest.Svc(0, 0x70) == NativeA32HostAction::Resume,
                    "ControlProcessMemory did not resume");
            return s.r[0];
        };
        Require(callControlProcMem(0x12345678U, kPatchAddr, kPatchSize, 6U, 7U) != 0U,
                "ControlProcessMemory accepted invalid process handle");
        Require(callControlProcMem(procHandle, kPatchAddr + 4U, kPatchSize, 6U, 7U) != 0U,
                "ControlProcessMemory accepted misaligned address");
        Require(callControlProcMem(procHandle, kPatchAddr, kPatchSize, 6U, 0x10U) != 0U,
                "ControlProcessMemory accepted invalid permission bits");
        Require(callControlProcMem(procHandle, kPatchAddr, kPatchSize, 6U, 7U) == 0U,
                "ControlProcessMemory(MEMOP_PROT, RWX) failed");

        // Verify QueryMemory now reports RWX (7) for the protected region.
        procGuest.State(0).r[2] = kPatchAddr;
        Require(procGuest.Svc(0, 0x02) == NativeA32HostAction::Resume &&
                    procGuest.State(0).r[0] == 0U && procGuest.State(0).r[3] == 7U,
                "QueryMemory did not report updated RWX permissions");

        procGuest.State(0).r[0] = procHandle;
        Require(procGuest.Svc(0, 0x23) == NativeA32HostAction::Resume &&
                    procGuest.State(0).r[0] == 0U,
                "CloseHandle(process) failed");

        // OutputDebugString (SVC 0x3D) accepts valid, zero-length, and unmapped pointers cleanly.
        constexpr uint32_t kMsgAddr = kPatchAddr + 0x100U;
        const std::array<uint8_t, 5U> kMsg = {'o', 'k', ' ', 'o', 'k'};
        Require(procProcess.Memory().WriteBytes(kMsgAddr, kMsg), "WriteBytes(debug msg) failed");
        procGuest.State(0).r[0] = kMsgAddr;
        procGuest.State(0).r[1] = static_cast<uint32_t>(kMsg.size());
        Require(procGuest.Svc(0, 0x3D) == NativeA32HostAction::Resume &&
                    procGuest.State(0).r[0] == 0U,
                "OutputDebugString(valid) failed");
        procGuest.State(0).r[0] = 0U;
        procGuest.State(0).r[1] = 0U;
        Require(procGuest.Svc(0, 0x3D) == NativeA32HostAction::Resume &&
                    procGuest.State(0).r[0] == 0U,
                "OutputDebugString(empty) failed");
        procGuest.State(0).r[0] = 0xDEADBEEFU;
        procGuest.State(0).r[1] = 16U;
        Require(procGuest.Svc(0, 0x3D) == NativeA32HostAction::Resume &&
                    procGuest.State(0).r[0] == 0U,
                "OutputDebugString(unmapped) failed");
    }

    // Boot RomFS warm unstarving policy (Title/File Select fast mode + demand-only deferral).
    {
        const auto cold = NativeA32CtrHostServices::ResolveBootRomFsWarmPolicy(30U, 10U, false);
        Require(cold.Defer && !cold.FastMode, "cold boot < 60 frames defers RomFS warm");
        const auto demandHd = NativeA32CtrHostServices::ResolveBootRomFsWarmPolicy(200U, 20U, true);
        Require(demandHd.Defer && !demandHd.FastMode, "active foreground demand HD load defers RomFS warm");
        const auto titleFast = NativeA32CtrHostServices::ResolveBootRomFsWarmPolicy(200U, 30U, false);
        Require(!titleFast.Defer && titleFast.FastMode, "Title/File Select unstarves RomFS warm in fast mode");
        const auto menuFast = NativeA32CtrHostServices::ResolveBootRomFsWarmPolicy(1500U, 40U, false);
        Require(!menuFast.Defer && menuFast.FastMode, "low-draw menu (<= 48 draws) uses RomFS warm fast mode");
        const auto gameplayPaced = NativeA32CtrHostServices::ResolveBootRomFsWarmPolicy(1500U, 120U, false);
        Require(!gameplayPaced.Defer && !gameplayPaced.FastMode,
                "active 3D gameplay (>= 900 frames and > 48 draws) runs normal paced RomFS warm");
    }

    // Wave B #2: direct-view DSP HLE bit-exact equivalence, CoW rollback safety, and microbenchmark.
    {
        using AudioCore::HLE::DspConfiguration;
        using AudioCore::HLE::IntermediateMixSamples;
        using AudioCore::HLE::SharedMemory;
        using AudioCore::HLE::SourceConfiguration;
        using SourceConfig = SourceConfiguration::Configuration;

        constexpr uint32_t kDspRamBase = 0x1FF00000U;
        constexpr size_t kDspRamBytes = 0x80000U;
        constexpr uint32_t kRegion0Addr = 0x1FF50000U;
        constexpr uint32_t kRegion1Addr = 0x1FF70000U;
        constexpr uint32_t kSamplePhysBase = 0x20000000U;
        constexpr uint32_t kSampleVirtBase = 0x14000000U;
        constexpr size_t kSampleBytes = 0x100000U;
        constexpr std::array<int16_t, 16> kTestAdpcmCoeffs = {
            0, 0, 2048, 0, 0, 2048, 1024, 1024,
            3900, -1950, 3584, -1536, 2048, -1024, 3000, -1200};

        std::mt19937 rng(0x5A3D1234U);
        std::vector<uint8_t> initDspRam(kDspRamBytes);
        for (auto& b : initDspRam) b = static_cast<uint8_t>(rng());
        auto initRegion = [&](uint32_t regionAddr) {
            SharedMemory sh{};
            std::memcpy(&sh, initDspRam.data() + (regionAddr - kDspRamBase), sizeof(sh));
            std::memset(&sh.source_configurations, 0, sizeof(sh.source_configurations));
            std::memset(&sh.dsp_configuration, 0, sizeof(sh.dsp_configuration));
            for (auto& cfg : sh.source_configurations.config) {
                cfg.format.Assign(SourceConfig::Format::PCM16);
                cfg.mono_or_stereo.Assign(SourceConfig::MonoOrStereo::Mono);
            }
            sh.frame_counter = 0U;
            std::memcpy(initDspRam.data() + (regionAddr - kDspRamBase), &sh, sizeof(sh));
        };
        initRegion(kRegion0Addr);
        initRegion(kRegion1Addr);

        std::vector<uint8_t> initSamples(kSampleBytes);
        for (size_t i = 0; i < kSampleBytes / 4U; i += 2U) {
            const int16_t sample = static_cast<int16_t>(
                ((static_cast<int32_t>(i * 37U) & 0x7FFF) - 16384) / 2);
            std::memcpy(initSamples.data() + i, &sample, sizeof(sample));
        }
        for (size_t i = kSampleBytes / 4U; i < kSampleBytes / 2U; ++i) {
            initSamples[i] = static_cast<uint8_t>((i * 19U) & 0xFFU);
        }
        for (size_t frame = 0; frame * 8U < kSampleBytes / 2U; ++frame) {
            const size_t base = kSampleBytes / 2U + frame * 8U;
            const uint8_t pred = static_cast<uint8_t>(frame & 7U);
            const uint8_t shift = static_cast<uint8_t>(frame % 9U);
            initSamples[base] = static_cast<uint8_t>((pred << 4U) | shift);
            for (size_t j = 1U; j < 8U; ++j) {
                initSamples[base + j] = static_cast<uint8_t>(rng());
            }
        }

        const std::vector<NativeA32DspPhysicalRegion> physRegions{
            {kSamplePhysBase, kSampleVirtBase, kSampleBytes}};

        auto makeMemory = [&]() {
            NativeA32Memory mem;
            std::string mapErr;
            Require(mem.MapRegion({"ctr_dsp_ram", kDspRamBase, kDspRamBytes, true, false,
                                   initDspRam},
                                  &mapErr),
                    "map ctr_dsp_ram for DSP fast-path test");
            Require(mem.MapRegion({"linear_heap", kSampleVirtBase, kSampleBytes, true, false,
                                   initSamples},
                                  &mapErr),
                    "map linear_heap for DSP fast-path test");
            return mem;
        };

        auto makeGenericAccess = [&](NativeA32Memory& mem) {
            NativeDspMemoryAccess access;
            access.Read = [&mem](uint32_t addr, std::span<uint8_t> out) {
                return mem.ReadBytes(addr, out);
            };
            access.Write = [&mem](uint32_t addr, std::span<const uint8_t> in) {
                return mem.WriteBytes(addr, in);
            };
            access.ResolvePhysical = [&mem, &physRegions](uint32_t physAddr, size_t size) {
                for (const auto& r : physRegions) {
                    if (physAddr < r.PhysicalAddress) continue;
                    const uint64_t offset = physAddr - r.PhysicalAddress;
                    if (offset < r.Size && size <= r.Size - offset) {
                        return mem.SynchronousReadView(
                                      r.VirtualAddress + static_cast<uint32_t>(offset), size)
                            .data();
                    }
                }
                return static_cast<const uint8_t*>(nullptr);
            };
            return access;
        };

        auto applyGuestFrame = [&](NativeA32Memory& mem, uint32_t frameIdx, uint16_t frameCounter,
                                   uint32_t seedSalt) {
            const uint32_t regionAddr = (frameIdx & 1U) == 0U ? kRegion0Addr : kRegion1Addr;
            SharedMemory sh{};
            Require(mem.ReadBytes(
                        regionAddr,
                        std::span<uint8_t>(reinterpret_cast<uint8_t*>(&sh), sizeof(sh))),
                    "read DSP region for guest frame update");
            sh.frame_counter = frameCounter;

            auto& dsp = sh.dsp_configuration;
            if (frameIdx == 0U) {
                dsp.master_volume = 1.0f;
                dsp.master_volume_dirty.Assign(1);
                dsp.aux_return_volume[0] = 0.55f;
                dsp.aux_return_volume_0_dirty.Assign(1);
                dsp.aux_return_volume[1] = 0.35f;
                dsp.aux_return_volume_1_dirty.Assign(1);
                dsp.aux_bus_enable[0] = 1U;
                dsp.aux_bus_enable_0_dirty.Assign(1);
                dsp.aux_bus_enable[1] = 0U;
                dsp.aux_bus_enable_1_dirty.Assign(1);
                dsp.output_format = DspConfiguration::OutputFormat::Stereo;
                dsp.output_format_dirty.Assign(1);

                for (size_t v = 0U; v < 12U; ++v) {
                    auto& cfg = sh.source_configurations.config[v];
                    cfg.enable = 1U;
                    cfg.enable_dirty.Assign(1);
                    cfg.rate_multiplier = (v == 0U) ? 1.0f : (0.55f + 0.09f * static_cast<float>(v));
                    cfg.rate_multiplier_dirty.Assign(1);
                    cfg.interpolation_mode = (v % 3U == 0U)
                                                 ? SourceConfig::InterpolationMode::Polyphase
                                                 : (v % 3U == 1U)
                                                       ? SourceConfig::InterpolationMode::Linear
                                                       : SourceConfig::InterpolationMode::None;
                    cfg.interpolation_dirty.Assign(1);
                    const auto fmt = (v == 0U || v == 10U)
                                         ? SourceConfig::Format::PCM16
                                         : (v == 11U) ? SourceConfig::Format::PCM8
                                                      : SourceConfig::Format::ADPCM;
                    cfg.format.Assign(fmt);
                    cfg.format_dirty.Assign(1);
                    cfg.mono_or_stereo.Assign((v == 0U) ? SourceConfig::MonoOrStereo::Stereo
                                                        : SourceConfig::MonoOrStereo::Mono);
                    cfg.mono_or_stereo_dirty.Assign(1);
                    for (size_t c = 0U; c < 4U; ++c) {
                        cfg.gain[0][c] = 0.25f + 0.02f * static_cast<float>(v);
                        cfg.gain[1][c] = (v % 2U == 0U) ? 0.15f : 0.0f;
                        cfg.gain[2][c] = (v % 3U == 0U) ? 0.10f : 0.0f;
                    }
                    cfg.gain_0_dirty.Assign(1);
                    cfg.gain_1_dirty.Assign(1);
                    cfg.gain_2_dirty.Assign(1);
                    if (fmt == SourceConfig::Format::ADPCM) {
                        for (size_t k = 0U; k < 16U; ++k) {
                            sh.adpcm_coefficients.coeff[v][k] = kTestAdpcmCoeffs[k];
                        }
                        cfg.adpcm_coefficients_dirty.Assign(1);
                    }
                    if (v % 4U == 1U) {
                        cfg.simple_filter_enabled.Assign(1);
                        cfg.biquad_filter_enabled.Assign(v == 5U ? 1 : 0);
                        cfg.filters_enabled_dirty.Assign(1);
                        cfg.simple_filter.b0 = 20000;
                        cfg.simple_filter.a1 = 12000;
                        cfg.simple_filter_dirty.Assign(1);
                        cfg.biquad_filter.b0 = 9000;
                        cfg.biquad_filter.b1 = 4000;
                        cfg.biquad_filter.b2 = 2000;
                        cfg.biquad_filter.a1 = 3000;
                        cfg.biquad_filter.a2 = -1000;
                        cfg.biquad_filter_dirty.Assign(1);
                    }
                    if (v == 0U) {
                        cfg.buffers[0].physical_address = kSamplePhysBase;
                        cfg.buffers[0].length = 4096U;
                        cfg.buffers[0].is_looping = 0U;
                        cfg.buffers[0].buffer_id = 1U;
                        cfg.buffers[1].physical_address = kSamplePhysBase + 16384U;
                        cfg.buffers[1].length = 4096U;
                        cfg.buffers[1].is_looping = 1U;
                        cfg.buffers[1].buffer_id = 2U;
                        cfg.buffers_dirty = 0x3U;
                        cfg.buffer_queue_dirty.Assign(1);
                    } else {
                        const uint32_t offset =
                            (fmt == SourceConfig::Format::PCM16)
                                ? static_cast<uint32_t>(v * 4096U)
                                : (fmt == SourceConfig::Format::PCM8)
                                      ? static_cast<uint32_t>(kSampleBytes / 4U + v * 2048U)
                                      : static_cast<uint32_t>(kSampleBytes / 2U + v * 4096U);
                        cfg.physical_address = kSamplePhysBase + offset;
                        cfg.length = 2800U + static_cast<uint32_t>(v * 256U);
                        cfg.is_looping.Assign(v < 8U ? 1 : 0);
                        cfg.adpcm_dirty.Assign(1);
                        cfg.buffer_id = static_cast<uint16_t>(10U + v);
                        cfg.embedded_buffer_dirty.Assign(1);
                    }
                }
            } else {
                if (frameIdx == 80U) {
                    dsp.aux_bus_enable[1] = 1U;
                    dsp.aux_bus_enable_1_dirty.Assign(1);
                } else if (frameIdx == 160U) {
                    dsp.aux_bus_enable[0] = 0U;
                    dsp.aux_bus_enable_0_dirty.Assign(1);
                    dsp.aux_bus_enable[1] = 0U;
                    dsp.aux_bus_enable_1_dirty.Assign(1);
                }
                if (frameIdx % 12U == 0U) {
                    const size_t sfxVoice = 8U + ((frameIdx / 12U) % 4U);
                    auto& cfg = sh.source_configurations.config[sfxVoice];
                    cfg.enable = 1U;
                    cfg.enable_dirty.Assign(1);
                    cfg.physical_address =
                        kSamplePhysBase +
                        static_cast<uint32_t>(kSampleBytes / 2U +
                                              ((frameIdx * 64U + seedSalt) & 0x3FFF8U));
                    cfg.length = 1200U;
                    cfg.is_looping.Assign(0);
                    cfg.adpcm_dirty.Assign(1);
                    cfg.buffer_id = static_cast<uint16_t>(100U + frameIdx);
                    cfg.embedded_buffer_dirty.Assign(1);
                    for (size_t k = 0U; k < 16U; ++k) {
                        sh.adpcm_coefficients.coeff[sfxVoice][k] =
                            static_cast<int16_t>(kTestAdpcmCoeffs[k] +
                                                 static_cast<int16_t>((frameIdx + k) & 7U));
                    }
                    cfg.adpcm_coefficients_dirty.Assign(1);
                }
                if (frameIdx == 40U) {
                    // Briefly activate idle voice 15, then disable on frame 46.
                    auto& cfg = sh.source_configurations.config[15];
                    cfg.enable = 1U;
                    cfg.enable_dirty.Assign(1);
                    cfg.format.Assign(SourceConfig::Format::PCM16);
                    cfg.format_dirty.Assign(1);
                    cfg.mono_or_stereo.Assign(SourceConfig::MonoOrStereo::Mono);
                    cfg.mono_or_stereo_dirty.Assign(1);
                    cfg.gain[0][0] = 0.4f;
                    cfg.gain[0][1] = 0.4f;
                    cfg.gain_0_dirty.Assign(1);
                    cfg.rate_multiplier = 1.0f;
                    cfg.rate_multiplier_dirty.Assign(1);
                    cfg.physical_address = kSamplePhysBase + 2048U;
                    cfg.length = 2048U;
                    cfg.is_looping.Assign(0);
                    cfg.buffer_id = 300U;
                    cfg.embedded_buffer_dirty.Assign(1);
                } else if (frameIdx == 46U) {
                    auto& cfg = sh.source_configurations.config[15];
                    cfg.enable = 0U;
                    cfg.enable_dirty.Assign(1);
                } else if (frameIdx == 100U) {
                    auto& cfg = sh.source_configurations.config[9];
                    cfg.reset_flag.Assign(1);
                }
            }

            // Simulate ARM11 aux processing in place.
            for (size_t ch = 0U; ch < 4U; ++ch) {
                for (size_t s = 0U; s < AudioCore::samples_per_frame; ++s) {
                    sh.intermediate_mix_samples.mix1.pcm32[ch][s] =
                        static_cast<int32_t>(sh.intermediate_mix_samples.mix1.pcm32[ch][s]) / 2 +
                        static_cast<int32_t>((frameIdx + ch + s) & 31U);
                    sh.intermediate_mix_samples.mix2.pcm32[ch][s] =
                        static_cast<int32_t>(sh.intermediate_mix_samples.mix2.pcm32[ch][s]) -
                        (static_cast<int32_t>(sh.intermediate_mix_samples.mix2.pcm32[ch][s]) >> 3);
                }
            }

            Require(mem.WriteBytes(
                        regionAddr,
                        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&sh),
                                                 sizeof(sh))),
                    "write DSP region for guest frame update");
        };

        // 1. Bit-exact equivalence across 240 frames (dirty/idle/ADPCM/PCM/aux/wraparound).
        NativeA32Memory directMem = makeMemory();
        NativeA32Memory genericMem = makeMemory();
        NativeA32DspHle directHle(physRegions);
        NativeA32DspHle genericHle(physRegions);
        std::vector<int16_t> directPcm;
        std::vector<int16_t> genericPcm;
        std::vector<uint8_t> directRegion0(sizeof(SharedMemory));
        std::vector<uint8_t> directRegion1(sizeof(SharedMemory));
        std::vector<uint8_t> genericRegion0(sizeof(SharedMemory));
        std::vector<uint8_t> genericRegion1(sizeof(SharedMemory));
        uint64_t totalEnergy = 0U;
        for (uint32_t f = 0U; f < 240U; ++f) {
            const uint16_t counter = static_cast<uint16_t>(0xFFF8U + f);
            applyGuestFrame(directMem, f, counter, 0U);
            applyGuestFrame(genericMem, f, counter, 0U);

            directPcm.clear();
            genericPcm.clear();
            std::string dspErr;
            Require(directHle.ProcessFrame(directMem, directPcm, &dspErr),
                    "direct DSP ProcessFrame failed: " + dspErr);
            const auto genericAccess = makeGenericAccess(genericMem);
            Require(genericHle.ProcessFrame(genericAccess, genericPcm, &dspErr),
                    "generic DSP ProcessFrame failed: " + dspErr);

            Require(directPcm.size() == AudioCore::samples_per_frame * 2U &&
                        directPcm == genericPcm,
                    "direct-view DSP PCM differed from generic callback path at frame " +
                        std::to_string(f));
            for (const int16_t sample : directPcm) {
                totalEnergy += static_cast<uint64_t>(std::abs(static_cast<int32_t>(sample)));
            }

            Require(directMem.ReadBytes(kRegion0Addr, directRegion0) &&
                        directMem.ReadBytes(kRegion1Addr, directRegion1) &&
                        genericMem.ReadBytes(kRegion0Addr, genericRegion0) &&
                        genericMem.ReadBytes(kRegion1Addr, genericRegion1),
                    "read DSP shared memory regions for equivalence check");
            Require(directRegion0 == genericRegion0 && directRegion1 == genericRegion1,
                    "direct-view DSP shared memory differed from generic callback path at frame " +
                        std::to_string(f));
        }
        Require(totalEnergy > 0U, "DSP equivalence test produced silent output");
        Require(directHle.CaptureState() == genericHle.CaptureState(),
                "direct-view DSP CaptureState differed from generic callback path");

        // Verify RangeWatch fallback preserves byte-read watch counters and bit-exactness.
        const std::array<std::pair<uint32_t, uint32_t>, 1> dspWatch{
            std::pair<uint32_t, uint32_t>{kRegion0Addr, kRegion0Addr + sizeof(SharedMemory)}};
        directMem.SetRangeWatch(dspWatch);
        for (uint32_t f = 240U; f < 242U; ++f) {
            const uint16_t counter = static_cast<uint16_t>(0xFFF8U + f);
            applyGuestFrame(directMem, f, counter, 0U);
            applyGuestFrame(genericMem, f, counter, 0U);
            directPcm.clear();
            genericPcm.clear();
            std::string dspErr;
            Require(directHle.ProcessFrame(directMem, directPcm, &dspErr),
                    "watched direct DSP ProcessFrame failed");
            Require(genericHle.ProcessFrame(makeGenericAccess(genericMem), genericPcm, &dspErr),
                    "watched generic DSP ProcessFrame failed");
            Require(directPcm == genericPcm, "watched DSP ProcessFrame PCM mismatch");
        }
        Require(directMem.WatchCounters().ByteReads > 0U,
                "DSP ProcessFrame bypassed RangeWatch byte read counters");
        directMem.ClearRangeWatch();

        // 2. CoW rollback safety: ProcessFrame(NativeA32Memory&) must route all writes
        // through NativeA32Memory::WriteBytes so RollbackToCheckpoint restores DSP RAM bit-exactly.
        std::vector<uint8_t> dspBeforeRollback(kDspRamBytes);
        Require(directMem.ReadBytes(kDspRamBase, dspBeforeRollback),
                "snapshot DSP RAM before CoW rollback checkpoint");
        Require(directMem.BeginRollbackCheckpoint(),
                "BeginRollbackCheckpoint failed before DSP HLE test");
        for (uint32_t f = 0U; f < 4U; ++f) {
            const uint32_t regionAddr = (f & 1U) == 0U ? kRegion0Addr : kRegion1Addr;
            SharedMemory sh{};
            Require(directMem.ReadBytes(
                        regionAddr,
                        std::span<uint8_t>(reinterpret_cast<uint8_t*>(&sh), sizeof(sh))),
                    "read DSP region during CoW rollback test");
            sh.frame_counter = static_cast<uint16_t>(0x1000U + f);
            sh.dsp_configuration.aux_bus_enable[0] = 1U;
            sh.dsp_configuration.aux_bus_enable_0_dirty.Assign(1);
            sh.dsp_configuration.aux_bus_enable[1] = 1U;
            sh.dsp_configuration.aux_bus_enable_1_dirty.Assign(1);
            auto& v0 = sh.source_configurations.config[0];
            v0.buffers[0].physical_address = kSamplePhysBase;
            v0.buffers[0].length = 2048U;
            v0.buffers[0].buffer_id = static_cast<uint16_t>(500U + f);
            v0.buffers_dirty = 0x1U;
            v0.buffer_queue_dirty.Assign(1);
            auto& v1 = sh.source_configurations.config[1];
            v1.enable = 1U;
            v1.enable_dirty.Assign(1);
            v1.adpcm_coefficients_dirty.Assign(1);
            Require(directMem.WriteBytes(
                        regionAddr,
                        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&sh),
                                                 sizeof(sh))),
                    "write DSP region during CoW rollback test");
            directPcm.clear();
            std::string dspErr;
            Require(directHle.ProcessFrame(directMem, directPcm, &dspErr),
                    "direct DSP ProcessFrame during CoW rollback test failed");
        }
        std::vector<uint8_t> dspAfterMutations(kDspRamBytes);
        Require(directMem.ReadBytes(kDspRamBase, dspAfterMutations),
                "read DSP RAM after mutations");
        Require(dspAfterMutations != dspBeforeRollback,
                "DSP RAM did not change during CoW rollback test");
        Require(directMem.CanRollback() && !directMem.RollbackCheckpointAborted() &&
                    directMem.CurrentRollbackStats().SavedPages > 0U,
                "DSP ProcessFrame aborted CoW rollback checkpoint or failed to save pages");
        Require(directMem.RollbackToCheckpoint(),
                "RollbackToCheckpoint failed after DSP HLE ProcessFrame");
        std::vector<uint8_t> dspAfterRollback(kDspRamBytes);
        Require(directMem.ReadBytes(kDspRamBase, dspAfterRollback),
                "read DSP RAM after CoW rollback");
        Require(dspAfterRollback == dspBeforeRollback,
                "CoW rollback did not restore DSP RAM bit-exactly after direct ProcessFrame");

        // 3. Microbenchmark: generic callback path vs direct-view fast path (8 active / 16 idle, aux0).
        constexpr uint32_t kBenchFrames = 1200U;
        auto runBench = [&](bool useDirect, uint64_t& checksumOut) {
            NativeA32Memory mem = makeMemory();
            NativeA32DspHle hle(physRegions);
            // Seed 8 active voices + 16 idle voices + aux0 enabled on frame 0.
            SharedMemory r0{};
            Require(mem.ReadBytes(
                        kRegion0Addr,
                        std::span<uint8_t>(reinterpret_cast<uint8_t*>(&r0), sizeof(r0))),
                    "read bench region 0");
            r0.frame_counter = 1U;
            r0.dsp_configuration.master_volume = 1.0f;
            r0.dsp_configuration.master_volume_dirty.Assign(1);
            r0.dsp_configuration.aux_return_volume[0] = 0.6f;
            r0.dsp_configuration.aux_return_volume_0_dirty.Assign(1);
            r0.dsp_configuration.aux_bus_enable[0] = 1U;
            r0.dsp_configuration.aux_bus_enable_0_dirty.Assign(1);
            r0.dsp_configuration.output_format = DspConfiguration::OutputFormat::Stereo;
            r0.dsp_configuration.output_format_dirty.Assign(1);
            for (size_t v = 0U; v < 8U; ++v) {
                auto& cfg = r0.source_configurations.config[v];
                const bool stream = (v == 0U);
                cfg.enable = 1U;
                cfg.enable_dirty.Assign(1);
                cfg.rate_multiplier = stream ? 1.0f : (0.65f + 0.08f * static_cast<float>(v));
                cfg.rate_multiplier_dirty.Assign(1);
                cfg.interpolation_mode = SourceConfig::InterpolationMode::Polyphase;
                cfg.interpolation_dirty.Assign(1);
                cfg.format.Assign(stream ? SourceConfig::Format::PCM16
                                         : SourceConfig::Format::ADPCM);
                cfg.format_dirty.Assign(1);
                cfg.mono_or_stereo.Assign(stream ? SourceConfig::MonoOrStereo::Stereo
                                                 : SourceConfig::MonoOrStereo::Mono);
                cfg.mono_or_stereo_dirty.Assign(1);
                for (size_t k = 0U; k < 16U; ++k) {
                    r0.adpcm_coefficients.coeff[v][k] = kTestAdpcmCoeffs[k];
                }
                cfg.adpcm_coefficients_dirty.Assign(1);
                for (size_t c = 0U; c < 4U; ++c) {
                    cfg.gain[0][c] = 0.35f;
                    cfg.gain[1][c] = (v % 2U == 0U) ? 0.2f : 0.0f;
                    cfg.gain[2][c] = 0.0f;
                }
                cfg.gain_0_dirty.Assign(1);
                cfg.gain_1_dirty.Assign(1);
                cfg.gain_2_dirty.Assign(1);
                cfg.physical_address =
                    kSamplePhysBase +
                    (stream ? 0U : static_cast<uint32_t>(kSampleBytes / 2U)) +
                    static_cast<uint32_t>(v * 4096U);
                cfg.length = stream ? 8192U : 4096U;
                cfg.is_looping.Assign(1);
                cfg.adpcm_dirty.Assign(1);
                cfg.embedded_buffer_dirty.Assign(1);
            }
            Require(mem.WriteBytes(
                        kRegion0Addr,
                        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&r0),
                                                 sizeof(r0))),
                    "write bench region 0");

            std::vector<int16_t> pcm;
            pcm.reserve(AudioCore::samples_per_frame * 2U);
            uint64_t sink = 0U;
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t frame = 0U; frame < kBenchFrames; ++frame) {
                const uint32_t regionAddr = (frame & 1U) == 0U ? kRegion0Addr : kRegion1Addr;
                const uint16_t counter = static_cast<uint16_t>(frame + 1U);
                Require(mem.WriteBytes(
                            regionAddr + static_cast<uint32_t>(offsetof(SharedMemory, frame_counter)),
                            std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&counter),
                                                     sizeof(counter))),
                        "write bench frame_counter");
                if (frame > 0U && frame % 20U == 0U) {
                    const size_t sfxVoice = 5U + ((frame / 20U) % 3U);
                    SourceConfig cfg{};
                    cfg.enable = 1U;
                    cfg.enable_dirty.Assign(1);
                    cfg.format.Assign(SourceConfig::Format::ADPCM);
                    cfg.mono_or_stereo.Assign(SourceConfig::MonoOrStereo::Mono);
                    cfg.physical_address =
                        kSamplePhysBase +
                        static_cast<uint32_t>(kSampleBytes / 2U + ((frame * 128U) & 0x3FFF8U));
                    cfg.length = 2048U;
                    cfg.is_looping.Assign(1);
                    cfg.buffer_id = static_cast<uint16_t>(frame);
                    cfg.embedded_buffer_dirty.Assign(1);
                    const uint32_t cfgAddr =
                        regionAddr +
                        static_cast<uint32_t>(offsetof(SharedMemory, source_configurations) +
                                              sfxVoice * sizeof(SourceConfig));
                    Require(mem.WriteBytes(
                                cfgAddr,
                                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&cfg),
                                                         sizeof(cfg))),
                            "write bench sfx config");
                }
                pcm.clear();
                if (useDirect) {
                    Require(hle.ProcessFrame(mem, pcm), "bench direct ProcessFrame failed");
                } else {
                    const auto genericAccess = makeGenericAccess(mem);
                    Require(hle.ProcessFrame(genericAccess, pcm),
                            "bench generic ProcessFrame failed");
                }
                sink = (sink * 1315423911ULL) ^
                       static_cast<uint16_t>(pcm[frame % pcm.size()]);
            }
            const auto t1 = std::chrono::steady_clock::now();
            checksumOut = sink;
            return std::chrono::duration<double, std::micro>(t1 - t0).count() /
                   static_cast<double>(kBenchFrames);
        };

        double bestGenericUs = 1e9;
        double bestDirectUs = 1e9;
        uint64_t sinkGeneric = 0U;
        uint64_t sinkDirect = 0U;
        for (int round = 0; round < 3; ++round) {
            bestGenericUs = std::min(bestGenericUs, runBench(false, sinkGeneric));
            bestDirectUs = std::min(bestDirectUs, runBench(true, sinkDirect));
        }
        Require(sinkGeneric == sinkDirect,
                "DSP microbenchmark generic vs direct checksum mismatch");
        std::cout << std::fixed << std::setprecision(2)
                  << "[dsp_hle_bench] generic=" << bestGenericUs
                  << " us/frame direct=" << bestDirectUs
                  << " us/frame speedup="
                  << (bestDirectUs > 0.0 ? (bestGenericUs / bestDirectUs) : 0.0)
                  << "x (8 active / 16 idle, aux0)\n";
    }

    std::cout << "sm3dl_native_a32_ctr_host_tests: ok\n";
    return 0;
}
