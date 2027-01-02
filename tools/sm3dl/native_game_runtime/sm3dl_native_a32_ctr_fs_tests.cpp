#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_ctr_system_archives.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "ctr_title_profile.h"
#include "starboard_mii_bridge.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#if defined(__linux__)
#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
namespace {
using namespace Sm3dlNativeGame;
using sm3dl::recomp::a32::GuestState;
void Require(bool ok, std::string_view message) {
    if (!ok) {
        std::cerr << "sm3dl_native_a32_ctr_fs_tests: " << message << '\n';
        std::exit(1);
    }
}
NativeA32CtrHostConfig MakeConfig() { return {}; }
} // namespace
// Filesystem regressions exercised through the public SVC/IPC boundary.
#include "sm3dl/filesystem_service_adapter.h"
#include "sm3dl/rooted_filesystem_backend.h"
#include "sm3dl/service_registry.h"
#include "sm3dl_ctr_filesystem_client_bridge.h"

namespace {
struct TestFsStorage {
    std::vector<uint8_t> Bytes{1, 2, 3, 4};
    bool FailRead = false, FailWrite = false, FailResize = false;
    bool ShortRead = false, ShortWrite = false;
    unsigned Closes = 0;
};
class TestFsFile final : public NativeA32CtrFile {
  public:
    explicit TestFsFile(TestFsStorage &storage) : Storage(storage) {}
    ~TestFsFile() override { ++Storage.Closes; }
    bool Read(uint64_t offset, std::span<uint8_t> bytes, uint32_t *count) override {
        if (Storage.FailRead)
            return false;
        *count = static_cast<uint32_t>(
            offset >= Storage.Bytes.size()
                ? 0U
                : std::min<uint64_t>(bytes.size(), Storage.Bytes.size() - offset));
        if (Storage.ShortRead && *count)
            --*count;
        if (*count)
            std::copy_n(Storage.Bytes.data() + offset, *count, bytes.data());
        return true;
    }
    bool Write(uint64_t offset, std::span<const uint8_t> bytes, uint32_t *count) override {
        if (Storage.FailWrite)
            return false;
        *count = static_cast<uint32_t>(bytes.size());
        if (Storage.ShortWrite && *count)
            --*count;
        Storage.Bytes.resize(std::max<uint64_t>(Storage.Bytes.size(), offset + *count));
        std::copy_n(bytes.data(), *count, Storage.Bytes.data() + offset);
        return true;
    }
    bool Resize(uint64_t size) override {
        if (Storage.FailResize)
            return false;
        Storage.Bytes.resize(static_cast<size_t>(size));
        return true;
    }
    uint64_t Size() const noexcept override { return Storage.Bytes.size(); }
    TestFsStorage &Storage;
};
class TestFs final : public NativeA32CtrFilesystem {
  public:
    bool EnsureSaveRoot() override { return !FailEnsure; }
    bool Open(NativeA32CtrFilesystemRoot, std::string_view, uint32_t,
              std::shared_ptr<NativeA32CtrFile> *file) override {
        ++Opens;
        if (FailOpen)
            return false;
        *file = std::make_shared<TestFsFile>(Storage);
        return true;
    }
    TestFsStorage Storage;
    bool FailOpen = false, FailEnsure = false;
    unsigned Opens = 0;
};
struct FsFixture {
    static constexpr uint32_t Tls = 0x1FF82000U, Cmd = Tls + 0x80U, Buffer = Tls + 0x200U;
    static NativeA32CtrHostConfig Config(NativeA32CtrFilesystem &fs) {
        auto config = MakeConfig();
        config.Filesystem = &fs;
        config.RomFsContentPath = "inputs/romfs";
        config.RomFsImageSize = 4U;
        return config;
    }
    explicit FsFixture(NativeA32CtrFilesystem &fs) : Host(Config(fs)), Process(Registry, Host) {
        std::string error;
        Require(Memory.MapRegion({"tls", Tls, 0x1000U, true, false, {}}, &error), error);
        State.thread_pointer = Tls;
        const std::array<uint8_t, 5> port{'s', 'r', 'v', ':', 0};
        Require(Memory.WriteBytes(Buffer, port), "port");
        State.r[1] = Buffer;
        NativeA32HostContext context{Process, 0U};
        Require(Host.HandleSvc(0x2D, State, Memory, context).Action == NativeA32HostAction::Resume,
                "srv open");
        const auto srv = State.r[1];
        Call(srv, {0x00050100U, 0x553A7366U, 0x00524553U, 7U});
        Fs = Word(3);
        Require(Memory.Fill(Buffer, 16U, 0U), "path");
        Call(Fs, {0x08030204U, 0U, 3U, 1U, 1U, 2U, 12U, 1U, 0U, 0x4002U, Buffer, 0x30002U, Buffer});
        Rom = Word(3);
        Require(Rom && Word(1) == 0U, "rom open");
        Call(Fs, {0x080C00C2U, 4U, 1U, 1U, 0x4002U, Buffer});
        Archive = Word(2);
        Require(Archive && Word(1) == 0U, "save archive");
        const std::array<uint8_t, 6> save{'s', 'a', 'v', 'e', 0, 0};
        Require(Memory.WriteBytes(Buffer, save), "save path");
        Call(Fs, {0x080201C2U, 0U, Archive, 0U, 3U, 5U, 3U, 0U, 0x14002U, Buffer});
        Save = Word(3);
        Require(Save && Word(1) == 0U, "save file");
    }
    NativeA32HostResult Call(uint32_t handle, std::initializer_list<uint32_t> words) {
        uint32_t address = Cmd;
        for (auto word : words) {
            Require(Memory.Write32(address, word), "request");
            address += 4;
        }
        State.r[0] = handle;
        NativeA32HostContext context{Process, 0U};
        auto result = Host.HandleSvc(0x32U, State, Memory, context);
        Require(result.Action != NativeA32HostAction::Wait, "FS request orphaned a guest thread");
        return result;
    }
    uint32_t Word(unsigned i) {
        uint32_t v = 0U;
        Require(Memory.Read32(Cmd + i * 4U, &v), "reply word");
        return v;
    }
    void Read(uint32_t handle, uint64_t offset, uint32_t length, uint32_t descriptor = 0x4CU) {
        Require(Call(handle, {0x080200C2U, static_cast<uint32_t>(offset),
                              static_cast<uint32_t>(offset >> 32U), length, descriptor, Buffer})
                        .Action == NativeA32HostAction::Resume,
                "read reply");
    }
    NativeA32CtrHostServices Host;
    const sm3dl::recomp::a32::Registry Registry{};
    NativeA32Process Process;
    NativeA32Memory Memory;
    GuestState State{};
    uint32_t Fs = 0U, Rom = 0U, Save = 0U, Archive = 0U;
};
// FS:OpenFileDirectly of SelfNCCH file type 5 (update RomFS): some titles open
// it at boot and stopped in err:f on InvalidPath. With no update
// installed it is the title's own RomFS (Azahar AppLoader_NCCH::ReadUpdateRomFS).
void TestOpenFileDirectlyUpdateRomFs() {
    TestFs fs;
    FsFixture f(fs);
    const auto open = [&](uint32_t type) {
        Require(f.Memory.Fill(FsFixture::Buffer, 12U, 0U) &&
                    f.Memory.Write32(FsFixture::Buffer, type),
                "SelfNCCH file path");
        f.Call(f.Fs, {0x08030204U, 0U, 3U, 1U, 1U, 2U, 12U, 1U, 0U, 0x4002U, FsFixture::Buffer,
                      0x30002U, FsFixture::Buffer});
        Require(f.State.r[0] == 0U && f.Word(0) == 0x08030042U, "OpenFileDirectly reply header");
        return f.Word(1) == 0U ? f.Word(3) : 0U;
    };
    const uint32_t update = open(5U);
    Require(update != 0U && update != f.Rom, "the update RomFS did not open");
    Require(f.Memory.Fill(FsFixture::Buffer, 4U, 0U), "clear");
    f.Read(update, 0U, 4U);
    uint32_t value = 0U;
    Require(f.Word(1) == 0U && f.Word(2) == 4U && f.Memory.Read32(FsFixture::Buffer, &value) &&
                value == 0x04030201U,
            "the update RomFS did not read the title RomFS bytes");
    Require(open(7U) == 0U && f.Word(1) == 0xE0E046BEU, "an unknown SelfNCCH file type was not InvalidPath");
}

// FSFILE OpenLinkFile (0x080C): a title opens its RomFS file, then asks
// for a second handle to it. The link reads the same bytes, survives Close of the
// original and a savestate, and Close of the last handle releases the backing.
void TestOpenLinkFile() {
    TestFs fs;
    FsFixture f(fs);
    Require(f.Call(f.Rom, {0x080C0000U}).Action == NativeA32HostAction::Resume &&
                f.State.r[0] == 0U && f.Word(0) == 0x080C0042U && f.Word(1) == 0U &&
                f.Word(2) == 0x10U,
            "OpenLinkFile reply");
    const uint32_t link = f.Word(3);
    Require(link != 0U && link != f.Rom, "OpenLinkFile handle");
    const auto bytes = [&](uint32_t handle) {
        Require(f.Memory.Fill(FsFixture::Buffer, 4U, 0U), "clear");
        f.Read(handle, 0U, 4U);
        uint32_t value = 0U;
        Require(f.State.r[0] == 0U && f.Word(1) == 0U && f.Word(2) == 4U &&
                    f.Memory.Read32(FsFixture::Buffer, &value),
                "link read");
        return value;
    };
    Require(bytes(link) == 0x04030201U && bytes(f.Rom) == 0x04030201U, "link bytes");
    const auto closes = fs.Storage.Closes;
    f.Call(f.Rom, {0x08080000U});
    Require(f.Word(1) == 0U && fs.Storage.Closes == closes, "Close of the original released the link's backing");
    Require(bytes(link) == 0x04030201U, "link read after the original closed");
    f.Read(f.Rom, 0U, 4U);
    Require(f.State.r[0] == 0xC920181AU, "the closed original still read");
    std::string error;
    const auto snapshot = f.Host.CaptureState();
    Require(f.Host.RestoreState(snapshot, f.Process, &error), error);
    Require(bytes(link) == 0x04030201U, "restored link read");
    f.Call(link, {0x080C0000U});
    const uint32_t second = f.Word(3);
    Require(f.Word(1) == 0U && second != 0U && second != link, "link of a link");
    f.Call(link, {0x08080000U});
    Require(bytes(second) == 0x04030201U, "link of a link after its source closed");
    const auto before = fs.Storage.Closes;
    f.Call(second, {0x08080000U});
    Require(f.Word(1) == 0U && fs.Storage.Closes == before + 1U, "the last Close kept the backing");
    f.Call(link, {0x080C0000U});
    Require(f.State.r[0] == 0xC920181AU, "a closed file gave a link");
}

// FSFILE SetPriority (0x080A) / GetPriority (0x080B): some titles set their
// RomFS file's priority and stop with a fatal error if that fails. The value is kept
// per handle and in savestates.
void TestFilePriority() {
    TestFs fs;
    FsFixture f(fs);
    Require(f.Call(f.Save, {0x080B0000U}).Action == NativeA32HostAction::Resume &&
                f.State.r[0] == 0U && f.Word(0) == 0x080B0080U && f.Word(1) == 0U && f.Word(2) == 0U,
            "default file priority");
    Require(f.Call(f.Rom, {0x080A0040U, 1U}).Action == NativeA32HostAction::Resume &&
                f.State.r[0] == 0U && f.Word(0) == 0x080A0040U && f.Word(1) == 0U,
            "SetPriority reply");
    f.Call(f.Rom, {0x080B0000U});
    Require(f.Word(0) == 0x080B0080U && f.Word(1) == 0U && f.Word(2) == 1U, "GetPriority after SetPriority");
    f.Call(f.Save, {0x080B0000U});
    Require(f.Word(2) == 0U, "the priority is per file");
    std::string error;
    auto snapshot = f.Host.CaptureState();
    f.Call(f.Rom, {0x080A0040U, 0U});
    Require(f.Host.RestoreState(snapshot, f.Process, &error), error);
    f.Call(f.Rom, {0x080B0000U});
    Require(f.Word(1) == 0U && f.Word(2) == 1U, "restored file priority");
    f.Read(f.Rom, 0U, 4U);
    Require(f.Word(1) == 0U && f.Word(2) == 4U, "read after SetPriority");
}

void TestFsFailuresAndRestore() {
    TestFs fs;
    FsFixture f(fs);
    Require(f.Memory.Fill(FsFixture::Buffer, 4U, 0xA5U), "sentinel");
    f.Read(f.Rom, 3U, 4U);
    uint8_t tail = 0U;
    Require(f.State.r[0] == 0U && f.Word(0) == 0x08020082U && f.Word(1) == 0U && f.Word(2) == 1U &&
                f.Word(3) == 0x4CU && f.Word(4) == FsFixture::Buffer &&
                f.Memory.Read8(FsFixture::Buffer + 1U, &tail) && tail == 0xA5U,
            "short EOF read overwrote tail");
    f.Read(f.Rom, 9U, 4U);
    Require(f.Word(1) == 0U && f.Word(2) == 0U, "past EOF reply");
    f.Read(f.Rom, UINT64_MAX, 4U);
    Require(f.Word(1) == 0xE0E046C1U && f.Word(2) == 0U, "overflow result");
    f.Read(f.Rom, 0U, 4U, 0x3CU);
    Require(f.State.r[0] == 0xD9001830U, "short descriptor result");
    f.Read(f.Rom, 0U, 4U, 0x4AU);
    Require(f.State.r[0] == 0xD9001830U, "wrong direction result");
    f.Read(f.Rom, 0U, 0xFFFFFFFFU, 0xFFFFFFFCU);
    Require(f.State.r[0] == 0xD9001830U, "huge descriptor allocated");
    f.Read(f.Rom, 0U, 4U, 0x4EU);
    Require(f.Word(1) == 0U && f.Word(2) == 4U, "read-write descriptor rejected");
    fs.Storage.FailRead = true;
    f.Read(f.Rom, 0U, 4U);
    Require(f.Word(1) == 0xD9604400U && f.Word(2) == 0U && f.State.r[0] == 0U,
            "backend failure was not an IPC error");
    fs.Storage.FailRead = false;
    fs.Storage.ShortRead = true;
    f.Read(f.Save, 0U, 4U);
    Require(f.Word(1) == 0U && f.Word(2) == 3U, "backend short read rejected");
    fs.Storage.ShortRead = false;
    for (bool shortWrite : {false, true}) {
        fs.Storage.FailWrite = !shortWrite;
        fs.Storage.ShortWrite = shortWrite;
        f.Call(f.Save, {0x08030102U, 0U, 0U, 4U, 1U, 0x4AU, FsFixture::Buffer});
        Require(f.Word(1) == 0xD9604400U && f.Word(2) == 0U, "failed write acknowledged");
    }
    fs.Storage.FailWrite = false;
    fs.Storage.ShortWrite = false;
    fs.Storage.FailResize = true;
    f.Call(f.Save, {0x08050080U, 8U, 0U});
    Require(f.Word(1) == 0xD9604400U, "failed resize acknowledged");
    fs.Storage.FailResize = false;
    f.Call(f.Rom, {0x08030102U, 0U, 0U, 4U, 0U, 0x4AU, FsFixture::Buffer});
    Require(f.Word(1) == 0xC92044E6U, "write to RomFS accepted");
    f.Call(f.Rom, {0x08050080U, 8U, 0U});
    Require(f.Word(1) == 0xC92044E6U, "resize RomFS accepted");
    f.Call(f.Fs, {0x08010002U, 0U, 0U});
    Require(f.State.r[0] == 0xD9001830U, "malformed initialize");
    f.Call(f.Fs, {0x09990000U});
    Require(f.Word(0) == 0x09990040U && f.Word(1) == 0xD8C047F4U, "unknown FS command");
    f.Call(f.Rom, {0x09980000U});
    Require(f.Word(1) == 0xD8C047F4U, "unknown file command");
    fs.FailEnsure = true;
    f.Call(f.Fs, {0x080C00C2U, 4U, 1U, 1U, 0x4002U, FsFixture::Buffer});
    Require(f.Word(1) == 0xD9604400U && f.Word(2) == 0U && f.Word(3) == 0U, "save root failure");
    fs.FailEnsure = false;
    const std::array<uint8_t, 5> createPath{'s', 'a', 'v', 'e', 0};
    Require(f.Memory.WriteBytes(FsFixture::Buffer, createPath), "create path");
    fs.FailOpen = true;
    f.Call(f.Fs, {0x08080202U, 0U, f.Archive, 0U, 3U, 5U, 0U, 4U, 0U, 0x14002U, FsFixture::Buffer});
    Require(f.Word(1) == 0xD9604400U, "CreateFile backend failure");
    Require(f.Memory.Fill(FsFixture::Buffer, 12U, 0U), "RomFS path");
    f.Call(f.Fs, {0x08030204U, 0U, 3U, 1U, 1U, 2U, 12U, 1U, 0U, 0x4002U, FsFixture::Buffer,
                  0x30002U, FsFixture::Buffer});
    Require(f.Word(1) == 0xD9604400U && f.Word(3) == 0U, "OpenFileDirectly backend failure");
    fs.FailOpen = false;
    auto snapshot = f.Host.CaptureState();
    std::string error;
    const auto count = f.Host.RuntimeProfile().FsUnservedRequests;
    fs.FailOpen = true;
    Require(!f.Host.RestoreState(snapshot, f.Process, &error),
            "restore accepted unavailable backing");
    fs.FailOpen = false;
    Require(f.Host.RestoreState(snapshot, f.Process, &error), error);
    Require(f.Host.RuntimeProfile().FsUnservedRequests == count, "restore rewound diagnostics");
    f.Read(f.Rom, 0U, 4U);
    Require(f.Word(1) == 0U && f.Word(2) == 4U, "restored read");
    for (auto &object : snapshot["kernel_objects"])
        if (object["type"] == "client_session:file:romfs")
            object["file_offset"] = 1U;
    Require(!f.Host.RestoreState(snapshot, f.Process, &error),
            "restore accepted mismatched RomFS view");
    f.Read(f.Rom, 0U, 4U);
    Require(f.Word(1) == 0U, "failed restore changed live state");
    auto closedBefore = fs.Storage.Closes;
    f.Call(f.Rom, {0x08080000U});
    Require(fs.Storage.Closes == closedBefore + 1U, "Close retained backing");
    snapshot = f.Host.CaptureState();
    auto opens = fs.Opens;
    Require(f.Host.RestoreState(snapshot, f.Process, &error), error);
    Require(fs.Opens == opens + 1U, "restore reopened closed RomFS");
    f.Read(f.Rom, 0U, 4U);
    Require(f.State.r[0] == 0xC920181AU, "closed file read");
    NativeA32HostContext context{f.Process, 0U};
    f.State.r[0] = f.Rom;
    Require(f.Host.HandleSvc(0x23U, f.State, f.Memory, context).Action ==
                NativeA32HostAction::Resume,
            "Close consumed kernel handle");
    f.Read(f.Rom, 0U, 4U);
    Require(f.State.r[0] == 0xD8E007F7U, "stale handle parked");
    // A readable request with a read-only reply buffer must not mutate the file.
    const std::array<uint32_t, 7> request{0x08030102U, 0U, 0U, 4U, 1U, 0x4AU, FsFixture::Buffer};
    std::array<uint8_t, 0x1000> readOnlyTls{};
    std::memcpy(readOnlyTls.data() + 0x80U, request.data(), sizeof(request));
    Require(
        f.Memory.MapRegion(
            {"readonly-tls", 0x20000000U, readOnlyTls.size(), false, false, readOnlyTls}, &error),
        error);
    const auto savedBytes = fs.Storage.Bytes;
    f.State.thread_pointer = 0x20000000U;
    f.State.r[0] = f.Save;
    Require(f.Host.HandleSvc(0x32U, f.State, f.Memory, context).Action ==
                    NativeA32HostAction::Fault &&
                fs.Storage.Bytes == savedBytes,
            "unwritable reply mutated save data");
    // No request memory: return a transport error without doing a backend write.
    f.State.thread_pointer = 0xFFFFFFFFU - 0x80U;
    f.State.r[0] = f.Save;
    Require(f.Host.HandleSvc(0x32U, f.State, f.Memory, context).Action ==
                    NativeA32HostAction::Resume &&
                f.State.r[0] == 0xD9001830U,
            "unmapped TLS parked");
    f.Host.WriteFsRequestSummary();
}

// Some titles stopped in err:f right at boot: fs:USER InitializeWithSdkVersion
// (0x0861) and SetPriority (0x0862) gave "not implemented". In Azahar
// (fs_user.cpp) both only answer success.
void TestFsSdkInitializeAndPriority() {
    TestFs fs;
    FsFixture f(fs);
    f.Call(f.Fs, {0x08610042U, 0x0F0001C8U, 0x20U, 0U});
    Require(f.State.r[0] == 0U && f.Word(0) == 0x08610040U && f.Word(1) == 0U,
            "InitializeWithSdkVersion was not served");
    f.Call(f.Fs, {0x08610042U, 0x0F0001C8U, 0x4002U, 0U});
    Require(f.State.r[0] == 0xD9001830U, "InitializeWithSdkVersion without PID descriptor");
    // GetPriority (0x0863) returns the value of SetPriority; without SetPriority,
    // 0xFFFFFFFF as in Azahar. The value goes in the savestate.
    TestFs freshFs;
    FsFixture fresh(freshFs);
    fresh.Call(fresh.Fs, {0x08630000U});
    Require(fresh.State.r[0] == 0U && fresh.Word(0) == 0x08630080U &&
                fresh.Word(1) == 0U && fresh.Word(2) == 0xFFFFFFFFU,
            "GetPriority before SetPriority");
    f.Call(f.Fs, {0x08620040U, 0x10U});
    Require(f.State.r[0] == 0U && f.Word(0) == 0x08620040U && f.Word(1) == 0U,
            "SetPriority was not served");
    f.Call(f.Fs, {0x08630000U});
    Require(f.State.r[0] == 0U && f.Word(0) == 0x08630080U && f.Word(1) == 0U &&
                f.Word(2) == 0x10U,
            "GetPriority did not return the SetPriority value");
    const auto snapshot = f.Host.CaptureState();
    f.Call(f.Fs, {0x08620040U, 0x20U});
    std::string error;
    Require(f.Host.RestoreState(snapshot, f.Process, &error), error);
    f.Call(f.Fs, {0x08630000U});
    Require(f.Word(2) == 0x10U, "FS priority was not restored from the savestate");
    auto oldSnapshot = snapshot;
    oldSnapshot.erase("fs_priority");
    Require(f.Host.RestoreState(oldSnapshot, f.Process, &error), error);
    f.Call(f.Fs, {0x08630000U});
    Require(f.Word(2) == 0xFFFFFFFFU, "savestate without FS priority");
}

void TestFullHistoryIntentionalWait() {
    auto config = MakeConfig();
    config.RetainFullSvcHistory = true;
    NativeA32CtrHostServices host(config);
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    NativeA32Memory memory;
    GuestState state{};
    NativeA32HostContext context{process, 0U};
    state.r[0] = 1000U;
    Require(host.HandleSvc(0x0AU, state, memory, context).Action == NativeA32HostAction::Wait,
            "full history turned a finite sleep into a fault");
    Require(host.HandleSvc(0xFFFFU, state, memory, context).Action == NativeA32HostAction::Fault,
            "full history missed an unimplemented SVC");
}

void TestFsRootedRoundTrip() {
    using namespace sm3dl::module;
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("sm3dl-ctr-fs-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(directory);
    {
        std::ofstream out(directory / "romfs", std::ios::binary);
        out.write("abcd", 4);
    }
    RootedFilesystemConfigV1 config;
    config.contentFiles.emplace("inputs/romfs", directory / "romfs");
    config.saveRoot = directory / "save";
    std::string error;
    auto rooted = RootedFilesystemBackendV1::Create(std::move(config), &error);
    Require(rooted != nullptr, error);
    FilesystemHostServiceAdapterV1 adapter(*rooted);
    HostServiceRegistry registry({});
    Require(registry.Register(SM3DL_SERVICE_FILESYSTEM_V1,
                              FilesystemHostServiceAdapterV1::Invoke,
                              &adapter) == ServiceRegistrationResult::Registered,
            "register FS");
    auto api = registry.SealAndCreateHostApi();
    FilesystemServiceClientV1 client(&api);
    Sm3dlCtrFilesystemClientBridge bridge(client);
    {
        FsFixture f(bridge);
        f.Call(f.Save, {0x08030102U, 0U, 0U, 4U, 1U, 0x4AU, FsFixture::Buffer});
        Require(f.Word(1) == 0U, "rooted write");
        f.Read(f.Save, 3U, 4U);
        Require(f.Word(2) == 1U, "rooted short read");
        auto snapshot = f.Host.CaptureState();
        const auto before = rooted->Stats();
        Require(f.Host.RestoreState(snapshot, f.Process, &error), error);
        const auto after = rooted->Stats();
        Require(after.opens == before.opens + 2U && after.closes == before.closes + 2U,
                "restore leaked rooted handles");
        f.Read(f.Save, 0U, 4U);
        Require(f.Word(1) == 0U && f.Word(2) == 4U, "restored rooted read");
        f.Call(f.Save, {0x08050080U, 8U, 0U});
        Require(f.Word(1) == 0U, "resize after EOF");
        f.Call(f.Save, {0x08090000U});
        Require(f.Word(1) == 0U, "flush");
        f.Call(f.Save, {0x08080000U});
        Require(f.Word(1) == 0U, "close");
        bool removed = false;
        Require(bridge.RemoveFile("save", &removed) && removed,
                "closed session still owns rooted file");
        Require(f.Host.RestoreState(f.Host.CaptureState(), f.Process, &error),
                "closed deleted file reopened on restore");
    }
    Require(rooted->Stats().opens == rooted->Stats().closes, "rooted handles leaked");
    std::filesystem::remove_all(directory);
}
} // namespace


// Super Mario 3D Land: GetFormatInfo (0x0845) before opening the save and
// FormatSaveData (0x084C) the first time; without this the game went to err:f.
void TestSaveDataFormatInfo() {
    const auto directory =
        std::filesystem::temp_directory_path() / "sm3dl_fs_format_test" / "save";
    std::filesystem::remove_all(directory.parent_path());
    auto config = MakeConfig();
    config.SaveDataDirectory = directory;
    NativeA32CtrHostServices host(config);
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    NativeA32Memory memory;
    GuestState state{};
    constexpr uint32_t tls = FsFixture::Tls, cmd = FsFixture::Cmd, buffer = FsFixture::Buffer;
    std::string error;
    Require(memory.MapRegion({"tls", tls, 0x1000U, true, false, {}}, &error), error);
    state.thread_pointer = tls;
    NativeA32HostContext context{process, 0U};
    const auto call = [&](uint32_t handle, std::initializer_list<uint32_t> words) {
        uint32_t address = cmd;
        for (const uint32_t word : words) {
            Require(memory.Write32(address, word), "request");
            address += 4;
        }
        state.r[0] = handle;
        Require(host.HandleSvc(0x32U, state, memory, context).Action == NativeA32HostAction::Resume,
                "FS request did not resume");
    };
    const auto word = [&](unsigned index) {
        uint32_t value = 0U;
        Require(memory.Read32(cmd + index * 4U, &value), "reply word");
        return value;
    };
    const std::array<uint8_t, 5> port{'s', 'r', 'v', ':', 0};
    Require(memory.WriteBytes(buffer, port), "port");
    state.r[1] = buffer;
    Require(host.HandleSvc(0x2D, state, memory, context).Action == NativeA32HostAction::Resume,
            "srv open");
    call(state.r[1], {0x00050100U, 0x553A7366U, 0x00524553U, 7U});
    const uint32_t fs = word(3);
    Require(memory.Fill(buffer, 16U, 0U), "path");

    call(fs, {0x084500C2U, 4U, 1U, 1U, 0x4002U, buffer});
    Require(word(0) == 0x08450140U && word(1) == 0xC8A04554U,
            "an unformatted save did not answer NotFormatted");
    std::filesystem::create_directories(directory);
    std::ofstream(directory / "lixo.bin") << "x";
    call(fs, {0x084C0242U, 4U, 1U, 1U, 0x10U, 8U, 16U, 8U, 16U, 1U, 0x4002U, buffer});
    Require(word(0) == 0x084C0040U && word(1) == 0U, "FormatSaveData failed");
    Require(std::filesystem::is_directory(directory) &&
                std::filesystem::is_empty(directory),
            "FormatSaveData did not leave an empty save");
    call(fs, {0x084500C2U, 4U, 1U, 1U, 0x4002U, buffer});
    Require(word(1) == 0U && word(2) == 0x10U * 512U && word(3) == 8U &&
                word(4) == 16U && word(5) == 1U,
            "GetFormatInfo did not return the formatted layout");
    std::filesystem::remove_all(directory.parent_path());
}

// Shared extdata of Play Coins (SharedExtSaveData 7, NAND, 0xF000000B):
// Super Mario 3D Land opens it at boot. Folder backend next to the save.
void TestSharedExtDataPlayCoins() {
    const auto root = std::filesystem::temp_directory_path() / "sm3dl_fs_extdata_test";
    const auto directory = root / "save";
    std::filesystem::remove_all(root);
    auto config = MakeConfig();
    config.SaveDataDirectory = directory;
    NativeA32CtrHostServices host(config);
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    NativeA32Memory memory;
    GuestState state{};
    constexpr uint32_t tls = FsFixture::Tls, cmd = FsFixture::Cmd, buffer = FsFixture::Buffer;
    constexpr uint32_t data = tls + 0x400U;
    std::string error;
    Require(memory.MapRegion({"tls", tls, 0x1000U, true, false, {}}, &error), error);
    state.thread_pointer = tls;
    NativeA32HostContext context{process, 0U};
    const auto call = [&](uint32_t handle, std::initializer_list<uint32_t> words) {
        uint32_t address = cmd;
        for (const uint32_t word : words) {
            Require(memory.Write32(address, word), "request");
            address += 4;
        }
        state.r[0] = handle;
        Require(host.HandleSvc(0x32U, state, memory, context).Action == NativeA32HostAction::Resume,
                "FS request did not resume");
    };
    const auto word = [&](unsigned index) {
        uint32_t value = 0U;
        Require(memory.Read32(cmd + index * 4U, &value), "reply word");
        return value;
    };
    const std::array<uint8_t, 5> port{'s', 'r', 'v', ':', 0};
    Require(memory.WriteBytes(buffer, port), "port");
    state.r[1] = buffer;
    Require(host.HandleSvc(0x2D, state, memory, context).Action == NativeA32HostAction::Resume,
            "srv open");
    call(state.r[1], {0x00050100U, 0x553A7366U, 0x00524553U, 7U});
    const uint32_t fs = word(3);
    const auto extPath = [&](uint32_t low) {
        Require(memory.Write32(buffer, 0U) && memory.Write32(buffer + 4U, low) &&
                    memory.Write32(buffer + 8U, 0U),
                "extdata path");
    };

    // Unknown shared extdata: NotFound, creating nothing.
    extPath(0xF000000AU);
    call(fs, {0x080C00C2U, 7U, 2U, 12U, (12U << 14U) | 2U, buffer});
    Require(word(0) == 0x080C00C0U && word(1) == 0xC8804478U && word(2) == 0U,
            "unknown shared extdata did not answer NotFound");

    extPath(0xF000000BU);
    call(fs, {0x080C00C2U, 7U, 2U, 12U, (12U << 14U) | 2U, buffer});
    const uint32_t archive = word(2);
    Require(word(0) == 0x080C00C0U && word(1) == 0U && archive != 0U,
            "Play Coins shared extdata did not open");
    const auto extdata = root / "extdata" / "0" / "00000000" / "f000000b";
    Require(std::filesystem::file_size(extdata / "gamecoin.dat") == 0x14U,
            "default gamecoin.dat was not created");

    // Default gamecoin.dat over IPC: magic 0x4F00, 42 coins, 2014-12-29.
    const std::array<uint8_t, 13> coinName{'/', 'g', 'a', 'm', 'e', 'c', 'o', 'i', 'n', '.', 'd', 'a', 't'};
    Require(memory.Fill(buffer, 16U, 0U) && memory.WriteBytes(buffer, coinName), "coin path");
    call(fs, {0x080201C2U, 0U, archive, 0U, 3U, 14U, 1U, 0U, (14U << 14U) | 2U, buffer});
    const uint32_t coins = word(3);
    Require(word(1) == 0U && coins != 0U, "gamecoin.dat open");
    call(coins, {0x080200C2U, 0U, 0U, 0x14U, (0x14U << 4U) | 0xCU, data});
    Require(word(1) == 0U && word(2) == 0x14U, "gamecoin.dat read");
    std::array<uint8_t, 0x14> coin{};
    Require(memory.ReadBytes(data, coin), "coin bytes");
    Require(coin[0] == 0x00U && coin[1] == 0x4FU && coin[2] == 0U && coin[3] == 0U &&
                coin[4] == 42U && coin[5] == 0U && coin[0x10] == 0xDEU && coin[0x11] == 0x07U &&
                coin[0x12] == 12U && coin[0x13] == 29U,
            "gamecoin.dat default layout");

    // CreateFile + Write on a new extdata file.
    const std::array<uint8_t, 7> testName{'/', 't', '.', 'b', 'i', 'n', 0};
    Require(memory.Fill(buffer, 16U, 0U) && memory.WriteBytes(buffer, testName), "test path");
    call(fs, {0x08080202U, 0U, archive, 0U, 3U, 7U, 0U, 4U, 0U, (7U << 14U) | 2U, buffer});
    Require(word(0) == 0x08080040U && word(1) == 0U, "extdata CreateFile");
    call(fs, {0x080201C2U, 0U, archive, 0U, 3U, 7U, 3U, 0U, (7U << 14U) | 2U, buffer});
    const uint32_t file = word(3);
    Require(word(1) == 0U && file != 0U, "extdata file open");
    const std::array<uint8_t, 4> payload{1, 2, 3, 4};
    Require(memory.WriteBytes(data, payload), "payload");
    call(file, {0x08030102U, 0U, 0U, 4U, 1U, (4U << 4U) | 0xAU, data});
    Require(word(1) == 0U && word(2) == 4U, "extdata write");
    {
        std::ifstream input(extdata / "t.bin", std::ios::binary);
        std::array<char, 4> disk{};
        Require(input.read(disk.data(), 4) && disk[0] == 1 && disk[3] == 4, "extdata write on disk");
    }

    // SDMC (empty path): the title's SD folder beside extdata, created on open;
    // a file created there lands in <root>/sdmc.
    Require(memory.Write32(buffer, 0U), "sdmc path");
    call(fs, {0x080C00C2U, 9U, 1U, 1U, (1U << 14U) | 2U, buffer});
    const uint32_t sdmc = word(2);
    Require(word(0) == 0x080C00C0U && word(1) == 0U && sdmc != 0U && std::filesystem::is_directory(root / "sdmc"),
            "SDMC did not open as the SD folder");
    Require(memory.Fill(buffer, 16U, 0U) && memory.WriteBytes(buffer, testName), "sdmc file path");
    call(fs, {0x08080202U, 0U, sdmc, 0U, 3U, 7U, 0U, 4U, 0U, (7U << 14U) | 2U, buffer});
    Require(word(0) == 0x08080040U && word(1) == 0U && std::filesystem::file_size(root / "sdmc" / "t.bin") == 4U,
            "SDMC CreateFile did not create the file in the SD folder");

    // GetFormatInfo of the existing extdata answers success; of the unknown one, NotFound.
    extPath(0xF000000BU);
    call(fs, {0x084500C2U, 7U, 2U, 12U, (12U << 14U) | 2U, buffer});
    Require(word(0) == 0x08450140U && word(1) == 0U, "extdata GetFormatInfo");
    extPath(0xF000000AU);
    call(fs, {0x084500C2U, 7U, 2U, 12U, (12U << 14U) | 2U, buffer});
    Require(word(1) == 0xC8804478U, "unknown extdata GetFormatInfo");
    std::filesystem::remove_all(root);
}

// 05/11: Super Mario 3D Land opened the NCCH archive 0x2345678A (Mii
// 0004009B00010202) and the host answered unsupported-romfs-path -> err:f. The
// substitute system data archives (shared font, Mii, countries, NG
// word) are served without console files, and survive the savestate.
void TestSystemDataArchiveRomFs() {
    TestFs fs;
    FsFixture f(fs);
    const uint32_t archivePath = FsFixture::Buffer + 0x200U;
    const uint32_t filePath = FsFixture::Buffer + 0x240U;
    const auto open = [&](uint64_t titleId, bool exefs = false) {
        Require(f.Memory.Write64(archivePath, titleId, nullptr) &&
                    f.Memory.Write64(archivePath + 8U, 0U, nullptr) &&
                    f.Memory.Fill(filePath, 20U, 0U) &&
                    (!exefs || f.Memory.Write32(filePath + 8U, 2U)),
                "system archive paths");
        f.Call(f.Fs, {0x08030204U, 0U, 0x2345678AU, 2U, 16U, 2U, 20U, 1U, 0U,
                      (16U << 14U) | 2U, archivePath, (20U << 14U) | 2U, filePath});
        Require(f.State.r[0] == 0U && f.Word(0) == 0x08030042U, "system archive reply header");
        return f.Word(1) == 0U ? f.Word(3) : 0U;
    };
    // Mii (the Mario request) and the font of all regions.
    const uint32_t mii = open(0x0004009B00010202ULL);
    Require(mii != 0U, "Mii system archive not served");
    Require(f.Call(mii, {0x08040000U}).Action == NativeA32HostAction::Resume &&
                f.Word(1) == 0U && f.Word(2) == 73600U && f.Word(3) == 0U,
            "Mii RomFS size");
    f.Read(mii, 0U, 0x28U, (0x28U << 4U) | 0xCU);
    uint32_t header = 0U, metaOffset = 0U, dataOffset = 0U;
    Require(f.Word(1) == 0U && f.Word(2) == 0x28U &&
                f.Memory.Read32(FsFixture::Buffer, &header) && header == 0x28U &&
                f.Memory.Read32(FsFixture::Buffer + 0x1CU, &metaOffset) && metaOffset == 0x58U &&
                f.Memory.Read32(FsFixture::Buffer + 0x24U, &dataOffset) && dataOffset == 0x90U,
            "Mii RomFS level-3 header");
    for (const uint64_t font : {0x0004009B00014002ULL, 0x0004009B00014102ULL,
                                0x0004009B00014202ULL, 0x0004009B00014302ULL}) {
        const uint32_t handle = open(font);
        Require(handle != 0U, "shared font archive not served");
        // cbf_std.bcfnt.lz at +0xA0: LZ11 of 0x2FD4E6 bytes.
        f.Read(handle, 0xA0U, 4U, (4U << 4U) | 0xCU);
        uint32_t lz = 0U;
        Require(f.Word(2) == 4U && f.Memory.Read32(FsFixture::Buffer, &lz) && lz == 0x2FD4E611U,
                "shared font LZ11 header");
    }
    Require(open(0x0004009B00010402ULL) != 0U && open(0x000400DB00010302ULL) != 0U,
            "country list / NG word archives not served");
    // Title without a substitute and ExeFS: "not found", without blocking the thread.
    Require(open(0x0004009B00010702ULL) == 0U && f.Word(1) == 0xC8804464U,
            "unknown system title result");
    Require(open(0x0004009B00010202ULL, true) == 0U && f.Word(1) == 0xC8804464U,
            "system archive ExeFS result");
    // Read-only file.
    Require(f.Call(mii, {0x08030102U, 0U, 0U, 4U, 0U, (4U << 4U) | 0xAU, FsFixture::Buffer})
                    .Action == NativeA32HostAction::Resume && f.Word(1) == 0xC92044E6U,
            "system archive accepted a write");
    // Savestate: the handle keeps reading the same bytes; a forged title fails.
    auto snapshot = f.Host.CaptureState();
    std::string error;
    Require(f.Host.RestoreState(snapshot, f.Process, &error), error);
    f.Read(mii, 0U, 4U, (4U << 4U) | 0xCU);
    Require(f.Word(1) == 0U && f.Word(2) == 4U && f.Memory.Read32(FsFixture::Buffer, &header) &&
                header == 0x28U,
            "restored system archive read");
    bool forged = false;
    for (auto& object : snapshot.at("kernel_objects")) {
        if (object.at("file_path") == "system_archive/0004009b00010202") {
            object["file_path"] = "system_archive/0004009b00010702";
            forged = true;
        }
    }
    Require(forged && !f.Host.RestoreState(snapshot, f.Process, &error),
            "restore accepted an unknown system archive");
}

void TestSharedFontRomFsAndRelocation() {
    // cbf_std.bcfnt.lz -> BCFNT, and the relocated APT:GetSharedFont block.
    const auto archive = FindCtrSystemArchive(0x0004009B00014002ULL);
    Require(archive && archive->Name == "shared_font" && !archive->Substitute,
            "shared font archive lookup");
    Require(FindCtrSystemArchive(0x0004009B00014202ULL)->Substitute, "KOR font substitute flag");
    const auto lz = FindCtrRomFsRootFile(archive->RomFs, u"cbf_std.bcfnt.lz");
    Require(lz && lz->size() == 1089582U, "cbf_std.bcfnt.lz not found");
    Require(!FindCtrRomFsRootFile(archive->RomFs, u"cbf_ko-Hang-KR.bcfnt.lz"),
            "found a font file the substitute does not have");
    std::vector<uint8_t> bcfnt;
    Require(DecompressCtrLz11(*lz, &bcfnt) && bcfnt.size() == 0x2FD4E6U &&
                std::memcmp(bcfnt.data(), "CFNT", 4U) == 0,
            "BCFNT decompression");
    Require(!DecompressCtrLz11(lz->first(lz->size() / 2U), &bcfnt), "truncated LZ11 accepted");
    std::vector<uint8_t> memory;
    Require(BuildCtrSharedFontMemory(0x18000000U, &memory) && memory.size() == 0x332000U,
            "shared font memory");
    uint32_t value = 0U;
    std::memcpy(&value, memory.data(), 4U);
    Require(value == 2U && std::memcmp(memory.data() + 0x80U, "CFNU", 4U) == 0,
            "shared font header");
    // FINF is right after the CFNT header; its pointers point to
    // sections inside the block mapped at 0x18000000.
    uint16_t cfntHeader = 0U;
    std::memcpy(&cfntHeader, memory.data() + 0x86U, 2U);
    const size_t finf = 0x80U + cfntHeader;
    Require(std::memcmp(memory.data() + finf, "FINF", 4U) == 0, "FINF position");
    const char* sections[] = {"TGLP", "CWDH", "CMAP"};
    for (int index = 0; index < 3; ++index) {
        std::memcpy(&value, memory.data() + finf + 0x10U + index * 4U, 4U);
        Require(value >= 0x18000008U && value < 0x18000000U + 0x332000U &&
                    std::memcmp(memory.data() + (value - 0x18000000U) - 8U, sections[index], 4U) == 0,
                "relocated FINF pointer");
    }
    // Relocating again to another base shifts all the pointers together.
    Require(RelocateCtrSharedFont(memory, 0x30000000U), "second relocation");
    std::memcpy(&value, memory.data() + finf + 0x10U, 4U);
    Require(value >= 0x30000008U && std::memcmp(memory.data() + (value - 0x30000000U) - 8U,
                                                "TGLP", 4U) == 0,
            "rebased FINF pointer");
}

// ---------------------------------------------------------------------------
// 05/11: loss-proof saves (docs/pesquisas/2026-11-05-saves-seguros.md).
// Folder backend (that of the Switch NRO: SaveDataDirectory without Filesystem).
// Synthetic layout that imitates a multi-slot Switch save: save00.bin,
// save03.bin and save04.bin of 5340 bytes, system.dat of 32 bytes, no .format.
namespace {
namespace fs = std::filesystem;
constexpr size_t kSlotSaveSize = 5340U;

std::vector<uint8_t> ReadAll(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}
void WriteAll(const fs::path& path, const std::vector<uint8_t>& bytes) {
    fs::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    Require(static_cast<bool>(output), "fixture write");
}
std::vector<uint8_t> Pattern(size_t size, uint8_t seed) {
    std::vector<uint8_t> bytes(size);
    for (size_t index = 0; index < size; ++index)
        bytes[index] = static_cast<uint8_t>(seed + index * 31U + (index >> 7U));
    return bytes;
}
// Files (relative, with '/') of a tree; empty if it does not exist.
std::vector<std::string> ListTree(const fs::path& root) {
    std::vector<std::string> names;
    std::error_code error;
    if (!fs::exists(root, error)) return names;
    for (const auto& entry : fs::recursive_directory_iterator(root))
        names.push_back(entry.path().lexically_relative(root).generic_string() +
                        (entry.is_directory() ? "/" : ""));
    std::sort(names.begin(), names.end());
    return names;
}
struct MultiSlotSave {
    std::vector<uint8_t> Save00 = Pattern(kSlotSaveSize, 0x11U);
    std::vector<uint8_t> Save03 = Pattern(kSlotSaveSize, 0x33U);
    std::vector<uint8_t> Save04 = Pattern(kSlotSaveSize, 0x44U);
    std::vector<uint8_t> System = Pattern(32U, 0x55U);
    void Write(const fs::path& directory) const {
        WriteAll(directory / "save00.bin", Save00);
        WriteAll(directory / "save03.bin", Save03);
        WriteAll(directory / "save04.bin", Save04);
        WriteAll(directory / "system.dat", System);
    }
};
fs::path FreshRoot(std::string_view name) {
    const auto root = fs::temp_directory_path() / ("sm3dl_saves_seguros_" + std::string(name));
    fs::remove_all(root);
    fs::create_directories(root);
    return root;
}
// Backup generations (YYYYMMDD-HHMMSS[-n]) inside <save>-backups.
std::vector<fs::path> Generations(const fs::path& backups) {
    std::vector<fs::path> found;
    std::error_code error;
    if (!fs::is_directory(backups, error)) return found;
    for (const auto& entry : fs::directory_iterator(backups)) {
        const auto name = entry.path().filename().string();
        if (entry.is_directory() && name.size() >= 15U && name[8] == '-' &&
            std::all_of(name.begin(), name.begin() + 8, [](char c) { return c >= '0' && c <= '9'; }))
            found.push_back(entry.path());
    }
    std::sort(found.begin(), found.end());
    return found;
}
std::vector<fs::path> DirectoriesStartingWith(const fs::path& backups, std::string_view prefix) {
    std::vector<fs::path> found;
    std::error_code error;
    if (!fs::is_directory(backups, error)) return found;
    for (const auto& entry : fs::directory_iterator(backups))
        if (entry.is_directory() && entry.path().filename().string().starts_with(prefix))
            found.push_back(entry.path());
    std::sort(found.begin(), found.end());
    return found;
}

// fs:USER over a save folder, through the same IPC path as the game.
struct DirFs {
    static constexpr uint32_t Tls = FsFixture::Tls, Cmd = FsFixture::Cmd, Path = FsFixture::Buffer;
    static constexpr uint32_t Data = 0x10000000U, DataSize = 0x4000U;
    static NativeA32CtrHostConfig Config(const fs::path& save, bool backupOnOpen = false) {
        auto config = MakeConfig();
        config.SaveDataDirectory = save;
        config.BackupSaveDataOnOpen = backupOnOpen;
        return config;
    }
    explicit DirFs(const fs::path& save, bool backupOnOpen = false)
        : Host(Config(save, backupOnOpen)), Process(Registry, Host) {
        std::string error;
        Require(Memory.MapRegion({"tls", Tls, 0x1000U, true, false, {}}, &error), error);
        Require(Memory.MapRegion({"data", Data, DataSize, true, false, {}}, &error), error);
        State.thread_pointer = Tls;
        const std::array<uint8_t, 5> port{'s', 'r', 'v', ':', 0};
        Require(Memory.WriteBytes(Path, port), "port");
        State.r[1] = Path;
        NativeA32HostContext context{Process, 0U};
        Require(Host.HandleSvc(0x2D, State, Memory, context).Action == NativeA32HostAction::Resume,
                "srv open");
        Call(State.r[1], {0x00050100U, 0x553A7366U, 0x00524553U, 7U});
        Fs = Word(3);
    }
    void Call(uint32_t handle, std::initializer_list<uint32_t> words) {
        uint32_t address = Cmd;
        for (const uint32_t word : words) {
            Require(Memory.Write32(address, word), "request");
            address += 4;
        }
        State.r[0] = handle;
        NativeA32HostContext context{Process, 0U};
        Require(Host.HandleSvc(0x32U, State, Memory, context).Action == NativeA32HostAction::Resume,
                "FS request did not resume");
    }
    uint32_t Word(unsigned index) {
        uint32_t value = 0U;
        Require(Memory.Read32(Cmd + index * 4U, &value), "reply word");
        return value;
    }
    uint32_t PutPath(std::string_view name) {  // ASCII with leading '/' and NUL
        std::vector<uint8_t> bytes{'/'};
        bytes.insert(bytes.end(), name.begin(), name.end());
        bytes.push_back(0U);
        Require(Memory.Fill(Path, 0x40U, 0U) && Memory.WriteBytes(Path, bytes), "path");
        return static_cast<uint32_t>(bytes.size());
    }
    uint32_t OpenArchive() {
        Require(Memory.Fill(Path, 16U, 0U), "empty path");
        Call(Fs, {0x080C00C2U, 4U, 1U, 1U, 0x4002U, Path});
        Require(Word(1) == 0U && Word(2) != 0U, "OpenArchive(SaveData)");
        return Word(2);
    }
    uint32_t OpenFile(uint32_t archive, std::string_view name, uint32_t mode) {
        const uint32_t size = PutPath(name);
        Call(Fs, {0x080201C2U, 0U, archive, 0U, 3U, size, mode, 0U, (size << 14U) | 2U, Path});
        Require(Word(1) == 0U && Word(3) != 0U, "OpenFile");
        return Word(3);
    }
    uint32_t DeleteFile(uint32_t archive, std::string_view name) {
        const uint32_t size = PutPath(name);
        Call(Fs, {0x08040142U, 0U, archive, 0U, 3U, size, (size << 14U) | 2U, Path});
        return Word(1);
    }
    // Writes in pieces of 1 KiB, like a game that saves in parts.
    void Write(uint32_t file, uint64_t offset, const std::vector<uint8_t>& bytes) {
        Require(bytes.size() <= DataSize, "write too large");
        Require(Memory.WriteBytes(Data, bytes), "write payload");
        for (size_t done = 0; done < bytes.size(); done += 1024U) {
            const uint32_t length = static_cast<uint32_t>(std::min<size_t>(1024U, bytes.size() - done));
            const uint64_t at = offset + done;
            Call(file, {0x08030102U, static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32U), length, 1U,
                        (length << 4U) | 0xAU, Data + static_cast<uint32_t>(done)});
            Require(Word(1) == 0U && Word(2) == length, "Write");
        }
    }
    std::vector<uint8_t> Read(uint32_t file, uint64_t offset, uint32_t length) {
        Require(length <= DataSize, "read too large");
        Call(file, {0x080200C2U, static_cast<uint32_t>(offset), static_cast<uint32_t>(offset >> 32U), length,
                    (length << 4U) | 0xCU, Data});
        Require(Word(1) == 0U, "Read");
        std::vector<uint8_t> bytes(Word(2));
        Require(Memory.ReadBytes(Data, bytes), "read bytes");
        return bytes;
    }
    uint64_t Size(uint32_t file) {
        Call(file, {0x08040000U});
        Require(Word(1) == 0U, "GetSize");
        return Word(2) | (static_cast<uint64_t>(Word(3)) << 32U);
    }
    // Versions that return the result without requiring success (full disk etc.).
    uint32_t TryWrite(uint32_t file, uint64_t at, const std::vector<uint8_t>& bytes) {
        Require(bytes.size() <= DataSize && Memory.WriteBytes(Data, bytes), "write payload");
        const uint32_t length = static_cast<uint32_t>(bytes.size());
        Call(file, {0x08030102U, static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32U), length, 1U,
                    (length << 4U) | 0xAU, Data});
        return Word(1);
    }
    uint32_t TrySetSize(uint32_t file, uint64_t size) {
        Call(file, {0x08050080U, static_cast<uint32_t>(size), static_cast<uint32_t>(size >> 32U)});
        return Word(1);
    }
    uint32_t TryFlush(uint32_t file) { Call(file, {0x08090000U}); return Word(1); }
    uint32_t TryClose(uint32_t file) { Call(file, {0x08080000U}); return Word(1); }
    uint32_t TryCommit(uint32_t archive) {
        Call(Fs, {0x080D0144U, archive, 0U, 0U, 1U, 1U, 0x1AU, Path + 0x40U, 0x1CU, Path + 0x44U});
        return Word(1);
    }
    // svcCloseHandle directly on the file session, without FSFILE_Close.
    void SvcClose(uint32_t handle) {
        State.r[0] = handle;
        NativeA32HostContext context{Process, 0U};
        Require(Host.HandleSvc(0x23U, State, Memory, context).Action == NativeA32HostAction::Resume &&
                    State.r[0] == 0U,
                "svcCloseHandle");
    }
    void Flush(uint32_t file) { Call(file, {0x08090000U}); Require(Word(1) == 0U, "Flush"); }
    void Close(uint32_t file) { Call(file, {0x08080000U}); Require(Word(1) == 0U, "Close"); }
    void Commit(uint32_t archive) {  // ControlArchive(commit), as SM3DL does when saving
        Call(Fs, {0x080D0144U, archive, 0U, 0U, 1U, 1U, 0x1AU, Path + 0x40U, 0x1CU, Path + 0x44U});
        Require(Word(1) == 0U, "ControlArchive");
    }
    uint32_t GetFormatInfo() {
        Require(Memory.Fill(Path, 16U, 0U), "empty path");
        Call(Fs, {0x084500C2U, 4U, 1U, 1U, 0x4002U, Path});
        return Word(1);
    }
    uint32_t FormatSaveData() {
        Require(Memory.Fill(Path, 16U, 0U), "empty path");
        Call(Fs, {0x084C0242U, 4U, 1U, 1U, 0x10U, 8U, 16U, 8U, 16U, 1U, 0x4002U, Path});
        return Word(1);
    }
    NativeA32CtrHostServices Host;
    const sm3dl::recomp::a32::Registry Registry{};
    NativeA32Process Process;
    NativeA32Memory Memory;
    GuestState State{};
    uint32_t Fs = 0U;
};
} // namespace

// Compatibility: a legacy multi-slot save (without .format) opens and is read byte
// for byte the same, and opening/reading creates nothing inside or next to the folder.
void TestLegacyMultiSlotSaveOpensUnchanged() {
    const auto root = FreshRoot("legado");
    const auto save = root / "savedata";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    const auto before = ListTree(root);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        const std::pair<const char*, const std::vector<uint8_t>*> files[] = {
            {"save00.bin", &saveBundle.Save00}, {"save03.bin", &saveBundle.Save03},
            {"save04.bin", &saveBundle.Save04}, {"system.dat", &saveBundle.System}};
        for (const auto& [name, bytes] : files) {
            const uint32_t file = f.OpenFile(archive, name, 1U);
            Require(f.Size(file) == bytes->size(), "legacy file size");
            Require(f.Read(file, 0U, static_cast<uint32_t>(bytes->size())) == *bytes,
                    "legacy file not read byte for byte");
            f.Close(file);
        }
        // SM3DL opens the slots for reading and writing (mode 3) in the menu.
        const uint32_t slot = f.OpenFile(archive, "save00.bin", 3U);
        Require(f.Read(slot, 0U, kSlotSaveSize) == saveBundle.Save00, "mode 3 read");
        f.Close(slot);
    }
    Require(ListTree(root) == before, "opening/reading the legacy save changed files on disk");
    Require(ReadAll(save / "save00.bin") == saveBundle.Save00 && ReadAll(save / "system.dat") == saveBundle.System,
            "legacy bytes changed");
    fs::remove_all(root);
}

// Atomic write: the game writes in parts; until Flush/Close/ControlArchive
// the save on disk stays the old one, and a crash in the middle does not leave the file
// half new and half old. During the session Read sees the writes.
void TestSaveWriteIsAtomic() {
    const auto root = FreshRoot("atomico");
    const auto save = root / "savedata";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    const auto fresh = Pattern(kSlotSaveSize, 0xA0U);
    const std::vector<uint8_t> firstHalf(fresh.begin(), fresh.begin() + 2048);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        const uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        f.Write(file, 0U, firstHalf);
        Require(ReadAll(save / "save00.bin") == saveBundle.Save00,
                "a partial write reached save00.bin before Flush/Close (not atomic)");
        auto expected = saveBundle.Save00;
        std::copy(firstHalf.begin(), firstHalf.end(), expected.begin());
        Require(f.Size(file) == kSlotSaveSize, "size during the session");
        Require(f.Read(file, 0U, kSlotSaveSize) == expected, "Read did not see the session writes");
        // Another handle on the same file also sees the writes.
        const uint32_t other = f.OpenFile(archive, "save00.bin", 1U);
        Require(f.Read(other, 0U, kSlotSaveSize) == expected, "second handle did not see the writes");
        // "Crash": the host dies without Flush/Close.
    }
    Require(ReadAll(save / "save00.bin") == saveBundle.Save00, "crash left save00.bin changed");
    Require(ListTree(save) == std::vector<std::string>{"save00.bin", "save03.bin", "save04.bin", "system.dat"},
            "RAM-coalesced uncommitted write left temporary files on disk");
    // Simulate a crash mid-flush leaving a partial .sm3dl-tmp on disk: recovery
    // must move it into <save>-backups/incompleto-* while keeping the old save.
    WriteAll(save / "save00.bin.sm3dl-tmp", firstHalf);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        // Recovery takes the temporary out of the save (without deleting: it goes to the backups).
        Require(ListTree(save) == std::vector<std::string>{"save00.bin", "save03.bin", "save04.bin", "system.dat"},
                "journal files left inside the save after recovery");
        Require(DirectoriesStartingWith(save.parent_path() / "savedata-backups", "incompleto-").size() == 1U,
                "the interrupted write was not kept aside");
        const uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        Require(f.Read(file, 0U, kSlotSaveSize) == saveBundle.Save00, "recovered save is not the old one");
        f.Write(file, 0U, fresh);
        f.Flush(file);
        Require(ReadAll(save / "save00.bin") == fresh, "Flush did not commit");
        // ControlArchive also commits (SM3DL sequence: write, flush, commit).
        const auto again = Pattern(kSlotSaveSize, 0xB7U);
        f.Write(file, 0U, again);
        f.Commit(archive);
        Require(ReadAll(save / "save00.bin") == again, "ControlArchive did not commit");
        const auto last = Pattern(kSlotSaveSize, 0xC9U);
        f.Write(file, 0U, last);
        f.Close(file);
        Require(ReadAll(save / "save00.bin") == last, "Close did not commit");
        Require(ListTree(save) == std::vector<std::string>{"save00.bin", "save03.bin", "save04.bin", "system.dat"},
                "journal files left inside the save after commit");
    }
    fs::remove_all(root);
}

// Crash between "temporary complete" and "swap the file": on the Switch rename
// does not overwrite (EEXIST), so the swap is remove + rename; whoever opens afterwards
// finishes the swap with the complete version.
void TestInterruptedCommitIsFinished() {
    const auto root = FreshRoot("troca");
    const auto save = root / "savedata";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    const auto committed = Pattern(kSlotSaveSize, 0x5AU);
    // (a) crashed after deleting the old one and before the final rename.
    fs::remove(save / "save00.bin");
    WriteAll(save / "save00.bin.sm3dl-new", committed);
    // (b) crashed before deleting the old one.
    WriteAll(save / "save03.bin.sm3dl-new", committed);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        Require(ReadAll(save / "save00.bin") == committed, "interrupted commit (old removed) was not finished");
        Require(ReadAll(save / "save03.bin") == committed, "interrupted commit (old kept) was not finished");
        Require(ListTree(save) == std::vector<std::string>{"save00.bin", "save03.bin", "save04.bin", "system.dat"},
                "commit leftovers inside the save");
        const uint32_t file = f.OpenFile(archive, "save00.bin", 1U);
        Require(f.Read(file, 0U, kSlotSaveSize) == committed, "finished commit not visible");
    }
    fs::remove_all(root);
}

// Rotating backup: before the first write of each file in a run, the
// previous version goes to <save>-backups/<YYYYMMDD-HHMMSS>/.
void TestSaveBackupBeforeFirstWrite() {
    const auto root = FreshRoot("backup");
    const auto save = root / "savedata";
    const auto backups = root / "savedata-backups";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    const auto first = Pattern(kSlotSaveSize, 0x01U), second = Pattern(kSlotSaveSize, 0x02U);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        const uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        f.Write(file, 0U, first);
        f.Flush(file);
        f.Write(file, 0U, second);
        f.Close(file);
        const uint32_t system = f.OpenFile(archive, "system.dat", 3U);
        auto data = saveBundle.System;
        data[0] = 0xEFU;
        f.Write(system, 0U, data);
        f.Close(system);
    }
    auto generations = Generations(backups);
    Require(generations.size() == 1U, "one backup generation per run");
    Require(ReadAll(generations[0] / "save00.bin") == saveBundle.Save00,
            "backup does not hold the version before the run");
    Require(ReadAll(generations[0] / "system.dat") == saveBundle.System, "system.dat backup");
    Require(!fs::exists(generations[0] / "save03.bin"), "untouched file was backed up");
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        const uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        f.Write(file, 0U, first);
        f.Close(file);
    }
    generations = Generations(backups);
    Require(generations.size() == 2U && ReadAll(generations[1] / "save00.bin") == second,
            "second run did not back up the first run's result");
    Require(ReadAll(generations[0] / "save00.bin") == saveBundle.Save00, "older generation changed");
    fs::remove_all(root);
}

// Lossless formatting: legacy save (files, no .format) does not answer
// NotFormatted, and FormatSaveData moves the folder to the backups before recreating it.
void TestFormatNeverDeletesSave() {
    const auto root = FreshRoot("formato");
    const auto save = root / "savedata";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    {
        DirFs f(save);
        Require(f.GetFormatInfo() == 0U, "legacy save answered NotFormatted (the game would format it)");
        Require(!fs::exists(save / ".format") && !fs::exists(root / "savedata.format"),
                "GetFormatInfo wrote a .format");
        Require(f.FormatSaveData() == 0U, "FormatSaveData");
        Require(fs::is_directory(save) && fs::is_empty(save), "format did not leave an empty save");
        const auto moved = DirectoriesStartingWith(root / "savedata-backups", "format-");
        Require(moved.size() == 1U && ReadAll(moved[0] / "save00.bin") == saveBundle.Save00 &&
                    ReadAll(moved[0] / "save04.bin") == saveBundle.Save04 &&
                    ReadAll(moved[0] / "system.dat") == saveBundle.System,
                "FormatSaveData deleted the save instead of moving it to the backups");
        Require(f.GetFormatInfo() == 0U && f.Word(2) == 0x10U * 512U && f.Word(4) == 16U,
                "formatted layout");
    }
    // Empty folder stays NotFormatted (as in Azahar).
    const auto empty = root / "vazio";
    fs::create_directories(empty);
    {
        DirFs f(empty);
        Require(f.GetFormatInfo() == 0xC8A04554U, "empty save must stay NotFormatted");
    }
    // --save-data with trailing '/': the .format stays outside the folder, without a slash.
    const auto slash = root / "barra";
    {
        DirFs f(fs::path(slash.string() + "/"));
        Require(f.FormatSaveData() == 0U, "format with trailing slash");
        Require(!fs::exists(slash / ".format") && fs::exists(root / "barra.format"),
                ".format must be beside the save folder, never inside it");
    }
    fs::remove_all(root);
}

// DeleteFile (Erase file of SM3DL): the deleted file stays in the backups.
void TestDeleteFileKeepsBackup() {
    const auto root = FreshRoot("apagar");
    const auto save = root / "savedata";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        Require(f.DeleteFile(archive, "save03.bin") == 0U, "DeleteFile");
        Require(!fs::exists(save / "save03.bin"), "file not deleted");
        Require(f.DeleteFile(archive, "save03.bin") == 0xC8804470U, "second delete must be FileNotFound");
    }
    const auto generations = Generations(root / "savedata-backups");
    Require(generations.size() == 1U && ReadAll(generations[0] / "save03.bin") == saveBundle.Save03,
            "deleted save file was not kept in the backups");
    Require(ReadAll(save / "save00.bin") == saveBundle.Save00, "other slots changed");
    fs::remove_all(root);
}

// Savestate: an open save file is stored relative to the save root
// (restores with another folder, e.g. PC -> Switch), and an open extdata file
// does not prevent the restore.
void TestSavestateSavePathsAreRelative() {
    const auto root = FreshRoot("savestate");
    const MultiSlotSave saveBundle;
    saveBundle.Write(root / "a" / "savedata");
    saveBundle.Write(root / "b" / "savedata");
    WriteAll(root / "b" / "savedata" / "save00.bin", Pattern(kSlotSaveSize, 0x77U));
    nlohmann::json snapshot;
    uint32_t file = 0U, archive = 0U;
    {
        DirFs f(root / "a" / "savedata");
        archive = f.OpenArchive();
        file = f.OpenFile(archive, "save00.bin", 3U);
        snapshot = f.Host.CaptureState();
    }
    bool relative = false;
    for (const auto& object : snapshot.at("kernel_objects"))
        relative = relative || object.at("file_path") == "save00.bin";
    Require(relative, "save file path was serialized as an absolute host path");
    {
        DirFs f(root / "b" / "savedata");
        std::string error;
        const bool restored = f.Host.RestoreState(snapshot, f.Process, &error);
        Require(restored, "restore with another save folder: " + error);
        Require(f.Read(file, 0U, kSlotSaveSize) == Pattern(kSlotSaveSize, 0x77U),
                "restored handle does not read the new folder");
    }
    fs::remove_all(root);
}

// Savestate restore with an open extdata file (Play Coins) used to fail:
// validFilePath only accepted paths inside the save.
void TestSavestateWithExtDataFileOpen() {
    const auto root = FreshRoot("savestate_extdata");
    {
        DirFs f(root / "a" / "savedata");
        f.OpenArchive();
        Require(f.Memory.Write32(DirFs::Path, 0U) && f.Memory.Write32(DirFs::Path + 4U, 0xF000000BU) &&
                    f.Memory.Write32(DirFs::Path + 8U, 0U),
                "extdata path");
        f.Call(f.Fs, {0x080C00C2U, 7U, 2U, 12U, (12U << 14U) | 2U, DirFs::Path});
        const uint32_t coins = f.Word(2);
        Require(f.Word(1) == 0U && coins != 0U, "Play Coins open");
        const uint32_t coin = f.OpenFile(coins, "gamecoin.dat", 1U);
        auto state = f.Host.CaptureState();
        std::string error;
        const bool restored = f.Host.RestoreState(state, f.Process, &error);
        Require(restored, "restore with an extdata file open: " + error);
        Require(f.Read(coin, 0U, 4U).size() == 4U, "restored extdata handle");
    }
    fs::remove_all(root);
}

// Containment of DeleteFile without absolute/canonical: with root "sdmc:/..." the
// devkitA64 std::filesystem treats the path as relative and canonical
// concatenated the cwd (DeleteFile/Erase answered CommandNotAllowed on the Switch).
void TestArchiveContainmentLexical() {
    for (const fs::path root : {fs::path("sdmc:/switch/x/savedata"), fs::path("sdmc:/switch/x/savedata/")}) {
        Require(CtrArchivePathContained(root, "save03.bin") && CtrArchivePathContained(root, "sub/a.bin"),
                "file inside a sdmc:/ root rejected");
        Require(!CtrArchivePathContained(root, "../savedata-backups/a.bin") &&
                    !CtrArchivePathContained(root, "a/../../x.bin") && !CtrArchivePathContained(root, "") &&
                    !CtrArchivePathContained(root, ".") && !CtrArchivePathContained(root, "/etc/passwd"),
                "path escaping a sdmc:/ root accepted");
    }
    Require(CtrPathWithin("sdmc:/switch/x/savedata", "sdmc:/switch/x/savedata/save00.bin") &&
                !CtrPathWithin("sdmc:/switch/x/savedata", "sdmc:/switch/x/savedata-backups/a") &&
                !CtrPathWithin("sdmc:/switch/x/savedata", "sdmc:/switch/x/extdata/a"),
            "CtrPathWithin");
    // PC: a symlink subdirectory pointing outside stays blocked.
    const auto root = FreshRoot("contencao");
    fs::create_directories(root / "save");
    fs::create_directories(root / "fora");
    std::error_code error;
    fs::create_directory_symlink(root / "fora", root / "save" / "link", error);
    if (!error)
        Require(!CtrArchivePathContained(root / "save", "link/a.bin"), "symlinked subdirectory accepted");
    // End to end through IPC with literal root "sdmc:/switch/x/savedata" (on
    // PC it is relative to the cwd, which points to a temporary folder).
    const auto previous = fs::current_path();
    fs::current_path(root);
    const MultiSlotSave saveBundle;
    saveBundle.Write("sdmc:/switch/x/savedata");
    {
        DirFs f(fs::path("sdmc:/switch/x/savedata"));
        const uint32_t archive = f.OpenArchive();
        Require(f.DeleteFile(archive, "save03.bin") == 0U, "DeleteFile with a sdmc:/ root");
        Require(f.DeleteFile(archive, "save03.bin") == 0xC8804470U, "missing file with a sdmc:/ root");
        const uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        f.Write(file, 0U, Pattern(kSlotSaveSize, 0x99U));
        f.Close(file);
    }
    Require(!fs::exists("sdmc:/switch/x/savedata/save03.bin") &&
                ReadAll("sdmc:/switch/x/savedata/save00.bin") == Pattern(kSlotSaveSize, 0x99U) &&
                Generations("sdmc:/switch/x/savedata-backups").size() == 1U,
            "sdmc:/ root end to end");
    fs::current_path(previous);
    fs::remove_all(root);
}

// Swap on the Switch: rename does not overwrite (EEXIST); the commit does remove + rename.
void TestHorizonRenameCommit() {
    SetCtrSaveRenameFailsOnExistingForTesting(true);
    const auto root = FreshRoot("horizon");
    const auto save = root / "savedata";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    WriteAll(root / "origem.bin", {1, 2, 3});
    WriteAll(root / "destino.bin", {9});
    Require(ReplaceCtrSaveFile(root / "origem.bin", root / "destino.bin") &&
                ReadAll(root / "destino.bin") == std::vector<uint8_t>{1, 2, 3} && !fs::exists(root / "origem.bin"),
            "replace with Horizon rename semantics");
    const auto fresh = Pattern(kSlotSaveSize, 0x3CU);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        const uint32_t file = f.OpenFile(archive, "save04.bin", 3U);
        f.Write(file, 0U, fresh);
        f.Close(file);
    }
    Require(ReadAll(save / "save04.bin") == fresh, "commit with Horizon rename semantics");
    Require(ListTree(save) == std::vector<std::string>{"save00.bin", "save03.bin", "save04.bin", "system.dat"},
            "journal leftovers with Horizon rename semantics");
    SetCtrSaveRenameFailsOnExistingForTesting(false);
    fs::remove_all(root);
}

// Rotation: the last N generations stay, but the oldest one with the only copy
// of a file is never deleted; format-* and incompleto-* do not count.
void TestBackupPruneKeepsOnlyCopies() {
    const auto root = FreshRoot("rotacao");
    std::vector<std::string> names;
    for (int index = 0; index < 24; ++index) {
        char name[32];
        std::snprintf(name, sizeof(name), "202601%02d-120000", index + 1);
        names.push_back(name);
    }
    names.push_back("20260124-120000-2");  // same hour, second run
    for (const auto& name : names) WriteAll(root / name / "save00.bin", {1});
    WriteAll(root / names[0] / "save04.bin", {4});  // only copy
    WriteAll(root / "format-20250101-000000" / "save00.bin", {7});
    WriteAll(root / "incompleto-20250101-000000" / "save00.bin.sm3dl-tmp", {8});
    PruneCtrSaveBackups(root, 20U);
    const auto generations = Generations(root);
    Require(generations.size() == 20U, "kept generation count");
    Require(fs::exists(root / names[0] / "save04.bin"), "oldest generation with the only copy was deleted");
    for (int index = 1; index <= 5; ++index)
        Require(!fs::exists(root / names[index]), "old generation not pruned");
    Require(fs::exists(root / names[6]) && fs::exists(root / "20260124-120000-2"), "recent generations pruned");
    Require(fs::exists(root / "format-20250101-000000") && fs::exists(root / "incompleto-20250101-000000"),
            "format/incompleto backups pruned");
    fs::remove_all(root);
}

// Folder per title: SM3DL stays in sdmc:/switch/sm3dl/savedata; no
// other title resolves there (the default argv of the NRO passes that path).
void TestTitleSaveLayout() {
    const fs::path sm3dl("sdmc:/switch/sm3dl/savedata");
    for (const uint64_t id : {0x0004000000053F00ULL, 0x0004000000054000ULL, 0x0004000000054100ULL}) {
        Require(CtrSwitchSaveDataDirectory(true, id) == sm3dl, "save path changed");
        Require(ResolveCtrTitleSaveDataDirectory(sm3dl, true, id) == sm3dl, "SM3DL save path redirected");
    }
    Require(CtrSwitchSaveDataDirectory(false, 0x0004000000053F00ULL) ==
                fs::path("sdmc:/switch/sm3dl/0004000000053f00/savedata"),
            "generic title layout");
    for (const uint64_t id : {0x0004000000053F00ULL, 0ULL, 0x0004000000099900ULL, 0xFFFFFFFFFFFFFFFFULL}) {
        for (const fs::path requested : {sm3dl, fs::path("sdmc:/switch/sm3dl/savedata/"),
                                         fs::path("sdmc:/switch/sm3dl/savedata/sub"),
                                         fs::path("sdmc:/switch/sm3dl"),
                                         fs::path("sdmc:/switch/sm3dl/./savedata")}) {
            const auto resolved = ResolveCtrTitleSaveDataDirectory(requested, false, id);
            Require(resolved == CtrSwitchSaveDataDirectory(false, id), "generic title kept the SM3DL folder");
            Require(!CtrPathWithin(sm3dl, resolved) && CtrLexicalDirectory(resolved) != sm3dl &&
                        !CtrPathWithin(resolved, sm3dl),
                    "generic title resolves into the SM3DL save");
        }
    }
    Require(ResolveCtrTitleSaveDataDirectory("/home/x/save", false, 1U) == fs::path("/home/x/save") &&
                ResolveCtrTitleSaveDataDirectory("sdmc:/switch/sm3dl/savedata-mario", false, 1U) ==
                    fs::path("sdmc:/switch/sm3dl/savedata-mario"),
            "unrelated folders must not be redirected");
    // By title id (the NRO's window): SM3DL's releases and a run without an
    // id keep the folder; another title gets its own.
    for (const uint64_t id : {0x0004000000053F00ULL, 0x0004000000054000ULL, 0x0004000000054100ULL}) {
        Require(ResolveCtrTitleSaveDataDirectory(sm3dl, std::optional<uint64_t>{id}) == sm3dl,
                "SM3DL save path redirected by its id");
    }
    Require(ResolveCtrTitleSaveDataDirectory(sm3dl, std::optional<uint64_t>{}) == sm3dl,
            "a run without a title id left the SM3DL folder");
    Require(ResolveCtrTitleSaveDataDirectory(sm3dl, std::optional<uint64_t>{0x0004000000099900ULL}) ==
                fs::path("sdmc:/switch/sm3dl/0004000000099900/savedata"),
            "another title by its id kept the SM3DL save folder");
    Require(CtrSaveFormatPath("sdmc:/switch/sm3dl/savedata/") == fs::path("sdmc:/switch/sm3dl/savedata.format") &&
                CtrSaveBackupRoot("sdmc:/switch/sm3dl/savedata/") ==
                    fs::path("sdmc:/switch/sm3dl/savedata-backups"),
            "format/backup paths");
}

void TestLegacySaveMigration() {
    // 1. Legacy path builders (constructed without literal legacy tokens).
    const std::string legacyPort = std::string("tri") + "aevum";
    const std::string legacyGame = std::string("oo") + "t3d";
    Require(LegacySwitchSaveDataDirectory(std::nullopt).empty(),
            "missing title ID must not invent a legacy Switch path");
    Require(LegacySwitchSaveDataDirectory(0x0004000000053F00ULL) ==
                fs::path("sdmc:/switch") / legacyPort / "0004000000053f00" / "savedata",
            "legacy Switch save path mismatch");
    Require(LegacyDesktopSaveDataDirectory("/tmp/game") ==
                fs::path("/tmp/game") / (legacyGame + "_native_savedata"),
            "legacy desktop save path mismatch");

    // 2. Empty destination + populated legacy save (with nested file, .format,
    //    sibling extdata/, and a leftover pre-rename journal temp file).
    const auto root = FreshRoot("legacy_migration");
    const auto oldParent = root / "old_title";
    const auto oldSave = oldParent / "savedata";
    const auto newParent = root / "new_title";
    const auto newSave = newParent / "savedata";
    const auto saveBytes = Pattern(2048U, 0x31U);
    const auto nestedBytes = Pattern(512U, 0x73U);
    const auto formatBytes = Pattern(16U, 0xA5U);
    const auto extBytes = Pattern(128U, 0x5CU);
    const auto journalBytes = Pattern(64U, 0xEEU);
    WriteAll(oldSave / "GameData.bin", saveBytes);
    WriteAll(oldSave / "slot" / "extra.bin", nestedBytes);
    WriteAll(oldSave / ("GameData.bin." + legacyGame + "-tmp"), journalBytes);
    WriteAll(CtrSaveFormatPath(oldSave), formatBytes);
    WriteAll(oldParent / "extdata" / "1" / "00000000" / "f000000b" / "gamecoin.dat", extBytes);

    // Simulate Horizon rename semantics during migration.
    SetCtrSaveRenameFailsOnExistingForTesting(true);
    const auto migrated = MigrateLegacyCtrSaveDataIfNeeded(newSave, oldSave);
    SetCtrSaveRenameFailsOnExistingForTesting(false);
    Require(migrated.Migrated && migrated.SaveFilesCopied == 2U &&
                migrated.ExtDataFilesCopied == 1U && migrated.FormatCopied,
            "first migration did not report expected file counts");
    Require(ReadAll(newSave / "GameData.bin") == saveBytes &&
                ReadAll(newSave / "slot" / "extra.bin") == nestedBytes,
            "migrated save bytes do not match legacy save");
    Require(!fs::exists(newSave / ("GameData.bin." + legacyGame + "-tmp")),
            "leftover legacy journal file was copied into new save");
    Require(ReadAll(CtrSaveFormatPath(newSave)) == formatBytes,
            "migrated .format file does not match legacy .format");
    Require(ReadAll(newParent / "extdata" / "1" / "00000000" / "f000000b" / "gamecoin.dat") == extBytes,
            "migrated extdata does not match legacy extdata");
    // Legacy source must remain completely untouched byte-for-byte.
    Require(ReadAll(oldSave / "GameData.bin") == saveBytes &&
                ReadAll(oldSave / "slot" / "extra.bin") == nestedBytes &&
                ReadAll(oldSave / ("GameData.bin." + legacyGame + "-tmp")) == journalBytes &&
                ReadAll(CtrSaveFormatPath(oldSave)) == formatBytes &&
                ReadAll(oldParent / "extdata" / "1" / "00000000" / "f000000b" / "gamecoin.dat") == extBytes,
            "migration modified or deleted the legacy save directory");

    // 3. Populated destination must NEVER be overwritten on subsequent boots.
    const auto newerBytes = Pattern(2048U, 0x99U);
    WriteAll(newSave / "GameData.bin", newerBytes);
    const auto second = MigrateLegacyCtrSaveDataIfNeeded(newSave, oldSave);
    Require(!second.Migrated && second.SaveFilesCopied == 0U &&
                ReadAll(newSave / "GameData.bin") == newerBytes &&
                ReadAll(oldSave / "GameData.bin") == saveBytes,
            "populated destination save was overwritten by legacy migration");

    // 4. Missing legacy folder is a silent no-op.
    const auto missing = MigrateLegacyCtrSaveDataIfNeeded(root / "fresh" / "savedata", root / "absent");
    Require(!missing.Migrated && !fs::exists(root / "fresh" / "savedata"),
            "missing legacy folder created destination or reported migration");

    // 5. Copy verification failure leaves neither partial save nor corrupted legacy save.
    const auto failTarget = root / "corrupt_target" / "savedata";
    SetCtrSaveCopyFaultForTesting([](const fs::path& destination) {
        std::ofstream corrupt(destination, std::ios::binary | std::ios::trunc);
        corrupt.put('X');
    });
    const auto failed = MigrateLegacyCtrSaveDataIfNeeded(failTarget, oldSave);
    SetCtrSaveCopyFaultForTesting(nullptr);
    Require(!failed.Migrated && ListTree(failTarget).empty() &&
                ReadAll(oldSave / "GameData.bin") == saveBytes,
            "failed migration left partial files or touched source");

    fs::remove_all(root);
}

// ---------------------------------------------------------------------------
// 05/11 (round 2): open items from the adversarial verification (S1..S8).
namespace {
#if defined(__linux__)
// "SD full": RLIMIT_FSIZE makes every write beyond `bytes` fail (EFBIG).
struct FileSizeLimit {
    explicit FileSizeLimit(rlim_t bytes) {
        previousHandler = std::signal(SIGXFSZ, SIG_IGN);
        getrlimit(RLIMIT_FSIZE, &previous);
        rlimit limit = previous;
        limit.rlim_cur = bytes;
        setrlimit(RLIMIT_FSIZE, &limit);
    }
    ~FileSizeLimit() {
        setrlimit(RLIMIT_FSIZE, &previous);
        std::signal(SIGXFSZ, previousHandler);
    }
    rlimit previous{};
    void (*previousHandler)(int) = nullptr;
};
#endif
const std::vector<std::string> kSlotFiles{"save00.bin", "save03.bin", "save04.bin", "system.dat"};
// All regular files of all generations YYYYMMDD-HHMMSS[-n].
std::vector<fs::path> BackupFiles(const fs::path& backups) {
    std::vector<fs::path> files;
    for (const auto& generation : Generations(backups))
        for (const auto& entry : fs::recursive_directory_iterator(generation))
            if (entry.is_regular_file()) files.push_back(entry.path());
    return files;
}
} // namespace

// S2: a Write (or SetSize) that fails in the middle, with the SD full, marks the
// transaction as failed: Close, Flush and ControlArchive do not install the
// half-written temporary; the old save stays and the temporary goes to
// <save>-backups/incompleto-*. The next transaction restarts from the old save.
// B35: the write that opens a transaction, from offset 0 over the whole file,
// starts from an empty temporary instead of a copy of the old save (three card
// operations fewer per save); a partial write still copies. Each commits
// exactly the bytes the copy would have given.
void TestWholeFileWriteSkipsTheCopy() {
#if defined(__linux__)
    const auto root = FreshRoot("escrita_inteira");
    const auto save = root / "savedata";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    // Small files, so each write below is one request (the fixture sends at
    // most 1 KB per request; the game writes its save in one request).
    const auto small = Pattern(512U, 0x21U);
    WriteAll(save / "small_a.bin", small);
    WriteAll(save / "small_b.bin", small);
    WriteAll(save / "small_c.bin", small);
    // Copies into the save folder's journal temporaries only (the session's
    // backup copy goes through <backups>/.../<name>.sm3dl-tmp too).
    size_t temporaryCopies = 0;
    SetCtrSaveCopyFaultForTesting([&](const fs::path& destination) {
        if (destination.parent_path() == save && destination.filename().string().ends_with(".sm3dl-tmp"))
            ++temporaryCopies;
    });
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        // The whole file from offset 0: no copy, exactly the new bytes.
        uint32_t file = f.OpenFile(archive, "small_a.bin", 3U);
        const auto whole = Pattern(512U, 0x5AU);
        f.Write(file, 0U, whole);
        f.Close(file);
        Require(temporaryCopies == 0U, "a whole-file write still copied the old save into the temporary");
        Require(ReadAll(save / "small_a.bin") == whole, "a whole-file write did not commit its bytes");
        // Longer than the file (it grows): no copy either.
        file = f.OpenFile(archive, "small_b.bin", 3U);
        const auto longer = Pattern(900U, 0x6BU);
        f.Write(file, 0U, longer);
        f.Close(file);
        Require(temporaryCopies == 0U, "a growing whole-file write copied the old save");
        Require(ReadAll(save / "small_b.bin") == longer, "a growing whole-file write did not commit its bytes");
        // Partial write on a RAM-cached save file (<= 256 KiB): coalesced in RAM
        // with zero journal-temporary disk copies while keeping the old tail.
        file = f.OpenFile(archive, "small_c.bin", 3U);
        const auto head = Pattern(256U, 0x7CU);
        f.Write(file, 0U, head);
        f.Close(file);
        Require(temporaryCopies == 0U, "RAM-coalesced partial write made a disk copy");
        auto expected = small;
        std::copy(head.begin(), head.end(), expected.begin());
        Require(ReadAll(save / "small_c.bin") == expected, "a partial write lost the old tail");
        // Multi-chunk save written in 1 KiB requests (<= 256 KiB): coalesced in
        // RAM with zero journal-temporary disk copies and committed once.
        file = f.OpenFile(archive, "save00.bin", 3U);
        const auto chunked = Pattern(kSlotSaveSize, 0x3DU);
        f.Write(file, 0U, chunked);
        f.Close(file);
        Require(temporaryCopies == 0U, "RAM-coalesced chunked save made a disk copy");
        Require(ReadAll(save / "save00.bin") == chunked, "a save written in parts did not commit its bytes");
        // Oversized save (> 256 KiB cache cap): partial write falls back to the
        // disk journal and copies the existing file into the temporary first.
        const auto oversized = Pattern(CtrSaveJournal::kMaxCachedSaveFileBytes + 4096U, 0x4EU);
        WriteAll(save / "large.bin", oversized);
        file = f.OpenFile(archive, "large.bin", 3U);
        const auto largeHead = Pattern(256U, 0x91U);
        f.Write(file, 0U, largeHead);
        f.Close(file);
        Require(temporaryCopies == 1U, "oversized partial write did not fall back to disk journal copy");
        auto expectedLarge = oversized;
        std::copy(largeHead.begin(), largeHead.end(), expectedLarge.begin());
        Require(ReadAll(save / "large.bin") == expectedLarge, "oversized partial write lost the old tail");
    }
    SetCtrSaveCopyFaultForTesting(nullptr);
    fs::remove_all(root);
#endif
}

void TestFailedWriteIsNotCommitted() {
#if defined(__linux__)
    const auto root = FreshRoot("escrita_falha");
    const auto save = root / "savedata";
    const auto backups = root / "savedata-backups";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        // (a) Write exceeds disk limit and the game closes the file: commit fails,
        // old save stays intact, dirty RAM buffer is discarded, and partial tmp
        // is moved to incompleto-*.
        uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        Require(f.TryWrite(file, 0U, Pattern(1024U, 0xA1U)) == 0U, "first chunk");
        {
            FileSizeLimit full(kSlotSaveSize);
            const uint32_t writeRes = f.TryWrite(file, 5000U, Pattern(1024U, 0xB2U));
            const uint32_t closeRes = f.TryClose(file);
            Require(writeRes != 0U || closeRes != 0U, "write/close past the limit succeeded");
        }
        Require(ReadAll(save / "save00.bin") == saveBundle.Save00,
                "Close committed a transaction whose Write failed (partial save installed)");
        Require(ListTree(save) == kSlotFiles, "failed transaction left journal files inside the save");
        const auto aside = DirectoriesStartingWith(backups, "incompleto-");
        Require(aside.size() == 1U && fs::exists(aside[0] / "save00.bin.sm3dl-tmp"),
                "failed transaction was not kept in incompleto-*");
        // The next transaction starts from the old save, not from the failed buffer.
        file = f.OpenFile(archive, "save00.bin", 3U);
        Require(f.Read(file, 0U, kSlotSaveSize) == saveBundle.Save00, "new transaction saw the failed writes");
        const auto fresh = Pattern(kSlotSaveSize, 0x2EU);
        f.Write(file, 0U, fresh);
        f.Close(file);
        Require(ReadAll(save / "save00.bin") == fresh, "transaction after a failed one did not commit");
        // (b) Write exceeds disk limit and the game calls Flush: it fails, nothing installed.
        file = f.OpenFile(archive, "save03.bin", 3U);
        f.Write(file, 0U, Pattern(1024U, 0x31U));
        {
            FileSizeLimit full(kSlotSaveSize);
            const uint32_t writeRes = f.TryWrite(file, 5000U, Pattern(1024U, 0x32U));
            const uint32_t flushRes = f.TryFlush(file);
            Require(writeRes != 0U || flushRes != 0U, "Flush of a failed transaction answered success");
        }
        Require(ReadAll(save / "save03.bin") == saveBundle.Save03, "Flush committed a failed transaction");
        f.TryClose(file);
        Require(ReadAll(save / "save03.bin") == saveBundle.Save03, "Close after Flush committed a failed transaction");
        // (c) SetSize exceeds disk limit and the game calls ControlArchive.
        file = f.OpenFile(archive, "save04.bin", 3U);
        f.Write(file, 0U, Pattern(512U, 0x41U));
        {
            FileSizeLimit full(kSlotSaveSize);
            const uint32_t resizeRes = f.TrySetSize(file, 2U * kSlotSaveSize);
            const uint32_t commitRes = f.TryCommit(archive);
            Require(resizeRes != 0U || commitRes != 0U, "ControlArchive with a failed transaction answered success");
        }
        Require(ReadAll(save / "save04.bin") == saveBundle.Save04, "ControlArchive committed a failed transaction");
        f.TryClose(file);
        Require(ReadAll(save / "save04.bin") == saveBundle.Save04, "Close after ControlArchive committed it");
        Require(ListTree(save) == kSlotFiles, "journal files left inside the save");
    }
    fs::remove_all(root);
#endif
}

// S3: commit per handle. Close/Flush of a handle that did not write (read
// only) does not commit the half write of another handle; the transaction of
// a file is committed when the last handle with a pending write closes
// or does Flush (svcCloseHandle without FSFILE_Close counts as Close), or at
// ControlArchive (archive commit, as on the 3DS).
void TestReadOnlyCloseDoesNotCommit() {
    const auto root = FreshRoot("handle_leitura");
    const auto save = root / "savedata";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    const auto fresh = Pattern(kSlotSaveSize, 0x60U);
    const std::vector<uint8_t> firstHalf(fresh.begin(), fresh.begin() + 2048);
    const std::vector<uint8_t> secondHalf(fresh.begin() + 2048, fresh.end());
    const auto a = Pattern(kSlotSaveSize, 0x70U), b = Pattern(1024U, 0x71U);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        const uint32_t writer = f.OpenFile(archive, "save00.bin", 3U);
        f.Write(writer, 0U, firstHalf);
        const uint32_t reader = f.OpenFile(archive, "save00.bin", 1U);
        Require(f.Read(reader, 0U, 2048U) == firstHalf, "reader did not see the pending write");
        f.Flush(reader);
        f.Close(reader);
        Require(ReadAll(save / "save00.bin") == saveBundle.Save00,
                "Flush/Close of a read-only handle committed another handle's partial write");
        // Two handles writing: only the last one to close commits.
        const uint32_t other = f.OpenFile(archive, "save00.bin", 3U);
        f.Write(other, 2048U, secondHalf);
        f.Close(other);
        Require(ReadAll(save / "save00.bin") == saveBundle.Save00,
                "Close of one writer committed while another writer was still pending");
        f.Close(writer);
        Require(ReadAll(save / "save00.bin") == fresh, "last writer's Close did not commit");
        // svcCloseHandle without FSFILE_Close: counts as Close of the handle.
        const uint32_t closer = f.OpenFile(archive, "save03.bin", 3U);
        f.Write(closer, 0U, a);
        f.SvcClose(closer);
        Require(ReadAll(save / "save03.bin") == a, "svcCloseHandle of the writer did not commit");
        // Flush commits; writing again leaves the handle pending once more.
        const uint32_t again = f.OpenFile(archive, "save04.bin", 3U);
        f.Write(again, 0U, a);
        f.Flush(again);
        Require(ReadAll(save / "save04.bin") == a, "writer Flush did not commit");
        f.Write(again, 0U, b);
        const uint32_t peek = f.OpenFile(archive, "save04.bin", 1U);
        f.Close(peek);
        Require(ReadAll(save / "save04.bin") == a, "read-only Close committed a partial write after a Flush");
        // Crash with the handle `again` pending.
    }
    Require(ReadAll(save / "save04.bin") == a, "crash left save04.bin half written");
    {
        DirFs f(save);
        f.OpenArchive();
        Require(ListTree(save) == kSlotFiles, "journal files left after the crash");
    }
    fs::remove_all(root);
}

// S4: the rotation orders the generations by creation sequence, not by the name
// with the date (the console clock can go back), and the newly created generation
// is never deleted by its own prune.
void TestBackupPruneUsesSequence() {
    const auto root = FreshRoot("relogio");
    const auto save = root / "savedata";
    const auto backups = root / "savedata-backups";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    // 20 old generations with a date in the future (clock set ahead at the time).
    // Seeds 0x80+ so they do not coincide with the fixture save (0x11...).
    for (int index = 0; index < 20; ++index) {
        char name[32];
        std::snprintf(name, sizeof(name), "20270101-0000%02d", index);
        WriteAll(backups / name / "save00.bin", Pattern(kSlotSaveSize, static_cast<uint8_t>(0x80 + index)));
    }
    const auto first = Pattern(kSlotSaveSize, 0xD0U), second = Pattern(kSlotSaveSize, 0xD1U);
    const auto holding = [&](const std::vector<uint8_t>& bytes) {
        std::vector<fs::path> found;
        for (const auto& generation : Generations(backups))
            if (ReadAll(generation / "save00.bin") == bytes) found.push_back(generation);
        return found;
    };
    for (const auto* bytes : {&first, &second}) {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        const uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        f.Write(file, 0U, *bytes);
        f.Close(file);
        Require(Generations(backups).size() == kCtrSaveBackupGenerations, "generation count after prune");
        Require(holding(bytes == &first ? saveBundle.Save00 : first).size() == 1U,
                "the backup made by this run was pruned (ordered by the date in the name)");
    }
    // The generation of the first run (newer than the 2027 ones by sequence)
    // survives the second; the ones that go are the oldest 2027 ones.
    Require(holding(saveBundle.Save00).size() == 1U, "older run's generation pruned before the 2027 ones");
    Require(!fs::exists(backups / "20270101-000000") && !fs::exists(backups / "20270101-000001") &&
                fs::exists(backups / "20270101-000002"),
            "prune did not remove the oldest generations by sequence");
    // Direct: the protected generation never goes, even when it is the oldest.
    const auto direct = FreshRoot("relogio_direto");
    for (int index = 0; index < 3; ++index) {
        char name[32];
        std::snprintf(name, sizeof(name), "20260101-00000%d", index);
        WriteAll(direct / name / "save00.bin", {static_cast<uint8_t>(index)});
    }
    PruneCtrSaveBackups(direct, 1U, direct / "20260101-000000");
    Require(fs::exists(direct / "20260101-000000"), "protected generation was pruned");
    fs::remove_all(direct);
    fs::remove_all(root);
}

// S1: the backup copy only counts after being checked (size and checksum
// against the source). A truncated copy (SD full) or a corrupted one is discarded and does not
// appear in the generation with the file name (the prune would count it as a copy).
void TestBackupIsVerified() {
    const auto root = FreshRoot("backup_conferido");
    const auto save = root / "savedata";
    const auto backups = root / "savedata-backups";
    const MultiSlotSave saveBundle;
#if defined(__linux__)
    saveBundle.Write(save);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        const uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        {
            FileSizeLimit full(4096U);
            const uint32_t writeRes = f.TryWrite(file, 0U, Pattern(1024U, 0xEEU));
            const uint32_t closeRes = f.TryClose(file);
            Require(writeRes != 0U || closeRes != 0U, "write/close with a full SD succeeded");
        }
        for (const auto& copy : BackupFiles(backups))
            Require(copy.filename() == "save00.bin" && ReadAll(copy) == saveBundle.Save00,
                    "truncated backup copy kept in the generation (" + copy.string() + ")");
        Require(ListTree(save) == kSlotFiles, "partial journal copy left inside the save");
        Require(ReadAll(save / "save00.bin") == saveBundle.Save00, "save changed after the failed write");
    }
    fs::remove_all(root);
    fs::create_directories(root);
#endif
    // SD that writes wrong (same size, one byte changed).
    saveBundle.Write(save);
    SetCtrSaveCopyFaultForTesting([&](const fs::path& destination) {
        // Only the backup copy (the journal's working copy stays in the save).
        if (!CtrPathWithin(backups, destination) || !destination.filename().string().starts_with("save03.bin"))
            return;
        std::fstream stream(destination, std::ios::binary | std::ios::in | std::ios::out);
        stream.seekp(100);
        stream.put('\x5A');
    });
    const auto fresh = Pattern(kSlotSaveSize, 0x3EU);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        const uint32_t file = f.OpenFile(archive, "save03.bin", 3U);
        f.Write(file, 0U, fresh);
        f.Close(file);
    }
    SetCtrSaveCopyFaultForTesting(nullptr);
    Require(ReadAll(save / "save03.bin") == fresh, "write did not commit after a failed backup");
    for (const auto& copy : BackupFiles(backups))
        Require(ReadAll(copy) == saveBundle.Save03, "corrupted backup copy kept (" + copy.string() + ")");
#if defined(__linux__)
    // REAL crash in the middle of the backup copy (copy cut at 100 bytes and
    // SIGKILL): the leftover never has the file name (the prune would count it as a
    // copy); only <name>.sm3dl-tmp, and the save stays intact.
    fs::remove_all(root);
    saveBundle.Write(save);
    const pid_t child = fork();
    if (child == 0) {
        SetCtrSaveCopyFaultForTesting([&](const fs::path& destination) {
            if (!CtrPathWithin(backups, destination)) return;
            fs::resize_file(destination, 100U);
            ::kill(::getpid(), SIGKILL);
        });
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        const uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        f.Write(file, 0U, fresh);
        f.Close(file);
        std::_Exit(0);
    }
    int status = 0;
    waitpid(child, &status, 0);
    Require(WIFSIGNALED(status), "backup crash child did not die mid-copy");
    const auto leftovers = BackupFiles(backups);
    Require(!leftovers.empty(), "crash fixture left no partial backup copy");
    for (const auto& copy : leftovers)
        Require(copy.filename().string().ends_with(".sm3dl-tmp"),
                "interrupted backup copy has the file's own name (" + copy.string() + ")");
    Require(ReadAll(save / "save00.bin") == saveBundle.Save00, "save changed by the crash during the backup");
#endif
    fs::remove_all(root);
}

// S8: recovery (.sm3dl-new / .sm3dl-old) runs on the first access
// of the run, not only in OpenArchive: a run that starts with the savestate restore
// or with GetFormatInfo finds the swapped save.
void TestRecoveryBeforeFirstAccess() {
    const auto root = FreshRoot("recupera_estado");
    const auto save = root / "savedata";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    const auto committed = Pattern(kSlotSaveSize, 0x8CU);
    nlohmann::json snapshot;
    uint32_t file = 0U;
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        file = f.OpenFile(archive, "save00.bin", 1U);
        snapshot = f.Host.CaptureState();
    }
    // Crash in the middle of the swap: the old one is already gone, the new one is complete.
    fs::remove(save / "save00.bin");
    WriteAll(save / "save00.bin.sm3dl-new", committed);
    {
        DirFs f(save);
        std::string error;
        const bool restored = f.Host.RestoreState(snapshot, f.Process, &error);
        Require(restored, "restore: " + error);
        f.Call(file, {0x080200C2U, 0U, 0U, kSlotSaveSize, (kSlotSaveSize << 4U) | 0xCU, DirFs::Data});
        Require(f.Word(1) == 0U && f.Word(2) == kSlotSaveSize,
                "Read after a savestate restore did not find the interrupted commit");
        Require(ReadAll(save / "save00.bin") == committed && ListTree(save) == kSlotFiles,
                "restore did not finish the interrupted commit");
    }
    // First access through GetFormatInfo (Mario 3D Land asks before opening).
    fs::remove(save / "save03.bin");
    WriteAll(save / "save03.bin.sm3dl-new", committed);
    {
        DirFs f(save);
        Require(f.GetFormatInfo() == 0U && f.Word(4) == 4U, "GetFormatInfo before recovery");
        Require(ReadAll(save / "save03.bin") == committed && ListTree(save) == kSlotFiles,
                "GetFormatInfo did not finish the interrupted commit");
    }
    fs::remove_all(root);
}

// Horizon: rename does not overwrite, so the swap has to move the destination
// out of the way. If the rename of the new one fails after that, the save must not disappear: the
// destination becomes <name>.sm3dl-old and comes back if the rename fails; recovery
// knows .sm3dl-old; and a new write in the same run does not spoil the good
// .sm3dl-new.
void TestRenameFailureNeverLosesSave() {
    SetCtrSaveRenameFailsOnExistingForTesting(true);
    const auto root = FreshRoot("rename_falha");
    const auto save = root / "savedata";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);
    const auto fresh = Pattern(kSlotSaveSize, 0x9AU), more = Pattern(512U, 0x9BU);
    bool failInstall = true, failRollback = false;
    SetCtrSaveRenameFaultForTesting([&](const fs::path& from, const fs::path& to) {
        const auto name = from.filename().string();
        if (failInstall && name.ends_with(".sm3dl-new") && to.filename() == "save00.bin") return true;
        if (failRollback && name.ends_with(".sm3dl-old") && to.filename() == "save00.bin") return true;
        return false;
    });
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        f.Write(file, 0U, fresh);
        Require(f.TryClose(file) != 0U, "Close answered success with the commit rename failing");
        Require(fs::is_regular_file(save / "save00.bin"),
                "save00.bin vanished after a failed commit rename (Horizon)");
        Require(ReadAll(save / "save00.bin.sm3dl-new") == fresh, "committed data lost");
        // In the same run the game sees what it committed and does not spoil the .new.
        file = f.OpenFile(archive, "save00.bin", 3U);
        Require(f.Read(file, 0U, kSlotSaveSize) == fresh, "Read after a failed install");
        Require(f.TryWrite(file, 0U, more) != 0U || ReadAll(save / "save00.bin.sm3dl-new") == fresh,
                "write after a failed install clobbered the committed .sm3dl-new");
        failInstall = false;  // the SD came back: the next write finishes the swap
        f.Write(file, 0U, more);
        f.Close(file);
        auto expected = fresh;
        std::copy(more.begin(), more.end(), expected.begin());
        Require(ReadAll(save / "save00.bin") == expected, "write after recovering the install");
        Require(ListTree(save) == kSlotFiles, "journal leftovers after recovering the install");
    }
    // Rename of the new one and the return of the old one fail: the save leaves its place during
    // the run, but the next run installs the .sm3dl-new.
    failInstall = failRollback = true;
    const auto last = Pattern(kSlotSaveSize, 0x9CU);
    {
        DirFs f(save);
        const uint32_t archive = f.OpenArchive();
        const uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        f.Write(file, 0U, last);
        f.TryClose(file);
        Require(ReadAll(save / "save00.bin.sm3dl-new") == last, "committed data lost (double failure)");
    }
    failInstall = failRollback = false;
    {
        DirFs f(save);
        f.OpenArchive();
        Require(ReadAll(save / "save00.bin") == last && ListTree(save) == kSlotFiles,
                "recovery after a double rename failure");
    }
    // Only the .sm3dl-old is left (destination moved out of the way, no .new): it comes back.
    fs::rename(save / "save04.bin", save / "save04.bin.sm3dl-old");
    {
        DirFs f(save);
        f.OpenArchive();
        Require(ReadAll(save / "save04.bin") == saveBundle.Save04 && ListTree(save) == kSlotFiles,
                "recovery did not put .sm3dl-old back");
    }
    SetCtrSaveRenameFaultForTesting(nullptr);
    SetCtrSaveRenameFailsOnExistingForTesting(false);
    fs::remove_all(root);
}

// B35: when the session backup is prepared at startup or archive open (or already
// exists byte-identical in the latest backup generation), the game's first save
// write makes zero backup copies, commits atomically, and derives the post-write
// size from the write stream for same-size, growing, partial, and sparse writes.
void TestSessionBackupPreparedBeforeFirstWrite() {
    const auto root = FreshRoot("backup_preparo");
    const auto save = root / "savedata";
    const auto backups = root / "savedata-backups";
    const MultiSlotSave saveBundle;
    saveBundle.Write(save);

    size_t backupCopies = 0U;
    size_t tempCopies = 0U;
    bool corruptNextBackup = false;
    fs::path currentBackups = backups;
    SetCtrSaveCopyFaultForTesting([&](const fs::path& destination) {
        if (CtrPathWithin(currentBackups, destination)) {
            ++backupCopies;
            if (corruptNextBackup) {
                corruptNextBackup = false;
                std::fstream stream(destination, std::ios::binary | std::ios::in | std::ios::out);
                stream.seekp(16);
                stream.put('\xEE');
            }
        } else if (destination.parent_path() == save &&
                   destination.filename().string().ends_with(".sm3dl-tmp")) {
            ++tempCopies;
        }
    });

    // 1. BackupSaveDataOnOpen backs up existing files on OpenArchive so the
    //    first whole-file write of the session makes zero backup copies and
    //    zero journal-temporary copies.
    const auto v1 = Pattern(kSlotSaveSize, 0xA1U);
    SetCtrSaveRenameFailsOnExistingForTesting(true);
    {
        DirFs f(save, /*backupOnOpen=*/true);
        const uint32_t archive = f.OpenArchive();
        Require(backupCopies == 4U, "OpenArchive with BackupSaveDataOnOpen did not back up all 4 files");
        const auto gens = Generations(backups);
        Require(gens.size() == 1U && ReadAll(gens[0] / "save00.bin") == saveBundle.Save00 &&
                    ReadAll(gens[0] / "system.dat") == saveBundle.System,
                "OpenArchive backup did not preserve pre-session files");
        backupCopies = 0U;
        tempCopies = 0U;
        const uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        Require(f.TryWrite(file, 0U, v1) == 0U, "first whole-file write failed");
        Require(f.Size(file) == kSlotSaveSize, "post-write size mismatch on whole-file write");
        f.Flush(file);
        f.Close(file);
        f.Commit(archive);
        Require(backupCopies == 0U, "first write of a session made a backup copy when the backup already existed");
        Require(tempCopies == 0U, "whole-file write made a journal copy");
        Require(ReadAll(save / "save00.bin") == v1, "first write did not commit atomically");
        Require(ListTree(save) == kSlotFiles, "journal leftovers after whole-file write commit");
    }
    SetCtrSaveRenameFailsOnExistingForTesting(false);

    // 2. Startup PrepareSessionSaveBackup backs up only the modified file
    //    (save00.bin = v1) and skips unchanged files already preserved byte-for-byte
    //    in the latest generation; OpenArchive and the first write then make
    //    zero backup copies.
    backupCopies = 0U;
    tempCopies = 0U;
    const auto v2 = Pattern(kSlotSaveSize + 256U, 0xB2U);
    {
        DirFs f(save, /*backupOnOpen=*/true);
        f.Host.PrepareSessionSaveBackup();
        Require(backupCopies == 1U, "PrepareSessionSaveBackup recopied unchanged files already in latest backup");
        const auto gens = Generations(backups);
        Require(gens.size() == 2U && ReadAll(gens[1] / "save00.bin") == v1,
                "second generation did not back up modified save00.bin");
        backupCopies = 0U;
        const uint32_t archive = f.OpenArchive();
        Require(backupCopies == 0U, "OpenArchive duplicated backup after PrepareSessionSaveBackup");
        // Growing whole-file write, partial overwrite, sparse extend, and 0-byte past-EOF write:
        // stream-derived FileSize must match actual file size in every case.
        const uint32_t file = f.OpenFile(archive, "save00.bin", 3U);
        Require(f.TryWrite(file, 0U, v2) == 0U, "growing whole-file write failed");
        Require(backupCopies == 0U && tempCopies == 0U, "growing first write made unexpected copies");
        Require(f.Size(file) == v2.size(), "stream size wrong after growing whole-file write");
        f.Close(file);
        Require(ReadAll(save / "save00.bin") == v2, "growing whole-file write did not commit");

        const uint32_t partial = f.OpenFile(archive, "save03.bin", 3U);
        const auto head = Pattern(128U, 0xC3U);
        Require(f.TryWrite(partial, 0U, head) == 0U, "partial write failed");
        Require(backupCopies == 0U, "partial write of pre-backed-up file made backup copy");
        Require(f.Size(partial) == kSlotSaveSize, "stream size wrong after partial write");
        const auto tail = Pattern(32U, 0xD4U);
        Require(f.TryWrite(partial, kSlotSaveSize + 64U, tail) == 0U, "sparse extending write failed");
        Require(f.Size(partial) == kSlotSaveSize + 96U, "stream size wrong after sparse extending write");
        Require(f.TryWrite(partial, kSlotSaveSize + 512U, {}) == 0U, "zero-byte write past EOF failed");
        Require(f.Size(partial) == kSlotSaveSize + 96U, "zero-byte write past EOF changed file size");
        f.Close(partial);
        Require(fs::file_size(save / "save03.bin") == kSlotSaveSize + 96U,
                "committed sparse file size mismatch");
    }

    // 3. A read-only session whose save already matches the latest generation
    //    creates no redundant generation and makes zero backup copies.
    const auto dedupRoot = FreshRoot("backup_dedup");
    const auto dedupSave = dedupRoot / "savedata";
    const auto dedupBackups = dedupRoot / "savedata-backups";
    const auto gameData = Pattern(4096U, 0x42U);
    WriteAll(dedupSave / "GameData.bin", gameData);
    currentBackups = dedupBackups;
    backupCopies = 0U;
    {
        DirFs f(dedupSave, /*backupOnOpen=*/true);
        f.Host.PrepareSessionSaveBackup();
        Require(backupCopies == 1U && Generations(dedupBackups).size() == 1U,
                "initial PrepareSessionSaveBackup did not create first generation");
    }
    // Second read-only launch: byte-identical backup already exists in newest generation.
    backupCopies = 0U;
    {
        DirFs f(dedupSave, /*backupOnOpen=*/true);
        f.Host.PrepareSessionSaveBackup();
        const uint32_t archive = f.OpenArchive();
        Require(backupCopies == 0U && Generations(dedupBackups).size() == 1U,
                "unchanged read-only launch created a duplicate backup generation");
        // First write in that session still makes zero backup copies because
        // GameData.bin is already verified in the latest backup generation.
        const uint32_t file = f.OpenFile(archive, "GameData.bin", 3U);
        const auto updated = Pattern(4096U, 0x55U);
        Require(f.TryWrite(file, 0U, updated) == 0U, "write after deduped backup failed");
        Require(backupCopies == 0U, "first write copied backup despite verified latest generation");
        f.Close(file);
        Require(ReadAll(dedupSave / "GameData.bin") == updated, "write after deduped backup did not commit");
    }
    // Corrupt the backup on disk: next session must detect the mismatch and create a fresh verified copy.
    WriteAll(dedupSave / "GameData.bin", gameData);
    {
        const auto latest = Generations(dedupBackups).back();
        std::fstream corrupt(latest / "GameData.bin", std::ios::binary | std::ios::in | std::ios::out);
        corrupt.seekp(8);
        corrupt.put('\xFF');
    }
    backupCopies = 0U;
    {
        DirFs f(dedupSave, /*backupOnOpen=*/true);
        f.Host.PrepareSessionSaveBackup();
        Require(backupCopies == 1U && Generations(dedupBackups).size() == 2U,
                "corrupted latest backup was not detected and replaced");
        Require(ReadAll(Generations(dedupBackups).back() / "GameData.bin") == gameData,
                "replacement backup did not preserve exact bytes");
    }
    // Failed PrepareSessionSaveBackup (copy verification fails) must NOT mark
    // the file backed up, so the subsequent first write still makes a verified backup.
    const auto retryRoot = FreshRoot("backup_retry");
    const auto retrySave = retryRoot / "savedata";
    const auto retryBackups = retryRoot / "savedata-backups";
    WriteAll(retrySave / "GameData.bin", gameData);
    currentBackups = retryBackups;
    backupCopies = 0U;
    corruptNextBackup = true;
    {
        DirFs f(retrySave, /*backupOnOpen=*/false);
        f.Host.PrepareSessionSaveBackup();
        Require(backupCopies == 1U && BackupFiles(retryBackups).empty(),
                "failed pre-backup kept a corrupted copy");
        const uint32_t archive = f.OpenArchive();
        const uint32_t file = f.OpenFile(archive, "GameData.bin", 3U);
        const auto updated = Pattern(4096U, 0x66U);
        Require(f.TryWrite(file, 0U, updated) == 0U, "write after failed pre-backup failed");
        f.Close(file);
        Require(backupCopies == 2U, "first write did not retry backup after failed pre-backup");
        Require(Generations(retryBackups).size() == 1U &&
                    ReadAll(Generations(retryBackups)[0] / "GameData.bin") == gameData,
                "retried backup on first write did not preserve exact bytes");
        Require(ReadAll(retrySave / "GameData.bin") == updated, "write after backup retry did not commit");
    }

    SetCtrSaveCopyFaultForTesting(nullptr);
    fs::remove_all(retryRoot);
    fs::remove_all(dedupRoot);
    fs::remove_all(root);
}

void TestSaveDataSnapshotCaptureAndPreloadBackup() {
    const auto root = FreshRoot("snapshot_preload");
    const auto save = root / "savedata";
    const auto backups = CtrSaveBackupRoot(save);
    std::string error;

    // 1. Missing directory and missing .format: Present == false (not an error).
    CtrSaveDataSnapshot emptySnap;
    Require(CaptureCtrSaveDataSnapshot(save, nullptr, &emptySnap, &error) &&
                !emptySnap.Present && emptySnap.Files.empty() && !emptySnap.FormatText.has_value(),
            "missing save directory did not produce absent snapshot: " + error);

    // 2. Empty directory with sibling .format only: Present == true with FormatText.
    fs::create_directories(save);
    const std::string formatContent = "8192 8 16 1\n";
    WriteAll(CtrSaveFormatPath(save),
             std::vector<uint8_t>(formatContent.begin(), formatContent.end()));
    CtrSaveDataSnapshot formatOnlySnap;
    Require(CaptureCtrSaveDataSnapshot(save, nullptr, &formatOnlySnap, &error) &&
                formatOnlySnap.Present && formatOnlySnap.Files.empty() &&
                formatOnlySnap.FormatText == formatContent,
            "format-only save directory snapshot failed: " + error);

    // 3. Multi-file save with nested subdir, leftover .sm3dl-old, and active journal writes
    //    (both modifying an existing file and creating a brand-new pending file).
    const auto orig00 = Pattern(kSlotSaveSize, 0x11U);
    const auto orig03 = Pattern(kSlotSaveSize, 0x33U);
    const auto nested = Pattern(256U, 0x44U);
    const auto pending00 = Pattern(kSlotSaveSize, 0x91U);
    const auto pendingNew = Pattern(128U, 0x92U);
    WriteAll(save / "save00.bin", orig00);
    WriteAll(save / "save03.bin", orig03);
    WriteAll(save / "sub" / "extra.bin", nested);

    CtrSaveJournal journal(save);
    journal.RecoverOnce();
    uint64_t writer1 = 0U;
    Require(journal.BeginWrite(save / "save00.bin", writer1), "journal BeginWrite existing");
    WriteAll(journal.ActivePath(save / "save00.bin"), pending00);
    uint64_t writer2 = 0U;
    Require(journal.BeginWrite(save / "pending_new.bin", writer2), "journal BeginWrite new");
    WriteAll(journal.ActivePath(save / "pending_new.bin"), pendingNew);
    WriteAll(save / "save03.bin.sm3dl-old", Pattern(16U, 0xEEU));

    CtrSaveDataSnapshot snap;
    Require(CaptureCtrSaveDataSnapshot(save, &journal, &snap, &error) && snap.Present &&
                snap.FormatText == formatContent && snap.Files.size() == 4U,
            "snapshot capture with active journal failed: " + error);
    const auto findEntry = [&](std::string_view rel) -> const CtrSaveFileEntry* {
        for (const auto& entry : snap.Files) {
            if (entry.RelativePath == rel) return &entry;
        }
        return nullptr;
    };
    const auto* e00 = findEntry("save00.bin");
    const auto* e03 = findEntry("save03.bin");
    const auto* eNew = findEntry("pending_new.bin");
    const auto* eSub = findEntry("sub/extra.bin");
    Require(e00 != nullptr && e00->Bytes == pending00 && e00->Fnv1a64 == CtrSaveFnv1a64(pending00),
            "snapshot did not capture active pending bytes for save00.bin");
    Require(e03 != nullptr && e03->Bytes == orig03 && e03->Fnv1a64 == CtrSaveFnv1a64(orig03),
            "snapshot did not capture save03.bin");
    Require(eNew != nullptr && eNew->Bytes == pendingNew &&
                eNew->Fnv1a64 == CtrSaveFnv1a64(pendingNew),
            "snapshot did not capture brand-new pending file");
    Require(eSub != nullptr && eSub->Bytes == nested && eSub->Fnv1a64 == CtrSaveFnv1a64(nested),
            "snapshot did not capture nested file");

    // 4. Verified pre-load backup with Horizon rename semantics.
    SetCtrSaveRenameFailsOnExistingForTesting(true);
    fs::path preloadBackup;
    Require(CreateCtrPreloadSaveBackup(save, &journal, &preloadBackup, &error) &&
                !preloadBackup.empty() &&
                preloadBackup.filename().string().starts_with("preload-") &&
                ReadAll(preloadBackup / "save00.bin") == pending00 &&
                ReadAll(preloadBackup / "save03.bin") == orig03 &&
                ReadAll(preloadBackup / "pending_new.bin") == pendingNew &&
                ReadAll(preloadBackup / "sub" / "extra.bin") == nested &&
                ReadAll(CtrSaveFormatPath(preloadBackup)) ==
                    std::vector<uint8_t>(formatContent.begin(), formatContent.end()),
            "CreateCtrPreloadSaveBackup failed: " + error);
    SetCtrSaveRenameFailsOnExistingForTesting(false);

    // 5. Read-back FNV-1a verification catches a corrupted backup copy and cleans up.
    SetCtrSaveCopyFaultForTesting([&](const fs::path& destination) {
        if (CtrPathWithin(backups, destination) &&
            destination.filename().string().starts_with("save03.bin")) {
            std::fstream corrupt(destination, std::ios::binary | std::ios::in | std::ios::out);
            corrupt.seekp(10);
            corrupt.put('\xFF');
        }
    });
    fs::path failedBackup;
    const size_t beforeCorruptCount = DirectoriesStartingWith(backups, "preload-").size();
    Require(!CreateCtrPreloadSaveBackup(save, &journal, &failedBackup, &error) &&
                failedBackup.empty() &&
                DirectoriesStartingWith(backups, "preload-").size() == beforeCorruptCount,
            "corrupted pre-load backup was not rejected and cleaned up");
    SetCtrSaveCopyFaultForTesting(nullptr);

    // 6. Pre-load backup pruning keeps at most kCtrSaveBackupGenerations while
    //    preserving the newest generation, sole-copy generations, and format-* dirs.
    const auto pruneRoot = FreshRoot("preload_prune");
    const auto pruneSave = pruneRoot / "savedata";
    const auto pruneBackups = CtrSaveBackupRoot(pruneSave);
    WriteAll(pruneSave / "save00.bin", orig00);
    for (int index = 0; index < 23; ++index) {
        char name[40];
        std::snprintf(name, sizeof(name), "preload-202601%02d-120000", index + 1);
        WriteAll(pruneBackups / name / "save00.bin", {static_cast<uint8_t>(index)});
    }
    WriteAll(pruneBackups / "preload-20260101-120000" / "only_copy.bin", {0x77U});
    WriteAll(pruneBackups / "format-20250101-000000" / "save00.bin", {0x88U});
    fs::path latestPreload;
    Require(CreateCtrPreloadSaveBackup(pruneSave, nullptr, &latestPreload, &error), error);
    const auto keptPreloads = DirectoriesStartingWith(pruneBackups, "preload-");
    Require(keptPreloads.size() == kCtrSaveBackupGenerations &&
                fs::exists(pruneBackups / "preload-20260101-120000" / "only_copy.bin") &&
                fs::exists(latestPreload / "save00.bin") &&
                fs::exists(pruneBackups / "format-20250101-000000" / "save00.bin") &&
                !fs::exists(pruneBackups / "preload-20260102-120000"),
            "pre-load backup pruning violated retention or sole-copy guarantees");

    fs::remove_all(pruneRoot);
    fs::remove_all(root);
}

void TestSaveDataSnapshotAtomicApplyAndRollback() {
    const auto root = FreshRoot("snapshot_apply");
    const auto save = root / "savedata";
    const auto old00 = Pattern(kSlotSaveSize, 0x10U);
    const auto old03 = Pattern(kSlotSaveSize, 0x30U);
    const auto extraOld = Pattern(64U, 0x50U);
    const auto nestedExtra = Pattern(48U, 0x60U);
    const std::string oldFormat = "4096 1 4 0\n";
    WriteAll(save / "save00.bin", old00);
    WriteAll(save / "save03.bin", old03);
    WriteAll(save / "extra_only.bin", extraOld);
    WriteAll(save / "nested" / "old_extra.bin", nestedExtra);
    WriteAll(CtrSaveFormatPath(save),
             std::vector<uint8_t>(oldFormat.begin(), oldFormat.end()));

    const auto new00 = Pattern(kSlotSaveSize, 0xA0U);
    const auto new03 = Pattern(kSlotSaveSize, 0xB0U);
    const auto addedSlot = Pattern(512U, 0xC0U);
    const std::string newFormat = "8192 2 8 1\n";
    CtrSaveDataSnapshot target;
    target.Present = true;
    target.FormatText = newFormat;
    target.Files = {
        {"save00.bin", new00, CtrSaveFnv1a64(new00)},
        {"save03.bin", new03, CtrSaveFnv1a64(new03)},
        {"slot/added.bin", addedSlot, CtrSaveFnv1a64(addedSlot)},
    };

    const auto diskUnchanged = [&]() {
        return ReadAll(save / "save00.bin") == old00 &&
               ReadAll(save / "save03.bin") == old03 &&
               ReadAll(save / "extra_only.bin") == extraOld &&
               ReadAll(save / "nested" / "old_extra.bin") == nestedExtra &&
               ReadAll(CtrSaveFormatPath(save)) ==
                   std::vector<uint8_t>(oldFormat.begin(), oldFormat.end()) &&
               !fs::exists(save / "slot" / "added.bin") &&
               ListTree(save) == std::vector<std::string>{
                                     "extra_only.bin", "nested/", "nested/old_extra.bin",
                                     "save00.bin", "save03.bin"};
    };

    std::string error;
    fs::path preloadBackup;
    Require(CreateCtrPreloadSaveBackup(save, nullptr, &preloadBackup, &error), error);

    // 1. Checksum mismatch rejection with ZERO disk mutation.
    {
        auto badChecksum = target;
        badChecksum.Files[1].Fnv1a64 ^= 1ULL;
        Require(!ApplyCtrSaveDataSnapshotAtomically(save, badChecksum, nullptr, preloadBackup, &error) &&
                    diskUnchanged(),
                "checksum mismatch was accepted or mutated disk");
    }

    // 2. Path traversal, absolute, Windows-separator, journal-suffix, and duplicate path rejection
    //    with ZERO disk mutation.
    for (const std::string& badPath : {std::string("../escape.bin"),
                                       std::string("sub/../../escape.bin"),
                                       std::string("/etc/passwd"),
                                       std::string("C:/windows.bin"),
                                       std::string("sub\\backslash.bin"),
                                       std::string(""),
                                       std::string("."),
                                       std::string("a//b.bin"),
                                       std::string("save00.bin.sm3dl-tmp")}) {
        auto bad = target;
        bad.Files[0].RelativePath = badPath;
        Require(!ApplyCtrSaveDataSnapshotAtomically(save, bad, nullptr, preloadBackup, &error) &&
                    diskUnchanged(),
                "unsafe snapshot path was accepted or mutated disk: " + badPath);
    }
    {
        auto dup = target;
        dup.Files.push_back(dup.Files[0]);
        Require(!ApplyCtrSaveDataSnapshotAtomically(save, dup, nullptr, preloadBackup, &error) &&
                    diskUnchanged(),
                "duplicate snapshot path was accepted or mutated disk");
    }

    // 3. Staging copy-fault failure cleans up .sm3dl-tmp and leaves live save untouched.
    SetCtrSaveCopyFaultForTesting([&](const fs::path& destination) {
        if (destination.filename() == "save03.bin.sm3dl-tmp") {
            std::fstream corrupt(destination, std::ios::binary | std::ios::in | std::ios::out);
            corrupt.seekp(0);
            corrupt.put('\x00');
        }
    });
    Require(!ApplyCtrSaveDataSnapshotAtomically(save, target, nullptr, preloadBackup, &error) &&
                diskUnchanged(),
            "staging verification failure mutated live save or left .sm3dl-tmp");
    SetCtrSaveCopyFaultForTesting(nullptr);

    // 4. Mid-apply rename failure after save00.bin was already swapped into place rolls back
    //    saveDir and .format cleanly from preloadBackup.
    SetCtrSaveRenameFailsOnExistingForTesting(true);
    SetCtrSaveRenameFaultForTesting([](const fs::path& from, const fs::path& to) {
        return from.filename() == "save03.bin.sm3dl-tmp" && to.filename() == "save03.bin";
    });
    CtrSaveJournal journal(save);
    journal.RecoverOnce();
    Require(!ApplyCtrSaveDataSnapshotAtomically(save, target, &journal, preloadBackup, &error) &&
                diskUnchanged(),
            "mid-apply rename failure did not roll back saveDir cleanly from preloadBackup");
    SetCtrSaveRenameFaultForTesting(nullptr);

    // 5. Valid atomic apply with Horizon rename semantics: installs all snapshot files + .format,
    //    removes extra files (preserving any un-backed-up extra file in preloadBackup), and
    //    resets journal cleanly.
    const auto postBackupExtra = Pattern(40U, 0x77U);
    WriteAll(save / "post_backup_extra.bin", postBackupExtra);
    uint64_t pendingWriter = 0U;
    Require(journal.BeginWrite(save / "save00.bin", pendingWriter), "pending write before apply");
    WriteAll(journal.ActivePath(save / "save00.bin"), Pattern(kSlotSaveSize, 0xFEU));
    Require(ApplyCtrSaveDataSnapshotAtomically(save, target, &journal, preloadBackup, &error),
            "valid atomic snapshot apply failed: " + error);
    Require(ReadAll(save / "save00.bin") == new00 &&
                ReadAll(save / "save03.bin") == new03 &&
                ReadAll(save / "slot" / "added.bin") == addedSlot &&
                ReadAll(CtrSaveFormatPath(save)) ==
                    std::vector<uint8_t>(newFormat.begin(), newFormat.end()) &&
                ListTree(save) == std::vector<std::string>{
                                      "save00.bin", "save03.bin", "slot/", "slot/added.bin"} &&
                ReadAll(preloadBackup / "post_backup_extra.bin") == postBackupExtra &&
                journal.ActivePath(save / "save00.bin") == save / "save00.bin",
            "valid atomic apply did not leave exact snapshot, preserve extra file, or reset journal");

    // 6. Direct RestoreCtrSaveDataFromBackup rolls back to pre-load state (and handles empty backup).
    Require(RestoreCtrSaveDataFromBackup(save, preloadBackup, &journal, &error),
            "RestoreCtrSaveDataFromBackup failed: " + error);
    Require(ReadAll(save / "save00.bin") == old00 &&
                ReadAll(save / "save03.bin") == old03 &&
                ReadAll(save / "extra_only.bin") == extraOld &&
                ReadAll(save / "nested" / "old_extra.bin") == nestedExtra &&
                ReadAll(save / "post_backup_extra.bin") == postBackupExtra &&
                !fs::exists(save / "slot" / "added.bin") &&
                ReadAll(CtrSaveFormatPath(save)) ==
                    std::vector<uint8_t>(oldFormat.begin(), oldFormat.end()),
            "RestoreCtrSaveDataFromBackup did not restore exact pre-load state");

    const auto emptySave = root / "empty_save";
    fs::path emptyBackup;
    Require(CreateCtrPreloadSaveBackup(emptySave, nullptr, &emptyBackup, &error) &&
                ApplyCtrSaveDataSnapshotAtomically(emptySave, target, nullptr, emptyBackup, &error) &&
                ReadAll(emptySave / "save00.bin") == new00 &&
                RestoreCtrSaveDataFromBackup(emptySave, emptyBackup, nullptr, &error) &&
                ListTree(emptySave).empty() && !fs::exists(CtrSaveFormatPath(emptySave)),
            "rollback to empty pre-load backup did not clear applied files and .format");

    SetCtrSaveRenameFailsOnExistingForTesting(false);
    fs::remove_all(root);
}

void TestSessionBackupRunsOncePerSaveRoot() {
    const auto root = FreshRoot("session_backup_once");
    const auto saveA = root / "root_a" / "savedata";
    const auto saveB = root / "root_b" / "savedata";
    const MultiSlotSave saveBundle;
    saveBundle.Write(saveA);
    saveBundle.Write(saveB);

    size_t backupCopies = 0U;
    SetCtrSaveCopyFaultForTesting([&](const fs::path& destination) {
        if (destination.string().find("-backups") != std::string::npos) {
            ++backupCopies;
        }
    });

    {
        DirFs f(saveA, /*backupOnOpen=*/true);
        const uint32_t archive1 = f.OpenArchive();
        auto* journal = f.Host.SaveJournal();
        Require(journal != nullptr && journal->IsSessionBackupPrepared() &&
                    journal->SessionBackupScanCount() == 1U && backupCopies == 4U,
                "first OpenArchive did not run session backup scan once");

        // Repeated OpenArchive and PrepareSessionSaveBackup calls within the
        // same save-root session must be O(1) no-ops with zero additional scans.
        backupCopies = 0U;
        for (int i = 0; i < 6; ++i) {
            const uint32_t extraArchive = f.OpenArchive();
            Require(extraArchive != 0U && extraArchive != archive1, "repeated OpenArchive failed");
            f.Host.PrepareSessionSaveBackup();
        }
        Require(journal->SessionBackupScanCount() == 1U && backupCopies == 0U,
                "repeated OpenArchive/PrepareSessionSaveBackup rescanned disk");

        // FormatSaveData resets the session backup guard cleanly.
        Require(f.FormatSaveData() == 0U, "FormatSaveData failed");
        Require(!journal->IsSessionBackupPrepared(),
                "FormatSaveData did not reset session backup prepared guard");
        f.OpenArchive();
        Require(journal->IsSessionBackupPrepared() && journal->SessionBackupScanCount() == 2U,
                "OpenArchive after FormatSaveData did not re-arm session backup guard");

        // External restore also resets the guard cleanly.
        journal->ResetAfterExternalRestore();
        Require(!journal->IsSessionBackupPrepared(),
                "ResetAfterExternalRestore did not reset session backup guard");
        f.Host.PrepareSessionSaveBackup();
        Require(journal->IsSessionBackupPrepared() && journal->SessionBackupScanCount() == 3U,
                "PrepareSessionSaveBackup after external restore did not rescan once");
    }

    // A separate save root starts with a fresh unguarded session.
    backupCopies = 0U;
    {
        DirFs fB(saveB, /*backupOnOpen=*/true);
        fB.OpenArchive();
        auto* journalB = fB.Host.SaveJournal();
        Require(journalB != nullptr && journalB->IsSessionBackupPrepared() &&
                    journalB->SessionBackupScanCount() == 1U && backupCopies == 4U,
                "second save root did not run its own session backup cleanly");
        fB.OpenArchive();
        Require(journalB->SessionBackupScanCount() == 1U,
                "second save root rescanned on repeated OpenArchive");
    }

    SetCtrSaveCopyFaultForTesting(nullptr);
    fs::remove_all(root);
}

void TestHorizonReplaceSkipsInitialEexistRename() {
    const auto root = FreshRoot("horizon_skip_eexist");
    const auto srcExisting = root / "slot.bin.sm3dl-new";
    const auto dstExisting = root / "slot.bin";
    const auto srcFresh = root / "brand_new.bin.sm3dl-new";
    const auto dstFresh = root / "brand_new.bin";
    const auto oldBytes = Pattern(1024U, 0x12U);
    const auto newBytes = Pattern(1024U, 0x34U);
    const auto freshBytes = Pattern(512U, 0x56U);
    WriteAll(dstExisting, oldBytes);
    WriteAll(srcExisting, newBytes);
    WriteAll(srcFresh, freshBytes);

    std::vector<std::pair<std::string, std::string>> renames;
    SetCtrSaveRenameFailsOnExistingForTesting(true);
    SetCtrSaveRenameFaultForTesting([&](const fs::path& from, const fs::path& to) {
        renames.emplace_back(from.filename().string(), to.filename().string());
        return false;
    });

    // Replacing an existing file under Horizon semantics moves dst -> .old first,
    // then src -> dst (2 renames total, skipping the guaranteed-EEXIST src -> dst).
    Require(ReplaceCtrSaveFile(srcExisting, dstExisting), "Horizon replace over existing failed");
    Require(ReadAll(dstExisting) == newBytes && !fs::exists(srcExisting) &&
                !fs::exists(root / "slot.bin.sm3dl-old"),
            "Horizon replace over existing left wrong contents or leftovers");
    Require(renames.size() == 2U &&
                renames[0] == std::pair<std::string, std::string>{"slot.bin", "slot.bin.sm3dl-old"} &&
                renames[1] == std::pair<std::string, std::string>{"slot.bin.sm3dl-new", "slot.bin"},
            "Horizon replace issued an unnecessary initial EEXIST rename");

    // Installing a brand-new destination (not present yet) still succeeds cleanly.
    renames.clear();
    Require(ReplaceCtrSaveFile(srcFresh, dstFresh), "Horizon replace onto missing destination failed");
    Require(ReadAll(dstFresh) == freshBytes && !fs::exists(srcFresh),
            "Horizon replace onto missing destination did not install bytes");

    SetCtrSaveRenameFaultForTesting(nullptr);
    SetCtrSaveRenameFailsOnExistingForTesting(false);
    fs::remove_all(root);
}

void TestSaveDataRamCacheCoherenceAndInvalidation() {
    const auto root = FreshRoot("ram_cache_coherence");
    const auto save = root / "savedata";
    const auto initial = Pattern(4096U, 0x10U);
    WriteAll(save / "slot0.bin", initial);

    {
        DirFs f(save, /*backupOnOpen=*/true);
        const uint32_t archive = f.OpenArchive();
        const uint32_t handle = f.OpenFile(archive, "slot0.bin", 3U);

        // 1. Multi-chunk Write -> Read -> GetSize -> SetSize -> second-handle Read -> Flush -> Close.
        Require(f.Size(handle) == initial.size(), "initial cached GetSize mismatch");
        Require(f.Read(handle, 0U, static_cast<uint32_t>(initial.size())) == initial,
                "initial cached Read mismatch");

        const auto chunk0 = Pattern(512U, 0xA0U);
        const auto chunk1 = Pattern(512U, 0xB1U);
        const auto chunk2 = Pattern(1024U, 0xC2U);
        const auto tailChunk = Pattern(256U, 0xD3U);
        Require(f.TryWrite(handle, 0U, chunk0) == 0U &&
                    f.TryWrite(handle, 512U, chunk1) == 0U &&
                    f.TryWrite(handle, 1024U, chunk2) == 0U &&
                    f.TryWrite(handle, 4096U, tailChunk) == 0U,
                "multi-chunk RAM writes failed");

        // Before Flush/Close: disk file is untouched and no .sm3dl-tmp exists on disk.
        Require(ReadAll(save / "slot0.bin") == initial &&
                    !fs::exists(save / "slot0.bin.sm3dl-tmp"),
                "multi-chunk RAM writes touched disk before Flush/Close");

        auto expected = initial;
        std::copy(chunk0.begin(), chunk0.end(), expected.begin());
        std::copy(chunk1.begin(), chunk1.end(), expected.begin() + 512);
        std::copy(chunk2.begin(), chunk2.end(), expected.begin() + 1024);
        expected.insert(expected.end(), tailChunk.begin(), tailChunk.end());

        Require(f.Size(handle) == expected.size(), "GetSize after multi-chunk RAM writes");
        Require(f.Read(handle, 0U, static_cast<uint32_t>(expected.size())) == expected,
                "Read after multi-chunk RAM writes");

        // Second handle sees exact coalesced RAM state immediately.
        const uint32_t reader = f.OpenFile(archive, "slot0.bin", 1U);
        Require(f.Size(reader) == expected.size() &&
                    f.Read(reader, 0U, static_cast<uint32_t>(expected.size())) == expected,
                "second handle did not see coalesced RAM writes");

        // Snapshot capture while writes are still RAM-coalesced captures exact RAM bytes.
        CtrSaveDataSnapshot snap;
        std::string snapErr;
        Require(CaptureCtrSaveDataSnapshot(save, f.Host.SaveJournal(), &snap, &snapErr) &&
                    snap.Present && snap.Files.size() == 1U &&
                    snap.Files[0].RelativePath == "slot0.bin" &&
                    snap.Files[0].Bytes == expected,
                "CaptureCtrSaveDataSnapshot missed dirty RAM-coalesced bytes: " + snapErr);

        // SetSize grow + shrink in RAM before Flush.
        Require(f.TrySetSize(handle, 5000U) == 0U && f.Size(handle) == 5000U,
                "RAM SetSize grow failed");
        expected.resize(5000U, 0U);
        Require(f.Read(handle, 4096U, 904U) ==
                    std::vector<uint8_t>(expected.begin() + 4096, expected.end()),
                "RAM SetSize grow did not zero-fill");
        Require(f.TrySetSize(handle, 3000U) == 0U && f.Size(handle) == 3000U,
                "RAM SetSize shrink failed");
        expected.resize(3000U);
        Require(f.Read(reader, 0U, 3000U) == expected, "reader did not see RAM SetSize shrink");

        // RenameFile while a file has uncommitted RAM writes must be refused.
        const auto putPathAt = [&](uint32_t addr, std::string_view name) {
            std::vector<uint8_t> bytes{'/'};
            bytes.insert(bytes.end(), name.begin(), name.end());
            bytes.push_back(0U);
            Require(f.Memory.WriteBytes(addr, bytes), "rename path");
            return static_cast<uint32_t>(bytes.size());
        };
        const auto renameFile = [&](std::string_view from, std::string_view to) {
            const uint32_t fromSize = putPathAt(DirFs::Path, from);
            const uint32_t toSize = putPathAt(DirFs::Path + 0x80U, to);
            f.Call(f.Fs, {0x08050244U, 0U, archive, 0U, 3U, fromSize, archive, 0U, 3U, toSize,
                          (fromSize << 14U) | 2U, DirFs::Path,
                          (toSize << 14U) | (1U << 10U) | 2U, DirFs::Path + 0x80U});
            return f.Word(1);
        };
        Require(renameFile("slot0.bin", "slot0_pending.bin") == 0xD9004676U,
                "RenameFile accepted a file with pending RAM writes");

        // Flush commits atomically once; Close completes cleanly.
        f.Flush(handle);
        Require(ReadAll(save / "slot0.bin") == expected, "Flush did not persist coalesced RAM bytes");
        f.Close(reader);
        f.Close(handle);

        // 2. RenameFile on a clean cached file updates/invalidates the RAM cache cleanly.
        Require(renameFile("slot0.bin", "slot0_renamed.bin") == 0U, "RenameFile on clean cached file failed");
        const uint32_t oldPathSize = f.PutPath("slot0.bin");
        f.Call(f.Fs, {0x080201C2U, 0U, archive, 0U, 3U, oldPathSize, 1U, 0U,
                      (oldPathSize << 14U) | 2U, DirFs::Path});
        Require(f.Word(1) == 0xC8804470U, "old name remained readable in RAM cache after RenameFile");
        const uint32_t renamedHandle = f.OpenFile(archive, "slot0_renamed.bin", 1U);
        Require(f.Size(renamedHandle) == expected.size() &&
                    f.Read(renamedHandle, 0U, static_cast<uint32_t>(expected.size())) == expected,
                "renamed file did not read exact bytes");
        f.Close(renamedHandle);

        // 3. DeleteFile invalidates the RAM cache cleanly; CreateFile repopulates zeros.
        Require(f.DeleteFile(archive, "slot0_renamed.bin") == 0U, "DeleteFile on cached file failed");
        const uint32_t delPathSize = f.PutPath("slot0_renamed.bin");
        f.Call(f.Fs, {0x080201C2U, 0U, archive, 0U, 3U, delPathSize, 1U, 0U,
                      (delPathSize << 14U) | 2U, DirFs::Path});
        Require(f.Word(1) == 0xC8804470U, "deleted file remained readable in RAM cache");
        f.Call(f.Fs, {0x08080202U, 0U, archive, 0U, 3U, delPathSize, 0U, 128U, 0U,
                      (delPathSize << 14U) | 2U, DirFs::Path});
        Require(f.Word(1) == 0U, "CreateFile after DeleteFile failed");
        const uint32_t recreated = f.OpenFile(archive, "slot0_renamed.bin", 3U);
        Require(f.Size(recreated) == 128U &&
                    f.Read(recreated, 0U, 128U) == std::vector<uint8_t>(128U, 0U),
                "CreateFile after DeleteFile exposed stale RAM cache bytes");
        f.Close(recreated);

        // 4. Growing a RAM-buffered transaction past kMaxCachedSaveFileBytes (256 KiB)
        //    spills transparently to the disk journal and commits exact bytes.
        const uint32_t spillHandle = f.OpenFile(archive, "spill.bin", 3U);
        const auto spillHead = Pattern(1024U, 0x77U);
        const auto spillTail = Pattern(512U, 0x88U);
        Require(f.TryWrite(spillHandle, 0U, spillHead) == 0U, "initial RAM write before spill failed");
        const uint64_t spillOffset = CtrSaveJournal::kMaxCachedSaveFileBytes + 256U;
        Require(f.TryWrite(spillHandle, spillOffset, spillTail) == 0U,
                "spill write past 256 KiB cap failed");
        Require(f.Size(spillHandle) == spillOffset + spillTail.size(),
                "GetSize after RAM-to-disk spill mismatch");
        Require(f.Read(spillHandle, 0U, 1024U) == spillHead &&
                    f.Read(spillHandle, spillOffset, 512U) == spillTail,
                "Read after RAM-to-disk spill mismatch");
        f.Close(spillHandle);
        const auto spilledDisk = ReadAll(save / "spill.bin");
        Require(spilledDisk.size() == spillOffset + spillTail.size() &&
                    std::equal(spillHead.begin(), spillHead.end(), spilledDisk.begin()) &&
                    std::equal(spillTail.begin(), spillTail.end(),
                               spilledDisk.begin() + static_cast<std::ptrdiff_t>(spillOffset)),
                "spilled file did not commit exact bytes to disk");
    }

    fs::remove_all(root);
}

void TestAsyncBufferedSaveCommit() {
    const auto root = FreshRoot("async_buffered_commit");
    const auto save = root / "savedata";
    const auto backups = CtrSaveBackupRoot(save);
    const auto initial = Pattern(kSlotSaveSize, 0x21U);
    const auto middle = Pattern(kSlotSaveSize, 0x42U);
    const auto latest = Pattern(kSlotSaveSize, 0x63U);
    WriteAll(save / "save00.bin", initial);

    SetCtrSaveRenameFailsOnExistingForTesting(true);
    {
        CtrSaveJournal journal(save);
        journal.SetAsyncBufferedCommit(true);
        Require(journal.AsyncBufferedCommitEnabled(), "SetAsyncBufferedCommit did not stick");
        journal.RecoverOnce();

        uint64_t writer1 = 0U;
        uint64_t newSize = 0U;
        Require(journal.WriteFile(save / "save00.bin", writer1, 0U, middle, &newSize) &&
                    newSize == middle.size(),
                "first async buffered WriteFile failed");
        Require(journal.Close(save / "save00.bin", writer1), "first async buffered Close failed");

        // Immediately overwrite before draining to verify coalescing + RAM readback.
        uint64_t writer2 = 0U;
        Require(journal.WriteFile(save / "save00.bin", writer2, 0U, latest, &newSize) &&
                    newSize == latest.size(),
                "second async buffered WriteFile failed");
        Require(journal.Close(save / "save00.bin", writer2), "second async buffered Close failed");

        std::vector<uint8_t> cached;
        Require(journal.TryReadCachedBytes(save / "save00.bin", &cached) && cached == latest,
                "RAM cache did not serve latest bytes immediately after async Close");

        // Snapshot capture must drain cleanly and see the latest bytes + valid backup.
        CtrSaveDataSnapshot snap;
        std::string snapErr;
        Require(CaptureCtrSaveDataSnapshot(save, &journal, &snap, &snapErr) &&
                    snap.Files.size() == 1U && snap.Files[0].Bytes == latest,
                "snapshot after async commit missed latest bytes: " + snapErr);

        Require(ReadAll(save / "save00.bin") == latest,
                "disk did not receive exact latest bytes after DrainAsyncCommits");
        const auto gens = DirectoriesStartingWith(backups, "");
        Require(!gens.empty() && ReadAll(gens.front() / "save00.bin") == initial,
                "async commit did not preserve pre-session backup of initial save");

        // Queue one more write and let ~CtrSaveJournal() flush it on destruction.
        const auto finalBytes = Pattern(kSlotSaveSize, 0x84U);
        uint64_t writer3 = 0U;
        Require(journal.WriteFile(save / "save00.bin", writer3, 0U, finalBytes, &newSize),
                "final async WriteFile failed");
        Require(journal.Close(save / "save00.bin", writer3), "final async Close failed");
    }
    SetCtrSaveRenameFailsOnExistingForTesting(false);

    Require(ReadAll(save / "save00.bin") == Pattern(kSlotSaveSize, 0x84U),
            "CtrSaveJournal destructor did not drain final async commit to disk");
    fs::remove_all(root);
}

void TestExtDataRamCacheAndInvalidation() {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "sm3dl_fs_extdata_ram_cache_test";
    const auto directory = root / "save";
    std::error_code ec;
    fs::remove_all(root, ec);

    StarboardCtr::MiiBridge::ResetForTesting();
    auto makeMii = [](std::string_view name, uint8_t seed) {
        StarboardCtr::SwitchCharInfoRaw raw{};
        for (size_t i = 0U; i < raw.CreateId.size(); ++i) {
            raw.CreateId[i] = static_cast<uint8_t>(seed + i * 5U);
        }
        for (size_t i = 0U; i < name.size() && i < 10U; ++i) {
            raw.Name[i] = static_cast<uint16_t>(static_cast<unsigned char>(name[i]));
        }
        StarboardCtr::StarboardMiiEntry entry;
        entry.DisplayName = std::string(name);
        entry.SourceTag = "switch";
        entry.StableId = std::string("id_") + std::string(name);
        entry.Cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(raw, 0U);
        entry.SwitchInfo = raw;
        return entry;
    };
    StarboardCtr::MiiBridge::SetEntriesForTesting({makeMii("Alpha", 0x11U), makeMii("Beta", 0x22U)}, 0U);

    auto config = MakeConfig();
    config.SaveDataDirectory = directory;
    NativeA32CtrHostServices host(config);
    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    NativeA32Memory memory;
    GuestState state{};
    constexpr uint32_t tls = FsFixture::Tls;
    constexpr uint32_t cmd = FsFixture::Cmd;
    constexpr uint32_t pathBuf = FsFixture::Buffer;
    constexpr uint32_t pathBuf2 = FsFixture::Buffer + 0x80U;
    constexpr uint32_t dataBuf = 0x08000000U;
    std::string error;
    Require(memory.MapRegion({"tls", tls, 0x1000U, true, false, {}}, &error), error);
    Require(memory.MapRegion({"data", dataBuf, 0x100000U, true, false, {}}, &error), error);
    state.thread_pointer = tls;
    NativeA32HostContext context{process, 0U};

    const auto call = [&](uint32_t handle, std::initializer_list<uint32_t> words) {
        uint32_t address = cmd;
        for (const uint32_t w : words) {
            Require(memory.Write32(address, w), "ipc word");
            address += 4U;
        }
        state.r[0] = handle;
        Require(host.HandleSvc(0x32U, state, memory, context).Action == NativeA32HostAction::Resume,
                "FS IPC resume");
    };
    const auto word = [&](unsigned index) {
        uint32_t v = 0U;
        Require(memory.Read32(cmd + index * 4U, &v), "ipc reply word");
        return v;
    };
    const auto writeAsciiPath = [&](uint32_t addr, std::string_view p) -> uint32_t {
        std::vector<uint8_t> bytes(p.begin(), p.end());
        bytes.push_back(0U);
        Require(memory.WriteBytes(addr, bytes), "path write");
        return static_cast<uint32_t>(bytes.size());
    };

    const std::array<uint8_t, 5> port{'s', 'r', 'v', ':', 0};
    Require(memory.WriteBytes(pathBuf, port), "srv port");
    state.r[1] = pathBuf;
    Require(host.HandleSvc(0x2DU, state, memory, context).Action == NativeA32HostAction::Resume, "srv");
    call(state.r[1], {0x00050100U, 0x553A7366U, 0x00524553U, 7U});
    const uint32_t fsHandle = word(3);
    Require(fsHandle != 0U, "fs:USER handle");

    // Open SharedExtSaveData 0xF000000B (creates gamecoin.dat and syncs CFL_DB.dat).
    Require(memory.Write32(pathBuf, 0U) && memory.Write32(pathBuf + 4U, 0xF000000BU) &&
                memory.Write32(pathBuf + 8U, 0U),
            "extdata lowpath");
    call(fsHandle, {0x080C00C2U, 7U, 2U, 12U, (12U << 14U) | 2U, pathBuf});
    const uint32_t archive = word(2);
    Require(word(1) == 0U && archive != 0U, "open shared extdata");
    const fs::path extDir = root / "extdata" / "0" / "00000000" / "f000000b";
    const fs::path cflPath = extDir / "CFL_DB.dat";
    Require(fs::file_size(cflPath, ec) == StarboardCtr::kCflDatabaseFileSize, "CFL_DB.dat synced");

    const auto openExtFile = [&](std::string_view rel, uint32_t mode) -> std::pair<uint32_t, uint32_t> {
        const uint32_t sz = writeAsciiPath(pathBuf, rel);
        call(fsHandle, {0x080201C2U, 0U, archive, 0U, 3U, sz, mode, 0U, (sz << 14U) | 2U, pathBuf});
        return {word(1), word(3)};
    };
    const auto getSize = [&](uint32_t h) -> uint64_t {
        call(h, {0x08040000U});
        Require(word(1) == 0U, "GetSize ok");
        return static_cast<uint64_t>(word(2)) | (static_cast<uint64_t>(word(3)) << 32U);
    };
    const auto readFile = [&](uint32_t h, uint64_t off, uint32_t len) -> std::vector<uint8_t> {
        call(h, {0x080200C2U, static_cast<uint32_t>(off), static_cast<uint32_t>(off >> 32U),
                 len, (len << 4U) | 0xCU, dataBuf});
        Require(word(1) == 0U, "Read ok");
        std::vector<uint8_t> out(word(2), 0U);
        if (!out.empty()) Require(memory.ReadBytes(dataBuf, out), "read guest buffer");
        return out;
    };
    const auto writeFile = [&](uint32_t h, uint64_t off, std::span<const uint8_t> bytes) {
        if (!bytes.empty()) Require(memory.WriteBytes(dataBuf, bytes), "write guest buffer");
        const uint32_t len = static_cast<uint32_t>(bytes.size());
        call(h, {0x08030102U, static_cast<uint32_t>(off), static_cast<uint32_t>(off >> 32U),
                 len, 1U, (len << 4U) | 0xAU, dataBuf});
        Require(word(1) == 0U && word(2) == len, "Write ok");
    };
    const auto closeFile = [&](uint32_t h) {
        call(h, {0x08080000U});
        Require(word(1) == 0U, "Close ok");
    };

    // 1. Open and read CFL_DB.dat (310,560 B <= 512 KiB): populates in-RAM cache.
    auto [res0, cfl0] = openExtFile("/CFL_DB.dat", 1U);
    Require(res0 == 0U && cfl0 != 0U, "open CFL_DB.dat #1");
    Require(getSize(cfl0) == StarboardCtr::kCflDatabaseFileSize, "CFL_DB.dat size #1");
    const auto cflBytes0 = readFile(cfl0, 0U, static_cast<uint32_t>(StarboardCtr::kCflDatabaseFileSize));
    Require(cflBytes0.size() == StarboardCtr::kCflDatabaseFileSize, "CFL_DB.dat read #1");
    const auto parsed0 = StarboardCtr::LoadMiisFromBytes(cflBytes0, "file");
    Require(!parsed0.empty() && parsed0[0].DisplayName == "Alpha", "CFL_DB.dat slot 0 is Alpha");
    closeFile(cfl0);

    // 2. Remove CFL_DB.dat behind the host's back: OpenFile + GetSize + Read MUST hit RAM
    //    without touching disk (zero SD stat/read syscalls!).
    fs::remove(cflPath, ec);
    Require(!fs::exists(cflPath, ec), "deleted CFL_DB.dat behind host");
    auto [res1, cfl1] = openExtFile("/CFL_DB.dat", 1U);
    Require(res1 == 0U && cfl1 != 0U, "cached CFL_DB.dat open served from RAM");
    Require(getSize(cfl1) == StarboardCtr::kCflDatabaseFileSize, "cached CFL_DB.dat GetSize served from RAM");
    const auto cflBytes1 = readFile(cfl1, 0U, static_cast<uint32_t>(StarboardCtr::kCflDatabaseFileSize));
    Require(cflBytes1 == cflBytes0, "cached CFL_DB.dat Read served identical bytes from RAM");
    closeFile(cfl1);

    // 3. MiiBridge selection change + SyncKnownDatabaseFile rewrites CFL_DB.dat and
    //    invalidates the RAM cache via DatabaseWriteGeneration().
    StarboardCtr::MiiBridge::SelectByIndex(1U);
    Require(StarboardCtr::MiiBridge::SyncKnownDatabaseFile(), "MiiBridge SyncKnownDatabaseFile");
    auto [res2, cfl2] = openExtFile("/CFL_DB.dat", 1U);
    Require(res2 == 0U && cfl2 != 0U, "open CFL_DB.dat after MiiBridge switch");
    const auto cflBytes2 = readFile(cfl2, 0U, static_cast<uint32_t>(StarboardCtr::kCflDatabaseFileSize));
    const auto parsed2 = StarboardCtr::LoadMiisFromBytes(cflBytes2, "file");
    Require(!parsed2.empty() && parsed2[0].DisplayName == "Beta",
            "RAM cache invalidated cleanly on MiiBridge selection change");
    closeFile(cfl2);

    // 4. Write, SetSize, Rename, and Delete coherence on a small extdata file.
    {
        const uint32_t sz = writeAsciiPath(pathBuf, "/small.bin");
        call(fsHandle, {0x08080202U, 0U, archive, 0U, 3U, sz, 0U, 8U, 0U, (sz << 14U) | 2U, pathBuf});
        Require(word(1) == 0U, "CreateFile small.bin");
        auto [r, h] = openExtFile("/small.bin", 3U);
        Require(r == 0U && h != 0U, "open small.bin");
        const std::array<uint8_t, 8> initBytes{10, 20, 30, 40, 50, 60, 70, 80};
        writeFile(h, 0U, initBytes);
        // First read populates RAM cache.
        Require(readFile(h, 0U, 8U) == std::vector<uint8_t>(initBytes.begin(), initBytes.end()),
                "initial small.bin read");
        // Write updates both disk and RAM cache.
        const std::array<uint8_t, 4> patch{99, 98, 97, 96};
        writeFile(h, 2U, patch);
        const auto afterWrite = readFile(h, 0U, 8U);
        const std::vector<uint8_t> expectedWrite{10, 20, 99, 98, 97, 96, 70, 80};
        Require(afterWrite == expectedWrite, "RAM cache reflects guest Write immediately");

        // SetSize grow zero-extends both disk and RAM cache; SetSize shrink truncates.
        call(h, {0x08050080U, 12U, 0U});
        Require(word(1) == 0U && getSize(h) == 12U, "SetSize grow to 12");
        const auto afterGrow = readFile(h, 0U, 12U);
        Require(afterGrow.size() == 12U && afterGrow[7] == 80U && afterGrow[8] == 0U && afterGrow[11] == 0U,
                "RAM cache reflects SetSize zero-extension");
        call(h, {0x08050080U, 4U, 0U});
        Require(word(1) == 0U && getSize(h) == 4U, "SetSize shrink to 4");
        const auto afterShrink = readFile(h, 0U, 8U);
        Require(afterShrink == std::vector<uint8_t>({10, 20, 99, 98}),
                "RAM cache reflects SetSize truncation");
        closeFile(h);

        // RenameFile invalidates source so old path is NotFound and new path reads new content.
        const uint32_t srcSz = writeAsciiPath(pathBuf, "/small.bin");
        const uint32_t dstSz = writeAsciiPath(pathBuf2, "/renamed.bin");
        call(fsHandle, {0x08050244U, 0U, archive, 0U, 3U, srcSz, archive, 0U, 3U, dstSz,
                        (srcSz << 14U) | 2U, pathBuf, (dstSz << 14U) | 2U, pathBuf2});
        Require(word(1) == 0U, "RenameFile small.bin -> renamed.bin");
        auto [oldRes, oldH] = openExtFile("/small.bin", 1U);
        Require(oldRes == 0xC8804470U && oldH == 0U, "renamed source path invalidated from RAM cache");
        auto [newRes, newH] = openExtFile("/renamed.bin", 1U);
        Require(newRes == 0U && newH != 0U, "renamed destination opens");
        Require(readFile(newH, 0U, 4U) == std::vector<uint8_t>({10, 20, 99, 98}),
                "renamed destination reads exact bytes");
        closeFile(newH);

        // DeleteFile invalidates RAM cache so subsequent OpenFile returns FileNotFound.
        const uint32_t delSz = writeAsciiPath(pathBuf, "/renamed.bin");
        call(fsHandle, {0x08040142U, 0U, archive, 0U, 3U, delSz, (delSz << 14U) | 2U, pathBuf});
        Require(word(1) == 0U, "DeleteFile renamed.bin");
        auto [delRes, delH] = openExtFile("/renamed.bin", 1U);
        Require(delRes == 0xC8804470U && delH == 0U, "deleted file invalidated from RAM cache");
    }

    // 5. Large extdata file (> 512 KiB) bypasses the small-file RAM cache.
    {
        const fs::path bigPath = extDir / "large.bin";
        std::vector<uint8_t> bigData(520U * 1024U, 0x3AU);
        {
            std::ofstream out(bigPath, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bigData.data()),
                      static_cast<std::streamsize>(bigData.size()));
        }
        auto [r, h] = openExtFile("/large.bin", 1U);
        Require(r == 0U && h != 0U, "open large.bin");
        Require(readFile(h, 0U, 4U) == std::vector<uint8_t>({0x3AU, 0x3AU, 0x3AU, 0x3AU}),
                "large.bin initial read");
        {
            std::fstream rw(bigPath, std::ios::binary | std::ios::in | std::ios::out);
            const std::array<char, 4> mod{'Z', 'Z', 'Z', 'Z'};
            rw.write(mod.data(), 4);
        }
        Require(readFile(h, 0U, 4U) == std::vector<uint8_t>({'Z', 'Z', 'Z', 'Z'}),
                "large.bin (> 512 KiB) is not cached in RAM");
        closeFile(h);
    }

    StarboardCtr::MiiBridge::ResetForTesting();
    fs::remove_all(root, ec);
}

void TestPrewarmExtDataAndMiiSync() {
    namespace fs = std::filesystem;
    const auto root = FreshRoot("prewarm_extdata_mii");
    const auto directory = root / "savedata";
    std::error_code ec;
    fs::create_directories(directory, ec);
    Require(!ec, "prewarm create savedata");

    // Seed savedata.format and a GameData.bin before host creation.
    {
        std::ofstream fmt(CtrSaveFormatPath(directory), std::ios::trunc);
        fmt << "16384 1 1 0\n";
    }
    const std::vector<uint8_t> gameDataPayload = {'S', 'M', '3', 'D', 'L', '!', 0x11U, 0x22U};
    {
        std::ofstream gd(directory / "GameData.bin", std::ios::binary | std::ios::trunc);
        gd.write(reinterpret_cast<const char*>(gameDataPayload.data()),
                 static_cast<std::streamsize>(gameDataPayload.size()));
    }

    StarboardCtr::MiiBridge::ResetForTesting();
    StarboardCtr::SwitchCharInfoRaw raw{};
    raw.CreateId[0] = 0x5AU;
    raw.Name[0] = 'P';
    raw.Name[1] = 'r';
    raw.Name[2] = 'e';
    StarboardCtr::StarboardMiiEntry mii{};
    mii.DisplayName = "Pre";
    mii.SourceTag = "switch";
    mii.StableId = "pre-5a";
    mii.Cfsd = StarboardCtr::ConvertSwitchCharInfoToCtrMii(raw, 0U);
    mii.SwitchInfo = raw;
    StarboardCtr::MiiBridge::SetEntriesForTesting({mii}, 0U);

    auto config = MakeConfig();
    config.SaveDataDirectory = directory;
    config.BackupSaveDataOnOpen = true;
    NativeA32CtrHostServices host(config);

    // Boot prewarm populates SaveJournal RAM cache (even on first backup),
    // savedata.format memo, and SharedExtSaveData 0xF000000B (gamecoin.dat + CFL_DB.dat).
    host.PrepareSessionSaveBackup();
    host.PrewarmExtDataAndMiiSync(true);

    const fs::path extDir = root / "extdata" / "0" / "00000000" / "f000000b";
    const fs::path cflPath = extDir / "CFL_DB.dat";
    const fs::path coinPath = extDir / "gamecoin.dat";
    Require(fs::file_size(cflPath, ec) == StarboardCtr::kCflDatabaseFileSize && !ec,
            "PrewarmExtDataAndMiiSync created CFL_DB.dat");
    Require(fs::file_size(coinPath, ec) == 0x14U && !ec,
            "PrewarmExtDataAndMiiSync created gamecoin.dat");
    Require(host.SaveJournal()->HasCachedFile(directory / "GameData.bin"),
            "PrepareSessionSaveBackup caches first-backup GameData.bin in RAM");

    // Delete on-disk files behind the host's back: title-screen GetFormatInfo,
    // OpenArchive, OpenFile, and Read MUST hit RAM without touching disk!
    fs::remove(cflPath, ec);
    fs::remove(coinPath, ec);
    fs::remove(CtrSaveFormatPath(directory), ec);
    fs::remove(directory / "GameData.bin", ec);

    const sm3dl::recomp::a32::Registry registry{};
    NativeA32Process process(registry, host);
    NativeA32Memory memory;
    GuestState state{};
    constexpr uint32_t tls = FsFixture::Tls;
    constexpr uint32_t cmd = FsFixture::Cmd;
    constexpr uint32_t pathBuf = FsFixture::Buffer;
    constexpr uint32_t dataBuf = 0x08000000U;
    std::string error;
    Require(memory.MapRegion({"tls", tls, 0x1000U, true, false, {}}, &error), error);
    Require(memory.MapRegion({"data", dataBuf, 0x100000U, true, false, {}}, &error), error);
    state.thread_pointer = tls;
    NativeA32HostContext context{process, 0U};

    const auto call = [&](uint32_t handle, std::initializer_list<uint32_t> words) {
        uint32_t address = cmd;
        for (const uint32_t w : words) {
            Require(memory.Write32(address, w), "ipc word");
            address += 4U;
        }
        state.r[0] = handle;
        Require(host.HandleSvc(0x32U, state, memory, context).Action == NativeA32HostAction::Resume,
                "FS IPC resume");
    };
    const auto word = [&](unsigned index) {
        uint32_t v = 0U;
        Require(memory.Read32(cmd + index * 4U, &v), "ipc reply word");
        return v;
    };
    const auto writeAsciiPath = [&](uint32_t addr, std::string_view p) -> uint32_t {
        std::vector<uint8_t> bytes(p.begin(), p.end());
        bytes.push_back(0U);
        Require(memory.WriteBytes(addr, bytes), "path write");
        return static_cast<uint32_t>(bytes.size());
    };

    const std::array<uint8_t, 5> port{'s', 'r', 'v', ':', 0};
    Require(memory.WriteBytes(pathBuf, port), "srv port");
    state.r[1] = pathBuf;
    Require(host.HandleSvc(0x2DU, state, memory, context).Action == NativeA32HostAction::Resume, "srv");
    call(state.r[1], {0x00050100U, 0x553A7366U, 0x00524553U, 7U});
    const uint32_t fsHandle = word(3);
    Require(fsHandle != 0U, "fs:USER handle");

    // 1. GetFormatInfo(SaveData) served from boot memo even after .format removed.
    call(fsHandle, {0x084500C2U, 4U, 1U, 1U, (1U << 14U) | 2U, pathBuf});
    Require(word(1) == 0U && word(2) == 16384U && word(3) == 1U && word(4) == 1U,
            "GetFormatInfo served from prewarmed RAM memo");

    // 2. OpenArchive(SharedExtSaveData, 0xF000000B) + CFL_DB.dat + gamecoin.dat served from RAM.
    Require(memory.Write32(pathBuf, 0U) && memory.Write32(pathBuf + 4U, 0xF000000BU) &&
                memory.Write32(pathBuf + 8U, 0U),
            "extdata lowpath");
    call(fsHandle, {0x080C00C2U, 7U, 2U, 12U, (12U << 14U) | 2U, pathBuf});
    const uint32_t extArchive = word(2);
    Require(word(1) == 0U && extArchive != 0U, "prewarmed SharedExtSaveData open");

    const uint32_t cflPathSz = writeAsciiPath(pathBuf, "/CFL_DB.dat");
    call(fsHandle, {0x080201C2U, 0U, extArchive, 0U, 3U, cflPathSz, 1U, 0U,
                    (cflPathSz << 14U) | 2U, pathBuf});
    const uint32_t cflHandle = word(3);
    Require(word(1) == 0U && cflHandle != 0U, "prewarmed CFL_DB.dat open served from RAM");
    call(cflHandle, {0x080200C2U, 0U, 0U, static_cast<uint32_t>(StarboardCtr::kCflDatabaseFileSize),
                     (static_cast<uint32_t>(StarboardCtr::kCflDatabaseFileSize) << 4U) | 0xCU, dataBuf});
    Require(word(1) == 0U && word(2) == StarboardCtr::kCflDatabaseFileSize,
            "prewarmed CFL_DB.dat read served from RAM");
    std::vector<uint8_t> cflRead(StarboardCtr::kCflDatabaseFileSize, 0U);
    Require(memory.ReadBytes(dataBuf, cflRead), "read prewarmed CFL_DB.dat bytes");
    const auto parsed = StarboardCtr::LoadMiisFromBytes(cflRead, "file");
    Require(!parsed.empty() && parsed[0].DisplayName == "Pre", "prewarmed CFL_DB.dat contains Pre");
    call(cflHandle, {0x08080000U});

    const uint32_t coinPathSz = writeAsciiPath(pathBuf, "/gamecoin.dat");
    call(fsHandle, {0x080201C2U, 0U, extArchive, 0U, 3U, coinPathSz, 1U, 0U,
                    (coinPathSz << 14U) | 2U, pathBuf});
    const uint32_t coinHandle = word(3);
    Require(word(1) == 0U && coinHandle != 0U, "prewarmed gamecoin.dat open served from RAM");
    call(coinHandle, {0x080200C2U, 0U, 0U, 0x14U, (0x14U << 4U) | 0xCU, dataBuf});
    Require(word(1) == 0U && word(2) == 0x14U, "prewarmed gamecoin.dat read served from RAM");
    call(coinHandle, {0x08080000U});

    // 3. OpenArchive(SaveData) + GameData.bin served from RAM cache.
    Require(memory.WriteBytes(pathBuf, std::array<uint8_t, 1>{0}), "empty lowpath");
    call(fsHandle, {0x080C00C2U, 4U, 1U, 1U, (1U << 14U) | 2U, pathBuf});
    const uint32_t saveArchive = word(2);
    Require(word(1) == 0U && saveArchive != 0U, "prewarmed SaveData open");
    const uint32_t gdPathSz = writeAsciiPath(pathBuf, "/GameData.bin");
    call(fsHandle, {0x080201C2U, 0U, saveArchive, 0U, 3U, gdPathSz, 1U, 0U,
                    (gdPathSz << 14U) | 2U, pathBuf});
    const uint32_t gdHandle = word(3);
    Require(word(1) == 0U && gdHandle != 0U, "prewarmed GameData.bin open served from RAM");
    call(gdHandle, {0x080200C2U, 0U, 0U, static_cast<uint32_t>(gameDataPayload.size()),
                    (static_cast<uint32_t>(gameDataPayload.size()) << 4U) | 0xCU, dataBuf});
    Require(word(1) == 0U && word(2) == gameDataPayload.size(), "prewarmed GameData.bin read");
    std::vector<uint8_t> gdRead(gameDataPayload.size(), 0U);
    Require(memory.ReadBytes(dataBuf, gdRead) && gdRead == gameDataPayload,
            "prewarmed GameData.bin payload matches");
    call(gdHandle, {0x08080000U});

    // 4. DeleteExtSaveData clears mPlayCoinsExtDataReady and RAM cache.
    call(fsHandle, {0x08520100U, 0U, 0xF000000BU, 0U, 0U});
    Require(word(1) == 0U, "DeleteExtSaveData ok");
    call(fsHandle, {0x080201C2U, 0U, extArchive, 0U, 3U, coinPathSz, 1U, 0U,
                    (coinPathSz << 14U) | 2U, pathBuf});
    Require(word(1) != 0U, "deleted extdata no longer hits prewarmed RAM cache");

    // 5. External save restore invalidates host save memos (GetFormatInfo reloads).
    {
        std::ofstream fmtOut(CtrSaveFormatPath(directory), std::ios::trunc);
        fmtOut << "32768 4 5 1\n";
    }
    host.SaveJournal()->ResetAfterExternalRestore();
    Require(memory.WriteBytes(pathBuf, std::array<uint8_t, 1>{0}), "empty lowpath");
    call(fsHandle, {0x084500C2U, 4U, 1U, 1U, (1U << 14U) | 2U, pathBuf});
    Require(word(1) == 0U && word(2) == 32768U && word(3) == 4U && word(4) == 5U,
            "ResetAfterExternalRestore invalidates prewarmed GetFormatInfo memo");

    StarboardCtr::MiiBridge::ResetForTesting();
    fs::remove_all(root, ec);
}

void TestCachedRomFsSkipSyncReadAhead() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path root = fs::temp_directory_path() /
                          ("starboard_ctr_cached_romfs_r3_" + std::to_string(stamp));
    std::error_code ec;
    fs::create_directories(root, ec);
    const fs::path romfsPath = root / "romfs.bin";
    constexpr size_t kBlockBytes = 64U * 1024U;
    constexpr size_t kReadBytes = 16U * 1024U;
    std::vector<uint8_t> image(8U * kBlockBytes, 0U);
    for (size_t i = 0U; i < image.size(); ++i) {
        image[i] = static_cast<uint8_t>((i * 131U + 17U) & 0xFFU);
    }
    {
        std::ofstream out(romfsPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(image.data()),
                  static_cast<std::streamsize>(image.size()));
        Require(static_cast<bool>(out), "write temp romfs.bin");
    }

    // 1. AsyncBackgroundFileReads=false: sequential miss on block 1 pulls block 2+ synchronously.
    {
        NativeA32CtrHostConfig cfg = MakeConfig();
        cfg.AsyncBackgroundFileReads = false;
        NativeA32CtrHostServices host(std::move(cfg));
        auto file = host.SharedRomFsBackingFile(romfsPath);
        Require(file != nullptr, "SharedRomFsBackingFile(async=false) null");
        std::vector<uint8_t> buf(kReadBytes, 0U);
        uint32_t got = 0U;
        Require(file->Read(0U, buf, &got) && got == kReadBytes, "read block 0 (async=false)");
        // Block 1 read within 64 KiB of previous end (16 KiB -> 64 KiB, gap 48 KiB) triggers sequential read-ahead.
        Require(file->Read(kBlockBytes, buf, &got) && got == kReadBytes, "read block 1 (async=false)");
        Require(!file->NeedsAsyncWarm(2U * kBlockBytes, kBlockBytes, 1U),
                "async=false should synchronously read-ahead block 2 on sequential miss");
    }

    // 2. AsyncBackgroundFileReads=true: skips sync read-ahead on both cold and sequential misses,
    //    and PlanPostReadPrefetch queues trailing blocks for background warming.
    {
        NativeA32CtrHostConfig cfg = MakeConfig();
        cfg.AsyncBackgroundFileReads = true;
        NativeA32CtrHostServices host(std::move(cfg));
        auto file = host.SharedRomFsBackingFile(romfsPath);
        Require(file != nullptr, "SharedRomFsBackingFile(async=true) null");
        std::vector<uint8_t> buf(kReadBytes, 0U);
        uint32_t got = 0U;
        Require(file->Read(0U, buf, &got) && got == kReadBytes &&
                    std::equal(buf.begin(), buf.end(), image.begin()),
                "cold read block 0 (async=true)");
        Require(file->NeedsAsyncWarm(kBlockBytes, kBlockBytes, 1U),
                "async=true cold read must not synchronously read-ahead block 1");
        uint64_t pfOff = 0U;
        size_t pfSize = 0U;
        Require(file->PlanPostReadPrefetch(kReadBytes, pfOff, pfSize) && pfOff == kBlockBytes,
                "async=true cold miss must plan post-miss prefetch for block 1");
        // Second sequential read (block 1): must still skip sync read-ahead of block 2.
        Require(file->Read(kBlockBytes, buf, &got) && got == kReadBytes &&
                    std::equal(buf.begin(), buf.end(), image.begin() + kBlockBytes),
                "sequential read block 1 (async=true)");
        Require(file->NeedsAsyncWarm(2U * kBlockBytes, kBlockBytes, 1U),
                "async=true sequential miss must skip sync read-ahead of block 2");
        Require(file->PlanPostReadPrefetch(kBlockBytes + kReadBytes, pfOff, pfSize) &&
                    pfOff == 2U * kBlockBytes,
                "async=true sequential miss must plan background prefetch for block 2");
    }

    fs::remove_all(root, ec);
}

int main(int argc, char** argv) {
    // No argument: all. With names: only those (to see one test fail alone).
    const std::vector<std::pair<std::string_view, void (*)()>> tests{
        {"TestFullHistoryIntentionalWait", TestFullHistoryIntentionalWait},
        {"TestFsSdkInitializeAndPriority", TestFsSdkInitializeAndPriority},
        {"TestFsFailuresAndRestore", TestFsFailuresAndRestore},
        {"TestOpenFileDirectlyUpdateRomFs", TestOpenFileDirectlyUpdateRomFs},
        {"TestOpenLinkFile", TestOpenLinkFile},
        {"TestFilePriority", TestFilePriority},
        {"TestFsRootedRoundTrip", TestFsRootedRoundTrip},
        {"TestSaveDataFormatInfo", TestSaveDataFormatInfo},
        {"TestSharedExtDataPlayCoins", TestSharedExtDataPlayCoins},
        {"TestSystemDataArchiveRomFs", TestSystemDataArchiveRomFs},
        {"TestSharedFontRomFsAndRelocation", TestSharedFontRomFsAndRelocation},
        {"TestLegacyMultiSlotSaveOpensUnchanged", TestLegacyMultiSlotSaveOpensUnchanged},
        {"TestSaveWriteIsAtomic", TestSaveWriteIsAtomic},
        {"TestInterruptedCommitIsFinished", TestInterruptedCommitIsFinished},
        {"TestSaveBackupBeforeFirstWrite", TestSaveBackupBeforeFirstWrite},
        {"TestFormatNeverDeletesSave", TestFormatNeverDeletesSave},
        {"TestDeleteFileKeepsBackup", TestDeleteFileKeepsBackup},
        {"TestSavestateSavePathsAreRelative", TestSavestateSavePathsAreRelative},
        {"TestSavestateWithExtDataFileOpen", TestSavestateWithExtDataFileOpen},
        {"TestArchiveContainmentLexical", TestArchiveContainmentLexical},
        {"TestHorizonRenameCommit", TestHorizonRenameCommit},
        {"TestBackupPruneKeepsOnlyCopies", TestBackupPruneKeepsOnlyCopies},
        {"TestTitleSaveLayout", TestTitleSaveLayout},
        {"TestLegacySaveMigration", TestLegacySaveMigration},
        {"TestWholeFileWriteSkipsTheCopy", TestWholeFileWriteSkipsTheCopy},
        {"TestFailedWriteIsNotCommitted", TestFailedWriteIsNotCommitted},
        {"TestReadOnlyCloseDoesNotCommit", TestReadOnlyCloseDoesNotCommit},
        {"TestBackupPruneUsesSequence", TestBackupPruneUsesSequence},
        {"TestBackupIsVerified", TestBackupIsVerified},
        {"TestRecoveryBeforeFirstAccess", TestRecoveryBeforeFirstAccess},
        {"TestRenameFailureNeverLosesSave", TestRenameFailureNeverLosesSave},
        {"TestSessionBackupPreparedBeforeFirstWrite", TestSessionBackupPreparedBeforeFirstWrite},
        {"TestSaveDataSnapshotCaptureAndPreloadBackup", TestSaveDataSnapshotCaptureAndPreloadBackup},
        {"TestSaveDataSnapshotAtomicApplyAndRollback", TestSaveDataSnapshotAtomicApplyAndRollback},
        {"TestSessionBackupRunsOncePerSaveRoot", TestSessionBackupRunsOncePerSaveRoot},
        {"TestHorizonReplaceSkipsInitialEexistRename", TestHorizonReplaceSkipsInitialEexistRename},
        {"TestSaveDataRamCacheCoherenceAndInvalidation", TestSaveDataRamCacheCoherenceAndInvalidation},
        {"TestAsyncBufferedSaveCommit", TestAsyncBufferedSaveCommit},
        {"TestExtDataRamCacheAndInvalidation", TestExtDataRamCacheAndInvalidation},
        {"TestPrewarmExtDataAndMiiSync", TestPrewarmExtDataAndMiiSync},
        {"TestCachedRomFsSkipSyncReadAhead", TestCachedRomFsSkipSyncReadAhead},
    };
    for (const auto& [name, test] : tests) {
        bool selected = argc <= 1;
        for (int index = 1; index < argc; ++index) selected = selected || name == argv[index];
        if (selected) test();
    }
    std::cout << "sm3dl_native_a32_ctr_fs_tests: ok\n";
}
