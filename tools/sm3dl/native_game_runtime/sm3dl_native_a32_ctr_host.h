#pragma once

#include "sm3dl_native_a32_ctr_pica_bridge.h"
#include "sm3dl_native_a32_input.h"
#include "sm3dl_native_a32_process.h"
#include "starboard_mii_bridge.h"
#include "../../ctr_services/y2r_service.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace Sm3dlNativeGame {

class CtrSaveJournal;
class FrameBoundaryProvider;
class Sm3dlNativePicaFrontend;
class NativeA32CtrPicaAsync;
class Sm3dlPicaCommandListCompositionProvider;
struct Sm3dlGspCommandPacket;
enum class Sm3dlPicaCompositionDomain : uint8_t;
enum class Sm3dlPicaInterruptId : uint8_t;

struct NativeA32CtrSvcEvent {
    uint32_t Immediate = 0;
    uint32_t Pc = 0;
    uint32_t ThreadId = 0;
    bool Handled = false;
    std::string Name;
    uint32_t Detail = 0;
};

struct CtrSoftwareKeyboardRequest {
    uint32_t Type = 0;            // 0=normal, 1=qwerty, 2=numpad, 3=western
    uint32_t ButtonsMinusOne = 0; // 0=OK only, 1=Cancel+OK, 2=Cancel+Mid+OK
    uint32_t ValidInput = 0;      // 0=anything, 1=not empty, 2=not blank, 3=not empty/blank, 4=fixed
    uint32_t MaxTextLength = 0;
    std::u16string InitialText;
    std::u16string HintText;
};

struct CtrSoftwareKeyboardResponse {
    bool Handled = false;   // false -> fall back to default console username
    bool Cancelled = false; // true -> user cancelled (uses left button when available)
    std::u16string Text;
};

using CtrSoftwareKeyboardHandler =
    std::function<CtrSoftwareKeyboardResponse(const CtrSoftwareKeyboardRequest&)>;

namespace detail {

// Keeps the diagnostic views consumed by the runtime status report without
// retaining every SVC. Full history remains available as an explicit opt-in
// for tools that serialize the complete trace.
class NativeA32CtrSvcEventHistory final {
  public:
    static constexpr size_t RecentEventCapacity = 32U;
    static constexpr size_t FilesystemEventCapacity = 64U;
    static constexpr size_t IpcEventCapacity = 128U;

    explicit NativeA32CtrSvcEventHistory(bool retainFullHistory = false,
                                         bool collectIpcNameCounts = false,
                                         size_t threadCapacityHint = 0U);

    void push_back(NativeA32CtrSvcEvent event);
    const std::vector<NativeA32CtrSvcEvent>& Events() const;
    const std::map<std::string, uint64_t>& IpcNameCounts() const noexcept;
    uint64_t TotalEventCount() const noexcept;
    bool RetainsFullHistory() const noexcept;
    const NativeA32CtrSvcEvent* LastEvent() const noexcept {
        if (mRetainFullHistory) return mFullEvents.empty() ? nullptr : &mFullEvents.back();
        if (mRecentEvents.Size == 0U) return nullptr;
        return &mRecentEvents.Records[(mRecentEvents.Start + mRecentEvents.Size - 1U) % RecentEventCapacity].Event;
    }

  private:
    struct RecordedEvent {
        uint64_t Sequence = 0;
        NativeA32CtrSvcEvent Event;
    };

    template <size_t Capacity> struct EventRing {
        std::array<RecordedEvent, Capacity> Records{};
        size_t Start = 0U;
        size_t Size = 0U;

        RecordedEvent* OldestIfFull() {
            return Size == Capacity ? &Records[Start] : nullptr;
        }

        void Push(uint64_t sequence, const NativeA32CtrSvcEvent& event) {
            const size_t slot =
                Size == Capacity ? Start : (Start + Size) % Capacity;
            if (Size == Capacity) {
                Start = (Start + 1U) % Capacity;
            } else {
                ++Size;
            }
            Records[slot].Sequence = sequence;
            Records[slot].Event = event;
        }

        void Push(uint64_t sequence, NativeA32CtrSvcEvent&& event) {
            const size_t slot =
                Size == Capacity ? Start : (Start + Size) % Capacity;
            if (Size == Capacity) {
                Start = (Start + 1U) % Capacity;
            } else {
                ++Size;
            }
            Records[slot].Sequence = sequence;
            Records[slot].Event = std::move(event);
        }
    };

    static bool IsFilesystemSummaryEvent(const NativeA32CtrSvcEvent& event);
    static bool IsIpcSummaryEvent(const NativeA32CtrSvcEvent& event);
    void EnsureThreadSlot(uint32_t threadId);

    bool mRetainFullHistory = false;
    bool mCollectIpcNameCounts = false;
    uint64_t mTotalEventCount = 0U;
    EventRing<RecentEventCapacity> mRecentEvents;
    EventRing<FilesystemEventCapacity> mFilesystemEvents;
    EventRing<IpcEventCapacity> mIpcEvents;
    std::vector<uint64_t> mLastSequenceByThread;
    std::vector<std::optional<RecordedEvent>> mArchivedLastByThread;
    std::map<std::string, uint64_t> mIpcNameCounts;
    std::vector<NativeA32CtrSvcEvent> mFullEvents;
    mutable std::vector<const RecordedEvent*> mSnapshotCandidates;
    mutable std::vector<NativeA32CtrSvcEvent> mSnapshot;
    mutable bool mSnapshotDirty = true;
};

} // namespace detail

struct NativeA32CtrFramebufferState {
    uint32_t AddressLeft = 0;
    uint32_t AddressRight = 0;
    uint32_t Stride = 0;
    uint32_t Format = 0;
    uint32_t BufferIndex = 0;
};

struct NativeA32CtrRuntimeProfile {
    uint64_t TriggerCommandQueueCalls = 0;
    uint64_t TriggerCommandQueueNanoseconds = 0;
    uint64_t CommandPackets = 0;
    uint64_t CommandListBytes = 0;
    uint64_t CommandListReadNanoseconds = 0;
    uint64_t PicaFrontendSubmitNanoseconds = 0;
    // Per GSP command id (RequestDma 0 ... CacheFlush 5, any other id in
    // slot 6): packets handled on the guest thread, their frontend submit
    // time and their FinishGspCommandPacket time (fills, DMA, CPU transfer
    // copies, interrupts). Packets the GX worker takes are counted only in
    // CommandPackets.
    static constexpr size_t kGspCommandSlots = 7U;
    static constexpr size_t GspCommandSlot(uint32_t commandId) noexcept {
        return commandId < kGspCommandSlots - 1U ? commandId
                                                 : kGspCommandSlots - 1U;
    }
    std::array<uint64_t, kGspCommandSlots> CommandPacketsById{};
    std::array<uint64_t, kGspCommandSlots> FrontendSubmitNanosecondsById{};
    std::array<uint64_t, kGspCommandSlots> FinishNanosecondsById{};
    // Process-lifetime diagnostics; never rewound by a guest savestate.
    uint64_t FsUnservedRequests = 0;
    uint64_t RomFsStreamOpenCalls = 0;
    uint64_t RomFsReadCalls = 0;
    uint64_t RomFsReadBytes = 0;
    uint64_t RomFsReadNanoseconds = 0;
};

enum class NativeA32CtrHidUpdateStatus : uint8_t {
    NotReady,
    Idle,
    Updated,
    Failed,
};

struct NativeA32CtrHidUpdateResult {
    NativeA32CtrHidUpdateStatus Status = NativeA32CtrHidUpdateStatus::NotReady;
    uint32_t SamplesWritten = 0;
    uint32_t AccelerometerSamplesWritten = 0;
    uint32_t GyroscopeSamplesWritten = 0;
    uint32_t IrRstSamplesWritten = 0;
    uint32_t IrUserSamplesWritten = 0;
    bool EventsSignaled = false;
};

struct NativeA32CtrHidRuntimeProfile {
    bool SharedMemoryMapped = false;
    uint64_t SamplesWritten = 0;
    uint64_t EventBatchesSignaled = 0;
    uint64_t AccelerometerSamplesWritten = 0;
    uint64_t GyroscopeSamplesWritten = 0;
    uint64_t IrRstSamplesWritten = 0;
    uint64_t IrUserSamplesWritten = 0;
    uint64_t LastSampleTick = 0;
    uint32_t LastButtons = 0;
    uint32_t LastAdditions = 0;
    uint32_t LastRemovals = 0;
    int16_t LastCirclePadX = 0;
    int16_t LastCirclePadY = 0;
    uint32_t LastIrRstButtons = 0;
    int16_t LastCStickX = 0;
    int16_t LastCStickY = 0;
    std::array<int16_t, 3> LastAccelerometer{};
    std::array<int16_t, 3> LastGyroscope{};
    uint32_t NextPadIndex = 0;
    uint32_t NextAccelerometerIndex = 0;
    uint32_t NextGyroscopeIndex = 0;
    uint32_t NextIrRstIndex = 0;
};

enum class NativeA32CtrFilesystemRoot : uint8_t {
    Content,
    Save,
};

enum NativeA32CtrFileOpenFlags : uint32_t {
    NativeA32CtrFileOpenRead = 1U << 0U,
    NativeA32CtrFileOpenWrite = 1U << 1U,
    NativeA32CtrFileOpenCreate = 1U << 2U,
    NativeA32CtrFileOpenTruncate = 1U << 3U,
};

class NativeA32CtrFile {
  public:
    virtual ~NativeA32CtrFile() = default;

    virtual bool Read(uint64_t offset, std::span<uint8_t> destination,
                      uint32_t* returnedSize) = 0;
    virtual bool Write(uint64_t offset, std::span<const uint8_t> data,
                       uint32_t* writtenSize) = 0;
    virtual bool Resize(uint64_t size) = 0;
    virtual uint64_t Size() const noexcept = 0;

    // Optional async warming hooks for read-only layered/lazy backends so
    // background guest loader threads park on the host warm worker instead of
    // blocking the cooperative A32 game thread.
    virtual bool NeedsAsyncWarm(uint64_t /*offset*/, size_t /*size*/,
                                size_t /*minAsyncBytes*/) const {
        return false;
    }
    virtual bool WarmRange(uint64_t /*offset*/, size_t /*size*/) {
        return true;
    }
    virtual bool PlanPostReadPrefetch(uint64_t /*readEnd*/,
                                      uint64_t& /*outOffset*/,
                                      size_t& /*outSize*/) const {
        return false;
    }
};

class NativeA32CtrFilesystem {
  public:
    virtual ~NativeA32CtrFilesystem() = default;

    virtual bool EnsureSaveRoot() = 0;
    virtual bool RemoveFile(std::string_view, bool*) { return false; }
    virtual bool Open(NativeA32CtrFilesystemRoot root, std::string_view path,
                      uint32_t flags,
                      std::shared_ptr<NativeA32CtrFile>* file) = 0;
};

struct NativeA32CtrHostConfig {
    std::array<uint64_t, 10> ResourceLimitValues{};
    std::array<uint64_t, 10> ResourceCurrentValues{};
    uint32_t LinearHeapBaseAddress = 0;
    size_t LinearHeapSize = 0;
    uint32_t HeapBaseAddress = 0;
    size_t HeapSize = 0;
    std::filesystem::path RomFsImagePath;
    uint64_t RomFsImageOffset = 0;
    uint64_t RomFsImageSize = 0;
    // Optional virtual RomFS file (e.g. runtime LayeredFS); when set, title
    // RomFS opens serve offset 0..RomFsOverride->Size() from this backend.
    std::shared_ptr<NativeA32CtrFile> RomFsOverride;
    // Optional on-demand resolver for legacy virtual RomFS layouts when loading
    // a savestate whose virtual RomFS size predates the active overlay.
    std::function<std::shared_ptr<NativeA32CtrFile>(uint64_t expectedRomFsSize)>
        ResolveLegacyRomFsOverride;
    NativeA32CtrFilesystem* Filesystem = nullptr;
    std::string RomFsContentPath = "inputs/romfs";
    Sm3dlNativePicaFrontend* PicaFrontend = nullptr;
    // GX requests run by a worker thread (sm3dl_native_pica_gx_worker.h);
    // null: every request runs inside the guest's call.
    NativeA32CtrPicaAsync* PicaAsync = nullptr;
    // Hold async GX submission on TextureCopy whenever raw texture copies
    // register deferred guest-RAM writebacks (including lazy GPU readbacks),
    // so a subsequent DisplayTransfer cannot race ahead on the GX worker
    // before DeferWrites is armed.
    bool HoldPicaAsyncOnTextureCopy = true;
    // Optional callback invoked synchronously on the guest thread immediately
    // after a GPU-deferred GSP TextureCopy finishes submission, so the host can
    // drain pending PICA work and arm deferred guest-RAM readbacks before any
    // following command in the same TriggerCmdReqQueue burst reads the copy
    // destination.
    std::function<bool(std::string* error)> OnDeferredRawTextureCopy;
    // Optional callback invoked on the guest thread to register guest write
    // observation on raw-copy destination spans before queuing TextureCopy or
    // raw-copy DisplayTransfer jobs to the async GX worker.
    std::function<bool(uint32_t guestAddress, size_t byteCount)>
        ObserveRawCopyDestination;
    // Fast lock-free query returning true when at least one raw-copy GPU
    // producer is active (gates async pre-observation of B2L/L2B transfers).
    std::function<bool()> HasRawCopyProducers;
    NativeA32CtrPicaBridge* PicaBridge = nullptr;
    const Sm3dlPicaCompositionDomain* PicaCompositionDomain = nullptr;
    Sm3dlPicaCommandListCompositionProvider* PicaCompositionProvider = nullptr;
    std::filesystem::path SaveDataDirectory;
    // Program id of the running title (ExHeader, process manifest): the
    // OtherSaveData archives open its own save as the SaveData archive.
    std::optional<uint64_t> TitleId;
    // ExeFS sections of the title itself (icon, banner, logo) served by the
    // SelfNCCH archive (id 3, binary path type 2): <ExeFsDirectory>/<name>,
    // extracted by tools/ctr/ncch_extract.py. Empty or missing file = section
    // does not exist (0xC8804637, as Azahar without the section).
    std::filesystem::path ExeFsDirectory;
    // Optional ExeFS override directories (highest priority first) checked
    // before ExeFsDirectory when serving icon/banner/logo sections.
    std::vector<std::filesystem::path> ExeFsOverrideDirectories;
    bool HeadphonesConnected = false;
    uint8_t SoundOutputMode = 1;
    uint8_t SystemLanguage = 1;
    uint8_t SystemRegion = 2;
    std::array<float, 8> StereoCameraSettings{
        62.0F, 289.0F, 76.80000305175781F, 46.08000183105469F,
        10.0F, 5.0F,   55.58000183105469F, 21.56999969482422F,
    };
    float GyroscopeRawToDpsCoefficient = 14.375F;
    bool DetailedSvcDiagnostics = false;
    bool ProfileRuntime = false;
    // A read of the game's own data by a guest thread other than the main
    // one, of at least AsyncBackgroundFileReadMinimumBytes and not yet in the
    // host's block cache, is read from the card by a host worker while only
    // that guest thread waits (as on the console, where the file service is
    // another process). Without it the read blocks every guest thread, the
    // main loop included, for as long as the card takes. Off: the read is
    // made in place, as before.
    bool AsyncBackgroundFileReads = false;
    uint32_t AsyncBackgroundFileReadMinimumBytes = 1U;
    // Non-blocking background RomFS read-ahead prefetch on the warm worker
    // (never parks guest threads; yields automatically to active sync reads).
#if defined(__SWITCH__)
    bool BackgroundRomFsPrefetch = true;
#else
    bool BackgroundRomFsPrefetch = false;
#endif
    // Extra time per card read (diagnostics and tests: a slow card).
    uint32_t FileReadDelayMicroseconds = 0U;
    // IPC count per name without the rest of the runtime profile (the
    // SM3DL_GUEST_STATE_DUMP dump, sm3dl_native_a32_guest_state_dump.h).
    bool CollectIpcNameCounts = false;
    std::array<int16_t, 9> GyroscopeCalibration{
        0, 6700, -6700, 0, 6700, -6700, 0, 6700, -6700,
    };
    bool RetainFullSvcHistory = false;
    // CTR RTC published in the shared page (0x1FF81000), in milliseconds
    // of local time since the Gregorian 1900-01-01 00:00:00 epoch, which
    // nn::fnd::DateTime places 36524 days before 2000-01-01 (ms since 2000 +
    // 3155673600000; 1900 is not a Gregorian leap year).
    // Unset follows the host's local wall clock (the Switch user clock and
    // time zone). Set, the RTC is this base plus the virtual ARM11 clock,
    // so probes, parity runs and replays stay deterministic.
    std::optional<uint64_t> FixedDateTimeMilliseconds;
    // Stub session (logged to stderr) for unknown services.
    bool StubUnknownServices = false;
    // SVC trace (config/svc_trace, SM3DL_SVC_TRACE): an event whose name
    // starts with one of these prefixes goes to stderr as it happens, with
    // the IPC request and response words; a rule starting with '-' leaves
    // out what the others let in. Empty (the default) traces nothing.
    std::vector<std::string> SvcTraceRules;
    // WaitSynchronization1/N with finite timeout expires (0x09401BFE).
    bool KernelWaitTimeouts = false;
    // Frame boundary via GSP (ctr_frame_boundary.h).
    FrameBoundaryProvider* FrameBoundary = nullptr;
    // Make the session's verified save backup when the save archive opens
    // (or via PrepareSessionSaveBackup), instead of inside the first write (B35).
    bool BackupSaveDataOnOpen = false;
    // Commit RAM-buffered save transactions on a serialized background service
    // thread while keeping mRamCache authoritative (zero live-frame SD stalls).
    bool AsyncSaveCommits = false;
    // Optional lock-free notification invoked whenever GSP commits a top-screen
    // (screenId == 0) framebuffer swap entry (used by CtrWidescreenFilter to
    // detect stereo <-> mono transitions immediately without dropping frames).
    std::function<void(uint32_t activeBuffer, uint32_t addressLeft,
                       uint32_t addressRight, uint32_t format)>
        OnTopScreenFramebufferCommit;
};

// SVC trace rules from text: one rule per line or comma, blanks and '#'
// comments skipped. A name matches when a rule is its prefix and no '-' rule is.
std::vector<std::string> ParseCtrSvcTraceRules(std::string_view text);
bool CtrSvcTraceMatches(const std::vector<std::string>& rules, std::string_view name) noexcept;

// The 3D slider the title reads from the shared page (0 to 1; 0 at start).
// Any thread; written to guest memory at the next shared-page refresh.
void SetNativeA32CtrHost3dSlider(float value) noexcept;

// Converts a local wall-clock timestamp (milliseconds since Unix epoch
// 1970-01-01 00:00:00) into the CTR shared-page RTC epoch (milliseconds since
// exact Gregorian 1900-01-01 00:00:00 = +2208988800000 ms).
[[nodiscard]] uint64_t CtrSharedPageDateTimeFromUnixLocalMilliseconds(
    int64_t unixLocalMilliseconds) noexcept;

// A range of the CTR address space as QueryMemory reports it.
struct CtrMemoryRange {
    uint32_t BaseAddress = 0;
    uint32_t Size = 0;
    uint32_t Permissions = 0;
    uint32_t State = 0;
};

struct CtrRomFsWarmJob;
class CtrRomFsWarmWorker;

struct CtrRomFsWarmRange {
    uint64_t Offset = 0U;
    uint64_t Size = 0U;
};

struct CtrBootRomFsWarmSummary {
    size_t SyncRanges = 0U;
    uint64_t SyncBytes = 0U;
    size_t AsyncRanges = 0U;
    uint64_t AsyncBytes = 0U;
};

struct CtrStickDirectionAxisState {
    int8_t ActiveSign = 0; // -1, 0, or +1
    bool SuppressPosActive = false;
    uint64_t SuppressPosArmedTick = 0U;
    uint64_t SuppressPosUntilTick = 0U;
    bool SuppressNegActive = false;
    uint64_t SuppressNegArmedTick = 0U;
    uint64_t SuppressNegUntilTick = 0U;
};

struct CtrStickDirectionFilterState {
    CtrStickDirectionAxisState X{};
    CtrStickDirectionAxisState Y{};
};

class NativeA32CtrHostServices final : public NativeA32HostServices {
  public:
    static constexpr uint64_t DspAudioFrameTicks = 160ULL * 4096ULL * 2ULL;
    static constexpr uint64_t HidPadUpdateTicks = 268111856ULL / 234ULL;
    static constexpr uint64_t HidAccelerometerUpdateTicks =
        268111856ULL / 104ULL;
    static constexpr uint64_t HidGyroscopeUpdateTicks = 268111856ULL / 101ULL;

    explicit NativeA32CtrHostServices(NativeA32CtrHostConfig config = {});
    void SetHoldPicaAsyncOnTextureCopy(bool hold) noexcept {
        mConfig.HoldPicaAsyncOnTextureCopy = hold;
    }
    // Installs layered RomFS / ExeFS overrides built asynchronously during boot
    // setup before guest execution or initial savestate load opens RomFS/ExeFS.
    void SetRomFsOverride(std::shared_ptr<NativeA32CtrFile> romFsOverride,
                          std::vector<std::filesystem::path> exeFsOverrideDirectories = {}) {
        mConfig.RomFsOverride = std::move(romFsOverride);
        if (!exeFsOverrideDirectories.empty()) {
            mConfig.ExeFsOverrideDirectories = std::move(exeFsOverrideDirectories);
        }
    }
    // Returns a NativeA32CtrFile wrapper backed by this host's shared
    // CtrRomFsBlockCache for `path`, so CtrLayeredRomFs base reads and boot
    // background warming share one unified block cache without duplicating RAM.
    std::shared_ptr<NativeA32CtrFile>
    SharedRomFsBackingFile(const std::filesystem::path& path);
    // Warms an optional short boot-critical prefix synchronously (up to
    // `syncPrefixBytes`) and queues all remaining priority-ordered ranges onto
    // the low-priority preemptible CtrRomFsWarmWorker (paced in <= 128 KiB
    // chunks, capped at `maxCachedBlocksCap`, yielding to live sync reads and
    // cancelling cleanly on shutdown).
    CtrBootRomFsWarmSummary StartBootRomFsBackgroundWarm(
        const std::filesystem::path& path,
        std::span<const CtrRomFsWarmRange> ranges,
        uint64_t syncPrefixBytes = 0U,
        size_t maxCachedBlocksCap = 0U);
    void SetBootRomFsWarmDeferred(bool deferred);
    void SetBootRomFsWarmFastMode(bool fastMode);
    void WaitForBootRomFsWarmForTesting();
    [[nodiscard]] bool IsBootRomFsWarmPending() const;

    struct BootRomFsWarmPolicy {
        bool Defer = false;
        bool FastMode = false;
    };
    // Resolves whether background RomFS warming should defer (very early cold
    // boot or active foreground demand HD texture loads -- never background HD
    // prewarm) or accelerate (2 ms / 256 KiB slices during Title / File Select
    // and early boot menus so RomFS is warm before gameplay begins).
    [[nodiscard]] static constexpr BootRomFsWarmPolicy ResolveBootRomFsWarmPolicy(
        uint32_t runFrameCount, size_t lastDraws,
        bool hasPendingDemandHdLoads) noexcept {
        const bool defer = runFrameCount < 60U || hasPendingDemandHdLoads;
        const bool fastMode = !defer && (runFrameCount < 900U || lastDraws <= 48U);
        return {defer, fastMode};
    }
    // Optional interactive software keyboard handler (e.g. native Switch swkbd).
    // When unset or returning Handled == false, falls back to kDefaultConsoleUsername.
    void SetSoftwareKeyboardHandler(CtrSoftwareKeyboardHandler handler) {
        mSoftwareKeyboardHandler = std::move(handler);
    }
    // Async interactive MiiSelector applet mode: when enabled, StartLibraryApplet
    // for MiiSelector (0x202/0x402) parses MiiConfig and parks the applet until
    // CompleteMiiSelector() delivers the chosen CFSD or cancellation reply.
    // Defaults to false so unit tests and automated input timelines stay
    // deterministic and non-blocking.
    void SetInteractiveMiiSelectorEnabled(bool enabled) noexcept {
        mInteractiveMiiSelectorEnabled = enabled;
    }
    [[nodiscard]] bool HasPendingMiiSelector() const noexcept {
        return mPendingMiiSelector;
    }
    [[nodiscard]] const CtrMiiSelectorRequest& PendingMiiSelectorRequest() const noexcept {
        return mPendingMiiSelectorRequest;
    }
    void CompleteMiiSelector(bool cancelled, const std::array<uint8_t, 96>* chosenCfsd);
    // Prepare the session's verified save backup ahead of the game's first
    // save write (no-op when SaveDataDirectory is unset or uses a backend).
    void PrepareSessionSaveBackup();
    // Boot-time prewarm of SaveData format/Mii slot portraits and Play Coins
    // SharedExtSaveData (0xF000000B: gamecoin.dat + CFL_DB.dat) into RAM caches
    // so title-screen archive/file opens and Mii portraits do not stall on
    // synchronous microSD I/O or render-thread CPU portrait rasterization.
    void PrewarmExtDataAndMiiSync(bool warmMiiBridge = true);
    CtrSaveJournal* SaveJournal();
    NativeA32HostResult HandleSvc(uint32_t immediate,
                                  sm3dl::recomp::a32::GuestState& state,
                                  NativeA32Memory& memory,
                                  NativeA32HostContext& context) override;
    NativeA32HostResult
    HandleFallback(sm3dl::recomp::a32::FallbackReason reason, uint32_t pc,
                   const sm3dl::recomp::a32::PackedOp& op,
                   sm3dl::recomp::a32::GuestState& state,
                   NativeA32Memory& memory) override;
    bool CompleteSynchronousWait(uint32_t immediate,
                                 const NativeA32HostResult& waitResult,
                                 sm3dl::recomp::a32::GuestState& state,
                                 NativeA32Memory& memory,
                                 NativeA32HostContext& context,
                                 std::string* error = nullptr) override;

    const std::vector<NativeA32CtrSvcEvent>& SvcEvents() const;
    const std::map<std::string, uint64_t>& IpcNameCounts() const noexcept;
    // Address where the guest mapped the GSP shared memory (GX command queue
    // at +0x800, interrupts at +0x000); empty before the mapping.
    std::optional<uint32_t> GspSharedMemoryAddress() const noexcept;
    bool CollectsIpcNameCounts() const noexcept {
        return mConfig.ProfileRuntime || mConfig.CollectIpcNameCounts;
    }
    uint64_t SvcEventCount() const noexcept;
    void AdvanceSystemTicks(uint64_t ticks);
    // Guest threads parked on a file read (AsyncBackgroundFileReads).
    size_t ParkedFileReadCount() const noexcept { return mParkedFileReads.size(); }
    // Completes the parked reads whose data has arrived: copies it to the
    // guest, writes the reply and makes the thread ready. Called whenever the
    // guest clock advances and before the frame loop's background windows.
    void CompleteParkedFileReads();
    // Waits for the worker and completes every parked read, so no guest
    // thread is left waiting on the host. Before a save state is captured
    // (a capture with a read in flight is refused) or loaded.
    void DrainParkedFileReads();
    // Next tick at which the host wakes something: SleepThread, kernel timer
    // (CreateTimer/SetTimer) or a WaitSynchronization deadline with timeout.
    std::optional<uint64_t> NextSleepWakeTick() const;
    size_t PendingSleepCount() const;
    uint32_t TakePendingDspAudioFrames();
    bool SignalDspAudioFrame();
    NativeA32CtrHidUpdateResult
    AdvanceHidToCurrentTick(NativeA32Memory& memory,
                            const NativeA32HidState& state,
                            const ThreeDsRecomp::Input::ExtraHidState& extraState = {},
                            std::span<const uint32_t> subFrameButtonHistory = {});
    [[nodiscard]] bool HasDueHidPadSample() const noexcept {
        return mHidScheduleInitialized &&
               mHidSharedMemory &&
               mHidSharedMemory->MappedAddress.has_value() &&
               mHidEvents[0] && mHidEvents[1] &&
               mNextHidPadTick <= mSystemTicks;
    }
    NativeA32CtrHidRuntimeProfile HidRuntimeProfile() const noexcept;
    uint64_t SystemTicks() const;
    // The CTR RTC (ms since 1900-01-01, local) at the current system tick.
    uint64_t CtrDateTimeMilliseconds() const;
    // Publishes the RTC into the shared page like the kernel/PTM: writes the
    // inactive DateTime slot, then flips date_time_counter. Rate-limited to
    // once per emulated second unless forced; false if the page is unmapped.
    bool RefreshSharedPageDateTime(NativeA32Memory& memory, bool force = false);
    uint32_t FallbackPc() const;
    sm3dl::recomp::a32::FallbackReason FallbackReason() const;
    uint32_t FallbackRawOperation() const;
    const std::vector<uint8_t>& DspComponent() const;
    uint16_t DspProgramMask() const;
    uint16_t DspDataMask() const;
    uint16_t DspSemaphoreMask() const;
    uint16_t DspSemaphoreValue() const;
    bool SignalDspInterrupt(uint32_t type, uint32_t channel);
    bool SignalPicaInterrupt(NativeA32Memory& memory,
                             Sm3dlPicaInterruptId interrupt);
    bool SignalVBlank(NativeA32Memory& memory);
    // With a GX worker: finishes, in order, the requests the worker has run
    // (the guest-memory part of a fill or transfer and the interrupts raised
    // at once). Returns how many were finished; throws when one failed.
    size_t DeliverFinishedPicaJobs(NativeA32Memory& memory);
    // Non-blocking GX worker state queries (for zero-stall auto-savestate gating).
    [[nodiscard]] bool IsPicaAsyncBusy() const noexcept;
    [[nodiscard]] bool HasFinishedPicaAsyncJobs() const noexcept;
    // Waits for the worker, then DeliverFinishedPicaJobs.
    size_t SynchronizePicaAsync(NativeA32Memory& memory);
    std::optional<NativeA32CtrFramebufferState>
    Framebuffer(uint32_t screenId) const;
    std::optional<NativeA32CtrFramebufferState> TopFramebuffer() const;
    std::optional<NativeA32CtrFramebufferState> BottomFramebuffer() const;
    uint32_t GspPriority() const;
    uint32_t GspPriorityWithRights() const;
    bool LcdForceBlack() const;
    bool HidAccelerometerEnabled() const;
    bool HidGyroscopeEnabled() const;
    bool IrRstEnabled() const noexcept { return mIrRstEnabled; }
    bool IrUserConnected() const noexcept { return mIrUserConnected; }
    bool IrUserPollingEnabled() const noexcept { return mIrUserPollingEnabled; }
    bool NdmSchedulerSuspended() const;
    bool NdmSchedulerRunsInBackground() const;
    NativeA32CtrRuntimeProfile RuntimeProfile() const noexcept;
    // Monotonic generation combining host save/extdata mutations and save
    // journal mutations so auto-savestates can reuse an unchanged save snapshot
    // with zero filesystem I/O.
    [[nodiscard]] uint64_t SaveDataMutationGeneration() const noexcept;
    void NoteSaveDataMutation() noexcept { ++mSaveMutationGeneration; }
    void WriteFsRequestSummary() const;
    struct RawStateSnapshot;
    std::shared_ptr<const RawStateSnapshot> CaptureRawStateSnapshot() const;
    [[nodiscard]] bool CanRestoreRawStateSnapshot(const RawStateSnapshot& raw) const noexcept;
    bool RestoreRawStateSnapshot(const RawStateSnapshot& raw,
                                 NativeA32Process& process);
    static nlohmann::json EncodeRawStateSnapshot(const RawStateSnapshot& raw);
    nlohmann::json CaptureState() const;
    [[nodiscard]] bool ValidateSavestateCompatibility(
        const nlohmann::json& state, std::string* error = nullptr) const;
    bool RestoreState(const nlohmann::json& state, NativeA32Process& process,
                      std::string* error = nullptr);

  private:
    NativeA32HostResult HandleSvcImpl(
        uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
        NativeA32Memory& memory, NativeA32HostContext& context);
    NativeA32HostResult FailFsRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        uint32_t commandBuffer, const std::optional<std::string>& sessionType,
        NativeA32CtrSvcEvent event, uint32_t result, std::string_view reason,
        uint64_t offset = 0U, uint64_t length = 0U);
    // fs:USER OpenFileDirectly of the NCCH archive 0x2345678A: RomFS of the
    // replacement system data archives (sm3dl_native_a32_ctr_system_archives.h).
    // words = the 12 request words after the header.
    NativeA32HostResult OpenCtrSystemArchiveRomFs(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        uint32_t commandBuffer, const std::optional<std::string>& sessionType,
        NativeA32CtrSvcEvent event, const std::array<uint32_t, 12>& words);
    // File session of the title's RomFS (OpenFileDirectly and SelfNCCH type 0).
    // 0 = RomFS unavailable or backend failure.
    uint32_t OpenTitleRomFsFile();
    // Resolves an ExeFS section ("icon", "banner", "logo") checking
    // mConfig.ExeFsOverrideDirectories (highest priority first) before
    // falling back to mConfig.ExeFsDirectory.
    std::optional<std::vector<uint8_t>> ReadCtrExeFsSection(std::string_view name) const;
    // FS:OpenFile in a SelfNCCH archive (id 3), as in Azahar
    // (file_sys/archive_selfncch.cpp): binary path {u32 type, char[8]}.
    NativeA32HostResult OpenSelfNcchFile(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event, uint32_t pathType,
        uint32_t pathSize, uint32_t pathAddress);
    struct RomFsBackingFile;
    // A guest thread waiting for the worker to bring its file range in.
    struct ParkedFileRead {
        NativeA32Process* Process = nullptr;
        uint32_t ThreadId = 0U;
        std::shared_ptr<RomFsBackingFile> Backing;
        std::shared_ptr<NativeA32CtrFile> FileBackend;
        std::shared_ptr<CtrRomFsWarmJob> Job;
        uint64_t BackingOffset = 0U;
        uint64_t FileOffset = 0U;
        uint32_t Requested = 0U;
        uint32_t Length = 0U;
        uint32_t CommandBuffer = 0U;
        uint32_t Descriptor = 0U;
        uint32_t Address = 0U;
        std::optional<std::string> SessionType;
        NativeA32CtrSvcEvent Event;
    };
    void CompleteParkedFileRead(ParkedFileRead& read);

    enum class KernelObjectKind : uint8_t {
        Other = 0,
        Mutex,
        Semaphore,
        Event,
        Timer,
        Thread,
        AddressArbiter,
        ClientSession,
    };

    enum class KernelServiceKind : uint8_t {
        None = 0,
        GspGpu,
        DspDsp,
        HidUser,
        FileSession,
        FsUser,
        AptU,
        IrRst,
        IrUser,
        Y2rU,
        CfgU,
        PtmU,
        Frd,
        NdmU,
        Errf,
        FsDirectory,
        Srv,
        Stub,
    };

    struct KernelObject {
        std::string Type;
        KernelObjectKind Kind = KernelObjectKind::Other;
        KernelServiceKind Service = KernelServiceKind::None;
        std::optional<uint32_t> ThreadId;
        std::optional<uint32_t> OwnerThreadId;
        uint32_t RecursionCount = 0;
        int64_t AvailableCount = 0;
        uint32_t ResetType = 0;
        std::filesystem::path FilePath;
        uint64_t FileOffset = 0;
        uint64_t FileSize = 0;
        uint32_t FileOpenMode = 0;
        // FSFILE SetPriority/GetPriority: kept, has no effect on the host.
        uint32_t FilePriority = 0;
        bool FileClosed = false;
        // Save file in the folder backend: identifier of this handle as a
        // writer in the journal (CtrSaveJournal; 0 = has not written yet).
        uint64_t SaveJournalWriter = 0;
        std::shared_ptr<NativeA32CtrFile> FileBackend;
        std::shared_ptr<RomFsBackingFile> RomFsBacking;
        std::optional<uint32_t> MappedAddress;
        // semaphore:guest (CreateSemaphore): maximum count.
        int64_t MaximumCount = 0;
        // timer:guest (CreateTimer/SetTimer): AvailableCount is the signal,
        // ResetType 0 = one-shot, 1 = sticky, 2 = pulse.
        bool TimerArmed = false;
        uint64_t TimerNextTick = 0;
        uint64_t TimerIntervalTicks = 0;
    };

    struct HandleRecord {
        uint32_t Value = 0;
        std::shared_ptr<KernelObject> Object;
    };

    // Pending APT parameter for the application (the initial Wakeup stays in
    // mAptWakeupPending) and the HLE library applet slot.
    struct AptParameter {
        uint32_t Sender = 0;
        uint32_t Destination = 0;
        uint32_t Signal = 0;
        std::shared_ptr<KernelObject> Object;
        std::vector<uint8_t> Buffer;
    };
    struct AptLibraryApplet {
        uint32_t AppletId = 0;
        uint32_t Parent = 0;
        bool Registered = false;
        bool Loaded = false;
        // Software keyboard started with a filter callback: it waits for the
        // application's Message with the callback result; the text goes to
        // the guest address of the application's shared memory block.
        bool AwaitingCallback = false;
        uint32_t TextAddress = 0;
    };

    struct ArbiterWaiter {
        std::shared_ptr<KernelObject> Arbiter;
        NativeA32Process* Process = nullptr;
        uint32_t ThreadId = 0;
        uint32_t Address = 0;
    };

    struct SynchronizationWaiter {
        std::vector<std::shared_ptr<KernelObject>> Objects;
        NativeA32Process* Process = nullptr;
        uint32_t ThreadId = 0;
        bool WaitAll = false;
        // WaitSynchronization1 returns only r0 (no index in r1).
        bool SingleObject = false;
        // Timeout deadline (KernelWaitTimeouts); absent = infinite wait.
        std::optional<uint64_t> DeadlineTick;
    };

    struct SleepWaiter {
        NativeA32Process* Process = nullptr;
        uint32_t ThreadId = 0;
        uint64_t WakeTick = 0;
    };

    struct ArchiveRecord {
        uint64_t Handle = 0;
        uint32_t Id = 0;
        std::filesystem::path Root;
    };

    struct GspFramebufferSlot {
        uint32_t AddressLeft = 0;
        uint32_t AddressRight = 0;
        uint32_t Stride = 0;
        uint32_t Format = 0;
        bool Configured = false;
    };

    struct GspScreenState {
        std::array<GspFramebufferSlot, 2> Slots{};
        uint32_t ShownBuffer = 0;
    };

    static void ClassifyKernelObject(KernelObject& object) noexcept;
    void RebuildHandleIndex();
    uint32_t CreateHandle(std::string type,
                          std::optional<uint32_t> threadId = std::nullopt);
    uint32_t CreateHandle(const std::shared_ptr<KernelObject>& object);
    const HandleRecord* LookupHandle(uint32_t handle) const;
    bool IsHandleType(uint32_t handle, const char* type) const;
    std::optional<std::string> LookupHandleType(uint32_t handle) const;
    bool CloseHandle(uint32_t handle);
    // Gives back the resource limit count of a guest-created event, mutex,
    // semaphore or timer whose last reference went.
    void ReleaseObjectResource(const KernelObject& object);
    bool IsKernelObjectReady(const KernelObject& object, uint32_t threadId,
                             const NativeA32Process& process) const;
    void AcquireKernelObject(KernelObject& object, uint32_t threadId);
    void WakeSynchronizationWaiters();
    void WakeSleepWaiters();
    // Kernel timers expired by mSystemTicks: signals, wakes and re-arms.
    void FireKernelTimers();
    void SignalKernelTimer(KernelObject& timer);
    // Waits with an expired deadline return 0x09401BFE (timeout).
    void ExpireSynchronizationTimeouts();
    NativeA32HostResult HandleWaitSynchronization(
        uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
        NativeA32Memory& memory, NativeA32HostContext& context,
        NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleKernelSyncObjectSvc(
        uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
        NativeA32HostContext& context, NativeA32CtrSvcEvent event);
    // Unknown service (StubUnknownServices): logs and replies with success.
    NativeA32HostResult HandleStubServiceRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        const std::string& sessionType, uint32_t commandBuffer,
        NativeA32CtrSvcEvent event);
    bool QueueGspInterrupt(NativeA32Memory& memory, uint8_t interruptId);
    bool ApplyGspFramebufferUpdate(NativeA32Memory& memory, uint32_t screenId);
    bool SetGspFramebuffer(uint32_t screenId, uint32_t activeBuffer,
                           uint32_t addressLeft, uint32_t addressRight,
                           uint32_t stride, uint32_t format,
                           uint32_t shownBuffer);
    bool HasPicaBackend() const noexcept;
    bool WritePicaHardwareRegisters(uint32_t base,
                                    std::span<const uint32_t> values,
                                    std::span<const uint32_t> masks,
                                    std::string* error);
    bool SubmitPicaGspCommand(const Sm3dlGspCommandPacket& packet,
                              std::span<const uint32_t> commandWords,
                              NativeA32CtrPicaSubmissionResult* result,
                              std::string* error);
    // What follows the frontend's part of one GX request: the guest-memory
    // work of a fill, DMA or transfer and the interrupts raised at once.
    // `interrupts` null: the frontend's pending interrupts are taken here.
    // The guest-memory write of a memory fill request (both buffers).
    bool ExecuteGspMemoryFillPacket(NativeA32Memory& memory,
                                    const Sm3dlGspCommandPacket& packet,
                                    std::string* picaError);
    // `cpuFillDone`: a memory fill's write to guest memory was already made
    // (ExecuteGspMemoryFillPacket, when the request was queued for the GX
    // worker); only its interrupt is left.
    bool FinishGspCommandPacket(NativeA32Memory& memory,
                                const Sm3dlGspCommandPacket& packet,
                                const NativeA32CtrPicaSubmissionResult& submissionResult,
                                const std::vector<uint8_t>* interrupts,
                                std::string* picaError,
                                bool cpuFillDone = false,
                                std::span<const uint8_t> inlineInterrupts = {},
                                bool allowRawCopyDrain = true);
    bool TakePicaPendingInterrupts(std::vector<uint8_t>* interrupts,
                                   std::string* error);
    NativeA32HostResult HandleResourceLimitValues(
        bool current, sm3dl::recomp::a32::GuestState& state,
        NativeA32Memory& memory, NativeA32CtrSvcEvent event);
    [[nodiscard]] uint32_t SharedFontAddress() const noexcept;
    NativeA32HostResult
    HandleControlMemory(sm3dl::recomp::a32::GuestState& state,
                        NativeA32Memory& memory, NativeA32CtrSvcEvent event);
    // SendSyncRequest, one method per service (sm3dl_native_a32_ctr_host_*.cpp).
    NativeA32HostResult HandleErrfRequest(sm3dl::recomp::a32::GuestState& state,
                                          NativeA32Memory& memory, uint32_t commandBuffer,
                                          NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleNdmRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        NativeA32HostContext& context, const std::optional<std::string>& sessionType,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleFrdRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    NativeA32HostResult HandlePtmRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleCfgRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        NativeA32HostContext& context, const std::optional<std::string>& sessionType,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleHidRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        NativeA32HostContext& context,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleIrRstRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        NativeA32HostContext& context, const std::optional<std::string>& sessionType,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleIrUserRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        NativeA32HostContext& context, const std::optional<std::string>& sessionType,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleY2rRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        NativeA32HostContext& context, const std::optional<std::string>& sessionType,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleDspRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        NativeA32HostContext& context,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleRomFsRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        NativeA32HostContext& context, const std::optional<std::string>& sessionType,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleGspRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        NativeA32HostContext& context,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleAptRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        NativeA32HostContext& context, const std::optional<std::string>& sessionType,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    // Library applet and generic APT parameters; nullopt = a command that is
    // not handled here (continues in HandleAptRequest).
    std::optional<NativeA32HostResult> HandleAptAppletRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        uint32_t commandBuffer, NativeA32CtrSvcEvent& event);
    void SendAptParameter(AptParameter parameter);
    NativeA32HostResult HandleFsRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        NativeA32HostContext& context, const std::optional<std::string>& sessionType,
        uint32_t commandBuffer, NativeA32CtrSvcEvent event);
    // fs:USER OpenDirectory and the directory session (Read/Close), only in
    // the folder backend (sm3dl_native_a32_ctr_host_directory.cpp).
    NativeA32HostResult OpenFsDirectory(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        const std::optional<std::string>& sessionType, uint32_t commandBuffer,
        NativeA32CtrSvcEvent event);
    NativeA32HostResult HandleDirectoryRequest(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        const std::optional<std::string>& sessionType, uint32_t commandBuffer,
        NativeA32CtrSvcEvent event);
    // fs:USER CreateDirectory, DeleteDirectory and RenameFile in a save or
    // extdata archive on disk.
    NativeA32HostResult CreateFsDirectory(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        const std::optional<std::string>& sessionType, uint32_t commandBuffer,
        NativeA32CtrSvcEvent event);
    NativeA32HostResult DeleteFsDirectory(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        const std::optional<std::string>& sessionType, uint32_t commandBuffer,
        NativeA32CtrSvcEvent event);
    NativeA32HostResult RenameFsFile(
        sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
        const std::optional<std::string>& sessionType, uint32_t commandBuffer,
        NativeA32CtrSvcEvent event);
    bool WriteHidSample(NativeA32Memory& memory, const NativeA32HidState& state,
                        uint64_t sampleTick);
    bool WriteHidAccelerometerSample(NativeA32Memory& memory,
                                     const NativeA32HidState& state,
                                     uint64_t sampleTick);
    bool WriteHidGyroscopeSample(NativeA32Memory& memory,
                                 const NativeA32HidState& state,
                                 uint64_t sampleTick);
    bool WriteIrRstSample(NativeA32Memory& memory,
                          const ThreeDsRecomp::Input::ExtraHidState& extraState,
                          uint64_t sampleTick);
    bool PutIrUserReceivePacket(NativeA32Memory& memory,
                                std::span<const uint8_t> payload);
    bool WriteIrUserExtraHidSample(
        NativeA32Memory& memory,
        const ThreeDsRecomp::Input::ExtraHidState& extraState);

    detail::NativeA32CtrSvcEventHistory mSvcEvents;
    NativeA32HostResult HandleSvcDispatch(uint32_t immediate, sm3dl::recomp::a32::GuestState& state,
                                        NativeA32Memory& memory, NativeA32HostContext& context);
    void TraceSvcEvent(uint32_t immediate, const sm3dl::recomp::a32::GuestState& state,
                       NativeA32Memory& memory, uint32_t threadId,
                       const std::array<uint32_t, 6>& request) const;
    NativeA32CtrHostConfig mConfig;
    NativeA32CtrRuntimeProfile mRuntimeProfile;
    std::vector<HandleRecord> mHandles;
    // Direct slot -> mHandles index table (slot = handle >> 15U) for O(1)
    // LookupHandle across hot kernel/IPC SVCs; UINT32_MAX means empty and
    // UINT32_MAX - 1 means two live handles share the slot (linear fallback).
    static constexpr uint32_t kInvalidHandleIndex = UINT32_MAX;
    static constexpr uint32_t kAmbiguousHandleIndex = UINT32_MAX - 1U;
    static constexpr size_t kMaxIndexedHandleSlots = 65536U;
    std::vector<uint32_t> mHandleSlotToIndex;
    std::vector<ArbiterWaiter> mArbiterWaiters;
    std::vector<SynchronizationWaiter> mSynchronizationWaiters;
    std::vector<SleepWaiter> mSleepWaiters;
    std::vector<ParkedFileRead> mParkedFileReads;
    std::shared_ptr<CtrRomFsWarmWorker> mRomFsWarmWorker;
    // Kernel timers created by the guest (empty in SM3DL).
    std::vector<std::shared_ptr<KernelObject>> mKernelTimers;
    // Pending waits with a deadline (0 in SM3DL: nothing to scan per tick).
    size_t mTimedSynchronizationWaiters = 0;
    // Calls per "service:command" of the stub sessions (log summary).
    std::map<std::string, uint64_t> mStubServiceCallCounts;
    std::vector<ArchiveRecord> mArchives;
    // UnmapMemoryBlock of a mapped shared block: guest memory cannot drop a
    // region (translated code may hold pointers into it), so the region stays
    // and is reused when a block is mapped again at the same address and size,
    // such as with library applet capture blocks.
    struct DormantMapping {
        uint32_t Address = 0;
        uint64_t Size = 0;
        std::weak_ptr<KernelObject> Object;
    };
    std::vector<DormantMapping> mDormantMappings;
    // Save journal in the folder backend (sm3dl_native_a32_ctr_save_safety.h):
    // atomic write, backups and recovery. Once per run; the savestate restore
    // passes the same object on.
    std::shared_ptr<CtrSaveJournal> mSaveJournal;
    uint16_t mNextSlot = 0;
    uint16_t mNextGeneration = 1;
    uint32_t mFallbackPc = 0;
    sm3dl::recomp::a32::FallbackReason mFallbackReason =
        sm3dl::recomp::a32::FallbackReason::None;
    uint32_t mFallbackRawOperation = 0;
    uint32_t mLinearHeapCursor = 0;
    uint32_t mAllocationIndex = 0;
    // ControlMemory FREE, MAP, UNMAP and PROTECT. Guest regions are never
    // dropped (translated code keeps their pointers), so a freed or unmapped
    // range keeps its backing and is listed here as free; QueryMemory applies
    // these ranges, oldest first, on top of the regions' own kinds.
    std::vector<CtrMemoryRange> mMemoryOverrides;
    // MAP copies the source into the alias and UNMAP copies it back: the SDK
    // protects the source (no access) while the alias is mapped.
    struct MemoryAlias {
        uint32_t Target = 0;
        uint32_t Source = 0;
        uint32_t Size = 0;
    };
    std::vector<MemoryAlias> mMemoryAliases;
    void AddMemoryOverride(CtrMemoryRange range);
    uint64_t mNextArchiveHandle = 1;
    uint64_t mSystemTicks = 0;
    // Host-side cadence of the shared-page RTC; not serialized, so a
    // restored savestate republishes the date on its first GetSystemTick.
    uint64_t mNextDateTimeUpdateTick = 0;
    bool mDateTimePublished = false;
    std::shared_ptr<KernelObject> mAptLock;
    std::shared_ptr<KernelObject> mAptNotificationEvent;
    std::shared_ptr<KernelObject> mAptParameterEvent;
    std::shared_ptr<KernelObject> mGpuRightOwner;
    std::shared_ptr<KernelObject> mGspInterruptEvent;
    std::shared_ptr<KernelObject> mGspSharedMemory;
    uint32_t mGspThreadId = 0;
    uint32_t mGspPriority = 0;
    uint32_t mFsPriority = 0xFFFFFFFFU; // fs:USER Set/GetPriority (Azahar: -1)
    uint32_t mGspPriorityWithRights = 0;
    std::array<GspScreenState, 2> mGspScreens{};
    // The GPU registers the game wrote with WriteHWRegs(WithMask), by offset
    // from 0x1EB00000. ReadHWRegs answers 0 for the others, as Azahar's
    // register array does for registers nothing wrote.
    std::map<uint32_t, uint32_t> mGspHardwareRegisters;
    bool mLcdForceBlack = true;
    uint32_t mAptApplicationId = 0;
    bool mAptWakeupPending = false;
    std::optional<AptParameter> mAptParameter;
    AptLibraryApplet mAptLibraryApplet;
    // APT:SendCaptureBufferInfo's CaptureBufferInfo until ReceiveCaptureBufferInfo
    // takes it, the application's CPU time limit (SetAppCpuTimeLimit, percent)
    // and its screen capture post permission (SetScreenCapturePostPermission).
    std::vector<uint8_t> mAptCaptureBufferInfo;
    uint32_t mAptCpuTimeLimit = 0;
    uint32_t mAptScreenCapturePostPermission = 0;
    std::vector<uint8_t> mDspComponent;
    uint16_t mDspProgramMask = 0;
    uint16_t mDspDataMask = 0;
    uint16_t mDspSemaphoreMask = 0;
    uint16_t mDspSemaphoreValue = 0;
    bool mDspAudioRunning = false;
    uint64_t mNextDspAudioFrameTick = 0;
    uint32_t mPendingDspAudioFrames = 0;
    std::array<std::array<std::shared_ptr<KernelObject>, 8>, 3>
        mDspInterruptEvents{};
    std::shared_ptr<KernelObject> mDspSemaphoreEvent;
    CtrServices::Y2rState mY2r;
    std::shared_ptr<KernelObject> mY2rCompletionEvent;
    std::array<std::vector<uint8_t>, 8> mDspPipeOutput;
    std::shared_ptr<KernelObject> mHidSharedMemory;
    std::array<std::shared_ptr<KernelObject>, 5> mHidEvents{};
    std::shared_ptr<KernelObject> mIrRstSharedMemory;
    std::shared_ptr<KernelObject> mIrRstEvent;
    std::shared_ptr<KernelObject> mIrUserSharedMemory;
    std::shared_ptr<KernelObject> mIrUserReceiveEvent;
    std::shared_ptr<KernelObject> mIrUserSendEvent;
    std::shared_ptr<KernelObject> mIrUserConnStatusEvent;
    NativeA32CtrHidRuntimeProfile mHidRuntimeProfile;
    uint64_t mNextHidPadTick = 0;
    uint64_t mNextHidAccelerometerTick = 0;
    uint64_t mNextHidGyroscopeTick = 0;
    uint64_t mNextIrRstTick = 0;
    uint64_t mNextIrUserTick = 0;
    uint32_t mNextHidPadIndex = 0;
    uint32_t mNextHidTouchIndex = 0;
    uint32_t mNextHidAccelerometerIndex = 0;
    uint32_t mNextHidGyroscopeIndex = 0;
    uint32_t mNextIrRstIndex = 0;
    CtrStickDirectionFilterState mCirclePadDirectionState{};
    CtrStickDirectionFilterState mCStickDirectionState{};
    uint32_t mIrRstUpdatePeriodMs = 10U;
    uint32_t mIrUserRecvMaxPackets = 0;
    uint32_t mIrUserRecvMaxDataSize = 0;
    uint32_t mIrUserRecvBegin = 0;
    uint32_t mIrUserRecvEnd = 0;
    uint32_t mIrUserRecvCount = 0;
    uint32_t mIrUserPollPeriodMs = 10U;
    bool mHidScheduleInitialized = false;
    bool mHidAccelerometerScheduleInitialized = false;
    bool mHidGyroscopeScheduleInitialized = false;
    bool mIrRstEnabled = false;
    bool mIrRstRawCStick = false;
    bool mIrRstScheduleInitialized = false;
    bool mIrUserConnected = false;
    bool mIrUserPollingEnabled = false;
    bool mIrUserScheduleInitialized = false;
    uint32_t mHidAccelerometerEnableCount = 0;
    uint32_t mHidGyroscopeEnableCount = 0;
    bool mNdmSchedulerSuspended = false;
    bool mNdmSchedulerRunsInBackground = false;
    std::vector<uint8_t> mGspDmaScratch;
    std::vector<uint32_t> mGspSyncCommandListScratch;
    CtrSoftwareKeyboardHandler mSoftwareKeyboardHandler;
    bool mInteractiveMiiSelectorEnabled = false;
    bool mPendingMiiSelector = false;
    uint32_t mPendingMiiSelectorAppletId = 0U;
    uint32_t mPendingMiiSelectorParent = 0U;
    CtrMiiSelectorRequest mPendingMiiSelectorRequest{};
    std::shared_ptr<RomFsBackingFile> SharedRomFsBacking(const std::filesystem::path& path);
    std::unordered_map<std::string, std::shared_ptr<RomFsBackingFile>> mSharedRomFsBackings;

    // Thread-safe in-RAM cache for small ExtSaveData / SharedExtSaveData files
    // (<= 512 KiB, such as CFL_DB.dat and gamecoin.dat) on the folder backend,
    // eliminating repeated synchronous microSD stats and reads during gameplay.
    struct ExtDataSmallFileCache;
    [[nodiscard]] bool IsCacheableExtDataPath(const std::filesystem::path& path) const;
    [[nodiscard]] bool TryGetExtDataCachedSize(const std::filesystem::path& path,
                                               uint64_t* outSize) const;
    [[nodiscard]] bool TryReadExtDataCached(const std::filesystem::path& path,
                                            uint64_t offset,
                                            std::span<uint8_t> dst,
                                            uint32_t* returned) const;
    void StoreExtDataCacheEntry(const std::filesystem::path& path,
                                std::vector<uint8_t> bytes,
                                uint64_t miiBridgeGen);
    void UpdateExtDataCacheOnWrite(const std::filesystem::path& path,
                                   uint64_t offset,
                                   std::span<const uint8_t> bytes,
                                   uint64_t newFileSize);
    void UpdateExtDataCacheOnResize(const std::filesystem::path& path,
                                    uint64_t newFileSize);
    void InvalidateExtDataCachePath(const std::filesystem::path& path);
    void InvalidateExtDataCacheDirectory(const std::filesystem::path& directory);
    bool PreloadSmallExtDataFileToCache(const std::filesystem::path& path);
    void SyncHostSaveMemosWithJournal(const CtrSaveJournal* journal) noexcept;
    std::shared_ptr<ExtDataSmallFileCache> mExtDataFileCache;
    // Host-session boot prewarm memos (intentionally excluded from savestate
    // serialization so restored savestates re-validate save/extdata cleanly).
    uint64_t mObservedSaveRestoreGen = 0U;
    uint64_t mSaveMutationGeneration = 1U;
    bool mSaveRootConfirmed = false;
    bool mSaveSlotMiisSyncedFromBoot = false;
    bool mPlayCoinsExtDataReady = false;
    bool mBootRomFsWarmDeferred = false;
    bool mBootRomFsWarmFastMode = false;
    std::optional<std::array<uint32_t, 4>> mCachedSaveFormatInfo;
};

// Commands of services without HLE that return an event handle; the stub
// session answers them with an event that is never signaled.
bool IsStubEventHandleCommand(std::string_view service, uint32_t command) noexcept;

// Commands of services without HLE whose reply carries one value that must not
// be 0; the stub session answers with that value after the result.
std::optional<uint32_t> StubReplyValue(std::string_view service, uint32_t command) noexcept;

} // namespace Sm3dlNativeGame
