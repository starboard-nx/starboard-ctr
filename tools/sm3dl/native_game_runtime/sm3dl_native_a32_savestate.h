#pragma once

#include "starboard_runtime_toggles.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

#include <array>
#include "sm3dl/renderer/pica_render_backend.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "sm3dl_native_frame_rate.h"

namespace Sm3dlNativeGame {

struct TopScreenPauseProjectionState {
    struct TrackedPosition {
        uint32_t Address = 0;
        uint32_t OriginalBits = 0;
        uint32_t LastWrittenBits = 0;
        bool Valid = false;
        bool operator==(const TrackedPosition&) const = default;
    };

    bool AlternatePage = true;
    float OffsetX = 0.0F;
    float OffsetY = 0.0F;
    bool NativeQuestGate = false;
    bool QuestDrawModelAdjusted = false;
    TrackedPosition MapX;
    TrackedPosition MapY;
    std::array<TrackedPosition, 4U * 64U> IconX;
    bool operator==(const TopScreenPauseProjectionState&) const = default;
};

class NativeA32CtrHostServices;
class NativeA32DspHle;
class NativeA32Process;
class Sm3dlNativePicaFrontend;
class Sm3dlNativePicaSubmissionQueue;

inline constexpr const char* NativeA32SavestateRuntimeAbi =
    "sm3dl-native-a32-state-v1";

struct NativeA32SavestateCompatibility {
    std::string CodeBinSha256;
    std::string ProcessName;
    std::string A32SourceSnapshotId;
    // The simulation rate is part of the game moment (a launch option, not a
    // setting): a state is refused before anything is restored when it was
    // saved at the other rate. Unset skips the check.
    std::optional<GameplayTimingMode> GameplayTiming;
};

// Host-side TopScreen routing survives across guest refreshes even though it
// is not part of the game's save data. Savestates must preserve this small
// temporal contract or a resumed process can route the first pause draws to a
// different target while reconstructing the latch from guest observations.
struct NativeTopScreenTemporalState {
    bool ProfileActive = false;
    bool PausePageRedrawActive = false;
    uint16_t PausePageRedrawDelayCalls = 0;
    bool PauseDrawNativeTransitionLatched = false;
    bool PauseDrawSuppressionDelayArmed = false;
    uint16_t PauseDrawSuppressionDelayCommands = 0;
    uint32_t PauseRoutePreviousRuntimeMode = 0;
    uint8_t PauseRouteTransitionPhase = 0;
    uint16_t PauseRouteRemainingCalls = 0;
    uint32_t AotPauseRoutePreviousRuntimeMode = 0;
    uint8_t AotPauseRouteTransitionPhase = 0;
    uint16_t AotPauseRouteRemainingCalls = 0;
    bool TouchCoordinateRuntimeSceneLatch = false;
    bool ProjectionAvailable = false;
    TopScreenPauseProjectionState Projection;
};

struct NativeA32SavestateRuntimeState {
    uint32_t FrameCount = 0;
    uint64_t RefreshTickRemainder = 0;
    uint64_t NextVblankTick = 0;
    uint32_t ProcessRunKind = 0;
    bool GameplayClockAvailable = false;
    GameplayTimingMode GameplayTiming =
        GameplayTimingMode::Native30Interpolated;
    NativeGameplayClockState GameplayClock;
    bool PresentationSchedulerAvailable = false;
    NativePresentationSchedulerState PresentationScheduler;
    bool FrameRatePolicyTemporalStateAvailable = false;
    NativeFrameRatePolicyTemporalState FrameRatePolicyTemporalState;
    bool TopScreenTemporalStateAvailable = false;
    NativeTopScreenTemporalState TopScreenTemporalState;
    bool PicaVisualReplayStateAvailable = false;
    std::vector<uint8_t> PicaVisualReplayState;
    bool PicaTextureCacheAvailable = false;
    std::vector<Sm3dl::Renderer::PicaTextureCacheEntrySnapshot>
        PicaTextureCache;
    bool PicaColorTargetsAvailable = false;
    std::vector<Sm3dl::Renderer::PicaRenderTargetColorSnapshot>
        PicaColorTargets;
    bool PicaPresentationStateAvailable = false;
    Sm3dl::Renderer::PicaPresentationStateSnapshot
        PicaPresentationState;
    // Graphics-free form: the game's render targets live in emulated memory
    // like on hardware (VRAM), and only their identities travel here (pixel
    // vectors empty). The writer patches GuestMemoryOverlays (virtual
    // address, native bytes) into its copy of the memory; the live process is
    // never written. The texture cache and display images are then absent and
    // rebuilt from memory by the restoring renderer.
    bool PicaGuestFramebuffersAvailable = false;
    std::vector<Sm3dl::Renderer::PicaRenderTargetColorSnapshot>
        PicaGuestFramebuffers;
    struct GuestMemoryOverlay {
        uint32_t VirtualAddress = 0;
        std::vector<uint8_t> Bytes;
    };
    std::vector<GuestMemoryOverlay> GuestMemoryOverlays;
    // Optional copy of the host settings (a JSON object owned by the window
    // session), written by a "state + settings" save. The game moment above
    // never depends on it.
    bool HostSettingsAvailable = false;
    std::string HostSettingsJson;
    // Optional opaque title-hook state (for example a co-op persist block)
    // saved alongside the game moment so loads restore hidden or bubbled state
    // immediately on frame 0. Older savestates load cleanly with Available == false.
    bool TitleCheatsStateAvailable = false;
    std::vector<uint8_t> TitleCheatsState;
    // Optional snapshot of the SaveData directory (plus sibling .format) so
    // savestate loads keep guest RAM and on-disk save files consistent. Older
    // savestates without this section load cleanly with Present == false.
    CtrSaveDataSnapshot SaveDataSnapshot;
    // Optional immutable shared snapshot (e.g. from CtrSaveDataSnapshotCache)
    // to avoid copying/re-hashing savedata bytes on Core 0 during auto-saves.
    // When non-null, takes precedence over SaveDataSnapshot during save.
    std::shared_ptr<const CtrSaveDataSnapshot> SharedSaveDataSnapshot;
};

struct NativeA32SavestateLoadHooks {
    // Invoked after container checksum, compatibility, runtime, savedata
    // snapshot, and section validation succeed, BEFORE any live RAM or HLE
    // state is mutated. Returning false aborts the load cleanly.
    std::function<bool(const NativeA32SavestateRuntimeState&, std::string*)>
        BeforeRestore;
    // Invoked after RAM/HLE restore succeeds, before the load commits.
    // Returning false triggers rollback of RAM/HLE where available.
    std::function<bool(const NativeA32SavestateRuntimeState&, std::string*)>
        AfterRestore;
};

struct NativeA32SavestateIoResult {
    uint64_t FileBytes = 0;
    uint64_t PayloadBytes = 0;
    uint64_t SemanticFingerprint = 0;
    double CaptureSeconds = 0.0;
    double EncodeSeconds = 0.0;
    double IoSeconds = 0.0;
    double DecodeSeconds = 0.0;
    double RestoreSeconds = 0.0;
    bool HotCacheHit = false;
};

// The command-line capture frame is zero-based and relative to the current
// host run. Guest FrameCount survives a reload and therefore must never be
// used to decide when this process has reached the requested capture point.
inline constexpr bool ShouldCaptureNativeA32AutomatedState(
    bool frameAvailable, bool alreadyCaptured,
    uint64_t completedRunFrames, uint32_t requestedRunFrame) noexcept {
    return frameAvailable && !alreadyCaptured &&
           completedRunFrames > static_cast<uint64_t>(requestedRunFrame);
}

bool SaveNativeA32State(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result = nullptr,
    std::string* error = nullptr);

// Streaming Zstd v3 savestate writer (peak extra RAM < 4 MiB). Kept for
// backwards-compatibility testing alongside the v4 fast streaming writer.
bool SaveNativeA32StateStreaming(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result = nullptr,
    std::string* error = nullptr);

// Fast Streaming Zstd v4 savestate writer (two independent Zstd frames with
// XXH64 checksums, sparse 4 KiB zero-page skipping, read-only region omission
// with FNV-1a-64 hash verification, 2 MiB buffered I/O, hot 1-slot in-memory
// cache, and single-pass RAM restore). Used automatically by SaveNativeA32State
// on Switch and exposed here for direct testing.
bool SaveNativeA32StateFastStreaming(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result = nullptr,
    std::string* error = nullptr);

// Async variant of SaveNativeA32StateFastStreaming: synchronously captures
// metadata + sparse non-zero writable RAM pages (skipping verified read-only
// segments) and releases the caller immediately while a joinable background
// worker runs Zstd compression, atomic SD write, and 1-slot hot-cache update.
// Always joins any previously pending async save before starting.
bool SaveNativeA32StateFastStreamingAsync(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result = nullptr,
    std::string* error = nullptr);

// Returns true while an async savestate background flush is still in flight.
[[nodiscard]] bool IsAsyncSavestatePending() noexcept;

// Returns true when `path` is already present in the hot RAM savestate cache
// (including a pending async save snapshot) and can be loaded immediately
// without disk I/O or a blocking "Loading state..." banner frame.
[[nodiscard]] bool HasHotSavestateCache(const std::filesystem::path& path) noexcept;
[[nodiscard]] size_t HotSavestateCacheEntryCountForTest() noexcept;

// Pre-allocates and touches the auto-savestate staging slabs on the background
// worker thread so the first periodic auto-save never incurs demand page faults
// on Core 0. When saveDataDir/saveJournal are supplied, also pre-warms the
// immutable .text hash and savedata snapshot off Core 0. Safe, non-blocking,
// idempotent.
void WarmAutoSavestateStagingAsync(
    const NativeA32Process& process,
    const std::filesystem::path& saveDataDir = {},
    CtrSaveJournal* saveJournal = nullptr,
    uint64_t saveMutationGeneration = 0U) noexcept;

// Pre-warms a CtrSaveDataSnapshot on the auto-savestate background worker so
// the next periodic auto-save hits CtrSaveDataSnapshotCache with zero Core-0
// filesystem I/O (after boot, load, or in-game save writes).
void WarmAutoSavestateSaveDataAsync(
    const std::filesystem::path& saveDataDir,
    CtrSaveJournal* saveJournal,
    uint64_t saveMutationGeneration) noexcept;

// Adopts a completed background-warmed CtrSaveDataSnapshot into `cache` in O(1)
// if its directory, journal, and mutation generation still match and no async
// journal commit is pending. Returns true when adopted.
bool TryAdoptWarmedAutoSavestateSaveData(
    const std::filesystem::path& saveDataDir,
    const CtrSaveJournal* saveJournal,
    uint64_t saveMutationGeneration,
    CtrSaveDataSnapshotCache* cache) noexcept;

// Advances the incremental dirty-page auto-savestate shadow mirror on Core 0
// in tiny bounded per-frame slices (64 pages/frame initial seed; up to 128
// dirty pages/frame during the pre-sync window before an auto-save triggers).
// Strictly non-blocking: returns immediately if the background worker is busy.
void TickAutoSavestateShadowMirror(const NativeA32Process& process,
                                   bool inPreSyncWindow) noexcept;

// Returns true once the incremental auto-savestate shadow mirror has completed
// initial seeding and at least one pre-sync dirty-page sweep so the final
// auto-savestate capture copies only the tiny 1-frame delta on Core 0.
[[nodiscard]] bool IsAutoSavestateShadowMirrorReadyForLowLatencyCapture(
    const NativeA32Process& process) noexcept;

// Invalidates the incremental auto-savestate shadow mirror (lock-free; safe to
// call at any time, e.g. on LoadState or process reset).
void InvalidateAutoSavestateShadowMirror() noexcept;

// JoinPendingAsyncSavestate() and ClearHotSavestateCache() are declared in
// starboard_runtime_toggles.h (included above).

// Non-blocking completion poll for interactive UI refresh: returns true once
// after a background async save finishes, optionally reporting its status.
bool ConsumeAsyncSavestateCompleted(bool* outSuccess = nullptr,
                                    std::string* outError = nullptr) noexcept;

inline constexpr uint32_t kAutoSavestateThumbWidth = 240U;
inline constexpr uint32_t kAutoSavestateThumbHeight = 135U;
inline constexpr size_t kAutoSavestateThumbRgbaBytes =
    static_cast<size_t>(kAutoSavestateThumbWidth) * kAutoSavestateThumbHeight * 4U;
inline constexpr int kMinAutoSavestateIntervalSeconds = 5;
inline constexpr int kMaxAutoSavestateIntervalSeconds = 3600;

// Atomically compresses and writes a top-row-first RGBA8 rewind snapshot
// preview to `thumbPath` using the STTH + Zstd format.
bool SaveSavestateThumbnailRgba8(const std::filesystem::path& thumbPath,
                                 std::span<const uint8_t> rgba8,
                                 uint32_t width,
                                 uint32_t height,
                                 uint64_t* outFileBytes = nullptr,
                                 std::string* error = nullptr);

// LoadSavestateThumbnailRgba8() is declared in starboard_runtime_toggles.h
// (included above) so UI translation units can decode .thumb sidecars without
// pulling in full savestate headers.

enum class AutoSavestateStatus : uint8_t {
    Started = 0,
    SkippedBusy,
    SkippedLowMemory,
    Failed,
};

struct AutoSavestateOptions {
    // Upper cap on reusable raw staging buffer bytes (0 = default 192 MiB).
    size_t MaxStagingBytes = 0U;
    // Minimum free RAM headroom required on Switch before allocating/growing
    // the staging buffer (0 = default 96 MiB).
    uint64_t MinFreeHeadroomBytes = 0U;
    // Keep and reuse a single staging buffer across periodic auto-saves so
    // steady-state captures avoid multi-megabyte malloc/free stalls.
    bool ReuseStagingBuffers = true;
    // Optional top-row-first RGBA8 preview frame (e.g. 240x135) staged into
    // the reusable worker buffer and compressed to <path>.thumb on Core 2.
    std::span<const uint8_t> ThumbnailRgba8;
    uint32_t ThumbnailWidth = 0U;
    uint32_t ThumbnailHeight = 0U;
    // Optional callback invoked on the background worker thread right after
    // the auto-savestate (and optional .thumb) finish writing atomically (e.g.
    // to record ring completion and prune excess slots off Core 0).
    std::function<void()> OnWriteSucceededBackground;
    // Test hook: optional worker sleep (ms) to deterministically verify
    // busy-skip and safe shutdown join without flaky timing.
    uint32_t TestWorkerDelayMs = 0U;
};

struct AutoSavestateMetrics {
    double LastCaptureSeconds = 0.0;
    double LastEncodeSeconds = 0.0;
    double LastIoSeconds = 0.0;
    double LastThumbEncodeSeconds = 0.0;
    uint64_t LastFileBytes = 0U;
    uint64_t LastThumbBytes = 0U;
    uint64_t LastPayloadBytes = 0U;
    uint64_t CompletedCount = 0U;
    uint64_t SkippedBusyCount = 0U;
    uint64_t SkippedLowMemoryCount = 0U;
    uint64_t StagingAllocations = 0U;
    uint64_t ThumbStagingAllocations = 0U;
    bool ShadowMirrorValid = false;
    uint64_t ShadowSeedSlices = 0U;
    uint64_t ShadowPreSyncSlices = 0U;
    uint64_t ShadowPreSyncPagesCopied = 0U;
    uint64_t ShadowIncrementalCaptures = 0U;
    uint64_t ShadowFullFallbackCaptures = 0U;
    uint64_t LastDirtyPagesCopied = 0U;
    uint64_t LastDirtyBytesCopied = 0U;
    // Budgeted pre-sync (TickAutoSavestateShadowMirror): bytes copied in all
    // slices, in the last slice and in the largest slice so far.
    uint64_t ShadowPreSyncBytesCopied = 0U;
    uint64_t LastPreSyncSliceBytes = 0U;
    uint64_t MaxPreSyncSliceBytes = 0U;
    // Final capture: pages dirty since the mirror's base generation that the
    // pre-sync had already copied (per-page synced generation), so skipped.
    uint64_t LastPresyncSkippedPages = 0U;
    // The last capture used the shadow mirror (false: full fallback copy).
    bool LastCaptureIncremental = false;
    bool LastCaptureUsedParallelPool = false;
    bool LastSuccess = true;
    std::string LastError;
};

// Zero-stutter rolling background auto-savestate capture. Never blocks the
// game thread waiting on a previous async save: returns SkippedBusy if either
// a manual or automatic background save is still flushing, or SkippedLowMemory
// if RAM headroom is below budget. Captures sparse raw pages into a reusable
// staging buffer and hands compression + atomic SD write to a dedicated
// low-priority background worker pinned off Core 0 on Switch.
AutoSavestateStatus TrySaveNativeA32StateAutoAsync(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    const AutoSavestateOptions& options = {},
    NativeA32SavestateIoResult* result = nullptr,
    std::string* error = nullptr);

// Waits for any in-flight background auto-save flush to finish atomically
// (boosting worker priority on Switch so shutdown/load never priority-inverts).
bool JoinPendingAutoSavestate(std::string* error = nullptr) noexcept;

// Non-blocking completion poll for rolling auto-save UI refresh.
bool ConsumeAutoSavestateCompleted(bool* outSuccess = nullptr,
                                   std::filesystem::path* outPath = nullptr,
                                   std::string* outError = nullptr) noexcept;

[[nodiscard]] AutoSavestateMetrics GetAutoSavestateMetrics() noexcept;
void ResetAutoSavestateMetricsForTest() noexcept;

// Safe gameplay boundary signals for periodic rolling auto-savestates.
struct AutoSavestateGateSignals {
    int IntervalSeconds = 0; // 0 = disabled; clamped to [5, 3600] when > 0
    int IntervalMinutes = 0; // Legacy fallback when IntervalSeconds == 0
    bool BootOrTitlePhase = false;
    bool LoadingPhase = false;
    bool MenuOrPaused = false;
    bool AppletOrModalOpen = false;
    bool FatalOrShuttingDown = false;
    bool GuestRefreshInterrupted = false;
    bool ParkedFileReadInFlight = false;
    bool SaveJournalCommitPending = false;
    bool AsyncSaveInFlight = false;
    bool PicaQuiescent = true;
    bool ScriptedSession = false;

    [[nodiscard]] constexpr int EffectiveIntervalSeconds() const noexcept {
        const int raw = IntervalSeconds > 0
                            ? IntervalSeconds
                            : (IntervalMinutes > 0 ? IntervalMinutes * 60 : 0);
        if (raw <= 0) {
            return 0;
        }
        if (raw < kMinAutoSavestateIntervalSeconds) {
            return kMinAutoSavestateIntervalSeconds;
        }
        if (raw > kMaxAutoSavestateIntervalSeconds) {
            return kMaxAutoSavestateIntervalSeconds;
        }
        return raw;
    }
};

// Computes available Switch RAM for auto-savestate headroom checks. On Switch,
// libnx reserves nearly the entire process pool into the newlib heap upfront
// (leaving totalMem - usedMem at ~4 MiB even with >2 GiB free in the heap), so
// combine unallocated process memory with unused newlib heap capacity.
[[nodiscard]] constexpr uint64_t ComputeSwitchAutoSaveAvailableRamBytes(
    uint64_t processTotalBytes, uint64_t processUsedBytes,
    uint64_t heapCapacityBytes, uint64_t heapArenaUsedBytes) noexcept {
    const uint64_t unallocatedProcessBytes =
        processTotalBytes > processUsedBytes
            ? (processTotalBytes - processUsedBytes)
            : 0U;
    const uint64_t freeHeapBytes =
        heapCapacityBytes > heapArenaUsedBytes
            ? (heapCapacityBytes - heapArenaUsedBytes)
            : 0U;
    return unallocatedProcessBytes + freeHeapBytes;
}

// Pure frame-loop scheduler for periodic rolling auto-savestates. Accumulates
// only active, safe gameplay time and returns true strictly at a quiescent
// gameplay frame boundary when an auto-save should be captured.
class AutoSavestateScheduler {
  public:
    void Reset() noexcept {
        mElapsedGameplaySeconds = 0.0;
        mBackoffSeconds = 0.0;
    }

    void NoteStarted() noexcept {
        mElapsedGameplaySeconds = 0.0;
        mBackoffSeconds = 0.0;
    }

    void NoteBackoff(double seconds) noexcept {
        if (seconds > mBackoffSeconds) {
            mBackoffSeconds = seconds;
        }
    }

    [[nodiscard]] double ElapsedGameplaySeconds() const noexcept {
        return mElapsedGameplaySeconds;
    }

    [[nodiscard]] double RemainingGameplaySeconds(
        const AutoSavestateGateSignals& signals) const noexcept {
        const int effectiveIntervalSec = signals.EffectiveIntervalSeconds();
        if (effectiveIntervalSec <= 0) {
            return 1.0e9;
        }
        const double target = static_cast<double>(effectiveIntervalSec);
        return mElapsedGameplaySeconds >= target
                   ? 0.0
                   : (target - mElapsedGameplaySeconds);
    }

    [[nodiscard]] bool Tick(double dtSeconds,
                            const AutoSavestateGateSignals& signals) noexcept {
        const int effectiveIntervalSec = signals.EffectiveIntervalSeconds();
        if (effectiveIntervalSec <= 0 || signals.ScriptedSession ||
            signals.FatalOrShuttingDown) {
            if (effectiveIntervalSec != mLastIntervalSeconds ||
                effectiveIntervalSec <= 0) {
                mElapsedGameplaySeconds = 0.0;
                mBackoffSeconds = 0.0;
            }
            mLastIntervalSeconds = effectiveIntervalSec;
            return false;
        }
        if (effectiveIntervalSec != mLastIntervalSeconds) {
            if (mLastIntervalSeconds <= 0) {
                mElapsedGameplaySeconds = 0.0;
                mBackoffSeconds = 0.0;
            }
            mLastIntervalSeconds = effectiveIntervalSec;
        }
        const double clampedDt =
            (dtSeconds > 0.0 && dtSeconds < 1.0) ? dtSeconds : 0.0;
        if (mBackoffSeconds > 0.0) {
            mBackoffSeconds =
                clampedDt >= mBackoffSeconds ? 0.0 : (mBackoffSeconds - clampedDt);
        }
        // Only accumulate active gameplay time (never count boot, loading,
        // menus, pause screens, or modal applets toward the interval).
        const bool activeGameplay =
            !signals.BootOrTitlePhase && !signals.LoadingPhase &&
            !signals.MenuOrPaused && !signals.AppletOrModalOpen;
        if (!activeGameplay) {
            return false;
        }
        const double targetSeconds = static_cast<double>(effectiveIntervalSec);
        if (mElapsedGameplaySeconds < targetSeconds) {
            mElapsedGameplaySeconds += clampedDt;
        }
        if (mElapsedGameplaySeconds < targetSeconds || mBackoffSeconds > 0.0) {
            return false;
        }
        // Armed: fire only when the boundary is completely quiescent and zero
        // blocking host/async I/O is in flight.
        return !signals.GuestRefreshInterrupted &&
               !signals.ParkedFileReadInFlight &&
               !signals.SaveJournalCommitPending &&
               !signals.AsyncSaveInFlight &&
               signals.PicaQuiescent;
    }

  private:
    int mLastIntervalSeconds = 0;
    double mElapsedGameplaySeconds = 0.0;
    double mBackoffSeconds = 0.0;
};

// Test hook for the v4 capture's page packing: the page bitset and the packed
// non-zero 4 KiB pages of `bytes`, by the serial pass or by the pass that
// large regions take on the calling thread plus `helpers` threads. Both must
// give the same bytes. Returns the packed size.
size_t CaptureSavestateNonZeroPagesForTest(std::span<const uint8_t> bytes,
                                           bool parallel, unsigned helpers,
                                           std::vector<uint8_t>& bitset,
                                           std::vector<uint8_t>& packed);

// Test hook for single-pass multi-core segmented sparse capture + non-temporal
// page copy (used on Switch auto-saves to avoid Core-0 L2 thrash and memmove).
// Flattens the produced segments into `packed` so callers can verify exact
// bit-for-bit equality against the serial pass.
size_t CaptureSavestateNonZeroPagesSegmentedForTest(std::span<const uint8_t> bytes,
                                                    unsigned helpers,
                                                    std::vector<uint8_t>& bitset,
                                                    std::vector<uint8_t>& packed);

bool LoadNativeA32State(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    NativeA32SavestateRuntimeState& runtime,
    NativeA32Process& process,
    NativeA32CtrHostServices& host,
    Sm3dlNativePicaFrontend& picaFrontend,
    Sm3dlNativePicaSubmissionQueue& submissionQueue,
    NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result = nullptr,
    std::string* error = nullptr,
    const NativeA32SavestateLoadHooks* hooks = nullptr);

// The document of a state file of any container version, checked against its
// header and checksum but not against a runtime (tools and diagnostics).
bool ReadNativeA32StateDocument(const std::filesystem::path& path,
                                nlohmann::json& document,
                                NativeA32SavestateIoResult* result = nullptr,
                                std::string* error = nullptr);

} // namespace Sm3dlNativeGame
