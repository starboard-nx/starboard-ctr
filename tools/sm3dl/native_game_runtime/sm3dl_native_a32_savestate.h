#pragma once

#include "starboard_runtime_toggles.h"

#include <cstdint>
#include <filesystem>
#include <functional>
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

// JoinPendingAsyncSavestate() and ClearHotSavestateCache() are declared in
// starboard_runtime_toggles.h (included above).

// Non-blocking completion poll for interactive UI refresh: returns true once
// after a background async save finishes, optionally reporting its status.
bool ConsumeAsyncSavestateCompleted(bool* outSuccess = nullptr,
                                    std::string* outError = nullptr) noexcept;

// Test hook for the v4 capture's page packing: the page bitset and the packed
// non-zero 4 KiB pages of `bytes`, by the serial pass or by the pass that
// large regions take on the calling thread plus `helpers` threads. Both must
// give the same bytes. Returns the packed size.
size_t CaptureSavestateNonZeroPagesForTest(std::span<const uint8_t> bytes,
                                           bool parallel, unsigned helpers,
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
