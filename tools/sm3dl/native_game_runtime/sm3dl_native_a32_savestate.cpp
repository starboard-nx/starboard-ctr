#include "sm3dl_native_a32_savestate_internal.h"
#include "starboard_runtime_toggles.h"

#include "sm3dl_hang_watchdog.h"
#include "sm3dl_switch_cpu_boost.h"
#include "sm3dl_native_a32_ctr_host.h"
#include "sm3dl_native_a32_ctr_save_safety.h"
#include "sm3dl_native_a32_dsp_hle.h"
#include "sm3dl_native_a32_process.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_submission.h"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <set>
#include <stdexcept>
#include <thread>

#include <zstd.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__SWITCH__)
#include <malloc.h>
#include <switch.h>

extern "C" {
extern struct mallinfo __malloc_current_mallinfo __attribute__((weak));
extern char* fake_heap_start;
extern char* fake_heap_end;
}
#endif

namespace Sm3dlNativeGame {

namespace SavestateInternal {

HotSavestateCache& GlobalHotSavestateCache() noexcept {
    static HotSavestateCache cache;
    return cache;
}

HotRawSavestateCache& GlobalHotRawSavestateCache() noexcept {
    static HotRawSavestateCache cache;
    return cache;
}

} // namespace SavestateInternal

using namespace SavestateInternal;

namespace {

nlohmann::json EncodeProjection(const TopScreenPauseProjectionState& state) {
    const auto word = [](const TopScreenPauseProjectionState::TrackedPosition& p) {
        return nlohmann::json::array({p.Address, p.OriginalBits, p.LastWrittenBits, p.Valid});
    };
    auto icons = nlohmann::json::array();
    for (const auto& p : state.IconX) icons.push_back(word(p));
    return {{"visible", state.AlternatePage}, {"offset_x", state.OffsetX},
            {"offset_y", state.OffsetY}, {"quest_gate", state.NativeQuestGate},
            {"model_adjusted", state.QuestDrawModelAdjusted},
            {"map_x", word(state.MapX)}, {"map_y", word(state.MapY)},
            {"icons", std::move(icons)}};
}

template <typename T>
void AppendLittleEndian(std::vector<uint8_t>& output, T value) {
    static_assert(std::is_unsigned_v<T>);
    for (size_t index = 0; index < sizeof(T); ++index) {
        output.push_back(static_cast<uint8_t>(value >> (index * 8U)));
    }
}

struct ZstdCCtxDeleter {
    void operator()(ZSTD_CCtx* ctx) const noexcept {
        if (ctx != nullptr) {
            ZSTD_freeCCtx(ctx);
        }
    }
};

using UniqueZstdCCtx = std::unique_ptr<ZSTD_CCtx, ZstdCCtxDeleter>;

std::array<uint8_t, kStateHeaderSize> EncodeStateHeader(
    const StateContainerHeader& header) {
    std::vector<uint8_t> encoded;
    encoded.reserve(kStateHeaderSize);
    encoded.insert(encoded.end(), kStateMagic.begin(), kStateMagic.end());
    AppendLittleEndian(encoded, header.Version);
    AppendLittleEndian(encoded, header.HeaderSize);
    AppendLittleEndian(encoded, header.PayloadSize);
    AppendLittleEndian(encoded, header.Checksum);
    AppendLittleEndian(encoded, header.UncompressedSize);
    std::array<uint8_t, kStateHeaderSize> result{};
    std::memcpy(result.data(), encoded.data(), result.size());
    return result;
}

std::array<uint8_t, kStateV4HeaderSize> EncodeStateHeaderV4(
    const StateContainerHeader& header) {
    std::vector<uint8_t> encoded;
    encoded.reserve(kStateV4HeaderSize);
    encoded.insert(encoded.end(), kStateMagic.begin(), kStateMagic.end());
    AppendLittleEndian(encoded, header.Version);
    AppendLittleEndian(encoded, header.HeaderSize);
    AppendLittleEndian(encoded, header.Flags);
    AppendLittleEndian(encoded, header.PageSize);
    AppendLittleEndian(encoded, header.RamRegionCount);
    AppendLittleEndian(encoded, header.Reserved);
    AppendLittleEndian(encoded, header.MetaRawSize);
    AppendLittleEndian(encoded, header.MetaCompSize);
    AppendLittleEndian(encoded, header.RamCompSize);
    AppendLittleEndian(encoded, header.TotalRawRamBytes);
    std::array<uint8_t, kStateV4HeaderSize> result{};
    std::memcpy(result.data(), encoded.data(), result.size());
    return result;
}

bool IsAllZeroPage(std::span<const uint8_t> page) noexcept {
    const uint8_t* ptr = page.data();
    size_t remaining = page.size();
#if defined(__ARM_NEON) || defined(__aarch64__)
    while (remaining >= 64U) {
        const uint64x2_t v0 = vld1q_u64(reinterpret_cast<const uint64_t*>(ptr));
        const uint64x2_t v1 = vld1q_u64(reinterpret_cast<const uint64_t*>(ptr + 16U));
        const uint64x2_t v2 = vld1q_u64(reinterpret_cast<const uint64_t*>(ptr + 32U));
        const uint64x2_t v3 = vld1q_u64(reinterpret_cast<const uint64_t*>(ptr + 48U));
        const uint64x2_t acc = vorrq_u64(vorrq_u64(v0, v1), vorrq_u64(v2, v3));
        if ((vgetq_lane_u64(acc, 0) | vgetq_lane_u64(acc, 1)) != 0U) {
            return false;
        }
        ptr += 64U;
        remaining -= 64U;
    }
#endif
    while (remaining >= 32U) {
        uint64_t a = 0U;
        uint64_t b = 0U;
        uint64_t c = 0U;
        uint64_t d = 0U;
        std::memcpy(&a, ptr, 8U);
        std::memcpy(&b, ptr + 8U, 8U);
        std::memcpy(&c, ptr + 16U, 8U);
        std::memcpy(&d, ptr + 24U, 8U);
        if ((a | b | c | d) != 0U) {
            return false;
        }
        ptr += 32U;
        remaining -= 32U;
    }
    while (remaining >= 8U) {
        uint64_t v = 0U;
        std::memcpy(&v, ptr, 8U);
        if (v != 0U) {
            return false;
        }
        ptr += 8U;
        remaining -= 8U;
    }
    for (size_t i = 0U; i < remaining; ++i) {
        if (ptr[i] != 0U) {
            return false;
        }
    }
    return true;
}

void InvalidateHotRawSavestateCache(const std::filesystem::path& path);
void ClearHotRawSavestateCache() noexcept;

struct AsyncSavestateManager {
    std::mutex LifecycleMutex;
    std::thread Worker;
    std::mutex StatusMutex;
    bool LastSuccess = true;
    std::string LastError;
    std::atomic<bool> Active{false};
    std::atomic<bool> CompletedPending{false};
#if defined(__SWITCH__)
    Handle WorkerHandle = INVALID_HANDLE;
#endif

    [[nodiscard]] bool IsPending() const noexcept {
        return Active.load(std::memory_order_acquire);
    }

    ~AsyncSavestateManager() {
        (void)Join(nullptr);
    }

    bool Join(std::string* error) noexcept {
        std::scoped_lock lifeLock(LifecycleMutex);
        if (Worker.joinable()) {
#if defined(__SWITCH__)
            // Boost the background worker to game-thread priority while we
            // synchronously wait for it so a queued save never priority-inverts
            // behind render/GX/pre-prep workers during load or shutdown.
            {
                std::scoped_lock statusLock(StatusMutex);
                if (WorkerHandle != INVALID_HANDLE) {
                    (void)svcSetThreadPriority(WorkerHandle, 0x2C);
                }
            }
#endif
            HangWatch::Advance();
            Worker.join();
            HangWatch::Advance();
        }
        std::scoped_lock statusLock(StatusMutex);
        if (!LastSuccess && error != nullptr && error->empty()) {
            try {
                *error = LastError;
            } catch (...) {
            }
        }
        return LastSuccess;
    }

    void Launch(std::function<bool(std::string*)> task) {
        std::scoped_lock lifeLock(LifecycleMutex);
        if (Worker.joinable()) {
#if defined(__SWITCH__)
            {
                std::scoped_lock statusLock(StatusMutex);
                if (WorkerHandle != INVALID_HANDLE) {
                    (void)svcSetThreadPriority(WorkerHandle, 0x2C);
                }
            }
#endif
            HangWatch::Advance();
            Worker.join();
            HangWatch::Advance();
        }
        {
            std::scoped_lock statusLock(StatusMutex);
            LastSuccess = true;
            LastError.clear();
        }
        CompletedPending.store(false, std::memory_order_release);
        Active.store(true, std::memory_order_release);
        Worker = std::thread([this, task = std::move(task)]() mutable {
#if defined(__SWITCH__)
            // Allow Horizon to schedule async zstd compression and SD writes
            // across all three application cores (including Core 0's idle
            // headroom) at priority 0x39, strictly below game (0x2C), render
            // (0x2D), PICA plan (0x2E), and audio (0x2A).
            const Handle self = threadGetCurHandle();
            (void)svcSetThreadCoreMask(self, -1, 0x7U);
            (void)svcSetThreadPriority(self, 0x39);
            {
                std::scoped_lock statusLock(StatusMutex);
                WorkerHandle = self;
            }
#endif
            std::string workerError;
            bool ok = false;
            try {
                ok = task(&workerError);
            } catch (const std::exception& ex) {
                ok = false;
                workerError = std::string("async savestate failed: ") + ex.what();
            } catch (...) {
                ok = false;
                workerError = "async savestate failed with unknown exception";
            }
            {
                std::scoped_lock statusLock(StatusMutex);
#if defined(__SWITCH__)
                WorkerHandle = INVALID_HANDLE;
#endif
                LastSuccess = ok;
                LastError = std::move(workerError);
            }
            Active.store(false, std::memory_order_release);
            CompletedPending.store(true, std::memory_order_release);
        });
    }

    bool ConsumeCompleted(bool* outSuccess, std::string* outError) noexcept {
        if (!CompletedPending.exchange(false, std::memory_order_acq_rel)) {
            return false;
        }
        std::scoped_lock lifeLock(LifecycleMutex);
        if (Worker.joinable()) {
            Worker.join();
        }
        std::scoped_lock statusLock(StatusMutex);
        if (outSuccess != nullptr) {
            *outSuccess = LastSuccess;
        }
        if (outError != nullptr) {
            try {
                *outError = LastError;
            } catch (...) {
            }
        }
        return true;
    }
};

AsyncSavestateManager& GlobalAsyncSavestate() noexcept {
    static AsyncSavestateManager manager;
    return manager;
}

// Covers 64 MiB O3DS, 96 MiB O3DS Mode 2, and 124 MiB New 3DS titles plus
// VRAM, DSP RAM, and thread stacks (~105-145 MiB writable regions), while
// kDefaultSwitchAutoSaveMinHeadroomBytes still enforces >= 96 MiB free RAM.
constexpr size_t kDefaultMaxAutoSavestateStagingBytes = size_t{192U} << 20U;
constexpr uint64_t kDefaultSwitchAutoSaveMinHeadroomBytes = uint64_t{96U} << 20U;
constexpr std::array<uint8_t, 4> kSavestateThumbMagic{'S', 'T', 'T', 'H'};
constexpr uint16_t kSavestateThumbVersion = 1U;
constexpr uint16_t kSavestateThumbFlagPlanarSub = 1U;
constexpr size_t kSavestateThumbHeaderBytes = 20U;
constexpr uint32_t kSavestateThumbMaxDimension = 512U;
constexpr size_t kSavestateThumbMaxCompressedBytes = 512U << 10U;
constexpr int kSavestateThumbCompressionLevel = 3;

bool WriteSavestateThumbnailInternal(const std::filesystem::path& thumbPath,
                                     std::span<const uint8_t> rgba8,
                                     uint32_t width,
                                     uint32_t height,
                                     ZSTD_CCtx* reusableCctx,
                                     std::vector<uint8_t>* reusableFilterScratch,
                                     std::vector<uint8_t>* reusableScratch,
                                     uint64_t* outFileBytes,
                                     std::string* error);

struct V4FlushReusableBuffers {
    UniqueZstdCCtx Cctx;
    std::vector<uint8_t> EncodedMetaStorage;
    std::vector<uint8_t> ScratchBitset;
    std::vector<uint8_t> OutStorage;
    std::vector<uint8_t> CompressedFile;
    std::vector<uint8_t> ThumbFiltered;
    std::vector<uint8_t> ThumbCompressed;
    std::vector<char> FileIoBuffer;
    bool SingleThreadedZstd = false;
    int CompressionLevel = kStateFastCompressionLevel;
    bool PaceBackgroundIo = false;
    const std::atomic<bool>* PaceSuppressed = nullptr;

    void Release() noexcept {
        Cctx.reset();
        std::vector<uint8_t>{}.swap(EncodedMetaStorage);
        std::vector<uint8_t>{}.swap(ScratchBitset);
        std::vector<uint8_t>{}.swap(OutStorage);
        std::vector<uint8_t>{}.swap(CompressedFile);
        std::vector<uint8_t>{}.swap(ThumbFiltered);
        std::vector<uint8_t>{}.swap(ThumbCompressed);
        std::vector<char>{}.swap(FileIoBuffer);
    }
};

constexpr int kAutoSavestateCompressionLevel = -1;
constexpr size_t kParallelCopyPoolMinimumBytes = size_t{2U} << 20U;
constexpr size_t kShadowSeedPagesPerFrame = 64U;
constexpr size_t kShadowSeedPreSyncPagesPerFrame = 128U;
constexpr size_t kShadowPreSyncDirtyPagesPerFrame = 128U;
// Byte budget of one pre-sync slice (the 128 pages above): about 0.25 to
// 0.4 ms of copying on the console's cores.
constexpr size_t kShadowPreSyncDirtyBytesPerFrame =
    kShadowPreSyncDirtyPagesPerFrame * 4096U;

inline void PaceAutoSaveBackgroundChunk(
    bool enabled, const std::atomic<bool>* suppressed) noexcept {
    if (!enabled) {
        return;
    }
    if (suppressed != nullptr && suppressed->load(std::memory_order_acquire)) {
        return;
    }
#if defined(__SWITCH__)
    // Brief 300 us yield every 256 KiB during background Zstd compression and
    // microSD writeback so LPDDR4 bandwidth and FS IPC never contend with
    // active 60 FPS gameplay.
    svcSleepThread(300'000LL);
#endif
}

bool EncodeSaveDataSnapshot(const CtrSaveDataSnapshot& snapshot,
                            nlohmann::json* out,
                            std::string* error);

bool BuildSavestateDocumentFromEncodedSubsystems(
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    nlohmann::json encodedProcess,
    nlohmann::json encodedHost,
    nlohmann::json encodedPicaFrontend,
    nlohmann::json encodedPicaSubmission,
    nlohmann::json encodedDspHle,
    bool includeMemoryBytes,
    bool deferSaveDataEncode,
    nlohmann::json& outDocument,
    std::string* error);

struct RawSavestateCaptureImpl {
    NativeA32SavestateCompatibility Compatibility;
    NativeA32SavestateRuntimeState Runtime;
    std::shared_ptr<const NativeA32Process::RawStateSnapshot> Process;
    std::shared_ptr<const NativeA32CtrHostServices::RawStateSnapshot> Host;
    std::shared_ptr<const Sm3dlNativePicaFrontend::RawStateSnapshot> PicaFrontend;
    std::shared_ptr<const Sm3dlNativePicaSubmissionQueue::RawStateSnapshot> SubmissionQueue;
    std::shared_ptr<const NativeA32DspHle::RawStateSnapshot> DspState;
    std::shared_ptr<const CtrSaveDataSnapshot> SaveDataSnapshot;
};

} // namespace

namespace SavestateInternal {
struct RawSavestateCapture {
    RawSavestateCaptureImpl Data;
};
} // namespace SavestateInternal

namespace {

bool FinalizeDeferredV4SnapshotDocument(CapturedV4SavestateSnapshot& snapshot,
                                        std::string* error) {
    if (snapshot.DeferredRawCapture != nullptr) {
        const auto& raw = snapshot.DeferredRawCapture->Data;
        nlohmann::json encodedProcess =
            NativeA32Process::EncodeRawStateSnapshotWithoutMemory(*raw.Process);
        nlohmann::json encodedHost =
            NativeA32CtrHostServices::EncodeRawStateSnapshot(*raw.Host);
        nlohmann::json encodedPicaFrontend =
            Sm3dlNativePicaFrontend::EncodeRawStateSnapshot(*raw.PicaFrontend);
        nlohmann::json encodedPicaSubmission =
            Sm3dlNativePicaSubmissionQueue::EncodeRawStateSnapshot(*raw.SubmissionQueue);
        nlohmann::json encodedDspHle =
            NativeA32DspHle::EncodeRawStateSnapshot(*raw.DspState, /*binaryCurrentBuffer=*/true);
        nlohmann::json document;
        if (!BuildSavestateDocumentFromEncodedSubsystems(
                raw.Compatibility, raw.Runtime,
                std::move(encodedProcess), std::move(encodedHost),
                std::move(encodedPicaFrontend), std::move(encodedPicaSubmission),
                std::move(encodedDspHle),
                /*includeMemoryBytes=*/false,
                /*deferSaveDataEncode=*/true,
                document, error)) {
            snapshot.DeferredRawCapture.reset();
            snapshot.DeferredDspState.reset();
            snapshot.DeferredSaveDataSnapshot.reset();
            return false;
        }
        auto& encodedRegions = document.at("process").at("memory").at("regions");
        if (encodedRegions.size() != snapshot.Regions.size()) {
            SetError(error, "savestate region metadata count mismatch during background finalize");
            snapshot.DeferredRawCapture.reset();
            return false;
        }
        for (size_t i = 0U; i < snapshot.Regions.size(); ++i) {
            if (snapshot.Regions[i].ReadOnlyOmitted) {
                encodedRegions[i]["stored_bytes"] = uint64_t{0U};
                encodedRegions[i]["region_hash64"] = snapshot.Regions[i].RegionHash64;
                encodedRegions[i]["read_only_omitted"] = true;
            }
        }
        document.at("process").at("memory").at("write_generation") = 1U;
        if (raw.SaveDataSnapshot != nullptr && raw.SaveDataSnapshot->Present) {
            nlohmann::json encodedSaveData;
            if (!EncodeSaveDataSnapshot(*raw.SaveDataSnapshot, &encodedSaveData, error)) {
                snapshot.DeferredRawCapture.reset();
                snapshot.DeferredDspState.reset();
                snapshot.DeferredSaveDataSnapshot.reset();
                return false;
            }
            document["savedata_snapshot"] = std::move(encodedSaveData);
        }
        snapshot.DeferredDocument = std::move(document);
        snapshot.DeferredRawCapture.reset();
        snapshot.DeferredDspState.reset();
        snapshot.DeferredSaveDataSnapshot.reset();
        return true;
    }
    if (snapshot.DeferredDocument.is_null()) {
        snapshot.DeferredDspState.reset();
        snapshot.DeferredSaveDataSnapshot.reset();
        return true;
    }
    if (snapshot.DeferredDspState != nullptr) {
        snapshot.DeferredDocument["dsp_hle"] =
            NativeA32DspHle::EncodeRawStateSnapshot(
                *snapshot.DeferredDspState, /*binaryCurrentBuffer=*/true);
        snapshot.DeferredDspState.reset();
    }
    if (snapshot.DeferredSaveDataSnapshot != nullptr) {
        if (snapshot.DeferredSaveDataSnapshot->Present) {
            nlohmann::json encodedSaveData;
            if (!EncodeSaveDataSnapshot(*snapshot.DeferredSaveDataSnapshot,
                                        &encodedSaveData, error)) {
                snapshot.DeferredSaveDataSnapshot.reset();
                return false;
            }
            snapshot.DeferredDocument["savedata_snapshot"] =
                std::move(encodedSaveData);
        }
        snapshot.DeferredSaveDataSnapshot.reset();
    }
    return true;
}

bool FlushV4SavestateSnapshotToDisk(
    const std::filesystem::path& path,
    const CapturedV4SavestateSnapshot& snapshot,
    bool tickHangWatch,
    bool cacheCompressedFile,
    uint64_t* outFileBytes,
    uint64_t* outSemanticFingerprint,
    double* outEncodeSeconds,
    double* outIoSeconds,
    std::string* error,
    V4FlushReusableBuffers* reusableBuffers = nullptr);

#if defined(__SWITCH__)
constexpr uint64_t kAutoSaveHotCacheMinHeadroomBytes = 256ULL << 20U;

bool QuerySwitchAutoSaveAvailableRamBytes(uint64_t* outAvailableBytes) noexcept {
    if (outAvailableBytes == nullptr) {
        return false;
    }
    uint64_t usedMem = 0U;
    uint64_t totalMem = 0U;
    if (R_FAILED(svcGetInfo(&usedMem, InfoType_UsedMemorySize, CUR_PROCESS_HANDLE, 0)) ||
        R_FAILED(svcGetInfo(&totalMem, InfoType_TotalMemorySize, CUR_PROCESS_HANDLE, 0))) {
        return false;
    }
    const uint64_t heapCapBytes =
        fake_heap_end > fake_heap_start
            ? static_cast<uint64_t>(fake_heap_end - fake_heap_start)
            : 0U;
    const uint64_t heapArenaBytes =
        (&__malloc_current_mallinfo != nullptr)
            ? static_cast<uint64_t>(__malloc_current_mallinfo.arena)
            : 0U;
    *outAvailableBytes = ComputeSwitchAutoSaveAvailableRamBytes(
        totalMem, usedMem, heapCapBytes, heapArenaBytes);
    return true;
}

bool HasAutoSaveHotCacheRamHeadroom(size_t entryBytes) noexcept {
    uint64_t availableBytes = 0U;
    if (!QuerySwitchAutoSaveAvailableRamBytes(&availableBytes)) {
        return true;
    }
    return availableBytes >=
           static_cast<uint64_t>(entryBytes) + kAutoSaveHotCacheMinHeadroomBytes;
}
#else
bool HasAutoSaveHotCacheRamHeadroom(size_t) noexcept {
    return true;
}
#endif

// Streaming non-temporal page copy: on ARM64 (Switch Cortex-A57), uses `stnp`
// (Store Non-Temporal Pair) to bypass L1/L2 write-allocate RFO when copying
// guest RAM into auto-save staging slabs, cutting DRAM traffic and avoiding
// Core-0 L2 eviction during live 60 FPS gameplay.
inline void StreamCopyPageNonTemporal(uint8_t* dst, const uint8_t* src,
                                      size_t len) noexcept {
#if defined(__aarch64__)
    if (len >= 64U &&
        (reinterpret_cast<uintptr_t>(dst) & 15U) == 0U &&
        (reinterpret_cast<uintptr_t>(src) & 7U) == 0U) {
        size_t remaining = len & ~size_t{63U};
        uint8_t* d = dst;
        const uint8_t* s = src;
        while (remaining != 0U) {
            uint64_t a0, a1, a2, a3, a4, a5, a6, a7;
            asm volatile(
                "prfm pldl1strm, [%[s], #256]\n"
                "ldp %[a0], %[a1], [%[s], #0]\n"
                "ldp %[a2], %[a3], [%[s], #16]\n"
                "ldp %[a4], %[a5], [%[s], #32]\n"
                "ldp %[a6], %[a7], [%[s], #48]\n"
                "stnp %[a0], %[a1], [%[d], #0]\n"
                "stnp %[a2], %[a3], [%[d], #16]\n"
                "stnp %[a4], %[a5], [%[d], #32]\n"
                "stnp %[a6], %[a7], [%[d], #48]\n"
                : [a0] "=&r"(a0), [a1] "=&r"(a1), [a2] "=&r"(a2), [a3] "=&r"(a3),
                  [a4] "=&r"(a4), [a5] "=&r"(a5), [a6] "=&r"(a6), [a7] "=&r"(a7)
                : [s] "r"(s), [d] "r"(d)
                : "memory");
            s += 64U;
            d += 64U;
            remaining -= 64U;
        }
        const size_t tail = len & 63U;
        if (tail != 0U) {
            std::memcpy(d, s, tail);
        }
        return;
    }
#endif
    std::memcpy(dst, src, len);
}

class PersistentParallelCopyPool {
  public:
    ~PersistentParallelCopyPool() { Shutdown(); }

    template <typename Fn>
    void RunWorkStealing(unsigned maxHelpers, Fn&& fn) {
        if (maxHelpers == 0U) {
            fn();
            return;
        }
        std::unique_lock<std::mutex> callLock(mCallMutex);
        EnsureHelpersStarted(maxHelpers);
        const size_t activeHelpers = std::min<size_t>(maxHelpers, mHelpers.size());
        if (activeHelpers == 0U) {
            fn();
            return;
        }
        auto trampoline = [](void* raw) {
            (*static_cast<std::remove_reference_t<Fn>*>(raw))();
        };
        {
            std::scoped_lock lock(mDispatchMutex);
            mActiveFn = trampoline;
            mActiveCtx = &fn;
            mActiveHelpers = activeHelpers;
            mJobOpen = true;
            ++mGeneration;
        }
        mWorkCv.notify_all();
        // Caller (Core 0) dynamically steals chunks from the shared atomic
        // queue alongside any helper threads that wake up on free cores.
        fn();
        // Close the dispatch window and wait ONLY for helpers that actually
        // entered `fn` (mInFlightHelpers > 0). If a helper on a busy core
        // (e.g. Core 2 inside Deko3D RenderStream) never woke up, Core 0
        // finishes the remaining chunks itself and returns with ZERO stall!
        {
            std::unique_lock<std::mutex> lock(mDispatchMutex);
            mJobOpen = false;
            if (mInFlightHelpers > 0U) {
                mDoneCv.wait(lock, [this]() { return mInFlightHelpers == 0U; });
            }
            mActiveFn = nullptr;
            mActiveCtx = nullptr;
        }
    }

    void Shutdown() noexcept {
        std::vector<std::thread> toJoin;
        {
            std::scoped_lock callLock(mCallMutex);
            {
                std::scoped_lock lock(mDispatchMutex);
                mStop = true;
                mJobOpen = false;
                ++mGeneration;
            }
            mWorkCv.notify_all();
            toJoin = std::move(mHelpers);
        }
        for (auto& thread : toJoin) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }

  private:
    using WorkerFn = void (*)(void*);

    void EnsureHelpersStarted(unsigned want) {
        const size_t target = std::min<size_t>(want, size_t{3U});
        if (mHelpers.size() >= target) {
            return;
        }
        uint64_t initialGen = 0U;
        {
            std::scoped_lock lock(mDispatchMutex);
            mStop = false;
            initialGen = mGeneration;
        }
        while (mHelpers.size() < target) {
            const size_t helperIdx = mHelpers.size() + 1U;
            try {
                mHelpers.emplace_back([this, helperIdx, initialGen]() {
                    HelperLoop(helperIdx, initialGen);
                });
            } catch (...) {
                break;
            }
        }
    }

    void HelperLoop(size_t helperIdx, uint64_t seenGen) {
#if defined(__SWITCH__)
        const Handle self = threadGetCurHandle();
        const s32 idealCore = (helperIdx == 1U) ? 1 : 2;
        // Float helpers across Cores 1 & 2 (mask 0x6) at priority 0x30,
        // strictly below RenderStream (0x2C), PicaFrontend (0x2D), and
        // PicaPlan (0x2E) so parallel copy helpers never preempt rendering.
        (void)svcSetThreadCoreMask(self, idealCore, 0x6U);
        (void)svcSetThreadPriority(self, 0x30);
#endif
        for (;;) {
            WorkerFn fn = nullptr;
            void* ctx = nullptr;
            {
                std::unique_lock<std::mutex> lock(mDispatchMutex);
                mWorkCv.wait(lock, [this, seenGen]() {
                    return mStop || (mJobOpen && mGeneration != seenGen);
                });
                if (mStop) {
                    return;
                }
                seenGen = mGeneration;
                if (!mJobOpen || mActiveFn == nullptr || helperIdx > mActiveHelpers) {
                    continue;
                }
                fn = mActiveFn;
                ctx = mActiveCtx;
                ++mInFlightHelpers;
            }
            fn(ctx);
            {
                std::scoped_lock lock(mDispatchMutex);
                --mInFlightHelpers;
                if (mInFlightHelpers == 0U && !mJobOpen) {
                    mDoneCv.notify_one();
                }
            }
        }
    }

    std::mutex mCallMutex;
    std::mutex mDispatchMutex;
    std::condition_variable mWorkCv;
    std::condition_variable mDoneCv;
    std::vector<std::thread> mHelpers;
    WorkerFn mActiveFn = nullptr;
    void* mActiveCtx = nullptr;
    size_t mActiveHelpers = 0U;
    size_t mInFlightHelpers = 0U;
    uint64_t mGeneration = 0U;
    bool mJobOpen = false;
    bool mStop = false;
};

PersistentParallelCopyPool& GlobalParallelCopyPool() noexcept {
    static PersistentParallelCopyPool pool;
    return pool;
}

bool IsImmutableStaticCodeRegion(
    const NativeA32MemoryRegionInfo& info) noexcept;
uint64_t CachedImmutableCodeHash(const NativeA32MemoryRegionInfo& info,
                                 std::span<const uint8_t> bytes) noexcept;

struct AutoSavestateShadowMirror {
    struct RegionKey {
        uint32_t BaseAddress = 0U;
        size_t Size = 0U;
        bool Writable = false;
        bool Executable = false;
        bool Omitted = false;
        const uint8_t* DataPtr = nullptr;
        bool operator==(const RegionKey&) const = default;
    };

    const NativeA32Memory* BoundMemory = nullptr;
    std::vector<RegionKey> Layout;
    bool Valid = false;
    uint64_t BaseGen = 0U;

    bool Seeding = false;
    uint64_t SeedStartGen = 0U;
    uint64_t SeedSafeGen = 0U;
    size_t SeedRegionIdx = 0U;
    size_t SeedPageIdx = 0U;

    bool SweepActive = false;
    uint64_t SweepStartGen = 0U;
    uint64_t SweepSafeGen = 0U;
    size_t SweepRegionIdx = 0U;
    size_t SweepPageIdx = 0U;
    bool PreSyncReady = false;

    // Reusable scratch for dirty page collection during final capture (0 steady-state allocs).
    std::vector<std::pair<size_t, size_t>> DirtyPageScratch;

    // Per region, per 4 KiB state page: the page's write generation read
    // BEFORE its last copy into the mirror (0: not copied since BaseGen).
    // A page is in the mirror as of max(BaseGen, PageSyncedGen) and needs a
    // copy only when its generation is above that. Reading the generation
    // before the copy keeps this exact when the page is written during or
    // after the copy: its generation then rises above the recorded one.
    // Cleared with the mirror: a new memory object restarts generations.
    std::vector<std::vector<uint64_t>> PageSyncedGen;

    [[nodiscard]] uint64_t SyncedGenOf(size_t region, size_t page) const noexcept {
        if (region >= PageSyncedGen.size() || page >= PageSyncedGen[region].size()) {
            return 0U;
        }
        return PageSyncedGen[region][page];
    }
    void NoteSynced(size_t region, size_t page, uint64_t genBefore) noexcept {
        if (region < PageSyncedGen.size() && page < PageSyncedGen[region].size()) {
            PageSyncedGen[region][page] = genBefore;
        }
    }
    // Sizes the per-page table to Layout (zeros). False on allocation failure.
    bool ResetPageSync() noexcept {
        try {
            PageSyncedGen.resize(Layout.size());
            for (size_t i = 0U; i < Layout.size(); ++i) {
                const auto& key = Layout[i];
                const size_t pages =
                    (key.Omitted || key.Size == 0U)
                        ? size_t{0U}
                        : ((key.Size - 1U) / 4096U) + 1U;
                PageSyncedGen[i].assign(pages, 0U);
            }
            return true;
        } catch (...) {
            PageSyncedGen.clear();
            return false;
        }
    }
    [[nodiscard]] bool PageSyncMatchesLayout() const noexcept {
        if (PageSyncedGen.size() != Layout.size()) {
            return false;
        }
        for (size_t i = 0U; i < Layout.size(); ++i) {
            const auto& key = Layout[i];
            const size_t pages = (key.Omitted || key.Size == 0U)
                                     ? size_t{0U}
                                     : ((key.Size - 1U) / 4096U) + 1U;
            if (PageSyncedGen[i].size() != pages) {
                return false;
            }
        }
        return true;
    }

    void Invalidate() noexcept {
        BoundMemory = nullptr;
        Layout.clear();
        Valid = false;
        BaseGen = 0U;
        Seeding = false;
        SeedStartGen = 0U;
        SeedSafeGen = 0U;
        SeedRegionIdx = 0U;
        SeedPageIdx = 0U;
        SweepActive = false;
        SweepStartGen = 0U;
        SweepSafeGen = 0U;
        SweepRegionIdx = 0U;
        SweepPageIdx = 0U;
        PreSyncReady = false;
        PageSyncedGen.clear();
    }
};

static_assert(kStateV4PageSize == 4096U,
              "AutoSavestateShadowMirror page tables assume 4 KiB state pages");

struct WarmImmutableCodeSpan {
    uint32_t BaseAddress = 0U;
    const uint8_t* Data = nullptr;
    size_t Size = 0U;
};

struct WarmedSaveDataEntry {
    std::filesystem::path SaveDir;
    const CtrSaveJournal* Journal = nullptr;
    uint64_t Generation = 0U;
    std::shared_ptr<const CtrSaveDataSnapshot> Snapshot;
    bool Valid = false;
};

struct AutoSavestateManager {
    std::mutex JobMutex;
    std::condition_variable JobCv;
    std::condition_variable DoneCv;
    std::thread Worker;
    bool WorkerStarted = false;
    bool StopRequested = false;
    bool HasJob = false;
    bool HasWarmJob = false;
    bool HasWarmSaveDataJob = false;
    bool StagingWarmed = false;
    std::atomic<bool> Busy{false};
    std::atomic<bool> CompletedPending{false};
    std::atomic<bool> ShadowInvalidatePending{false};
    std::atomic<bool> BoostedForSyncWait{false};

    // Exclusively touched by the game thread while Busy == false and by the
    // dedicated background worker while Busy == true.
    CapturedV4SavestateSnapshot StagingSnapshot;
    V4FlushReusableBuffers FlushBuffers;
    AutoSavestateShadowMirror ShadowMirror;

    std::vector<size_t> PendingWarmRegionSizes;
    std::vector<WarmImmutableCodeSpan> PendingWarmCodeSpans;
    std::filesystem::path PendingWarmSaveDir;
    CtrSaveJournal* PendingWarmSaveJournal = nullptr;
    uint64_t PendingWarmSaveGen = 0U;

    std::mutex WarmSaveDataMutex;
    WarmedSaveDataEntry WarmedSaveData;
    uint64_t LastQueuedWarmSaveGen = 0U;
    std::filesystem::path LastQueuedWarmSaveDir;
    const CtrSaveJournal* LastQueuedWarmSaveJournal = nullptr;

    std::filesystem::path PendingPath;
    std::vector<uint8_t> PendingThumbRgba;
    uint32_t PendingThumbWidth = 0U;
    uint32_t PendingThumbHeight = 0U;
    uint32_t PendingTestDelayMs = 0U;
    bool PendingReuseBuffers = true;
    std::function<void()> PendingOnWriteSucceeded;

    std::mutex MetricsMutex;
    AutoSavestateMetrics Metrics;
    std::filesystem::path LastCompletedPath;
    bool LastCompletedSuccess = true;
    std::string LastCompletedError;
#if defined(__SWITCH__)
    Handle WorkerHandle = INVALID_HANDLE;
#endif

    [[nodiscard]] bool IsPending() const noexcept {
        return Busy.load(std::memory_order_acquire);
    }

    ~AutoSavestateManager() {
        ReleaseResources();
    }

    void EnsureWorkerStartedLocked() {
        if (WorkerStarted) {
            return;
        }
        StopRequested = false;
        WorkerStarted = true;
        Worker = std::thread([this]() { WorkerLoop(); });
    }

    void BoostWorkerForSyncWaitLocked() noexcept {
        BoostedForSyncWait.store(true, std::memory_order_release);
#if defined(__SWITCH__)
        if (WorkerHandle != INVALID_HANDLE) {
            (void)svcSetThreadPriority(WorkerHandle, 0x2C);
        }
#endif
    }

    void WorkerLoop() {
#if defined(__SWITCH__)
        // Pin auto-savestate compression and SD I/O strictly to Core 1
        // (off Core 0 Game and Core 2 Render) at low background priority 0x3B
        // so active gameplay and rendering never experience compression hitches.
        const Handle self = threadGetCurHandle();
        (void)svcSetThreadCoreMask(self, 1, 0x2U);
        (void)svcSetThreadPriority(self, 0x3B);
        {
            std::scoped_lock lock(JobMutex);
            WorkerHandle = self;
        }
#endif
        for (;;) {
            std::vector<size_t> warmSizes;
            std::vector<WarmImmutableCodeSpan> warmCodeSpans;
            std::filesystem::path warmSaveDir;
            CtrSaveJournal* warmSaveJournal = nullptr;
            uint64_t warmSaveGen = 0U;
            bool isWarmJob = false;
            bool isWarmSaveDataOnlyJob = false;
            std::filesystem::path path;
            uint32_t testDelayMs = 0U;
            bool reuseBuffers = true;
            std::function<void()> onWriteSucceeded;
            {
                std::unique_lock lock(JobMutex);
                JobCv.wait(lock, [this]() {
                    return StopRequested || HasJob || HasWarmJob || HasWarmSaveDataJob;
                });
                if (StopRequested && !HasJob) {
                    HasWarmJob = false;
                    HasWarmSaveDataJob = false;
                    PendingWarmRegionSizes.clear();
                    PendingWarmCodeSpans.clear();
                    PendingWarmSaveDir.clear();
                    PendingWarmSaveJournal = nullptr;
                    PendingWarmSaveGen = 0U;
#if defined(__SWITCH__)
                    WorkerHandle = INVALID_HANDLE;
#endif
                    return;
                }
                if (HasJob) {
                    path = PendingPath;
                    testDelayMs = PendingTestDelayMs;
                    reuseBuffers = PendingReuseBuffers;
                    onWriteSucceeded = std::move(PendingOnWriteSucceeded);
                    PendingOnWriteSucceeded = nullptr;
                } else if (HasWarmJob) {
                    isWarmJob = true;
                    warmSizes = std::move(PendingWarmRegionSizes);
                    warmCodeSpans = std::move(PendingWarmCodeSpans);
                    warmSaveDir = std::move(PendingWarmSaveDir);
                    warmSaveJournal = PendingWarmSaveJournal;
                    warmSaveGen = PendingWarmSaveGen;
                    PendingWarmRegionSizes.clear();
                    PendingWarmCodeSpans.clear();
                    PendingWarmSaveDir.clear();
                    PendingWarmSaveJournal = nullptr;
                    PendingWarmSaveGen = 0U;
                    HasWarmSaveDataJob = false;
                } else {
                    isWarmSaveDataOnlyJob = true;
                    warmSaveDir = std::move(PendingWarmSaveDir);
                    warmSaveJournal = PendingWarmSaveJournal;
                    warmSaveGen = PendingWarmSaveGen;
                    PendingWarmSaveDir.clear();
                    PendingWarmSaveJournal = nullptr;
                    PendingWarmSaveGen = 0U;
                }
            }

            const auto runWarmSaveData = [&]() {
                if (warmSaveDir.empty() || warmSaveJournal == nullptr ||
                    warmSaveJournal->HasPendingAsyncCommits()) {
                    return;
                }
                try {
                    auto snap = std::make_shared<CtrSaveDataSnapshot>();
                    std::string err;
                    if (CaptureCtrSaveDataSnapshot(warmSaveDir, warmSaveJournal,
                                                   snap.get(), &err) &&
                        !warmSaveJournal->HasPendingAsyncCommits()) {
                        std::scoped_lock warmLock(WarmSaveDataMutex);
                        WarmedSaveData.SaveDir = warmSaveDir;
                        WarmedSaveData.Journal = warmSaveJournal;
                        WarmedSaveData.Generation = warmSaveGen;
                        WarmedSaveData.Snapshot = std::move(snap);
                        WarmedSaveData.Valid = true;
                    }
                } catch (...) {
                }
            };

            if (isWarmJob) {
                // Pre-allocate and demand-touch auto-save staging slabs, pre-hash
                // immutable executable .text segments, and pre-warm savedata
                // snapshot off Core 0 so the very first auto-save has zero cold spike.
                try {
                    if (StagingSnapshot.Regions.size() != warmSizes.size()) {
                        StagingSnapshot.Regions.resize(warmSizes.size());
                    }
                    for (size_t i = 0U; i < warmSizes.size(); ++i) {
                        const size_t sz = warmSizes[i];
                        if (sz == 0U) {
                            continue;
                        }
                        auto& slab = StagingSnapshot.Regions[i].NonZeroPageBytes;
                        bool allocatedFresh = false;
                        if (slab.ReserveAndResize(sz, &allocatedFresh) && allocatedFresh) {
                            uint8_t* const ptr = slab.data();
                            for (size_t off = 0U; off < sz; off += kStateV4PageSize) {
                                ptr[off] = 0U;
                            }
                            slab.SetSizeWithoutRealloc(0U);
                        }
                    }
                    for (const auto& codeSpan : warmCodeSpans) {
                        if (codeSpan.Data != nullptr && codeSpan.Size > 0U) {
                            NativeA32MemoryRegionInfo info{};
                            info.Name = "text";
                            info.BaseAddress = codeSpan.BaseAddress;
                            info.Size = codeSpan.Size;
                            info.Writable = false;
                            info.Executable = true;
                            (void)CachedImmutableCodeHash(
                                info, std::span<const uint8_t>(codeSpan.Data, codeSpan.Size));
                        }
                    }
                    runWarmSaveData();
                } catch (...) {
                }
                BoostedForSyncWait.store(false, std::memory_order_release);
#if defined(__SWITCH__)
                (void)svcSetThreadPriority(self, 0x3B);
#endif
                {
                    std::scoped_lock lock(JobMutex);
                    HasWarmJob = false;
                    if (!HasJob && !HasWarmSaveDataJob) {
                        Busy.store(false, std::memory_order_release);
                    }
                }
                DoneCv.notify_all();
                continue;
            }

            if (isWarmSaveDataOnlyJob) {
                runWarmSaveData();
                BoostedForSyncWait.store(false, std::memory_order_release);
#if defined(__SWITCH__)
                (void)svcSetThreadPriority(self, 0x3B);
#endif
                {
                    std::scoped_lock lock(JobMutex);
                    HasWarmSaveDataJob = false;
                    if (!HasJob && !HasWarmJob) {
                        Busy.store(false, std::memory_order_release);
                    }
                }
                DoneCv.notify_all();
                continue;
            }

            if (testDelayMs > 0U) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(testDelayMs));
            }

            // Invalidate any stale hot-cache entry for the target auto-save
            // path without evicting the player's manual Quick slot cache.
            GlobalHotSavestateCache().Invalidate(path);
            InvalidateHotRawSavestateCache(path);

#if defined(__SWITCH__)
            FlushBuffers.SingleThreadedZstd = true;
#else
            FlushBuffers.SingleThreadedZstd = false;
#endif
            FlushBuffers.CompressionLevel = kAutoSavestateCompressionLevel;
            FlushBuffers.PaceBackgroundIo = true;
            FlushBuffers.PaceSuppressed = &BoostedForSyncWait;

            uint64_t fileBytes = 0U;
            uint64_t thumbBytes = 0U;
            uint64_t fingerprint = 0U;
            double encodeSeconds = 0.0;
            double ioSeconds = 0.0;
            double thumbEncodeSeconds = 0.0;
            std::string workerError;
            bool ok = false;
            try {
                ok = FinalizeDeferredV4SnapshotDocument(StagingSnapshot,
                                                        &workerError);
                if (ok) {
                    const bool cacheInline = !reuseBuffers &&
                                             HasAutoSaveHotCacheRamHeadroom(kMaxHotSavestateCacheBytes);
                    ok = FlushV4SavestateSnapshotToDisk(
                        path, StagingSnapshot, /*tickHangWatch=*/false,
                        /*cacheCompressedFile=*/cacheInline, &fileBytes, &fingerprint,
                        &encodeSeconds, &ioSeconds, &workerError,
                        reuseBuffers ? &FlushBuffers : nullptr);
                    // Cache the compressed auto-save in the multi-slot RAM ring so
                    // Rewind LoadState restores directly from RAM (0 ms SD read).
                    if (ok && reuseBuffers && !FlushBuffers.CompressedFile.empty() &&
                        FlushBuffers.CompressedFile.size() <= kMaxHotSavestateCacheBytes &&
                        HasAutoSaveHotCacheRamHeadroom(FlushBuffers.CompressedFile.size())) {
                        auto cachedCopy = std::make_shared<std::vector<uint8_t>>(
                            FlushBuffers.CompressedFile);
                        GlobalHotSavestateCache().Store(path, std::move(cachedCopy));
                    }
                }
                if (ok) {
                    auto thumbPath = path;
                    thumbPath.replace_extension(".thumb");
                    const size_t expectedThumbBytes =
                        static_cast<size_t>(PendingThumbWidth) *
                        PendingThumbHeight * 4U;
                    if (PendingThumbWidth > 0U && PendingThumbHeight > 0U &&
                        PendingThumbRgba.size() == expectedThumbBytes) {
                        const auto thumbStart = std::chrono::steady_clock::now();
                        std::string thumbErr;
                        if (!WriteSavestateThumbnailInternal(
                                thumbPath, PendingThumbRgba, PendingThumbWidth,
                                PendingThumbHeight,
                                reuseBuffers ? FlushBuffers.Cctx.get() : nullptr,
                                reuseBuffers ? &FlushBuffers.ThumbFiltered : nullptr,
                                reuseBuffers ? &FlushBuffers.ThumbCompressed : nullptr,
                                &thumbBytes, &thumbErr)) {
                            thumbBytes = 0U;
                            std::error_code rmEc;
                            std::filesystem::remove(thumbPath, rmEc);
                        }
                        thumbEncodeSeconds = SecondsSince(thumbStart);
                    } else {
                        // Remove any stale thumbnail left by an earlier ring
                        // occupant so a fallback save never displays an old preview.
                        std::error_code rmEc;
                        std::filesystem::remove(thumbPath, rmEc);
                    }
                    if (onWriteSucceeded) {
                        onWriteSucceeded();
                    }
                }
            } catch (const std::exception& ex) {
                ok = false;
                workerError = std::string("auto-savestate failed: ") + ex.what();
            } catch (...) {
                ok = false;
                workerError = "auto-savestate failed with unknown exception";
            }

            // Release JSON DOM and CoW raw captures after msgpack encoding while
            // keeping the raw RAM shadow mirror intact for the next incremental save.
            StagingSnapshot.DeferredDocument = nlohmann::json();
            StagingSnapshot.DeferredRawCapture.reset();
            StagingSnapshot.DeferredSaveDataSnapshot.reset();
            StagingSnapshot.DeferredDspState.reset();
            PendingThumbWidth = 0U;
            PendingThumbHeight = 0U;
            PendingThumbRgba.clear();
            if (!reuseBuffers) {
                StagingSnapshot = {};
                ShadowMirror.Invalidate();
                std::vector<uint8_t>{}.swap(PendingThumbRgba);
                FlushBuffers.Release();
            }

            {
                std::scoped_lock metricsLock(MetricsMutex);
                Metrics.LastEncodeSeconds = encodeSeconds;
                Metrics.LastIoSeconds = ioSeconds;
                Metrics.LastThumbEncodeSeconds = thumbEncodeSeconds;
                Metrics.LastFileBytes = ok ? fileBytes : 0U;
                Metrics.LastThumbBytes = ok ? thumbBytes : 0U;
                Metrics.LastSuccess = ok;
                Metrics.LastError = workerError;
                if (ok) {
                    ++Metrics.CompletedCount;
                }
                LastCompletedPath = path;
                LastCompletedSuccess = ok;
                LastCompletedError = std::move(workerError);
            }

            BoostedForSyncWait.store(false, std::memory_order_release);
#if defined(__SWITCH__)
            // Restore background priority in case Join() temporarily boosted it.
            (void)svcSetThreadPriority(self, 0x3B);
#endif

            {
                std::scoped_lock lock(JobMutex);
                HasJob = false;
                if (!HasWarmJob && !HasWarmSaveDataJob) {
                    Busy.store(false, std::memory_order_release);
                }
                CompletedPending.store(true, std::memory_order_release);
            }
            DoneCv.notify_all();
        }
    }

    bool Join(std::string* error) noexcept {
        std::unique_lock lock(JobMutex);
        if (HasJob || HasWarmJob || HasWarmSaveDataJob ||
            Busy.load(std::memory_order_acquire)) {
            BoostWorkerForSyncWaitLocked();
            HangWatch::Advance();
            DoneCv.wait(lock, [this]() {
                return !HasJob && !HasWarmJob && !HasWarmSaveDataJob &&
                       !Busy.load(std::memory_order_acquire);
            });
            HangWatch::Advance();
        }
        std::scoped_lock metricsLock(MetricsMutex);
        if (!LastCompletedSuccess && error != nullptr && error->empty()) {
            try {
                *error = LastCompletedError;
            } catch (...) {
            }
        }
        return LastCompletedSuccess;
    }

    void ReleaseResources() noexcept {
        std::thread toJoin;
        {
            std::unique_lock lock(JobMutex);
            if (HasJob || HasWarmJob || HasWarmSaveDataJob ||
                Busy.load(std::memory_order_acquire)) {
                BoostWorkerForSyncWaitLocked();
                HangWatch::Advance();
                DoneCv.wait(lock, [this]() {
                    return !HasJob && !HasWarmJob && !HasWarmSaveDataJob &&
                           !Busy.load(std::memory_order_acquire);
                });
                HangWatch::Advance();
            }
            if (WorkerStarted) {
                StopRequested = true;
                JobCv.notify_all();
                toJoin = std::move(Worker);
                WorkerStarted = false;
            }
        }
        if (toJoin.joinable()) {
            toJoin.join();
        }
        GlobalParallelCopyPool().Shutdown();
        {
            std::scoped_lock warmLock(WarmSaveDataMutex);
            WarmedSaveData = {};
            LastQueuedWarmSaveGen = 0U;
            LastQueuedWarmSaveDir.clear();
            LastQueuedWarmSaveJournal = nullptr;
        }
        std::scoped_lock lock(JobMutex);
        StagingSnapshot = {};
        ShadowMirror.Invalidate();
        ShadowInvalidatePending.store(false, std::memory_order_release);
        BoostedForSyncWait.store(false, std::memory_order_release);
        StagingWarmed = false;
        PendingWarmRegionSizes.clear();
        PendingWarmCodeSpans.clear();
        PendingWarmSaveDir.clear();
        PendingWarmSaveJournal = nullptr;
        PendingWarmSaveGen = 0U;
        std::vector<uint8_t>{}.swap(PendingThumbRgba);
        PendingThumbWidth = 0U;
        PendingThumbHeight = 0U;
        FlushBuffers.Release();
        PendingPath.clear();
        PendingTestDelayMs = 0U;
        PendingOnWriteSucceeded = nullptr;
    }

    bool ConsumeCompleted(bool* outSuccess,
                          std::filesystem::path* outPath,
                          std::string* outError) noexcept {
        if (!CompletedPending.exchange(false, std::memory_order_acq_rel)) {
            return false;
        }
        std::scoped_lock metricsLock(MetricsMutex);
        if (outSuccess != nullptr) {
            *outSuccess = LastCompletedSuccess;
        }
        if (outPath != nullptr) {
            try {
                *outPath = LastCompletedPath;
            } catch (...) {
            }
        }
        if (outError != nullptr) {
            try {
                *outError = LastCompletedError;
            } catch (...) {
            }
        }
        return true;
    }

    [[nodiscard]] AutoSavestateMetrics SnapshotMetrics() noexcept {
        std::scoped_lock metricsLock(MetricsMutex);
        return Metrics;
    }

    void ResetMetricsForTest() noexcept {
        std::scoped_lock metricsLock(MetricsMutex);
        Metrics = {};
        LastCompletedPath.clear();
        LastCompletedSuccess = true;
        LastCompletedError.clear();
    }
};

AutoSavestateManager& GlobalAutoSavestate() noexcept {
    static AutoSavestateManager manager;
    return manager;
}

// Only truly immutable static code/rodata segments from the loaded executable
// may be omitted under kStateV4FlagSkipReadOnlyRegions. Host-updated regions
// mapped read-only to the guest (shared_memory:hid, shared_memory:gsp,
// shared_memory:ir_rst, ctr_shared_page, ctr_config_memory, ctr_vram,
// ctr_dsp_ram) mutate on every frame/input and must always be snapshotted and
// restored.
bool IsImmutableStaticCodeRegion(
    const NativeA32MemoryRegionInfo& info) noexcept {
    if (info.Writable) {
        return false;
    }
    const std::string_view name = info.Name;
    if (name.starts_with("shared_memory:") ||
        name == "ctr_config_memory" ||
        name == "ctr_shared_page" ||
        name == "ctr_vram" ||
        name == "ctr_dsp_ram") {
        return false;
    }
    return name == "text" || name == "rodata" || info.Executable;
}

bool EncodeSaveDataSnapshot(const CtrSaveDataSnapshot& snapshot,
                            nlohmann::json* out,
                            std::string* error) {
    if (!snapshot.Present) {
        return true;
    }
    if (snapshot.Files.size() > kMaximumCtrSaveSnapshotFiles) {
        SetError(error, "savestate savedata snapshot has too many files");
        return false;
    }
    if (snapshot.FormatText.has_value() &&
        snapshot.FormatText->size() > kMaximumSaveDataFormatTextBytes) {
        SetError(error, "savestate savedata format metadata is too large");
        return false;
    }
    nlohmann::json encodedFiles = nlohmann::json::array();
    std::set<std::string> seenPaths;
    uint64_t totalBytes = 0U;
    for (const auto& entry : snapshot.Files) {
        if (!IsValidCtrSaveSnapshotRelativePath(entry.RelativePath)) {
            SetError(error,
                     "savestate savedata snapshot path is invalid: " +
                         entry.RelativePath);
            return false;
        }
        if (!seenPaths.insert(entry.RelativePath).second) {
            SetError(error,
                     "savestate savedata snapshot contains duplicate path: " +
                         entry.RelativePath);
            return false;
        }
        if (entry.Bytes.size() > kMaximumCtrSaveSnapshotTotalBytes - totalBytes) {
            SetError(error, "savestate savedata snapshot exceeds maximum size");
            return false;
        }
        totalBytes += entry.Bytes.size();
        if (CtrSaveFnv1a64(entry.Bytes) != entry.Fnv1a64) {
            SetError(error,
                     "savestate savedata snapshot checksum mismatch: " +
                         entry.RelativePath);
            return false;
        }
        encodedFiles.push_back({
            {"path", entry.RelativePath},
            {"bytes", nlohmann::json::binary(entry.Bytes)},
            {"fnv1a64", entry.Fnv1a64},
        });
    }
    nlohmann::json encoded{
        {"files", std::move(encodedFiles)},
    };
    if (snapshot.FormatText.has_value()) {
        encoded["format_text"] = *snapshot.FormatText;
    }
    *out = std::move(encoded);
    return true;
}

bool ReplaceStateFile(const std::filesystem::path& temporary,
                      const std::filesystem::path& destination,
                      std::string* error) {
#ifdef _WIN32
    if (!MoveFileExW(temporary.c_str(), destination.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        SetError(error, "could not atomically replace savestate file (Win32 " +
                            std::to_string(GetLastError()) + ")");
        return false;
    }
    return true;
#else
    // Crash-safe replacement: uses rename, and on filesystems where rename over
    // an existing path returns EEXIST (Horizon SD), moves destination aside to
    // <destination>.sm3dl-old before swapping temporary in, restoring .sm3dl-old
    // if the swap fails so the previous savestate is never lost.
    if (!ReplaceCtrSaveFile(temporary, destination)) {
        SetError(error, "could not atomically replace savestate file");
        return false;
    }
    return true;
#endif
}

bool BuildSavestateDocumentFromEncodedSubsystems(
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    nlohmann::json encodedProcess,
    nlohmann::json encodedHost,
    nlohmann::json encodedPicaFrontend,
    nlohmann::json encodedPicaSubmission,
    nlohmann::json encodedDspHle,
    bool includeMemoryBytes,
    bool deferSaveDataEncode,
    nlohmann::json& outDocument,
    std::string* error) {
        if (runtime.PicaVisualReplayState.size() >
                kMaximumPicaVisualReplayStateBytes ||
            runtime.PicaVisualReplayStateAvailable !=
                !runtime.PicaVisualReplayState.empty()) {
            SetError(error,
                     "savestate native PICA visual replay state is invalid");
            return false;
        }
        nlohmann::json encodedPicaTextureCache = nlohmann::json::array();
        uint64_t picaTextureCacheBytes = 0U;
        std::set<PicaTextureSnapshotIdentity> picaTextureCacheIdentities;
        std::set<std::tuple<uint64_t, uint64_t, uint64_t>> producerIdentities;
        if (runtime.PicaTextureCache.size() >
            kMaximumPicaTextureCacheEntryCount) {
            SetError(error,
                     "savestate has too many native PICA cached textures");
            return false;
        }
        for (const auto& texture : runtime.PicaTextureCache) {
            const auto expectedBytes = PicaDecodedMipChainBytes(
                texture.ImageWidth, texture.ImageHeight,
                texture.MipLevels);
            const uint8_t imageFormat =
                static_cast<uint8_t>(texture.ImageFormat);
            picaTextureCacheBytes += texture.PixelBytes.size();
            // A GPU copy version carries its source identity in CopyProducer and
            // leaves the ordinary cache key fields zero.
            if ((!texture.HasCopyProducer &&
                 (texture.SourceWidth == 0U || texture.SourceHeight == 0U)) ||
                texture.ImageWidth == 0U || texture.ImageHeight == 0U ||
                texture.MipLevels == 0U || !expectedBytes.has_value() ||
                imageFormat > static_cast<uint8_t>(
                                  Sm3dl::Renderer::
                                      PicaTextureSnapshotFormat::R32Uint) ||
                (texture.ImageFormat ==
                         Sm3dl::Renderer::
                             PicaTextureSnapshotFormat::R32Uint &&
                 (texture.NativeType != 2U ||
                  texture.CustomReplacement)) ||
                (texture.ImageFormat ==
                         Sm3dl::Renderer::
                             PicaTextureSnapshotFormat::R32Uint &&
                 texture.MipLevels != 1U) ||
                *expectedBytes != texture.PixelBytes.size() ||
                !ValidCopyProducer(texture) ||
                picaTextureCacheBytes > kMaximumPicaTextureCacheBytes ||
                (texture.HasCopyProducer
                     ? !producerIdentities.emplace(
                           texture.CopyProducer.RenderTargetNamespace,
                           texture.CopyProducer.CompletionId,
                           texture.CopyProducer.AfterDrawSubmissionId).second
                     : !picaTextureCacheIdentities
                     .insert({texture.ContentHash,
                              texture.ReplacementGeneration,
                              texture.PhysicalAddress,
                              texture.SourceWidth,
                              texture.SourceHeight,
                              texture.NativeFormat,
                              texture.NativeType,
                              texture.NativeWrapS,
                              texture.NativeWrapT,
                              texture.MinLinear,
                              texture.MagLinear,
                              texture.MipLinear,
                              texture.LodBiasRaw,
                              texture.MinMipLevel,
                              texture.MaxMipLevel,
                              texture.CustomReplacement})
                     .second)) {
                SetError(error,
                         "savestate native PICA cached texture is invalid: address=" +
                         std::to_string(texture.PhysicalAddress) +
                         " source=" + std::to_string(texture.SourceWidth) + "x" + std::to_string(texture.SourceHeight) +
                         " image=" + std::to_string(texture.ImageWidth) + "x" + std::to_string(texture.ImageHeight) +
                         " mips=" + std::to_string(texture.MipLevels) +
                         " bytes=" + std::to_string(texture.PixelBytes.size()) +
                         " total_bytes=" + std::to_string(picaTextureCacheBytes) +
                         " entries=" + std::to_string(picaTextureCacheIdentities.size()));
                return false;
            }
            nlohmann::json encodedCopySpans = nlohmann::json::array();
            for (const auto& span : texture.CopyProducer.Spans) {
                encodedCopySpans.push_back(
                    {{"source_address", span.SourceAddress},
                     {"destination_address", span.DestinationAddress},
                     {"byte_count", span.ByteCount}});
            }
            encodedPicaTextureCache.push_back(
                {{"content_hash", texture.ContentHash},
                 {"replacement_generation",
                  texture.ReplacementGeneration},
                 {"physical_address", texture.PhysicalAddress},
                 {"source_width", texture.SourceWidth},
                 {"source_height", texture.SourceHeight},
                 {"native_format", texture.NativeFormat},
                 {"native_type", texture.NativeType},
                 {"native_wrap_s", texture.NativeWrapS},
                 {"native_wrap_t", texture.NativeWrapT},
                 {"min_linear", texture.MinLinear},
                 {"mag_linear", texture.MagLinear},
                 {"mip_linear", texture.MipLinear},
                 {"lod_bias_raw", texture.LodBiasRaw},
                 {"min_mip_level", texture.MinMipLevel},
                 {"max_mip_level", texture.MaxMipLevel},
                 {"custom_replacement", texture.CustomReplacement},
                 {"image_width", texture.ImageWidth},
                 {"image_height", texture.ImageHeight},
                 {"mip_levels", texture.MipLevels},
                 {"image_format", imageFormat},
                 {"custom_replacement_hash",
                  texture.CustomReplacementHash},
                 {"custom_replacement_pending",
                  texture.CustomReplacementPending},
                 {"custom_replacement_ready",
                  texture.CustomReplacementReady},
                 {"has_copy_producer", texture.HasCopyProducer},
                 {"copy_producer_namespace",
                  texture.CopyProducer.RenderTargetNamespace},
                 {"copy_producer_completion_id",
                  texture.CopyProducer.CompletionId},
                 {"copy_producer_after_draw_submission_id",
                  texture.CopyProducer.AfterDrawSubmissionId},
                 {"copy_producer_source_physical_address",
                  texture.CopyProducer.SourcePhysicalAddress},
                 {"copy_producer_source_width",
                  texture.CopyProducer.SourceWidth},
                 {"copy_producer_source_height",
                  texture.CopyProducer.SourceHeight},
                 {"copy_producer_source_native_format",
                  texture.CopyProducer.SourceNativeFormat},
                 {"copy_producer_spans", std::move(encodedCopySpans)},
                 {"copy_producer_color_encoding",
                  texture.CopyProducer.ColorEncoding},
                 {"copy_producer_scene_effects_resolved",
                  texture.CopyProducer.SceneEffectsResolved},
                 {"pixel_bytes",
                  nlohmann::json::binary(texture.PixelBytes)}});
        }
        nlohmann::json encodedPicaColorTargets = nlohmann::json::array();
        uint64_t picaColorTargetBytes = 0U;
        std::set<std::tuple<uint64_t, uint32_t, uint32_t, uint16_t,
                            uint16_t, uint8_t, uint8_t, uint16_t>>
            picaColorTargetIdentities;
        if (runtime.PicaColorTargets.size() >
            kMaximumPicaColorTargetCount) {
            SetError(error, "savestate has too many native PICA color targets");
            return false;
        }
        for (const auto& target : runtime.PicaColorTargets) {
            const uint64_t expectedBytes =
                static_cast<uint64_t>(target.ImageWidth) *
                target.ImageHeight * 4U;
            const uint64_t expectedPixels =
                static_cast<uint64_t>(target.ImageWidth) *
                target.ImageHeight;
            std::vector<uint8_t> encodedDepth;
            encodedDepth.reserve(target.DepthValues.size() *
                                 sizeof(float));
            bool validDepthValues = true;
            for (const float value : target.DepthValues) {
                if (!std::isfinite(value) || value < 0.0F ||
                    value > 1.0F) {
                    validDepthValues = false;
                    break;
                }
                uint32_t bits = 0U;
                static_assert(sizeof(bits) == sizeof(value));
                std::memcpy(&bits, &value, sizeof(bits));
                AppendLittleEndian(encodedDepth, bits);
            }
            picaColorTargetBytes +=
                target.ColorRgba8.size() +
                target.NormalGuideRgba8.size() +
                target.MaterialGuideRgba8.size() +
                target.RigidMotionGuideRgba16FloatLe.size() +
                target.AmbientGuideRgba8.size() +
                target.ShadowR32UintLe.size() + encodedDepth.size() +
                target.StencilValues.size();
            const char* invalidReason =
                target.ColorPhysicalAddress == 0U ? "address"
                : target.FramebufferWidth == 0U ||
                        target.FramebufferHeight == 0U ||
                        target.ImageWidth == 0U || target.ImageHeight == 0U
                    ? "extent"
                : target.SampleCount != 1U ? "samples"
                : expectedBytes != target.ColorRgba8.size() ? "color"
                : !PicaColorTargetGuidesValid(target) ? "guides"
                : expectedPixels != target.DepthValues.size() ? "depth"
                : !target.StencilValues.empty() &&
                        expectedPixels != target.StencilValues.size()
                    ? "stencil"
                : !validDepthValues ? "depth range"
                : picaColorTargetBytes > kMaximumPicaColorTargetBytes
                    ? "total bytes"
                : !picaColorTargetIdentities
                       .insert({target.RenderTargetNamespace,
                                target.ColorPhysicalAddress,
                                target.DepthPhysicalAddress,
                                target.FramebufferWidth,
                                target.FramebufferHeight,
                                target.FramebufferColorFormat,
                                target.FramebufferDepthFormat,
                                target.RenderScalePermille})
                       .second
                    ? "duplicate identity"
                    : nullptr;
            if (invalidReason != nullptr) {
                SetError(error,
                         std::string(
                             "savestate native PICA color target is "
                             "invalid (") +
                             invalidReason + ", " +
                             std::to_string(target.ImageWidth) + "x" +
                             std::to_string(target.ImageHeight) + ")");
                return false;
            }
            nlohmann::json encodedTarget{
                {"render_target_namespace",
                  target.RenderTargetNamespace},
                 {"color_physical_address",
                  target.ColorPhysicalAddress},
                 {"depth_physical_address",
                  target.DepthPhysicalAddress},
                 {"framebuffer_width", target.FramebufferWidth},
                 {"framebuffer_height", target.FramebufferHeight},
                 {"framebuffer_color_format",
                  target.FramebufferColorFormat},
                 {"framebuffer_depth_format",
                  target.FramebufferDepthFormat},
                 {"render_scale_permille",
                  target.RenderScalePermille},
                 {"image_width", target.ImageWidth},
                 {"image_height", target.ImageHeight},
                 {"sample_count", target.SampleCount},
                 {"w_buffering", target.WBuffering},
                 {"scene_effects_resolved", target.SceneEffectsResolved},
                 {"color_rgba8",
                  nlohmann::json::binary(target.ColorRgba8)},
                 {"depth_float32_le",
                  nlohmann::json::binary(encodedDepth)},
                 {"stencil_u8",
                  nlohmann::json::binary(target.StencilValues)}};
            // Guest-extent targets carry no guides; the field set itself
            // says so to the loader.
            if (!IsGuestExtentPicaColorTarget(target)) {
                encodedTarget.update(
                    {{"normal_guide_rgba8",
                      nlohmann::json::binary(target.NormalGuideRgba8)},
                     {"material_guide_rgba8",
                      nlohmann::json::binary(target.MaterialGuideRgba8)},
                     {"rigid_motion_guide_rgba16_float_le",
                      nlohmann::json::binary(
                          target.RigidMotionGuideRgba16FloatLe)},
                     {"ambient_guide_rgba8",
                      nlohmann::json::binary(target.AmbientGuideRgba8)},
                     {"shadow_r32_uint_le",
                      nlohmann::json::binary(target.ShadowR32UintLe)}});
            }
            encodedPicaColorTargets.push_back(std::move(encodedTarget));
        }
        const auto& presentation = runtime.PicaPresentationState;
        if (presentation.DisplayImages.size() >
            kMaximumPicaDisplayImageCount) {
            SetError(error,
                     "savestate has too many native PICA display images");
            return false;
        }
        nlohmann::json encodedPicaDisplayImages = nlohmann::json::array();
        uint64_t picaDisplayImageBytes = 0U;
        std::set<std::pair<uint64_t, uint32_t>> picaDisplayIdentities;
        for (const auto& image : presentation.DisplayImages) {
            const uint64_t expectedBytes =
                static_cast<uint64_t>(image.ImageWidth) *
                image.ImageHeight * 4U;
            picaDisplayImageBytes += image.ColorRgba8.size();
            const bool validDepthTarget =
                !image.HasDepthTarget ||
                picaColorTargetIdentities.contains(
                    {image.DepthTargetNamespace,
                     image.DepthTargetColorPhysicalAddress,
                     image.DepthTargetDepthPhysicalAddress,
                     image.DepthTargetFramebufferWidth,
                     image.DepthTargetFramebufferHeight,
                     image.DepthTargetFramebufferColorFormat,
                     image.DepthTargetFramebufferDepthFormat,
                     image.DepthTargetRenderScalePermille});
            if (image.OutputPhysicalAddress == 0U ||
                image.ImageWidth == 0U || image.ImageHeight == 0U ||
                (image.Initialized
                     ? expectedBytes != image.ColorRgba8.size()
                     : !image.ColorRgba8.empty()) ||
                picaDisplayImageBytes > kMaximumPicaDisplayImageBytes ||
                !validDepthTarget ||
                !picaDisplayIdentities
                     .insert({image.RenderTargetNamespace,
                              image.OutputPhysicalAddress})
                     .second) {
                SetError(error,
                         "savestate native PICA display image is invalid");
                return false;
            }
            encodedPicaDisplayImages.push_back(
                {{"render_target_namespace",
                  image.RenderTargetNamespace},
                 {"output_physical_address",
                  image.OutputPhysicalAddress},
                 {"image_width", image.ImageWidth},
                 {"image_height", image.ImageHeight},
                 {"initialized", image.Initialized},
                 {"scene_effects_resolved", image.SceneEffectsResolved},
                 {"color_rgba8",
                  nlohmann::json::binary(image.ColorRgba8)},
                 {"has_depth_target", image.HasDepthTarget},
                 {"depth_target_namespace",
                  image.DepthTargetNamespace},
                 {"depth_target_color_physical_address",
                  image.DepthTargetColorPhysicalAddress},
                 {"depth_target_depth_physical_address",
                  image.DepthTargetDepthPhysicalAddress},
                 {"depth_target_framebuffer_width",
                  image.DepthTargetFramebufferWidth},
                 {"depth_target_framebuffer_height",
                  image.DepthTargetFramebufferHeight},
                 {"depth_target_framebuffer_color_format",
                  image.DepthTargetFramebufferColorFormat},
                 {"depth_target_framebuffer_depth_format",
                  image.DepthTargetFramebufferDepthFormat},
                 {"depth_target_render_scale_permille",
                  image.DepthTargetRenderScalePermille}});
        }
        nlohmann::json encodedLastPresentedTransfer{
            {"available",
             presentation.LastPresentedTransfer.has_value()}};
        if (presentation.LastPresentedTransfer.has_value()) {
            const auto& transfer = *presentation.LastPresentedTransfer;
            const auto display = std::find_if(
                presentation.DisplayImages.begin(),
                presentation.DisplayImages.end(),
                [&](const auto& image) {
                    return image.RenderTargetNamespace ==
                               transfer.RenderTargetNamespace &&
                           image.OutputPhysicalAddress ==
                               transfer.OutputPhysicalAddress &&
                           image.Initialized;
                });
            if (transfer.CompletionId == 0U ||
                transfer.InputPhysicalAddress == 0U ||
                transfer.OutputPhysicalAddress == 0U ||
                transfer.InputWidth == 0U || transfer.InputHeight == 0U ||
                transfer.OutputWidth == 0U || transfer.OutputHeight == 0U ||
                static_cast<uint8_t>(transfer.PresentationMode) > 1U ||
                display == presentation.DisplayImages.end()) {
                SetError(error,
                         "savestate native PICA last presentation is invalid");
                return false;
            }
            encodedLastPresentedTransfer.update(
                {{"completion_id", transfer.CompletionId},
                 {"render_target_namespace",
                  transfer.RenderTargetNamespace},
                 {"input_physical_address",
                  transfer.InputPhysicalAddress},
                 {"output_physical_address",
                  transfer.OutputPhysicalAddress},
                 {"input_width", transfer.InputWidth},
                 {"input_height", transfer.InputHeight},
                 {"output_width", transfer.OutputWidth},
                 {"output_height", transfer.OutputHeight},
                 {"flags", transfer.Flags},
                 {"present", transfer.Present},
                 {"presentation_mode",
                  static_cast<uint8_t>(
                      transfer.PresentationMode)}});
        }
        const CtrSaveDataSnapshot* activeSaveDataSnapshot =
            runtime.SharedSaveDataSnapshot != nullptr
                ? runtime.SharedSaveDataSnapshot.get()
                : &runtime.SaveDataSnapshot;
        nlohmann::json encodedSaveDataSnapshot;
        if (!deferSaveDataEncode &&
            activeSaveDataSnapshot->Present &&
            !EncodeSaveDataSnapshot(*activeSaveDataSnapshot,
                                    &encodedSaveDataSnapshot, error)) {
            return false;
        }
        HangWatch::Advance();
        nlohmann::json document{
            {"format", "sm3dl_native_a32_savestate_v1"},
            {"compatibility",
             {{"runtime_state_abi", NativeA32SavestateRuntimeAbi},
              {"code_bin_sha256", compatibility.CodeBinSha256},
              {"process_name", compatibility.ProcessName},
              {"a32_source_snapshot_id",
               compatibility.A32SourceSnapshotId}}},
            {"runtime",
             {{"frame_count", runtime.FrameCount},
              {"refresh_tick_remainder", runtime.RefreshTickRemainder},
              {"next_vblank_tick", runtime.NextVblankTick},
              {"process_run_kind", runtime.ProcessRunKind},
              {"gameplay_clock",
               {{"available", runtime.GameplayClockAvailable},
                {"timing_mode",
                 static_cast<uint32_t>(runtime.GameplayTiming)},
                {"simulation_tick",
                 runtime.GameplayClock.SimulationTick},
                {"previous_logical_frame",
                 runtime.GameplayClock.PreviousLogicalFrame},
                {"current_logical_frame",
                 runtime.GameplayClock.CurrentLogicalFrame}}},
              {"presentation_scheduler",
               {{"available", runtime.PresentationSchedulerAvailable},
                {"guest_refresh_phase",
                 runtime.PresentationScheduler.GuestRefreshPhase},
                {"visual_sample_phase",
                 runtime.PresentationScheduler.VisualSamplePhase},
                {"started", runtime.PresentationScheduler.Started}}},
              {"frame_rate_policy_temporal_state",
               {{"available",
                 runtime.FrameRatePolicyTemporalStateAvailable},
                {"frame_pacing_state_address",
                 runtime.FrameRatePolicyTemporalState
                     .FramePacingStateAddress},
                {"frame_pacing_decision_pending",
                 runtime.FrameRatePolicyTemporalState
                     .FramePacingDecisionPending}}},
              {"topscreen_temporal_state",
               {{"available", runtime.TopScreenTemporalStateAvailable},
                {"projection", runtime.TopScreenTemporalState.ProjectionAvailable
                    ? EncodeProjection(runtime.TopScreenTemporalState.Projection)
                    : nlohmann::json(nullptr)},
                {"profile_active",
                 runtime.TopScreenTemporalState.ProfileActive},
                {"pause_page_redraw_active",
                 runtime.TopScreenTemporalState.PausePageRedrawActive},
                {"pause_page_redraw_delay_calls",
                 runtime.TopScreenTemporalState.PausePageRedrawDelayCalls},
                {"pause_draw_native_transition_latched",
                 runtime.TopScreenTemporalState
                     .PauseDrawNativeTransitionLatched},
                {"pause_draw_suppression_delay_armed",
                 runtime.TopScreenTemporalState
                     .PauseDrawSuppressionDelayArmed},
                {"pause_draw_suppression_delay_commands",
                 runtime.TopScreenTemporalState
                     .PauseDrawSuppressionDelayCommands},
                {"pause_route_previous_runtime_mode",
                 runtime.TopScreenTemporalState
                     .PauseRoutePreviousRuntimeMode},
                {"pause_route_transition_phase",
                 runtime.TopScreenTemporalState.PauseRouteTransitionPhase},
                {"pause_route_remaining_calls",
                 runtime.TopScreenTemporalState.PauseRouteRemainingCalls},
                {"aot_pause_route_previous_runtime_mode",
                 runtime.TopScreenTemporalState
                     .AotPauseRoutePreviousRuntimeMode},
                {"aot_pause_route_transition_phase",
                 runtime.TopScreenTemporalState
                     .AotPauseRouteTransitionPhase},
                {"aot_pause_route_remaining_calls",
                 runtime.TopScreenTemporalState
                     .AotPauseRouteRemainingCalls},
                {"touch_coordinate_runtime_scene_latch",
                 runtime.TopScreenTemporalState
                     .TouchCoordinateRuntimeSceneLatch}}},
              {"native_pica_visual_replay_state",
               {{"available", runtime.PicaVisualReplayStateAvailable},
                {"payload", nlohmann::json::binary(
                                runtime.PicaVisualReplayState)}}},
              {"native_pica_texture_cache",
               {{"available", runtime.PicaTextureCacheAvailable},
                {"entries", std::move(encodedPicaTextureCache)}}},
              {"native_pica_color_targets",
               {{"available", runtime.PicaColorTargetsAvailable},
                {"targets", std::move(encodedPicaColorTargets)}}},
              {"native_pica_presentation_state",
               {{"available",
                 runtime.PicaPresentationStateAvailable},
                {"display_images",
                 std::move(encodedPicaDisplayImages)},
                {"last_presented_transfer",
                 std::move(encodedLastPresentedTransfer)}}}}},
            {"process", std::move(encodedProcess)},
            {"ctr_host", std::move(encodedHost)},
            {"pica_frontend", std::move(encodedPicaFrontend)},
            {"pica_submission", std::move(encodedPicaSubmission)},
            {"dsp_hle", std::move(encodedDspHle)},
        };
        if (runtime.HostSettingsAvailable) {
            auto settings = nlohmann::json::parse(
                runtime.HostSettingsJson, nullptr, false);
            if (!settings.is_object()) {
                SetError(error, "savestate host settings are invalid");
                return false;
            }
            document["host_settings"] = std::move(settings);
        }
        if (runtime.TitleCheatsStateAvailable && !runtime.TitleCheatsState.empty()) {
            document["title_cheats_state"] =
                nlohmann::json::binary(runtime.TitleCheatsState);
        }
        if (!deferSaveDataEncode && activeSaveDataSnapshot->Present) {
            document["savedata_snapshot"] = std::move(encodedSaveDataSnapshot);
        }
        if (runtime.PicaGuestFramebuffersAvailable) {
            nlohmann::json targets = nlohmann::json::array();
            for (const auto& target : runtime.PicaGuestFramebuffers) {
                targets.push_back({
                    {"render_target_namespace", target.RenderTargetNamespace},
                    {"color_physical_address", target.ColorPhysicalAddress},
                    {"depth_physical_address", target.DepthPhysicalAddress},
                    {"framebuffer_width", target.FramebufferWidth},
                    {"framebuffer_height", target.FramebufferHeight},
                    {"framebuffer_color_format", target.FramebufferColorFormat},
                    {"framebuffer_depth_format", target.FramebufferDepthFormat},
                    {"w_buffering", target.WBuffering},
                    {"scene_effects_resolved", target.SceneEffectsResolved},
                });
            }
            document.at("runtime")["native_pica_guest_framebuffers"] = {
                {"available", true}, {"targets", std::move(targets)}};
        }
        if (includeMemoryBytes) {
            // The target pixels belong to emulated memory (VRAM), as on hardware:
            // patched into this document's copy, never into the live process.
            for (const auto& overlay : runtime.GuestMemoryOverlays) {
                bool patched = false;
                for (auto& region : document.at("process").at("memory").at("regions")) {
                    const uint64_t base = region.at("base_address").get<uint64_t>();
                    auto& bytes = region.at("bytes").get_binary();
                    if (overlay.VirtualAddress < base ||
                        overlay.VirtualAddress - base + overlay.Bytes.size() > bytes.size()) {
                        continue;
                    }
                    std::copy(overlay.Bytes.begin(), overlay.Bytes.end(),
                              bytes.begin() + static_cast<std::ptrdiff_t>(overlay.VirtualAddress - base));
                    patched = true;
                    break;
                }
                if (!patched) {
                    SetError(error, "savestate framebuffer lies outside emulated memory");
                    return false;
                }
            }
        }
        outDocument = std::move(document);
        return true;
}

bool BuildSavestateDocument(
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    bool includeMemoryBytes,
    nlohmann::json& outDocument,
    std::string* error,
    bool includeSubmissionSoftCaches = true,
    bool deferDspAndSaveDataEncode = false) {
        if (host.ParkedFileReadCount() != 0U) {
            SetError(error, "savestate capture requires no file read in flight");
            return false;
        }
        nlohmann::json encodedProcess = includeMemoryBytes
                                            ? process.CaptureState()
                                            : process.CaptureStateWithoutMemory();
        nlohmann::json encodedHost = host.CaptureState();
        nlohmann::json encodedPicaFrontend = picaFrontend.CaptureState();
        nlohmann::json encodedPicaSubmission =
            submissionQueue.CaptureState(includeSubmissionSoftCaches);
        nlohmann::json encodedDspHle =
            deferDspAndSaveDataEncode
                ? nlohmann::json(nullptr)
                : dspHle.CaptureState(/*binaryCurrentBuffer=*/true);
        return BuildSavestateDocumentFromEncodedSubsystems(
            compatibility, runtime,
            std::move(encodedProcess), std::move(encodedHost),
            std::move(encodedPicaFrontend), std::move(encodedPicaSubmission),
            std::move(encodedDspHle),
            includeMemoryBytes, deferDspAndSaveDataEncode,
            outDocument, error);
}

} // namespace

bool SaveNativeA32StateStreaming(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result,
    std::string* error) {
    const ScopedSwitchFastLoadBoost fastLoadBoost(true);
    (void)JoinPendingAsyncSavestate();
    GlobalHotSavestateCache().Invalidate(path);
    InvalidateHotRawSavestateCache(path);
    std::filesystem::path temporary;
    bool temporaryCreated = false;
    const auto cleanupTemporary = [&]() {
        if (temporaryCreated && !temporary.empty()) {
            std::error_code cleanupError;
            std::filesystem::remove(temporary, cleanupError);
            temporaryCreated = false;
        }
    };
    try {
        if (result != nullptr) {
            *result = {};
        }
        if (path.empty()) {
            SetError(error, "savestate output path is empty");
            return false;
        }
        if (!submissionQueue.IsQuiescent()) {
            SetError(error,
                     "savestate requires a quiescent native PICA boundary");
            return false;
        }
        const auto captureStarted = std::chrono::steady_clock::now();
        nlohmann::json document;
        if (!BuildSavestateDocument(compatibility, runtime, process, host,
                                    picaFrontend, submissionQueue, dspHle,
                                    /*includeMemoryBytes=*/false, document,
                                    error)) {
            return false;
        }
        const auto regionsInfo = process.Memory().Regions();
        for (const auto& overlay : runtime.GuestMemoryOverlays) {
            bool covered = false;
            for (const auto& region : regionsInfo) {
                const uint64_t base = region.BaseAddress;
                if (overlay.VirtualAddress < base ||
                    overlay.Bytes.size() > region.Size ||
                    static_cast<uint64_t>(overlay.VirtualAddress) - base >
                        region.Size - overlay.Bytes.size()) {
                    continue;
                }
                covered = true;
                break;
            }
            if (!covered) {
                SetError(error,
                         "savestate framebuffer lies outside emulated memory");
                return false;
            }
        }
        const double captureSeconds = SecondsSince(captureStarted);

        const auto encodeStarted = std::chrono::steady_clock::now();
        // Normalize host-local write_generation so semantic identity is
        // independent of redundant host writes, matching v2 behavior.
        document.at("process").at("memory").at("write_generation") = 1U;
        HangWatch::Advance();
        std::vector<uint8_t> metaBytes = nlohmann::json::to_msgpack(document);
        document = nlohmann::json();
        if (metaBytes.empty() ||
            metaBytes.size() > kMaximumStreamingMetadataBytes ||
            metaBytes.size() > std::numeric_limits<uint32_t>::max()) {
            SetError(error, "savestate metadata exceeds the supported size");
            return false;
        }

        UniqueZstdCCtx cctx(ZSTD_createCCtx());
        if (!cctx) {
            SetError(error, "could not allocate savestate compression context");
            return false;
        }
        if (const size_t levelErr = ZSTD_CCtx_setParameter(
                cctx.get(), ZSTD_c_compressionLevel, kStateCompressionLevel);
            ZSTD_isError(levelErr) != 0U) {
            SetError(error, std::string("savestate compression setup failed: ") +
                                ZSTD_getErrorName(levelErr));
            return false;
        }
        if (const size_t checksumErr = ZSTD_CCtx_setParameter(
                cctx.get(), ZSTD_c_checksumFlag, 1);
            ZSTD_isError(checksumErr) != 0U) {
            SetError(error, std::string("savestate compression setup failed: ") +
                                ZSTD_getErrorName(checksumErr));
            return false;
        }

        std::error_code directoryError;
        if (!path.parent_path().empty()) {
            std::filesystem::create_directories(path.parent_path(),
                                                directoryError);
        }
        if (directoryError) {
            SetError(error, "could not create savestate directory: " +
                                directoryError.message());
            return false;
        }

        temporary = path;
        temporary += ".tmp";
        std::vector<uint8_t> outStorage(
            std::max<size_t>(kStreamingChunkBytes, ZSTD_CStreamOutSize()));
        std::vector<uint8_t> overlayScratch;
        uint64_t runningChecksum = kFnv1a64OffsetBasis;
        uint64_t totalUncompressedBytes = 0U;
        uint64_t totalCompressedBytes = 0U;
        uint64_t bytesSinceHangTick = 0U;
        double ioSeconds = 0.0;
        {
            std::vector<char> fileIoBuffer(kSavestateIoBufferBytes);
            std::ofstream output;
            output.rdbuf()->pubsetbuf(
                fileIoBuffer.data(),
                static_cast<std::streamsize>(fileIoBuffer.size()));
            output.open(temporary, std::ios::binary | std::ios::trunc);
            temporaryCreated = true;
            StateContainerHeader placeholder{};
            placeholder.Version = kStateVersionStreaming;
            placeholder.HeaderSize = kStateHeaderSize;
            const auto placeholderHeader = EncodeStateHeader(placeholder);
            const auto headerWriteStart = std::chrono::steady_clock::now();
            if (!output ||
                !output.write(
                    reinterpret_cast<const char*>(placeholderHeader.data()),
                    static_cast<std::streamsize>(placeholderHeader.size()))) {
                output.close();
                cleanupTemporary();
                SetError(error, "could not write savestate file");
                return false;
            }
            ioSeconds += SecondsSince(headerWriteStart);

            const auto streamChunk = [&](std::span<const uint8_t> chunk,
                                         ZSTD_EndDirective mode) -> bool {
                if (!chunk.empty()) {
                    if (chunk.size() >
                        kMaximumStatePayloadBytes - totalUncompressedBytes) {
                        SetError(error,
                                 "savestate payload exceeds the supported size");
                        return false;
                    }
                    totalUncompressedBytes += chunk.size();
                    UpdateFnv1a64(runningChecksum, chunk);
                    bytesSinceHangTick += chunk.size();
                    if (bytesSinceHangTick >= kHangWatchTickIntervalBytes) {
                        HangWatch::Advance();
                        bytesSinceHangTick = 0U;
                    }
                }
                ZSTD_inBuffer inBuf{
                    chunk.empty() ? nullptr : chunk.data(),
                    chunk.size(),
                    0U,
                };
                bool finished = false;
                do {
                    ZSTD_outBuffer outBuf{
                        outStorage.data(), outStorage.size(), 0U};
                    const size_t remaining = ZSTD_compressStream2(
                        cctx.get(), &outBuf, &inBuf, mode);
                    if (ZSTD_isError(remaining) != 0U) {
                        SetError(error,
                                 std::string("savestate compression failed: ") +
                                     ZSTD_getErrorName(remaining));
                        return false;
                    }
                    if (outBuf.pos > 0U) {
                        if (outBuf.pos >
                            kMaximumStatePayloadBytes - totalCompressedBytes) {
                            SetError(error,
                                     "savestate compressed payload exceeds the "
                                     "supported size");
                            return false;
                        }
                        const auto writeStart =
                            std::chrono::steady_clock::now();
                        if (!output.write(
                                reinterpret_cast<const char*>(outStorage.data()),
                                static_cast<std::streamsize>(outBuf.pos))) {
                            SetError(error, "could not write savestate file");
                            return false;
                        }
                        ioSeconds += SecondsSince(writeStart);
                        totalCompressedBytes += outBuf.pos;
                    }
                    finished = (mode == ZSTD_e_end) ? (remaining == 0U)
                                                    : (inBuf.pos == inBuf.size);
                } while (!finished);
                return true;
            };

            // 1. Stream [u32 metadataByteSize] + metadataBytes.
            std::array<uint8_t, sizeof(uint32_t)> metaLenBytes{};
            const uint32_t metaLen = static_cast<uint32_t>(metaBytes.size());
            for (size_t index = 0U; index < metaLenBytes.size(); ++index) {
                metaLenBytes[index] =
                    static_cast<uint8_t>(metaLen >> (index * 8U));
            }
            if (!streamChunk(metaLenBytes, ZSTD_e_continue)) {
                output.close();
                cleanupTemporary();
                return false;
            }
            for (size_t offset = 0U; offset < metaBytes.size();
                 offset += kStreamingChunkBytes) {
                const size_t chunkLen =
                    std::min(kStreamingChunkBytes, metaBytes.size() - offset);
                if (!streamChunk(
                        std::span<const uint8_t>(metaBytes.data() + offset,
                                                 chunkLen),
                        ZSTD_e_continue)) {
                    output.close();
                    cleanupTemporary();
                    return false;
                }
            }
            std::vector<uint8_t>{}.swap(metaBytes);

            // 2. Stream each guest RAM region directly in 256 KiB slices.
            bool visitorFailed = false;
            size_t streamedRegionCount = 0U;
            const bool regionsOk = process.Memory().ForEachRegionBytes(
                [&](size_t index, const NativeA32MemoryRegionInfo& info,
                    std::span<const uint8_t> bytes) -> bool {
                    if (index >= regionsInfo.size() ||
                        regionsInfo[index].BaseAddress != info.BaseAddress ||
                        regionsInfo[index].Size != bytes.size()) {
                        SetError(error,
                                 "guest memory layout changed during savestate "
                                 "capture");
                        visitorFailed = true;
                        return false;
                    }
                    ++streamedRegionCount;
                    const uint64_t regionBase = info.BaseAddress;
                    const uint64_t regionEnd = regionBase + bytes.size();
                    bool regionHasOverlay = false;
                    for (const auto& overlay : runtime.GuestMemoryOverlays) {
                        if (overlay.Bytes.empty()) {
                            continue;
                        }
                        const uint64_t ovBegin = overlay.VirtualAddress;
                        const uint64_t ovEnd = ovBegin + overlay.Bytes.size();
                        if (ovBegin < regionEnd && ovEnd > regionBase) {
                            regionHasOverlay = true;
                            break;
                        }
                    }
                    for (size_t offset = 0U; offset < bytes.size();
                         offset += kStreamingChunkBytes) {
                        const size_t chunkLen =
                            std::min(kStreamingChunkBytes, bytes.size() - offset);
                        std::span<const uint8_t> slice =
                            bytes.subspan(offset, chunkLen);
                        if (regionHasOverlay) {
                            const uint64_t chunkBegin = regionBase + offset;
                            const uint64_t chunkEnd = chunkBegin + chunkLen;
                            bool chunkHasOverlay = false;
                            for (const auto& overlay :
                                 runtime.GuestMemoryOverlays) {
                                if (overlay.Bytes.empty()) {
                                    continue;
                                }
                                const uint64_t ovBegin = overlay.VirtualAddress;
                                const uint64_t ovEnd =
                                    ovBegin + overlay.Bytes.size();
                                if (ovBegin < chunkEnd && ovEnd > chunkBegin) {
                                    if (!chunkHasOverlay) {
                                        overlayScratch.resize(chunkLen);
                                        std::memcpy(overlayScratch.data(),
                                                    slice.data(), chunkLen);
                                        chunkHasOverlay = true;
                                    }
                                    const uint64_t clipBegin =
                                        std::max(chunkBegin, ovBegin);
                                    const uint64_t clipEnd =
                                        std::min(chunkEnd, ovEnd);
                                    std::memcpy(
                                        overlayScratch.data() +
                                            static_cast<size_t>(
                                                clipBegin - chunkBegin),
                                        overlay.Bytes.data() +
                                            static_cast<size_t>(
                                                clipBegin - ovBegin),
                                        static_cast<size_t>(
                                            clipEnd - clipBegin));
                                }
                            }
                            if (chunkHasOverlay) {
                                slice = std::span<const uint8_t>(
                                    overlayScratch.data(), chunkLen);
                            }
                        }
                        if (!streamChunk(slice, ZSTD_e_continue)) {
                            visitorFailed = true;
                            return false;
                        }
                    }
                    return true;
                });
            if (!regionsOk) {
                output.close();
                cleanupTemporary();
                if (!visitorFailed) {
                    SetError(error,
                             "could not materialize guest memory for savestate");
                }
                return false;
            }
            if (streamedRegionCount != regionsInfo.size()) {
                output.close();
                cleanupTemporary();
                SetError(error,
                         "guest memory region count changed during savestate "
                         "capture");
                return false;
            }

            // 3. Finalize the Zstd frame and overwrite the 40-byte header.
            if (!streamChunk({}, ZSTD_e_end)) {
                output.close();
                cleanupTemporary();
                return false;
            }
            if (totalCompressedBytes == 0U) {
                output.close();
                cleanupTemporary();
                SetError(error, "savestate compressed stream is empty");
                return false;
            }
            StateContainerHeader finalHdr{};
            finalHdr.Version = kStateVersionStreaming;
            finalHdr.HeaderSize = kStateHeaderSize;
            finalHdr.PayloadSize = totalCompressedBytes;
            finalHdr.Checksum = runningChecksum;
            finalHdr.UncompressedSize = totalUncompressedBytes;
            const auto finalHeader = EncodeStateHeader(finalHdr);
            const auto finalizeIoStart = std::chrono::steady_clock::now();
            output.seekp(0, std::ios::beg);
            if (!output ||
                !output.write(reinterpret_cast<const char*>(finalHeader.data()),
                              static_cast<std::streamsize>(finalHeader.size()))) {
                output.close();
                cleanupTemporary();
                SetError(error, "could not write final savestate header");
                return false;
            }
            output.flush();
            if (!output) {
                output.close();
                cleanupTemporary();
                SetError(error, "could not flush savestate file");
                return false;
            }
            output.close();
            ioSeconds += SecondsSince(finalizeIoStart);
        }
        const double totalEncodeAndIoSeconds = SecondsSince(encodeStarted);
        const double encodeSeconds =
            std::max(0.0, totalEncodeAndIoSeconds - ioSeconds);
        const auto replaceStart = std::chrono::steady_clock::now();
        HangWatch::Advance();
        if (!ReplaceStateFile(temporary, path, error)) {
            cleanupTemporary();
            return false;
        }
        temporaryCreated = false;
        ioSeconds += SecondsSince(replaceStart);
        HangWatch::Advance();
        if (result != nullptr) {
            result->PayloadBytes = totalUncompressedBytes;
            result->FileBytes = kStateHeaderSize + totalCompressedBytes;
            result->SemanticFingerprint = runningChecksum;
            result->CaptureSeconds = captureSeconds;
            result->EncodeSeconds = encodeSeconds;
            result->IoSeconds = ioSeconds;
        }
        return true;
    } catch (const std::exception& exception) {
        cleanupTemporary();
        SetError(error,
                 std::string("savestate capture failed: ") +
                     exception.what());
        return false;
    }
}

namespace {

uint64_t CachedImmutableCodeHash(const NativeA32MemoryRegionInfo& info,
                                 std::span<const uint8_t> bytes) noexcept {
    // Only cache strictly executable .text segments (guaranteed immutable for
    // the life of the process). .rodata may be hook-patched, so hash directly
    // or skip re-hashing unchanged pointer+length executable images.
    if (info.Executable) {
        struct Entry {
            const uint8_t* Data = nullptr;
            uint32_t BaseAddress = 0U;
            size_t Size = 0U;
            uint64_t FirstWord = 0U;
            uint64_t LastWord = 0U;
            uint64_t Hash = 0U;
        };
        static std::mutex cacheMutex;
        static std::vector<Entry> cache;
        uint64_t firstWord = 0U;
        uint64_t lastWord = 0U;
        if (bytes.size() >= 8U) {
            std::memcpy(&firstWord, bytes.data(), 8U);
            std::memcpy(&lastWord, bytes.data() + bytes.size() - 8U, 8U);
        }
        {
            std::scoped_lock lock(cacheMutex);
            for (const auto& entry : cache) {
                if (entry.Data == bytes.data() &&
                    entry.BaseAddress == info.BaseAddress &&
                    entry.Size == bytes.size() &&
                    entry.FirstWord == firstWord &&
                    entry.LastWord == lastWord) {
                    return entry.Hash;
                }
            }
        }
        const uint64_t computed = Fnv1a64(bytes);
        {
            std::scoped_lock lock(cacheMutex);
            if (cache.size() < 16U) {
                cache.push_back({bytes.data(), info.BaseAddress, bytes.size(),
                                 firstWord, lastWord, computed});
            }
        }
        return computed;
    }
    return Fnv1a64(bytes);
}

void InvalidateHotRawSavestateCache(const std::filesystem::path& path) {
    GlobalHotRawSavestateCache().Invalidate(path);
}

void ClearHotRawSavestateCache() noexcept {
    GlobalHotRawSavestateCache().Clear();
}

// Pages per unit of work: a multiple of 8, so that every unit owns whole
// bytes of the page bitset and no two threads write the same byte.
constexpr size_t kParallelCaptureChunkPages = 256U;
#if !defined(__SWITCH__)
// Regions at least this large are scanned and copied by the calling thread
// plus helper threads (CaptureNonZeroPagesParallel). Smaller ones keep the
// single L1-hot pass: starting threads would cost more than it saves.
constexpr size_t kParallelCaptureMinimumBytes = size_t{8U} * 1024U * 1024U;
constexpr unsigned kParallelCaptureHelperThreads = 3U;
#endif

// Runs work() on the calling thread and on up to `helpers` more threads, and
// returns once all of them are done. A thread that cannot be started is
// simply not used: work() claims its units from a shared counter, so the
// threads that do run finish everything.
template <typename Work>
void RunOnCallerAndHelpers(unsigned helpers, const Work& work) {
    std::vector<std::thread> threads;
    threads.reserve(helpers);
    for (unsigned index = 0U; index < helpers; ++index) {
        try {
            threads.emplace_back([&work]() { work(); });
        } catch (const std::exception&) {
            break;
        }
    }
    work();
    for (auto& thread : threads) {
        thread.join();
    }
}

// The page bitset and the packed non-zero pages of `bytes`, exactly as the
// serial pass produces them: bit p of `bitset` is set when page p has a
// non-zero byte, and `out` holds those pages in order (the last page of the
// region may be short). `out` must hold bytes.size() bytes. Pass 1 marks the
// pages and counts each unit's packed size; pass 2 copies every unit to the
// offset its predecessors add up to.
size_t CaptureNonZeroPagesParallel(std::span<const uint8_t> bytes,
                                   std::vector<uint8_t>& bitset,
                                   uint8_t* out, unsigned helpers) {
    const size_t pageSize = kStateV4PageSize;
    const size_t pageCount = bytes.empty() ? 0U : ((bytes.size() - 1U) / pageSize) + 1U;
    bitset.assign((pageCount + 7U) / 8U, 0U);
    if (pageCount == 0U) {
        return 0U;
    }
    const size_t chunkCount = ((pageCount - 1U) / kParallelCaptureChunkPages) + 1U;
    std::vector<size_t> chunkOffsets(chunkCount + 1U, 0U);
    std::atomic<size_t> nextChunk{0U};
    const auto markChunks = [&]() {
        for (;;) {
            const size_t chunk = nextChunk.fetch_add(1U, std::memory_order_relaxed);
            if (chunk >= chunkCount) {
                return;
            }
            const size_t firstPage = chunk * kParallelCaptureChunkPages;
            const size_t endPage = std::min(pageCount, firstPage + kParallelCaptureChunkPages);
            size_t packed = 0U;
            for (size_t page = firstPage; page < endPage; ++page) {
                const size_t pageStart = page * pageSize;
                const size_t pageLen = std::min(pageSize, bytes.size() - pageStart);
                if (!IsAllZeroPage(bytes.subspan(pageStart, pageLen))) {
                    bitset[page >> 3U] |= static_cast<uint8_t>(1U << (page & 7U));
                    packed += pageLen;
                }
            }
            chunkOffsets[chunk + 1U] = packed;
        }
    };
    RunOnCallerAndHelpers(helpers, markChunks);
    for (size_t chunk = 0U; chunk < chunkCount; ++chunk) {
        chunkOffsets[chunk + 1U] += chunkOffsets[chunk];
    }
    nextChunk.store(0U, std::memory_order_relaxed);
    const auto copyChunks = [&]() {
        for (;;) {
            const size_t chunk = nextChunk.fetch_add(1U, std::memory_order_relaxed);
            if (chunk >= chunkCount) {
                return;
            }
            const size_t firstPage = chunk * kParallelCaptureChunkPages;
            const size_t endPage = std::min(pageCount, firstPage + kParallelCaptureChunkPages);
            size_t cursor = chunkOffsets[chunk];
            for (size_t page = firstPage; page < endPage; ++page) {
                if ((bitset[page >> 3U] & static_cast<uint8_t>(1U << (page & 7U))) == 0U) {
                    continue;
                }
                const size_t pageStart = page * pageSize;
                const size_t pageLen = std::min(pageSize, bytes.size() - pageStart);
                std::memcpy(out + cursor, bytes.data() + pageStart, pageLen);
                cursor += pageLen;
            }
        }
    };
    RunOnCallerAndHelpers(helpers, copyChunks);
    return chunkOffsets[chunkCount];
}

// Single-pass lock-free work-stealing sparse capture with ARM64 non-temporal
// stores (`stnp`): divides `bytes` into 256 KiB (64-page, 8-bitset-byte) chunks
// claimed dynamically via `std::atomic<size_t> nextChunk`. If a helper core is
// busy (e.g. Core 2 in Deko3D RenderStream), Core 0 + free helpers seamlessly
// steal the remaining chunks and return with zero Core-0 wait stall!
constexpr size_t kWorkStealCaptureChunkPages = 64U; // 64 * 4 KiB = 256 KiB (exact 8 bitset bytes)

size_t CaptureNonZeroPagesParallelSegmented(
    std::span<const uint8_t> bytes,
    std::vector<uint8_t>& bitset,
    uint8_t* out,
    std::vector<PackedByteSegment>& outSegments,
    size_t& outSegmentCount,
    unsigned helpers) {
    const size_t pageSize = kStateV4PageSize;
    const size_t pageCount = bytes.empty() ? 0U : ((bytes.size() - 1U) / pageSize) + 1U;
    bitset.assign((pageCount + 7U) / 8U, 0U);
    outSegmentCount = 0U;
    if (pageCount == 0U) {
        return 0U;
    }
    const size_t chunkCount =
        ((pageCount - 1U) / kWorkStealCaptureChunkPages) + 1U;
    if (outSegments.size() < chunkCount) {
        outSegments.resize(chunkCount);
    }
    const unsigned activeHelpers = chunkCount > 1U ? helpers : 0U;
    std::atomic<size_t> nextChunk{0U};
    auto stealChunks = [&]() {
        bool wroteAny = false;
        for (;;) {
            const size_t chunk = nextChunk.fetch_add(1U, std::memory_order_relaxed);
            if (chunk >= chunkCount) {
                break;
            }
            const size_t firstPage = chunk * kWorkStealCaptureChunkPages;
            const size_t endPage =
                std::min(pageCount, firstPage + kWorkStealCaptureChunkPages);
            const size_t dstBase = firstPage * pageSize;
            size_t cursor = dstBase;
            for (size_t page = firstPage; page < endPage; ++page) {
                const size_t pageStart = page * pageSize;
                const size_t pageLen = std::min(pageSize, bytes.size() - pageStart);
                if (!IsAllZeroPage(bytes.subspan(pageStart, pageLen))) {
                    bitset[page >> 3U] |= static_cast<uint8_t>(1U << (page & 7U));
                    StreamCopyPageNonTemporal(out + cursor, bytes.data() + pageStart, pageLen);
                    cursor += pageLen;
                    wroteAny = true;
                }
            }
            outSegments[chunk] = {dstBase, cursor - dstBase};
        }
#if defined(__aarch64__)
        if (wroteAny) {
            asm volatile("dmb ishst" ::: "memory");
        }
#else
        (void)wroteAny;
#endif
    };
    GlobalParallelCopyPool().RunWorkStealing(activeHelpers, stealChunks);
    outSegmentCount = chunkCount;
    size_t totalWritten = 0U;
    for (size_t c = 0U; c < chunkCount; ++c) {
        totalWritten += outSegments[c].Length;
    }
    return totalWritten;
}

constexpr size_t kGuestPageSize = 4096U;
constexpr uint32_t kGuestPageShift = 12U;
constexpr size_t kGuestPageMask = kGuestPageSize - 1U;
static_assert(kGuestPageSize == kStateV4PageSize);

uint64_t QueryV4PageWriteGen(const NativeA32Memory& memory,
                             uint32_t regionBase,
                             size_t pageStart,
                             size_t pageLen,
                             bool& outAnyDeferred,
                             uint64_t& outMinDeferredGen) noexcept {
    outAnyDeferred = false;
    outMinDeferredGen = std::numeric_limits<uint64_t>::max();
    if (pageLen == 0U) {
        return 0U;
    }
    const uint64_t startAddr = static_cast<uint64_t>(regionBase) + pageStart;
    const uint64_t lastAddr = startAddr + (pageLen - 1U);
    const size_t firstGuestPage =
        static_cast<size_t>(startAddr >> kGuestPageShift);
    const size_t lastGuestPage =
        static_cast<size_t>(lastAddr >> kGuestPageShift);
    const bool hasDeferred = memory.HasDeferredWrites();
    uint64_t maxGen = 0U;
    for (size_t gp = firstGuestPage; gp <= lastGuestPage; ++gp) {
        const uint64_t g = memory.GuestPageWriteGeneration(gp);
        if (g > maxGen) {
            maxGen = g;
        }
        if (hasDeferred && memory.IsGuestPageDeferred(gp)) {
            outAnyDeferred = true;
            if (g < outMinDeferredGen) {
                outMinDeferredGen = g;
            }
        }
    }
    return maxGen;
}

void CopyRawRegionFlatAuto(uint8_t* dst,
                           std::span<const uint8_t> bytes,
                           bool* outUsedParallelPool) noexcept {
    if (bytes.empty()) {
        return;
    }
    if (bytes.size() < kParallelCopyPoolMinimumBytes) {
        StreamCopyPageNonTemporal(dst, bytes.data(), bytes.size());
#if defined(__aarch64__)
        asm volatile("dmb ishst" ::: "memory");
#endif
        return;
    }
    if (outUsedParallelPool != nullptr) {
        *outUsedParallelPool = true;
    }
#if defined(__SWITCH__)
    constexpr unsigned kAutoCaptureHelpers = 2U;
#else
    constexpr unsigned kAutoCaptureHelpers = 3U;
#endif
    constexpr size_t kChunkBytes = size_t{256U} << 10U;
    const size_t chunkCount = (bytes.size() + kChunkBytes - 1U) / kChunkBytes;
    const size_t activeHelpers = std::min<size_t>(
        kAutoCaptureHelpers, chunkCount > 1U ? chunkCount - 1U : 0U);
    if (activeHelpers == 0U) {
        StreamCopyPageNonTemporal(dst, bytes.data(), bytes.size());
#if defined(__aarch64__)
        asm volatile("dmb ishst" ::: "memory");
#endif
        return;
    }
    std::atomic<size_t> nextChunk{0U};
    auto stealChunks = [&]() {
        bool wroteAny = false;
        for (;;) {
            const size_t c = nextChunk.fetch_add(1U, std::memory_order_relaxed);
            if (c >= chunkCount) {
                break;
            }
            const size_t off = c * kChunkBytes;
            const size_t len = std::min(kChunkBytes, bytes.size() - off);
            StreamCopyPageNonTemporal(dst + off, bytes.data() + off, len);
            wroteAny = true;
        }
#if defined(__aarch64__)
        if (wroteAny) {
            asm volatile("dmb ishst" ::: "memory");
        }
#else
        (void)wroteAny;
#endif
    };
    GlobalParallelCopyPool().RunWorkStealing(activeHelpers, stealChunks);
}

bool CaptureV4SavestateSnapshot(
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    CapturedV4SavestateSnapshot& outSnapshot,
    std::string* error,
    bool deferMetaEncode = false,
    bool reuseStagingBuffers = false,
    size_t maxStagingBytes = 0U,
    uint64_t minFreeHeadroomBytes = 0U,
    bool* outSkippedLowRam = nullptr,
    uint64_t* outSlabAllocations = nullptr,
    bool deferHeavyWorkForAuto = false,
    bool* outUsedParallelPool = nullptr) {
    if (outSkippedLowRam != nullptr) {
        *outSkippedLowRam = false;
    }
    if (outSlabAllocations != nullptr) {
        *outSlabAllocations = 0U;
    }
    if (outUsedParallelPool != nullptr) {
        *outUsedParallelPool = false;
    }
    if (!reuseStagingBuffers) {
        outSnapshot = {};
    } else {
        outSnapshot.DeferredDocument = nlohmann::json();
        outSnapshot.DeferredRawCapture.reset();
        outSnapshot.DeferredSaveDataSnapshot.reset();
        outSnapshot.DeferredDspState.reset();
        outSnapshot.MetaBytes.clear();
        outSnapshot.MetaRawSize = 0U;
        outSnapshot.MetaHash64 = 0U;
        outSnapshot.TotalRawRamBytes = 0U;
        outSnapshot.RamRegionCount = 0U;
        outSnapshot.AnyReadOnlyOmitted = false;
    }
    const auto regionsInfo = process.Memory().Regions();
    if (regionsInfo.size() > std::numeric_limits<uint32_t>::max()) {
        SetError(error, "savestate has too many guest memory regions");
        return false;
    }
    uint64_t totalRawRamBytes = 0U;
    uint64_t totalWritableStagingBytes = 0U;
    uint64_t incrementalAllocBytes = 0U;
    for (size_t i = 0U; i < regionsInfo.size(); ++i) {
        const auto& region = regionsInfo[i];
        if (region.Size > kMaximumStatePayloadBytes - totalRawRamBytes) {
            SetError(error, "savestate RAM exceeds the supported size");
            return false;
        }
        totalRawRamBytes += region.Size;
        if (reuseStagingBuffers && !IsImmutableStaticCodeRegion(region)) {
            totalWritableStagingBytes += region.Size;
            const size_t existingCap =
                (i < outSnapshot.Regions.size())
                    ? outSnapshot.Regions[i].NonZeroPageBytes.capacity()
                    : 0U;
            if (region.Size > existingCap) {
                incrementalAllocBytes += region.Size;
            }
        }
    }
    if (reuseStagingBuffers) {
        const size_t effectiveMaxStaging =
            maxStagingBytes > 0U ? maxStagingBytes
                                 : kDefaultMaxAutoSavestateStagingBytes;
        if (totalWritableStagingBytes > effectiveMaxStaging) {
            if (outSkippedLowRam != nullptr) {
                *outSkippedLowRam = true;
            }
            SetError(error, "auto-savestate skipped: staging RAM budget exceeded");
            return false;
        }
#if defined(__SWITCH__)
        if (incrementalAllocBytes > 0U) {
            const uint64_t effectiveHeadroom =
                minFreeHeadroomBytes > 0U
                    ? minFreeHeadroomBytes
                    : kDefaultSwitchAutoSaveMinHeadroomBytes;
            uint64_t availableBytes = 0U;
            if (QuerySwitchAutoSaveAvailableRamBytes(&availableBytes)) {
                if (availableBytes <
                    incrementalAllocBytes + effectiveHeadroom) {
                    if (outSkippedLowRam != nullptr) {
                        *outSkippedLowRam = true;
                    }
                    SetError(error,
                             "auto-savestate skipped: Switch RAM headroom is tight");
                    return false;
                }
            }
        }
#else
        (void)minFreeHeadroomBytes;
        (void)incrementalAllocBytes;
#endif
    }
    nlohmann::json document;
#if defined(__SWITCH__)
    constexpr bool kIncludeSubmissionSoftCaches = false;
#else
    constexpr bool kIncludeSubmissionSoftCaches = true;
#endif
    const bool deferAllJsonToBackground = deferMetaEncode && deferHeavyWorkForAuto;
    if (deferAllJsonToBackground) {
        // Zero nlohmann::json DOM allocations on Core 0! Capture flat C++ POD/vector
        // snapshots here and construct the JSON document + msgpack on the background
        // AutoSavestateManager::WorkerLoop() thread.
        if (host.ParkedFileReadCount() != 0U) {
            SetError(error, "savestate capture requires no file read in flight");
            return false;
        }
        if (runtime.PicaVisualReplayState.size() >
                kMaximumPicaVisualReplayStateBytes ||
            runtime.PicaVisualReplayStateAvailable !=
                !runtime.PicaVisualReplayState.empty()) {
            SetError(error,
                     "savestate native PICA visual replay state is invalid");
            return false;
        }
        auto rawCapture = std::make_shared<SavestateInternal::RawSavestateCapture>();
        rawCapture->Data.Compatibility = compatibility;
        rawCapture->Data.Runtime = runtime;
        rawCapture->Data.Process = process.CaptureRawStateSnapshotWithoutMemory();
        rawCapture->Data.Host = host.CaptureRawStateSnapshot();
        rawCapture->Data.PicaFrontend = picaFrontend.CaptureRawStateSnapshot();
        rawCapture->Data.SubmissionQueue =
            submissionQueue.CaptureRawStateSnapshot(kIncludeSubmissionSoftCaches);
        rawCapture->Data.DspState = dspHle.CaptureRawStateSnapshot();
        if (runtime.SharedSaveDataSnapshot != nullptr) {
            rawCapture->Data.SaveDataSnapshot = runtime.SharedSaveDataSnapshot;
        } else if (runtime.SaveDataSnapshot.Present) {
            rawCapture->Data.SaveDataSnapshot =
                std::make_shared<CtrSaveDataSnapshot>(runtime.SaveDataSnapshot);
        }
        outSnapshot.DeferredRawCapture = std::move(rawCapture);
    } else {
        if (!BuildSavestateDocument(compatibility, runtime, process, host,
                                    picaFrontend, submissionQueue, dspHle,
                                    /*includeMemoryBytes=*/false, document, error,
                                    kIncludeSubmissionSoftCaches,
                                    /*deferDspAndSaveDataEncode=*/false)) {
            return false;
        }
    }
    for (const auto& overlay : runtime.GuestMemoryOverlays) {
        bool covered = false;
        for (const auto& region : regionsInfo) {
            const uint64_t base = region.BaseAddress;
            if (overlay.VirtualAddress < base ||
                overlay.Bytes.size() > region.Size ||
                static_cast<uint64_t>(overlay.VirtualAddress) - base >
                    region.Size - overlay.Bytes.size()) {
                continue;
            }
            covered = true;
            break;
        }
        if (!covered) {
            SetError(error,
                     "savestate framebuffer lies outside emulated memory");
            return false;
        }
    }

    outSnapshot.TotalRawRamBytes = totalRawRamBytes;
    outSnapshot.RamRegionCount = static_cast<uint32_t>(regionsInfo.size());
    if (outSnapshot.Regions.size() != regionsInfo.size()) {
        outSnapshot.Regions.resize(regionsInfo.size());
    }

    nlohmann::json* encodedRegionsPtr =
        deferAllJsonToBackground
            ? nullptr
            : &document.at("process").at("memory").at("regions");
    std::array<uint8_t, kStateV4PageSize> pageScratch;
    bool visitorFailed = false;
    size_t capturedRegionCount = 0U;
    const bool regionsOk = process.Memory().ForEachRegionBytes(
        [&](size_t index, const NativeA32MemoryRegionInfo& info,
            std::span<const uint8_t> bytes) -> bool {
            if (index >= regionsInfo.size() ||
                regionsInfo[index].BaseAddress != info.BaseAddress ||
                regionsInfo[index].Size != bytes.size()) {
                SetError(error,
                         "guest memory layout changed during savestate capture");
                visitorFailed = true;
                return false;
            }
            ++capturedRegionCount;
            auto& dst = outSnapshot.Regions[index];
            dst.ReadOnlyOmitted = false;
            dst.RawUnpacked = false;
            dst.PackedSegmentCount = 0U;
            dst.RegionHash64 = 0U;
            dst.RegionSize = bytes.size();
            if (bytes.empty()) {
                dst.Bitset.clear();
                dst.NonZeroPageBytes.SetSizeWithoutRealloc(0U);
                return true;
            }
            const uint64_t regionBase = info.BaseAddress;
            const uint64_t regionEnd = regionBase + bytes.size();
            bool regionHasOverlay = false;
            for (const auto& overlay : runtime.GuestMemoryOverlays) {
                if (overlay.Bytes.empty()) {
                    continue;
                }
                const uint64_t ovBegin = overlay.VirtualAddress;
                const uint64_t ovEnd = ovBegin + overlay.Bytes.size();
                if (ovBegin < regionEnd && ovEnd > regionBase) {
                    regionHasOverlay = true;
                    break;
                }
            }

            // Skip truly immutable static code/rodata segments when no overlay
            // targets them: store FNV-1a-64 hash in metadata and verify on load.
            // Host-updated read-only regions (shared_memory:hid, ctr_shared_page,
            // etc.) are always serialized so live input/clock ticks never cause
            // a read-only hash mismatch on load.
            if (IsImmutableStaticCodeRegion(info) && !regionHasOverlay) {
                dst.ReadOnlyOmitted = true;
                dst.RawUnpacked = false;
                dst.Bitset.clear();
                dst.NonZeroPageBytes.SetSizeWithoutRealloc(0U);
                // Skip byte-by-byte FNV-1a on hook-patched .rodata during fast
                // async saves (verified by base/size on load); cache immutable
                // executable .text hash once per process.
                dst.RegionHash64 =
                    (!info.Executable && info.Name == "rodata")
                        ? uint64_t{0U}
                        : CachedImmutableCodeHash(info, bytes);
                if (encodedRegionsPtr != nullptr) {
                    (*encodedRegionsPtr)[index]["stored_bytes"] = uint64_t{0U};
                    (*encodedRegionsPtr)[index]["region_hash64"] = dst.RegionHash64;
                    (*encodedRegionsPtr)[index]["read_only_omitted"] = true;
                }
                outSnapshot.AnyReadOnlyOmitted = true;
                return true;
            }

            // Allocate once without zero-fill (or reuse pre-allocated staging
            // slab for zero steady-state allocations on periodic auto-saves).
            if (reuseStagingBuffers) {
                bool allocatedFresh = false;
                if (!dst.NonZeroPageBytes.ReserveAndResize(bytes.size(),
                                                           &allocatedFresh)) {
                    if (outSkippedLowRam != nullptr) {
                        *outSkippedLowRam = true;
                    }
                    SetError(error, "out of memory capturing savestate region");
                    visitorFailed = true;
                    return false;
                }
                if (allocatedFresh && outSlabAllocations != nullptr) {
                    ++(*outSlabAllocations);
                }
            } else if (!dst.NonZeroPageBytes.Allocate(bytes.size())) {
                SetError(error, "out of memory capturing savestate region");
                visitorFailed = true;
                return false;
            } else if (outSlabAllocations != nullptr) {
                ++(*outSlabAllocations);
            }

            // Zero-stutter auto-save path: when staging buffers are reused and
            // no overlay is present, copy into flat RawUnpacked slabs so the
            // captured buffer immediately serves as the persistent shadow mirror
            // for subsequent < 0.25 ms incremental dirty-page auto-saves. Never
            // wake parallel copy helpers for regions smaller than 2 MiB.
            if (deferHeavyWorkForAuto) {
#if defined(__SWITCH__)
                constexpr unsigned kAutoCaptureHelpers = 2U;
#else
                constexpr unsigned kAutoCaptureHelpers = 3U;
#endif
                if (reuseStagingBuffers && !regionHasOverlay) {
                    dst.RawUnpacked = true;
                    dst.PackedSegmentCount = 0U;
                    dst.Bitset.clear();
                    CopyRawRegionFlatAuto(dst.NonZeroPageBytes.data(), bytes,
                                          outUsedParallelPool);
                    return true;
                }
                if (!regionHasOverlay &&
                    bytes.size() >= kParallelCopyPoolMinimumBytes) {
                    dst.RawUnpacked = false;
                    if (outUsedParallelPool != nullptr) {
                        *outUsedParallelPool = true;
                    }
                    (void)CaptureNonZeroPagesParallelSegmented(
                        bytes, dst.Bitset, dst.NonZeroPageBytes.data(),
                        dst.PackedSegments, dst.PackedSegmentCount,
                        kAutoCaptureHelpers);
                    return true;
                }
                dst.RawUnpacked = true;
                dst.PackedSegmentCount = 0U;
                dst.Bitset.clear();
                StreamCopyPageNonTemporal(dst.NonZeroPageBytes.data(), bytes.data(),
                                          bytes.size());
#if defined(__aarch64__)
                asm volatile("dmb ishst" ::: "memory");
#endif
                if (regionHasOverlay) {
                    for (const auto& overlay : runtime.GuestMemoryOverlays) {
                        if (overlay.Bytes.empty()) {
                            continue;
                        }
                        const uint64_t ovBegin = overlay.VirtualAddress;
                        const uint64_t ovEnd = ovBegin + overlay.Bytes.size();
                        if (ovBegin < regionEnd && ovEnd > regionBase) {
                            const uint64_t clipBegin =
                                std::max(regionBase, ovBegin);
                            const uint64_t clipEnd =
                                std::min(regionEnd, ovEnd);
                            std::memcpy(
                                dst.NonZeroPageBytes.data() +
                                    static_cast<size_t>(clipBegin - regionBase),
                                overlay.Bytes.data() +
                                    static_cast<size_t>(clipBegin - ovBegin),
                                static_cast<size_t>(clipEnd - clipBegin));
                        }
                    }
                }
                return true;
            }

            const size_t pageSize = kStateV4PageSize;
            const size_t pageCount = ((bytes.size() - 1U) / pageSize) + 1U;
            const size_t bitsetBytes = (pageCount + 7U) / 8U;
            dst.Bitset.assign(bitsetBytes, 0U);

            const auto pageSpanWithOverlays =
                [&](size_t pageStart,
                    size_t pageLen) -> std::span<const uint8_t> {
                std::span<const uint8_t> slice =
                    bytes.subspan(pageStart, pageLen);
                if (!regionHasOverlay) {
                    return slice;
                }
                const uint64_t pgBegin = regionBase + pageStart;
                const uint64_t pgEnd = pgBegin + pageLen;
                bool patched = false;
                for (const auto& overlay : runtime.GuestMemoryOverlays) {
                    if (overlay.Bytes.empty()) {
                        continue;
                    }
                    const uint64_t ovBegin = overlay.VirtualAddress;
                    const uint64_t ovEnd = ovBegin + overlay.Bytes.size();
                    if (ovBegin < pgEnd && ovEnd > pgBegin) {
                        if (!patched) {
                            std::memcpy(pageScratch.data(), slice.data(),
                                        pageLen);
                            patched = true;
                        }
                        const uint64_t clipBegin = std::max(pgBegin, ovBegin);
                        const uint64_t clipEnd = std::min(pgEnd, ovEnd);
                        std::memcpy(
                            pageScratch.data() +
                                static_cast<size_t>(clipBegin - pgBegin),
                            overlay.Bytes.data() +
                                static_cast<size_t>(clipBegin - ovBegin),
                            static_cast<size_t>(clipEnd - clipBegin));
                    }
                }
                return patched
                           ? std::span<const uint8_t>(pageScratch.data(),
                                                      pageLen)
                           : slice;
            };

            size_t writeCursor = 0U;
#if !defined(__SWITCH__)
            if (!regionHasOverlay && bytes.size() >= kParallelCaptureMinimumBytes) {
                // On desktop, split large non-overlaid regions across helper
                // cores. On Switch, spawning 0x3B pthreads allocates 4 MiB
                // stacks and priority-inverts the 0x2C game thread in join(),
                // while the single-pass L1-hot NEON scan+copy below runs in a
                // single DRAM read pass.
                writeCursor = CaptureNonZeroPagesParallel(
                    bytes, dst.Bitset, dst.NonZeroPageBytes.data(),
                    kParallelCaptureHelperThreads);
                if (reuseStagingBuffers) {
                    dst.NonZeroPageBytes.SetSizeWithoutRealloc(writeCursor);
                } else {
                    dst.NonZeroPageBytes.Truncate(writeCursor);
                }
                return true;
            }
#endif
            for (size_t p = 0U; p < pageCount; ++p) {
#if defined(__GNUC__) || defined(__clang__)
                if (p + 1U < pageCount) {
                    const size_t nextStart = (p + 1U) * pageSize;
                    __builtin_prefetch(bytes.data() + nextStart, 0, 0);
                    if (nextStart + 512U < bytes.size()) {
                        __builtin_prefetch(bytes.data() + nextStart + 512U, 0, 0);
                    }
                }
#endif
                const size_t pageStart = p * pageSize;
                const size_t pageLen =
                    std::min(pageSize, bytes.size() - pageStart);
                const auto pageSpan = pageSpanWithOverlays(pageStart, pageLen);
                if (!IsAllZeroPage(pageSpan)) {
                    dst.Bitset[p >> 3U] |= static_cast<uint8_t>(1U << (p & 7U));
                    std::memcpy(dst.NonZeroPageBytes.data() + writeCursor,
                                pageSpan.data(), pageLen);
                    writeCursor += pageLen;
                }
            }
            if (reuseStagingBuffers) {
                dst.NonZeroPageBytes.SetSizeWithoutRealloc(writeCursor);
            } else {
                dst.NonZeroPageBytes.Truncate(writeCursor);
            }
            return true;
        });
    if (!regionsOk) {
        if (!visitorFailed) {
            SetError(error,
                     "could not materialize guest memory for savestate");
        }
        return false;
    }
    if (capturedRegionCount != regionsInfo.size()) {
        SetError(error,
                 "guest memory region count changed during savestate capture");
        return false;
    }

    if (deferAllJsonToBackground) {
        outSnapshot.DeferredDocument = nlohmann::json();
        outSnapshot.MetaRawSize = 0U;
        outSnapshot.MetaHash64 = 0U;
        return true;
    }
    document.at("process").at("memory").at("write_generation") = 1U;
    if (deferMetaEncode) {
        outSnapshot.DeferredDocument = std::move(document);
        outSnapshot.MetaRawSize = 0U;
        outSnapshot.MetaHash64 = 0U;
        return true;
    }
    HangWatch::Advance();
    outSnapshot.MetaBytes = nlohmann::json::to_msgpack(document);
    if (outSnapshot.MetaBytes.empty() ||
        outSnapshot.MetaBytes.size() > kMaximumStreamingMetadataBytes) {
        SetError(error, "savestate metadata exceeds the supported size");
        return false;
    }
    outSnapshot.DeferredDocument = std::move(document);
    outSnapshot.MetaRawSize = outSnapshot.MetaBytes.size();
    outSnapshot.MetaHash64 = Fnv1a64(outSnapshot.MetaBytes);
    return true;
}

bool FlushV4SavestateSnapshotToDisk(
    const std::filesystem::path& path,
    const CapturedV4SavestateSnapshot& snapshot,
    bool tickHangWatch,
    bool cacheCompressedFile,
    uint64_t* outFileBytes,
    uint64_t* outSemanticFingerprint,
    double* outEncodeSeconds,
    double* outIoSeconds,
    std::string* error,
    V4FlushReusableBuffers* reusableBuffers) {
    std::filesystem::path temporary;
    bool temporaryCreated = false;
    const auto cleanupTemporary = [&]() {
        if (temporaryCreated && !temporary.empty()) {
            std::error_code cleanupError;
            std::filesystem::remove(temporary, cleanupError);
            temporaryCreated = false;
        }
    };
    const auto encodeStarted = std::chrono::steady_clock::now();

    std::vector<uint8_t> localEncodedMetaStorage;
    auto& encodedMetaStorage =
        reusableBuffers != nullptr ? reusableBuffers->EncodedMetaStorage
                                   : localEncodedMetaStorage;
    encodedMetaStorage.clear();
    std::span<const uint8_t> metaSpan = snapshot.MetaBytes;
    uint64_t metaRawSize = snapshot.MetaRawSize;
    uint64_t metaHash64 = snapshot.MetaHash64;
    if (metaSpan.empty() && !snapshot.DeferredDocument.is_null()) {
        encodedMetaStorage = nlohmann::json::to_msgpack(snapshot.DeferredDocument);
        if (encodedMetaStorage.empty() ||
            encodedMetaStorage.size() > kMaximumStreamingMetadataBytes) {
            SetError(error, "savestate metadata exceeds the supported size");
            return false;
        }
        metaSpan = encodedMetaStorage;
        metaRawSize = encodedMetaStorage.size();
        metaHash64 = Fnv1a64(encodedMetaStorage);
    }

    UniqueZstdCCtx localCctx;
    ZSTD_CCtx* cctxPtr = nullptr;
    if (reusableBuffers != nullptr) {
        if (!reusableBuffers->Cctx) {
            reusableBuffers->Cctx.reset(ZSTD_createCCtx());
        } else {
            (void)ZSTD_CCtx_reset(reusableBuffers->Cctx.get(),
                                  ZSTD_reset_session_only);
        }
        cctxPtr = reusableBuffers->Cctx.get();
    } else {
        localCctx.reset(ZSTD_createCCtx());
        cctxPtr = localCctx.get();
    }
    if (cctxPtr == nullptr) {
        SetError(error, "could not allocate savestate compression context");
        return false;
    }
    const int compressionLevel =
        reusableBuffers != nullptr ? reusableBuffers->CompressionLevel
                                   : kStateFastCompressionLevel;
    if (const size_t levelErr = ZSTD_CCtx_setParameter(
            cctxPtr, ZSTD_c_compressionLevel, compressionLevel);
        ZSTD_isError(levelErr) != 0U) {
        SetError(error, std::string("savestate compression setup failed: ") +
                            ZSTD_getErrorName(levelErr));
        return false;
    }
    if (const size_t checksumErr =
            ZSTD_CCtx_setParameter(cctxPtr, ZSTD_c_checksumFlag, 1);
        ZSTD_isError(checksumErr) != 0U) {
        SetError(error, std::string("savestate compression setup failed: ") +
                            ZSTD_getErrorName(checksumErr));
        return false;
    }
    // Auto-save on Switch stays strictly single-threaded on its pinned Core 2
    // priority-0x3B worker so zstd never spawns unpinned threads onto Core 0.
    const int nbWorkers =
        (reusableBuffers != nullptr && reusableBuffers->SingleThreadedZstd) ? 0
                                                                            : 2;
    (void)ZSTD_CCtx_setParameter(cctxPtr, ZSTD_c_nbWorkers, nbWorkers);

    std::shared_ptr<std::vector<uint8_t>> ownedCompressedFile;
    std::vector<uint8_t>* compressedFilePtr = nullptr;
    if (reusableBuffers != nullptr && !cacheCompressedFile) {
        compressedFilePtr = &reusableBuffers->CompressedFile;
        compressedFilePtr->clear();
        if (compressedFilePtr->capacity() < kStateV4HeaderSize + (2U << 20U)) {
            compressedFilePtr->reserve(kStateV4HeaderSize + (2U << 20U));
        }
        compressedFilePtr->resize(kStateV4HeaderSize, 0U);
    } else {
        ownedCompressedFile = std::make_shared<std::vector<uint8_t>>();
        ownedCompressedFile->reserve(kStateV4HeaderSize + (2U << 20U));
        ownedCompressedFile->resize(kStateV4HeaderSize, 0U);
        compressedFilePtr = ownedCompressedFile.get();
    }

    const size_t desiredOutBytes =
        std::max<size_t>(kStreamingChunkBytes, ZSTD_CStreamOutSize());
    std::vector<uint8_t> localOutStorage;
    auto& outStorage =
        reusableBuffers != nullptr ? reusableBuffers->OutStorage
                                   : localOutStorage;
    if (outStorage.size() < desiredOutBytes) {
        outStorage.resize(desiredOutBytes);
    }
    uint64_t metaCompSize = 0U;
    uint64_t ramCompSize = 0U;
    uint64_t bytesSinceHangTick = 0U;
    uint64_t bytesSincePace = 0U;
    const bool paceBackgroundIo =
        reusableBuffers != nullptr && reusableBuffers->PaceBackgroundIo;
    const std::atomic<bool>* paceSuppressed =
        reusableBuffers != nullptr ? reusableBuffers->PaceSuppressed : nullptr;
    std::array<uint8_t, 4> ramTrailer{};

    const auto streamToBuffer = [&](std::span<const uint8_t> chunk,
                                    ZSTD_EndDirective mode,
                                    uint64_t& frameCompBytes,
                                    bool trackTrailer) -> bool {
        if (tickHangWatch && !chunk.empty()) {
            bytesSinceHangTick += chunk.size();
            if (bytesSinceHangTick >= kHangWatchTickIntervalBytes) {
                HangWatch::Advance();
                bytesSinceHangTick = 0U;
            }
        }
        ZSTD_inBuffer inBuf{
            chunk.empty() ? nullptr : chunk.data(),
            chunk.size(),
            0U,
        };
        bool finished = false;
        do {
            ZSTD_outBuffer outBuf{outStorage.data(), outStorage.size(), 0U};
            const size_t remaining =
                ZSTD_compressStream2(cctxPtr, &outBuf, &inBuf, mode);
            if (ZSTD_isError(remaining) != 0U) {
                SetError(error, std::string("savestate compression failed: ") +
                                    ZSTD_getErrorName(remaining));
                return false;
            }
            if (outBuf.pos > 0U) {
                if (outBuf.pos > kMaximumStatePayloadBytes - frameCompBytes) {
                    SetError(error,
                             "savestate compressed payload exceeds the "
                             "supported size");
                    return false;
                }
                if (trackTrailer) {
                    if (outBuf.pos >= 4U) {
                        std::memcpy(ramTrailer.data(),
                                    outStorage.data() + outBuf.pos - 4U, 4U);
                    } else {
                        const size_t keep = 4U - outBuf.pos;
                        std::memmove(ramTrailer.data(),
                                     ramTrailer.data() + outBuf.pos, keep);
                        std::memcpy(ramTrailer.data() + keep, outStorage.data(),
                                    outBuf.pos);
                    }
                }
                compressedFilePtr->insert(compressedFilePtr->end(),
                                          outStorage.data(),
                                          outStorage.data() + outBuf.pos);
                frameCompBytes += outBuf.pos;
            }
            finished = (mode == ZSTD_e_end) ? (remaining == 0U)
                                            : (inBuf.pos == inBuf.size);
        } while (!finished);
        if (paceBackgroundIo && !chunk.empty()) {
            bytesSincePace += chunk.size();
            if (bytesSincePace >= kStreamingChunkBytes) {
                bytesSincePace = 0U;
                PaceAutoSaveBackgroundChunk(true, paceSuppressed);
            }
        }
        return true;
    };

    // Frame 1: independent Zstd frame for metadata (with XXH64 checksum).
    for (size_t offset = 0U; offset < metaSpan.size();
         offset += kStreamingChunkBytes) {
        const size_t chunkLen =
            std::min(kStreamingChunkBytes, metaSpan.size() - offset);
        if (!streamToBuffer(metaSpan.subspan(offset, chunkLen),
                            ZSTD_e_continue, metaCompSize, false)) {
            return false;
        }
    }
    if (!streamToBuffer({}, ZSTD_e_end, metaCompSize, false)) {
        return false;
    }
    if (reusableBuffers != nullptr) {
        encodedMetaStorage.clear();
    } else {
        std::vector<uint8_t>{}.swap(encodedMetaStorage);
    }

    if (const size_t resetErr =
            ZSTD_CCtx_reset(cctxPtr, ZSTD_reset_session_only);
        ZSTD_isError(resetErr) != 0U) {
        SetError(error, std::string("savestate compression reset failed: ") +
                            ZSTD_getErrorName(resetErr));
        return false;
    }

    // Frame 2: sparse 4 KiB-paged writable guest RAM (skipping verified RO).
    for (const auto& region : snapshot.Regions) {
        if (region.ReadOnlyOmitted || region.RegionSize == 0U) {
            continue;
        }
        if (region.RawUnpacked) {
            if (region.NonZeroPageBytes.size() != region.RegionSize) {
                SetError(error, "savestate raw region snapshot size mismatch");
                return false;
            }
            const size_t pageSize = kStateV4PageSize;
            const size_t pageCount = ((region.RegionSize - 1U) / pageSize) + 1U;
            const size_t bitsetBytes = (pageCount + 7U) / 8U;
            std::vector<uint8_t> localBitset;
            auto& bitset = reusableBuffers != nullptr
                               ? reusableBuffers->ScratchBitset
                               : localBitset;
            bitset.assign(bitsetBytes, 0U);
            const uint8_t* const rawData = region.NonZeroPageBytes.data();
            for (size_t p = 0U; p < pageCount; ++p) {
                const size_t pageStart = p * pageSize;
                const size_t pageLen =
                    std::min(pageSize, region.RegionSize - pageStart);
                if (!IsAllZeroPage(
                        std::span<const uint8_t>(rawData + pageStart, pageLen))) {
                    bitset[p >> 3U] |= static_cast<uint8_t>(1U << (p & 7U));
                }
                if (paceBackgroundIo && ((p + 1U) & 63U) == 0U) {
                    PaceAutoSaveBackgroundChunk(true, paceSuppressed);
                }
            }
            if (!streamToBuffer(bitset, ZSTD_e_continue, ramCompSize, true)) {
                return false;
            }
            size_t p = 0U;
            while (p < pageCount) {
                if ((bitset[p >> 3U] &
                     static_cast<uint8_t>(1U << (p & 7U))) == 0U) {
                    ++p;
                    continue;
                }
                const size_t runStart = p * pageSize;
                size_t runBytes = 0U;
                while (p < pageCount &&
                       (bitset[p >> 3U] &
                        static_cast<uint8_t>(1U << (p & 7U))) != 0U) {
                    const size_t pageStart = p * pageSize;
                    runBytes +=
                        std::min(pageSize, region.RegionSize - pageStart);
                    ++p;
                }
                for (size_t off = 0U; off < runBytes;
                     off += kStreamingChunkBytes) {
                    const size_t chunkLen =
                        std::min(kStreamingChunkBytes, runBytes - off);
                    if (!streamToBuffer(
                            std::span<const uint8_t>(
                                rawData + runStart + off, chunkLen),
                            ZSTD_e_continue, ramCompSize, true)) {
                        return false;
                    }
                }
            }
            continue;
        }
        if (!streamToBuffer(region.Bitset, ZSTD_e_continue, ramCompSize,
                            true)) {
            return false;
        }
        if (region.PackedSegmentCount > 0U) {
            for (size_t segIdx = 0U;
                 segIdx < region.PackedSegmentCount &&
                 segIdx < region.PackedSegments.size();
                 ++segIdx) {
                const auto& seg = region.PackedSegments[segIdx];
                for (size_t off = 0U; off < seg.Length;
                     off += kStreamingChunkBytes) {
                    const size_t chunkLen =
                        std::min(kStreamingChunkBytes, seg.Length - off);
                    if (!streamToBuffer(
                            std::span<const uint8_t>(
                                region.NonZeroPageBytes.data() + seg.Offset + off,
                                chunkLen),
                            ZSTD_e_continue, ramCompSize, true)) {
                        return false;
                    }
                }
            }
        } else {
            for (size_t off = 0U; off < region.NonZeroPageBytes.size();
                 off += kStreamingChunkBytes) {
                const size_t chunkLen = std::min(
                    kStreamingChunkBytes, region.NonZeroPageBytes.size() - off);
                if (!streamToBuffer(
                        std::span<const uint8_t>(
                            region.NonZeroPageBytes.data() + off, chunkLen),
                        ZSTD_e_continue, ramCompSize, true)) {
                    return false;
                }
            }
        }
    }

    if (!streamToBuffer({}, ZSTD_e_end, ramCompSize, true)) {
        return false;
    }
    if (reusableBuffers == nullptr) {
        std::vector<uint8_t>{}.swap(localOutStorage);
        localCctx.reset();
    }

    if (metaCompSize == 0U || ramCompSize == 0U) {
        SetError(error, "savestate compressed stream is empty");
        return false;
    }

    StateContainerHeader finalHdr{};
    finalHdr.Version = kStateVersionFastStreaming;
    finalHdr.HeaderSize = kStateV4HeaderSize;
    finalHdr.Flags =
        kStateV4FlagSparsePages |
        (snapshot.AnyReadOnlyOmitted ? kStateV4FlagSkipReadOnlyRegions : 0U);
    finalHdr.PageSize = kStateV4PageSize;
    finalHdr.RamRegionCount = snapshot.RamRegionCount;
    finalHdr.Reserved = 0U;
    finalHdr.MetaRawSize = metaRawSize;
    finalHdr.MetaCompSize = metaCompSize;
    finalHdr.RamCompSize = ramCompSize;
    finalHdr.TotalRawRamBytes = snapshot.TotalRawRamBytes;
    const auto finalHeaderBytes = EncodeStateHeaderV4(finalHdr);
    std::memcpy(compressedFilePtr->data(), finalHeaderBytes.data(),
                finalHeaderBytes.size());

    const double encodeSeconds = SecondsSince(encodeStarted);
    const auto ioStarted = std::chrono::steady_clock::now();

    std::error_code directoryError;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), directoryError);
    }
    if (directoryError) {
        SetError(error, "could not create savestate directory: " +
                            directoryError.message());
        return false;
    }

    temporary = path;
    temporary += ".tmp";
    {
        std::vector<char> localFileIoBuffer;
        auto& fileIoBuffer =
            reusableBuffers != nullptr ? reusableBuffers->FileIoBuffer
                                       : localFileIoBuffer;
        if (fileIoBuffer.size() != kSavestateIoBufferBytes) {
            fileIoBuffer.resize(kSavestateIoBufferBytes);
        }
        std::ofstream output;
        output.rdbuf()->pubsetbuf(
            fileIoBuffer.data(),
            static_cast<std::streamsize>(fileIoBuffer.size()));
        output.open(temporary, std::ios::binary | std::ios::trunc);
        temporaryCreated = true;
        bool writeOk = static_cast<bool>(output);
        if (writeOk) {
            if (paceBackgroundIo) {
                for (size_t off = 0U; off < compressedFilePtr->size();
                     off += kStreamingChunkBytes) {
                    const size_t chunkLen = std::min(
                        kStreamingChunkBytes, compressedFilePtr->size() - off);
                    if (!output.write(
                            reinterpret_cast<const char*>(
                                compressedFilePtr->data() + off),
                            static_cast<std::streamsize>(chunkLen))) {
                        writeOk = false;
                        break;
                    }
                    if (off + chunkLen < compressedFilePtr->size()) {
                        PaceAutoSaveBackgroundChunk(true, paceSuppressed);
                    }
                }
            } else {
                writeOk = static_cast<bool>(output.write(
                    reinterpret_cast<const char*>(compressedFilePtr->data()),
                    static_cast<std::streamsize>(compressedFilePtr->size())));
            }
        }
        if (!writeOk) {
            output.close();
            cleanupTemporary();
            SetError(error, "could not write savestate file");
            return false;
        }
        output.flush();
        if (!output) {
            output.close();
            cleanupTemporary();
            SetError(error, "could not flush savestate file");
            return false;
        }
        output.close();
    }
    if (tickHangWatch) {
        HangWatch::Advance();
    }
    if (!ReplaceStateFile(temporary, path, error)) {
        cleanupTemporary();
        return false;
    }
    temporaryCreated = false;
    const double ioSeconds = SecondsSince(ioStarted);

    const uint64_t finalFileBytes = compressedFilePtr->size();
    if (cacheCompressedFile && ownedCompressedFile) {
        GlobalHotSavestateCache().Store(path, std::move(ownedCompressedFile));
    }

    uint64_t semanticFingerprint = metaHash64;
    UpdateFnv1a64(semanticFingerprint, ramTrailer);
    if (outFileBytes != nullptr) {
        *outFileBytes = finalFileBytes;
    }
    if (outSemanticFingerprint != nullptr) {
        *outSemanticFingerprint = semanticFingerprint;
    }
    if (outEncodeSeconds != nullptr) {
        *outEncodeSeconds = encodeSeconds;
    }
    if (outIoSeconds != nullptr) {
        *outIoSeconds = ioSeconds;
    }
    return true;
}

bool WriteSavestateThumbnailInternal(const std::filesystem::path& thumbPath,
                                     std::span<const uint8_t> rgba8,
                                     uint32_t width,
                                     uint32_t height,
                                     ZSTD_CCtx* reusableCctx,
                                     std::vector<uint8_t>* reusableFilterScratch,
                                     std::vector<uint8_t>* reusableScratch,
                                     uint64_t* outFileBytes,
                                     std::string* error) {
    if (outFileBytes != nullptr) {
        *outFileBytes = 0U;
    }
    if (thumbPath.empty() || width == 0U || height == 0U ||
        width > kSavestateThumbMaxDimension ||
        height > kSavestateThumbMaxDimension) {
        SetError(error, "savestate thumbnail parameters are invalid");
        return false;
    }
    const size_t pixelCount =
        static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t expectedBytes = pixelCount * 4U;
    if (rgba8.size() != expectedBytes) {
        SetError(error, "savestate thumbnail byte size mismatch");
        return false;
    }

    UniqueZstdCCtx localCctx;
    ZSTD_CCtx* cctx = reusableCctx;
    if (cctx == nullptr) {
        localCctx.reset(ZSTD_createCCtx());
        cctx = localCctx.get();
        if (cctx == nullptr) {
            SetError(error, "could not allocate Zstd context for thumbnail");
            return false;
        }
    }
    (void)ZSTD_CCtx_reset(cctx, ZSTD_reset_session_and_parameters);
    (void)ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel,
                                 kSavestateThumbCompressionLevel);
    (void)ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);
    (void)ZSTD_CCtx_setParameter(cctx, ZSTD_c_nbWorkers, 0);

    // Lossless 4-plane horizontal Sub filter (R, G, B, A planes) dramatically
    // improves Zstd compression on 240x135 3D game previews (~12-25 KB vs ~90 KB)
    // while keeping bit-exact RGBA8 round-tripping and ~0.05 ms encode cost.
    std::vector<uint8_t> localFilter;
    auto& filtered =
        reusableFilterScratch != nullptr ? *reusableFilterScratch : localFilter;
    filtered.resize(expectedBytes);
    uint8_t* planeR = filtered.data();
    uint8_t* planeG = planeR + pixelCount;
    uint8_t* planeB = planeG + pixelCount;
    uint8_t* planeA = planeB + pixelCount;
    for (uint32_t y = 0U; y < height; ++y) {
        const size_t rowPx = static_cast<size_t>(y) * static_cast<size_t>(width);
        uint8_t prevR = 0U, prevG = 0U, prevB = 0U, prevA = 0U;
        for (uint32_t x = 0U; x < width; ++x) {
            const size_t idx = rowPx + x;
            const uint8_t* p = rgba8.data() + idx * 4U;
            planeR[idx] = static_cast<uint8_t>(p[0] - prevR);
            planeG[idx] = static_cast<uint8_t>(p[1] - prevG);
            planeB[idx] = static_cast<uint8_t>(p[2] - prevB);
            planeA[idx] = static_cast<uint8_t>(p[3] - prevA);
            prevR = p[0];
            prevG = p[1];
            prevB = p[2];
            prevA = p[3];
        }
    }

    const size_t maxPayload = ZSTD_compressBound(expectedBytes);
    std::vector<uint8_t> localScratch;
    auto& buf = reusableScratch != nullptr ? *reusableScratch : localScratch;
    buf.resize(kSavestateThumbHeaderBytes + maxPayload);

    const size_t compressedSize = ZSTD_compress2(
        cctx, buf.data() + kSavestateThumbHeaderBytes, maxPayload,
        filtered.data(), filtered.size());
    if (ZSTD_isError(compressedSize) != 0U || compressedSize == 0U ||
        compressedSize > kSavestateThumbMaxCompressedBytes) {
        SetError(error,
                 std::string("savestate thumbnail compression failed: ") +
                     ZSTD_getErrorName(compressedSize));
        return false;
    }
    buf.resize(kSavestateThumbHeaderBytes + compressedSize);

    // 20-byte header: magic("STTH"), u16 version, u16 flags, u32 w, u32 h, u32 payloadSize.
    std::memcpy(buf.data(), kSavestateThumbMagic.data(), kSavestateThumbMagic.size());
    const auto writeLe16 = [&](size_t off, uint16_t v) {
        buf[off + 0U] = static_cast<uint8_t>(v & 0xFFU);
        buf[off + 1U] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    };
    const auto writeLe32 = [&](size_t off, uint32_t v) {
        buf[off + 0U] = static_cast<uint8_t>(v & 0xFFU);
        buf[off + 1U] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
        buf[off + 2U] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
        buf[off + 3U] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
    };
    writeLe16(4U, kSavestateThumbVersion);
    writeLe16(6U, kSavestateThumbFlagPlanarSub);
    writeLe32(8U, width);
    writeLe32(12U, height);
    writeLe32(16U, static_cast<uint32_t>(compressedSize));

    std::error_code dirEc;
    if (!thumbPath.parent_path().empty()) {
        std::filesystem::create_directories(thumbPath.parent_path(), dirEc);
        if (dirEc) {
            SetError(error, "could not create thumbnail directory: " + dirEc.message());
            return false;
        }
    }
    auto temporary = thumbPath;
    temporary += ".tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output ||
            !output.write(reinterpret_cast<const char*>(buf.data()),
                          static_cast<std::streamsize>(buf.size()))) {
            output.close();
            std::error_code rmEc;
            std::filesystem::remove(temporary, rmEc);
            SetError(error, "could not write savestate thumbnail file");
            return false;
        }
        output.flush();
        if (!output) {
            output.close();
            std::error_code rmEc;
            std::filesystem::remove(temporary, rmEc);
            SetError(error, "could not flush savestate thumbnail file");
            return false;
        }
        output.close();
    }
    if (!ReplaceStateFile(temporary, thumbPath, error)) {
        std::error_code rmEc;
        std::filesystem::remove(temporary, rmEc);
        return false;
    }
    if (outFileBytes != nullptr) {
        *outFileBytes = static_cast<uint64_t>(buf.size());
    }
    return true;
}

} // namespace

bool SaveSavestateThumbnailRgba8(const std::filesystem::path& thumbPath,
                                 std::span<const uint8_t> rgba8,
                                 uint32_t width,
                                 uint32_t height,
                                 uint64_t* outFileBytes,
                                 std::string* error) {
    try {
        return WriteSavestateThumbnailInternal(
            thumbPath, rgba8, width, height, nullptr, nullptr, nullptr,
            outFileBytes, error);
    } catch (const std::exception& ex) {
        SetError(error, std::string("savestate thumbnail save failed: ") + ex.what());
        return false;
    }
}

bool LoadSavestateThumbnailRgba8(const std::filesystem::path& thumbPath,
                                 std::vector<uint8_t>& outRgba,
                                 uint32_t& outWidth,
                                 uint32_t& outHeight,
                                 std::string* error) {
    outRgba.clear();
    outWidth = 0U;
    outHeight = 0U;
    if (thumbPath.empty()) {
        SetError(error, "savestate thumbnail path is empty");
        return false;
    }
    std::error_code ec;
    const uint64_t fileSize = std::filesystem::file_size(thumbPath, ec);
    if (ec || fileSize <= kSavestateThumbHeaderBytes ||
        fileSize > kSavestateThumbHeaderBytes + kSavestateThumbMaxCompressedBytes) {
        SetError(error, "savestate thumbnail file missing or invalid size");
        return false;
    }
    std::ifstream input(thumbPath, std::ios::binary);
    if (!input) {
        SetError(error, "could not open savestate thumbnail file");
        return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(fileSize));
    if (!input.read(reinterpret_cast<char*>(raw.data()),
                    static_cast<std::streamsize>(raw.size()))) {
        SetError(error, "could not read savestate thumbnail file");
        return false;
    }
    if (std::memcmp(raw.data(), kSavestateThumbMagic.data(),
                    kSavestateThumbMagic.size()) != 0) {
        SetError(error, "savestate thumbnail magic mismatch");
        return false;
    }
    const auto readLe16 = [&](size_t off) -> uint16_t {
        return static_cast<uint16_t>(raw[off]) |
               static_cast<uint16_t>(static_cast<uint16_t>(raw[off + 1U]) << 8U);
    };
    const auto readLe32 = [&](size_t off) -> uint32_t {
        return static_cast<uint32_t>(raw[off]) |
               (static_cast<uint32_t>(raw[off + 1U]) << 8U) |
               (static_cast<uint32_t>(raw[off + 2U]) << 16U) |
               (static_cast<uint32_t>(raw[off + 3U]) << 24U);
    };
    const uint16_t version = readLe16(4U);
    const uint16_t flags = readLe16(6U);
    const uint32_t width = readLe32(8U);
    const uint32_t height = readLe32(12U);
    const uint32_t payloadSize = readLe32(16U);
    if (version != kSavestateThumbVersion ||
        (flags != 0U && flags != kSavestateThumbFlagPlanarSub) ||
        width == 0U || height == 0U ||
        width > kSavestateThumbMaxDimension ||
        height > kSavestateThumbMaxDimension ||
        payloadSize == 0U ||
        static_cast<uint64_t>(kSavestateThumbHeaderBytes) + payloadSize != fileSize) {
        SetError(error, "savestate thumbnail header is invalid");
        return false;
    }
    const size_t pixelCount =
        static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t expectedRgbaBytes = pixelCount * 4U;
    std::vector<uint8_t> decoded(expectedRgbaBytes);
    const size_t result = ZSTD_decompress(
        decoded.data(), decoded.size(),
        raw.data() + kSavestateThumbHeaderBytes, payloadSize);
    if (ZSTD_isError(result) != 0U || result != expectedRgbaBytes) {
        SetError(error, "savestate thumbnail decompression failed");
        return false;
    }
    if (flags == kSavestateThumbFlagPlanarSub) {
        outRgba.resize(expectedRgbaBytes);
        const uint8_t* planeR = decoded.data();
        const uint8_t* planeG = planeR + pixelCount;
        const uint8_t* planeB = planeG + pixelCount;
        const uint8_t* planeA = planeB + pixelCount;
        for (uint32_t y = 0U; y < height; ++y) {
            const size_t rowPx = static_cast<size_t>(y) * static_cast<size_t>(width);
            uint8_t curR = 0U, curG = 0U, curB = 0U, curA = 0U;
            for (uint32_t x = 0U; x < width; ++x) {
                const size_t idx = rowPx + x;
                curR = static_cast<uint8_t>(curR + planeR[idx]);
                curG = static_cast<uint8_t>(curG + planeG[idx]);
                curB = static_cast<uint8_t>(curB + planeB[idx]);
                curA = static_cast<uint8_t>(curA + planeA[idx]);
                uint8_t* dst = outRgba.data() + idx * 4U;
                dst[0] = curR;
                dst[1] = curG;
                dst[2] = curB;
                dst[3] = curA;
            }
        }
    } else {
        outRgba = std::move(decoded);
    }
    outWidth = width;
    outHeight = height;
    return true;
}

bool IsAsyncSavestatePending() noexcept {
    return GlobalAsyncSavestate().IsPending();
}

bool IsAutoSavestatePending() noexcept {
    return GlobalAutoSavestate().IsPending();
}

bool JoinPendingAutoSavestate(std::string* error) noexcept {
    return GlobalAutoSavestate().Join(error);
}

void ReleaseAutoSavestateResources() noexcept {
    GlobalAutoSavestate().ReleaseResources();
}

bool ConsumeAutoSavestateCompleted(bool* outSuccess,
                                   std::filesystem::path* outPath,
                                   std::string* outError) noexcept {
    return GlobalAutoSavestate().ConsumeCompleted(outSuccess, outPath, outError);
}

AutoSavestateMetrics GetAutoSavestateMetrics() noexcept {
    return GlobalAutoSavestate().SnapshotMetrics();
}

void ResetAutoSavestateMetricsForTest() noexcept {
    GlobalAutoSavestate().ResetMetricsForTest();
}

bool JoinPendingAsyncSavestate(std::string* error) noexcept {
    const bool manualOk = GlobalAsyncSavestate().Join(error);
    const bool autoOk = GlobalAutoSavestate().Join(error);
    return manualOk && autoOk;
}

AutoSavestateStatus TrySaveNativeA32StateAutoAsync(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    const AutoSavestateOptions& options,
    NativeA32SavestateIoResult* result,
    std::string* error) {
    auto& mgr = GlobalAutoSavestate();
    if (result != nullptr) {
        *result = {};
    }
    if (path.empty()) {
        SetError(error, "auto-savestate output path is empty");
        return AutoSavestateStatus::Failed;
    }
    // Never block the game thread on any in-flight manual or automatic flush,
    // parked host file read, or non-quiescent PICA submission queue.
    if (GlobalAsyncSavestate().IsPending() || mgr.IsPending() ||
        host.ParkedFileReadCount() != 0U || !submissionQueue.IsQuiescent()) {
        std::scoped_lock metricsLock(mgr.MetricsMutex);
        ++mgr.Metrics.SkippedBusyCount;
        return AutoSavestateStatus::SkippedBusy;
    }

    try {
        // Non-blocking ownership check before touching StagingSnapshot or ShadowMirror.
        {
            std::unique_lock lock(mgr.JobMutex, std::try_to_lock);
            if (!lock.owns_lock() || mgr.HasJob || mgr.HasWarmJob ||
                mgr.HasWarmSaveDataJob || mgr.IsPending()) {
                std::scoped_lock metricsLock(mgr.MetricsMutex);
                ++mgr.Metrics.SkippedBusyCount;
                return AutoSavestateStatus::SkippedBusy;
            }
        }

        if (mgr.ShadowInvalidatePending.exchange(false, std::memory_order_acq_rel)) {
            mgr.ShadowMirror.Invalidate();
            std::scoped_lock metricsLock(mgr.MetricsMutex);
            mgr.Metrics.ShadowMirrorValid = false;
        }

        const auto captureStarted = std::chrono::steady_clock::now();
        bool skippedLowRam = false;
        uint64_t slabAllocations = 0U;
        bool usedParallelPool = false;
        bool usedIncrementalShadow = false;
        uint64_t dirtyPagesCopied = 0U;
        uint64_t dirtyBytesCopied = 0U;
        // Pages dirty since BaseGen that a pre-sync slice already copied.
        uint64_t presyncedPagesSkipped = 0U;

        const auto& memory = process.Memory();
        std::vector<AutoSavestateShadowMirror::RegionKey> currentLayout;
        std::vector<NativeA32MemoryRegionInfo> currentInfos;
        std::vector<std::span<const uint8_t>> currentSpans;
        uint64_t totalRawRamBytes = 0U;
        uint64_t totalWritableStagingBytes = 0U;
        uint64_t totalWritablePages = 0U;
        bool rawRamOverflow = false;
        (void)memory.ForEachRegionRawBytesWithoutMaterialize(
            [&](size_t, const NativeA32MemoryRegionInfo& info,
                std::span<const uint8_t> bytes) -> bool {
                const bool omitted = IsImmutableStaticCodeRegion(info);
                currentLayout.push_back(AutoSavestateShadowMirror::RegionKey{
                    info.BaseAddress,
                    bytes.size(),
                    info.Writable,
                    info.Executable,
                    omitted,
                    bytes.data(),
                });
                currentInfos.push_back(info);
                currentSpans.push_back(bytes);
                if (bytes.size() > kMaximumStatePayloadBytes - totalRawRamBytes) {
                    rawRamOverflow = true;
                    return false;
                }
                totalRawRamBytes += bytes.size();
                if (!omitted && !bytes.empty()) {
                    totalWritableStagingBytes += bytes.size();
                    totalWritablePages +=
                        ((bytes.size() - 1U) / kStateV4PageSize) + 1U;
                }
                return true;
            });

        if (rawRamOverflow) {
            SetError(error, "savestate RAM exceeds the supported size");
            return AutoSavestateStatus::Failed;
        }

        // Check MaxStagingBytes budget before taking the incremental fast path
        // so low-memory caps are honored without invalidating the shadow mirror.
        if (options.ReuseStagingBuffers) {
            const size_t effectiveMaxStaging =
                options.MaxStagingBytes > 0U
                    ? options.MaxStagingBytes
                    : kDefaultMaxAutoSavestateStagingBytes;
            if (totalWritableStagingBytes > effectiveMaxStaging) {
                SetError(error, "auto-savestate skipped: staging RAM budget exceeded");
                std::scoped_lock metricsLock(mgr.MetricsMutex);
                ++mgr.Metrics.SkippedLowMemoryCount;
                return AutoSavestateStatus::SkippedLowMemory;
            }
        }

        const uint64_t finalCert = memory.GlobalWriteCertificateAcquire();
        bool canUseShadowMirror =
            options.ReuseStagingBuffers &&
            runtime.GuestMemoryOverlays.empty() &&
            mgr.ShadowMirror.Valid &&
            mgr.ShadowMirror.BoundMemory == &memory &&
            finalCert != 0U &&
            finalCert >= mgr.ShadowMirror.BaseGen &&
            mgr.ShadowMirror.Layout == currentLayout &&
            mgr.StagingSnapshot.Regions.size() == currentLayout.size();
        if (canUseShadowMirror) {
            for (size_t i = 0U; i < currentLayout.size(); ++i) {
                const auto& key = currentLayout[i];
                if (key.Omitted || key.Size == 0U) {
                    continue;
                }
                const auto& dst = mgr.StagingSnapshot.Regions[i];
                if (!dst.RawUnpacked || dst.RegionSize != key.Size ||
                    dst.NonZeroPageBytes.size() != key.Size ||
                    dst.NonZeroPageBytes.data() == nullptr) {
                    canUseShadowMirror = false;
                    break;
                }
            }
        }

        if (canUseShadowMirror) {
            if (runtime.PicaVisualReplayState.size() >
                    kMaximumPicaVisualReplayStateBytes ||
                runtime.PicaVisualReplayStateAvailable !=
                    !runtime.PicaVisualReplayState.empty()) {
                SetError(error,
                         "savestate native PICA visual replay state is invalid");
                return AutoSavestateStatus::Failed;
            }
            if (!memory.MaterializeDeferredWrites()) {
                SetError(error,
                         "could not materialize guest memory for savestate");
                return AutoSavestateStatus::Failed;
            }
#if defined(__SWITCH__)
            constexpr bool kIncludeSubmissionSoftCaches = false;
#else
            constexpr bool kIncludeSubmissionSoftCaches = true;
#endif
            auto rawCapture =
                std::make_shared<SavestateInternal::RawSavestateCapture>();
            rawCapture->Data.Compatibility = compatibility;
            rawCapture->Data.Runtime = runtime;
            rawCapture->Data.Process =
                process.CaptureRawStateSnapshotWithoutMemory();
            rawCapture->Data.Host = host.CaptureRawStateSnapshot();
            rawCapture->Data.PicaFrontend =
                picaFrontend.CaptureRawStateSnapshot();
            rawCapture->Data.SubmissionQueue =
                submissionQueue.CaptureRawStateSnapshot(
                    kIncludeSubmissionSoftCaches);
            rawCapture->Data.DspState = dspHle.CaptureRawStateSnapshot();
            if (runtime.SharedSaveDataSnapshot != nullptr) {
                rawCapture->Data.SaveDataSnapshot =
                    runtime.SharedSaveDataSnapshot;
            } else if (runtime.SaveDataSnapshot.Present) {
                rawCapture->Data.SaveDataSnapshot =
                    std::make_shared<CtrSaveDataSnapshot>(
                        runtime.SaveDataSnapshot);
            }

            mgr.StagingSnapshot.DeferredDocument = nlohmann::json();
            mgr.StagingSnapshot.DeferredRawCapture = std::move(rawCapture);
            mgr.StagingSnapshot.DeferredSaveDataSnapshot.reset();
            mgr.StagingSnapshot.DeferredDspState.reset();
            mgr.StagingSnapshot.MetaBytes.clear();
            mgr.StagingSnapshot.MetaRawSize = 0U;
            mgr.StagingSnapshot.MetaHash64 = 0U;
            mgr.StagingSnapshot.TotalRawRamBytes = totalRawRamBytes;
            mgr.StagingSnapshot.RamRegionCount =
                static_cast<uint32_t>(currentLayout.size());
            mgr.StagingSnapshot.AnyReadOnlyOmitted = false;

            auto& dirtyPages = mgr.ShadowMirror.DirtyPageScratch;
            dirtyPages.clear();
            const uint64_t baseGen = mgr.ShadowMirror.BaseGen;

            for (size_t regionIdx = 0U; regionIdx < currentLayout.size();
                 ++regionIdx) {
                const auto& key = currentLayout[regionIdx];
                auto& dst = mgr.StagingSnapshot.Regions[regionIdx];
                dst.RegionSize = key.Size;
                dst.PackedSegmentCount = 0U;
                dst.Bitset.clear();
                if (key.Size == 0U) {
                    dst.ReadOnlyOmitted = false;
                    dst.RawUnpacked = false;
                    dst.NonZeroPageBytes.SetSizeWithoutRealloc(0U);
                    continue;
                }
                if (key.Omitted) {
                    dst.ReadOnlyOmitted = true;
                    dst.RawUnpacked = false;
                    dst.NonZeroPageBytes.SetSizeWithoutRealloc(0U);
                    dst.RegionHash64 =
                        (!key.Executable && currentInfos[regionIdx].Name == "rodata")
                            ? uint64_t{0U}
                            : CachedImmutableCodeHash(currentInfos[regionIdx],
                                                      currentSpans[regionIdx]);
                    mgr.StagingSnapshot.AnyReadOnlyOmitted = true;
                    continue;
                }
                dst.ReadOnlyOmitted = false;
                dst.RawUnpacked = true;
                const size_t pageCount =
                    ((key.Size - 1U) / kStateV4PageSize) + 1U;
                if ((key.BaseAddress & kGuestPageMask) == 0U) {
                    const size_t baseGuestPage =
                        static_cast<size_t>(key.BaseAddress) >>
                        kGuestPageShift;
                    for (size_t p = 0U; p < pageCount; ++p) {
                        const uint64_t pageGen =
                            memory.GuestPageWriteGeneration(baseGuestPage + p);
                        if (pageGen <= baseGen) {
                            continue;
                        }
                        if (pageGen <= mgr.ShadowMirror.SyncedGenOf(regionIdx, p)) {
                            ++presyncedPagesSkipped;
                            continue;
                        }
                        {
                            const size_t pageStart = p * kStateV4PageSize;
                            const size_t pageLen = std::min<size_t>(
                                kStateV4PageSize, key.Size - pageStart);
                            dirtyPages.emplace_back(regionIdx, p);
                            dirtyBytesCopied += pageLen;
                        }
                    }
                } else {
                    for (size_t p = 0U; p < pageCount; ++p) {
                        const size_t pageStart = p * kStateV4PageSize;
                        const size_t pageLen =
                            std::min<size_t>(kStateV4PageSize, key.Size - pageStart);
                        bool unusedDeferred = false;
                        uint64_t unusedMinGen = 0U;
                        const uint64_t pageGen = QueryV4PageWriteGen(
                            memory, key.BaseAddress, pageStart, pageLen,
                            unusedDeferred, unusedMinGen);
                        if (pageGen > baseGen &&
                            pageGen <= mgr.ShadowMirror.SyncedGenOf(regionIdx, p)) {
                            ++presyncedPagesSkipped;
                        } else if (pageGen > baseGen) {
                            dirtyPages.emplace_back(regionIdx, p);
                            dirtyBytesCopied += pageLen;
                        }
                    }
                }
            }

            dirtyPagesCopied = dirtyPages.size();
            if (!dirtyPages.empty()) {
                if (dirtyBytesCopied < kParallelCopyPoolMinimumBytes) {
                    usedParallelPool = false;
                    for (const auto& [regionIdx, p] : dirtyPages) {
                        const size_t pageStart = p * kStateV4PageSize;
                        const size_t pageLen = std::min<size_t>(
                            kStateV4PageSize,
                            currentLayout[regionIdx].Size - pageStart);
                        StreamCopyPageNonTemporal(
                            mgr.StagingSnapshot.Regions[regionIdx]
                                    .NonZeroPageBytes.data() +
                                pageStart,
                            currentSpans[regionIdx].data() + pageStart,
                            pageLen);
                    }
#if defined(__aarch64__)
                    asm volatile("dmb ishst" ::: "memory");
#endif
                } else {
                    usedParallelPool = true;
#if defined(__SWITCH__)
                    constexpr unsigned kAutoDirtyHelpers = 2U;
#else
                    constexpr unsigned kAutoDirtyHelpers = 3U;
#endif
                    constexpr size_t kPagesPerBatch = 16U;
                    const size_t batchCount =
                        (dirtyPages.size() + kPagesPerBatch - 1U) /
                        kPagesPerBatch;
                    const size_t activeHelpers = std::min<size_t>(
                        kAutoDirtyHelpers,
                        batchCount > 1U ? batchCount - 1U : 0U);
                    std::atomic<size_t> nextBatch{0U};
                    auto stealDirty = [&]() {
                        bool wroteAny = false;
                        for (;;) {
                            const size_t b = nextBatch.fetch_add(
                                1U, std::memory_order_relaxed);
                            if (b >= batchCount) {
                                break;
                            }
                            const size_t beginIdx = b * kPagesPerBatch;
                            const size_t endIdx = std::min(
                                dirtyPages.size(), beginIdx + kPagesPerBatch);
                            for (size_t idx = beginIdx; idx < endIdx; ++idx) {
                                const auto [regionIdx, p] = dirtyPages[idx];
                                const size_t pageStart = p * kStateV4PageSize;
                                const size_t pageLen = std::min<size_t>(
                                    kStateV4PageSize,
                                    currentLayout[regionIdx].Size - pageStart);
                                StreamCopyPageNonTemporal(
                                    mgr.StagingSnapshot.Regions[regionIdx]
                                            .NonZeroPageBytes.data() +
                                        pageStart,
                                    currentSpans[regionIdx].data() + pageStart,
                                    pageLen);
                                wroteAny = true;
                            }
                        }
#if defined(__aarch64__)
                        if (wroteAny) {
                            asm volatile("dmb ishst" ::: "memory");
                        }
#else
                        (void)wroteAny;
#endif
                    };
                    if (activeHelpers > 0U) {
                        GlobalParallelCopyPool().RunWorkStealing(
                            activeHelpers, stealDirty);
                    } else {
                        stealDirty();
                    }
                }
            }

            mgr.ShadowMirror.BaseGen = finalCert;
            mgr.ShadowMirror.SweepActive = false;
            mgr.ShadowMirror.SweepRegionIdx = 0U;
            mgr.ShadowMirror.SweepPageIdx = 0U;
            mgr.ShadowMirror.PreSyncReady = false;
            usedIncrementalShadow = true;
        } else {
            mgr.ShadowMirror.Invalidate();
            const uint64_t preCopyCert = memory.GlobalWriteCertificateAcquire();
            if (!CaptureV4SavestateSnapshot(
                    compatibility, runtime, process, host, picaFrontend,
                    submissionQueue, dspHle, mgr.StagingSnapshot, error,
                    /*deferMetaEncode=*/true,
                    /*reuseStagingBuffers=*/options.ReuseStagingBuffers,
                    options.MaxStagingBytes, options.MinFreeHeadroomBytes,
                    &skippedLowRam, &slabAllocations,
                    /*deferHeavyWorkForAuto=*/true,
                    &usedParallelPool)) {
                if (skippedLowRam) {
                    std::scoped_lock metricsLock(mgr.MetricsMutex);
                    ++mgr.Metrics.SkippedLowMemoryCount;
                    mgr.Metrics.ShadowMirrorValid = false;
                    return AutoSavestateStatus::SkippedLowMemory;
                }
                std::scoped_lock metricsLock(mgr.MetricsMutex);
                mgr.Metrics.ShadowMirrorValid = false;
                return AutoSavestateStatus::Failed;
            }
            dirtyPagesCopied = totalWritablePages;
            dirtyBytesCopied = totalWritableStagingBytes;
            const uint64_t postCopyCert = memory.GlobalWriteCertificateAcquire();
            if (options.ReuseStagingBuffers &&
                runtime.GuestMemoryOverlays.empty() &&
                preCopyCert != 0U && postCopyCert >= preCopyCert &&
                mgr.StagingSnapshot.Regions.size() == currentLayout.size()) {
                bool allRawUnpacked = true;
                for (size_t i = 0U; i < currentLayout.size(); ++i) {
                    const auto& key = currentLayout[i];
                    if (key.Omitted || key.Size == 0U) {
                        continue;
                    }
                    const auto& dst = mgr.StagingSnapshot.Regions[i];
                    if (!dst.RawUnpacked || dst.RegionSize != key.Size ||
                        dst.NonZeroPageBytes.size() != key.Size ||
                        dst.NonZeroPageBytes.data() == nullptr) {
                        allRawUnpacked = false;
                        break;
                    }
                }
                if (allRawUnpacked) {
                    mgr.ShadowMirror.BoundMemory = &memory;
                    mgr.ShadowMirror.Layout = std::move(currentLayout);
                    mgr.ShadowMirror.Valid = true;
                    mgr.ShadowMirror.BaseGen = preCopyCert;
                    mgr.ShadowMirror.Seeding = false;
                    mgr.ShadowMirror.SweepActive = false;
                    mgr.ShadowMirror.PreSyncReady = false;
                }
            }
        }
        const double captureSeconds = SecondsSince(captureStarted);
        const uint64_t payloadBytes =
            mgr.StagingSnapshot.MetaRawSize +
            mgr.StagingSnapshot.TotalRawRamBytes;

        // Stage optional RGBA8 rewind preview into the reusable buffer with
        // zero steady-state allocations after the first capture.
        uint64_t thumbAllocations = 0U;
        const bool hasValidThumb =
            options.ThumbnailWidth > 0U &&
            options.ThumbnailHeight > 0U &&
            options.ThumbnailWidth <= kSavestateThumbMaxDimension &&
            options.ThumbnailHeight <= kSavestateThumbMaxDimension &&
            options.ThumbnailRgba8.size() ==
                static_cast<size_t>(options.ThumbnailWidth) *
                    options.ThumbnailHeight * 4U;
        if (hasValidThumb) {
            const size_t prevCap = mgr.PendingThumbRgba.capacity();
            if (prevCap < options.ThumbnailRgba8.size()) {
                mgr.PendingThumbRgba.reserve(options.ThumbnailRgba8.size());
                ++thumbAllocations;
            }
            mgr.PendingThumbRgba.assign(options.ThumbnailRgba8.begin(),
                                        options.ThumbnailRgba8.end());
            mgr.PendingThumbWidth = options.ThumbnailWidth;
            mgr.PendingThumbHeight = options.ThumbnailHeight;
        } else {
            mgr.PendingThumbRgba.clear();
            mgr.PendingThumbWidth = 0U;
            mgr.PendingThumbHeight = 0U;
        }

        {
            std::scoped_lock metricsLock(mgr.MetricsMutex);
            mgr.Metrics.LastCaptureSeconds = captureSeconds;
            mgr.Metrics.LastPayloadBytes = payloadBytes;
            mgr.Metrics.StagingAllocations += slabAllocations;
            mgr.Metrics.ThumbStagingAllocations += thumbAllocations;
            mgr.Metrics.ShadowMirrorValid = mgr.ShadowMirror.Valid;
            if (usedIncrementalShadow) {
                ++mgr.Metrics.ShadowIncrementalCaptures;
            } else {
                ++mgr.Metrics.ShadowFullFallbackCaptures;
            }
            mgr.Metrics.LastDirtyPagesCopied = dirtyPagesCopied;
            mgr.Metrics.LastDirtyBytesCopied = dirtyBytesCopied;
            mgr.Metrics.LastCaptureUsedParallelPool = usedParallelPool;
            mgr.Metrics.LastPresyncSkippedPages = presyncedPagesSkipped;
            mgr.Metrics.LastCaptureIncremental = usedIncrementalShadow;
        }
        {
            std::scoped_lock lock(mgr.JobMutex);
            mgr.EnsureWorkerStartedLocked();
            mgr.PendingPath = path;
            mgr.PendingTestDelayMs = options.TestWorkerDelayMs;
            mgr.PendingReuseBuffers = options.ReuseStagingBuffers;
            mgr.PendingOnWriteSucceeded = options.OnWriteSucceededBackground;
            mgr.CompletedPending.store(false, std::memory_order_release);
            mgr.Busy.store(true, std::memory_order_release);
            mgr.HasJob = true;
        }
        mgr.JobCv.notify_one();

        if (result != nullptr) {
            result->PayloadBytes = payloadBytes;
            result->FileBytes = 0U;
            result->CaptureSeconds = captureSeconds;
        }
        return AutoSavestateStatus::Started;
    } catch (const std::exception& exception) {
        SetError(error, std::string("auto-savestate capture failed: ") +
                            exception.what());
        return AutoSavestateStatus::Failed;
    }
}

bool ConsumeAsyncSavestateCompleted(bool* outSuccess,
                                    std::string* outError) noexcept {
    return GlobalAsyncSavestate().ConsumeCompleted(outSuccess, outError);
}

void ClearHotSavestateCache() noexcept {
    GlobalHotSavestateCache().Clear();
    ClearHotRawSavestateCache();
}

size_t HotSavestateCacheEntryCountForTest() noexcept {
    return GlobalHotSavestateCache().EntryCount();
}

void WarmAutoSavestateStagingAsync(
    const NativeA32Process& process,
    const std::filesystem::path& saveDataDir,
    CtrSaveJournal* saveJournal,
    uint64_t saveMutationGeneration) noexcept {
    try {
        auto& mgr = GlobalAutoSavestate();
        std::unique_lock lock(mgr.JobMutex, std::try_to_lock);
        if (!lock.owns_lock() || mgr.HasJob || mgr.HasWarmJob ||
            mgr.HasWarmSaveDataJob || mgr.Busy.load(std::memory_order_acquire)) {
            return;
        }
        std::vector<size_t> regionSizes;
        std::vector<WarmImmutableCodeSpan> codeSpans;
        uint64_t totalBytes = 0U;
        (void)process.Memory().ForEachRegionRawBytesWithoutMaterialize(
            [&](size_t, const NativeA32MemoryRegionInfo& info,
                std::span<const uint8_t> bytes) -> bool {
                if (bytes.empty() || IsImmutableStaticCodeRegion(info)) {
                    regionSizes.push_back(0U);
                    if (!bytes.empty() && info.Executable && !info.Writable) {
                        codeSpans.push_back(WarmImmutableCodeSpan{
                            info.BaseAddress, bytes.data(), bytes.size()});
                    }
                } else {
                    regionSizes.push_back(bytes.size());
                    totalBytes += bytes.size();
                }
                return true;
            });
        bool slabsAlreadyWarmed =
            mgr.StagingWarmed &&
            mgr.StagingSnapshot.Regions.size() == regionSizes.size();
        if (slabsAlreadyWarmed) {
            for (size_t i = 0U; i < regionSizes.size(); ++i) {
                if (regionSizes[i] > 0U &&
                    mgr.StagingSnapshot.Regions[i].NonZeroPageBytes.capacity() <
                        regionSizes[i]) {
                    slabsAlreadyWarmed = false;
                    break;
                }
            }
        }
        if (slabsAlreadyWarmed) {
            lock.unlock();
            if (!saveDataDir.empty() && saveJournal != nullptr) {
                WarmAutoSavestateSaveDataAsync(saveDataDir, saveJournal,
                                               saveMutationGeneration);
            }
            return;
        }
        if (totalBytes == 0U || totalBytes > kDefaultMaxAutoSavestateStagingBytes) {
            mgr.StagingWarmed = true;
            return;
        }
#if defined(__SWITCH__)
        uint64_t avail = 0U;
        if (QuerySwitchAutoSaveAvailableRamBytes(&avail) &&
            avail < totalBytes + kDefaultSwitchAutoSaveMinHeadroomBytes) {
            return;
        }
#endif
        mgr.EnsureWorkerStartedLocked();
        mgr.PendingWarmRegionSizes = std::move(regionSizes);
        mgr.PendingWarmCodeSpans = std::move(codeSpans);
        if (!saveDataDir.empty() && saveJournal != nullptr &&
            !saveJournal->HasPendingAsyncCommits()) {
            const uint64_t gen = saveMutationGeneration != 0U
                                     ? saveMutationGeneration
                                     : saveJournal->MutationGeneration();
            mgr.PendingWarmSaveDir = saveDataDir;
            mgr.PendingWarmSaveJournal = saveJournal;
            mgr.PendingWarmSaveGen = gen;
            std::scoped_lock warmLock(mgr.WarmSaveDataMutex);
            mgr.LastQueuedWarmSaveDir = saveDataDir;
            mgr.LastQueuedWarmSaveJournal = saveJournal;
            mgr.LastQueuedWarmSaveGen = gen;
        } else {
            mgr.PendingWarmSaveDir.clear();
            mgr.PendingWarmSaveJournal = nullptr;
            mgr.PendingWarmSaveGen = 0U;
        }
        mgr.StagingWarmed = true;
        mgr.HasWarmJob = true;
        mgr.Busy.store(true, std::memory_order_release);
        lock.unlock();
        mgr.JobCv.notify_one();
    } catch (...) {
    }
}

void WarmAutoSavestateSaveDataAsync(
    const std::filesystem::path& saveDataDir,
    CtrSaveJournal* saveJournal,
    uint64_t saveMutationGeneration) noexcept {
    try {
        if (saveDataDir.empty() || saveJournal == nullptr ||
            saveJournal->HasPendingAsyncCommits()) {
            return;
        }
        const uint64_t gen = saveMutationGeneration != 0U
                                 ? saveMutationGeneration
                                 : saveJournal->MutationGeneration();
        auto& mgr = GlobalAutoSavestate();
        {
            std::unique_lock warmLock(mgr.WarmSaveDataMutex, std::try_to_lock);
            if (!warmLock.owns_lock()) {
                return;
            }
            if ((mgr.WarmedSaveData.Valid &&
                 mgr.WarmedSaveData.Journal == saveJournal &&
                 mgr.WarmedSaveData.Generation == gen &&
                 mgr.WarmedSaveData.SaveDir == saveDataDir &&
                 mgr.WarmedSaveData.Snapshot != nullptr) ||
                (mgr.LastQueuedWarmSaveJournal == saveJournal &&
                 mgr.LastQueuedWarmSaveGen == gen &&
                 mgr.LastQueuedWarmSaveDir == saveDataDir)) {
                return;
            }
        }
        std::unique_lock lock(mgr.JobMutex, std::try_to_lock);
        if (!lock.owns_lock() || mgr.HasJob || mgr.HasWarmJob ||
            mgr.HasWarmSaveDataJob || mgr.Busy.load(std::memory_order_acquire)) {
            return;
        }
        mgr.EnsureWorkerStartedLocked();
        mgr.PendingWarmSaveDir = saveDataDir;
        mgr.PendingWarmSaveJournal = saveJournal;
        mgr.PendingWarmSaveGen = gen;
        {
            std::scoped_lock warmLock(mgr.WarmSaveDataMutex);
            mgr.LastQueuedWarmSaveDir = saveDataDir;
            mgr.LastQueuedWarmSaveJournal = saveJournal;
            mgr.LastQueuedWarmSaveGen = gen;
        }
        mgr.HasWarmSaveDataJob = true;
        mgr.Busy.store(true, std::memory_order_release);
        lock.unlock();
        mgr.JobCv.notify_one();
    } catch (...) {
    }
}

bool TryAdoptWarmedAutoSavestateSaveData(
    const std::filesystem::path& saveDataDir,
    const CtrSaveJournal* saveJournal,
    uint64_t saveMutationGeneration,
    CtrSaveDataSnapshotCache* cache) noexcept {
    try {
        if (cache == nullptr || saveDataDir.empty() || saveJournal == nullptr ||
            saveJournal->HasPendingAsyncCommits()) {
            return false;
        }
        const uint64_t gen = saveMutationGeneration != 0U
                                 ? saveMutationGeneration
                                 : saveJournal->MutationGeneration();
        if (cache->Valid && cache->Journal == saveJournal &&
            cache->Generation == gen && cache->Snapshot != nullptr &&
            cache->SaveDir == saveDataDir) {
            return false;
        }
        auto& mgr = GlobalAutoSavestate();
        std::unique_lock warmLock(mgr.WarmSaveDataMutex, std::try_to_lock);
        if (!warmLock.owns_lock() || !mgr.WarmedSaveData.Valid ||
            mgr.WarmedSaveData.Journal != saveJournal ||
            mgr.WarmedSaveData.Generation != gen ||
            mgr.WarmedSaveData.Snapshot == nullptr ||
            mgr.WarmedSaveData.SaveDir != saveDataDir) {
            return false;
        }
        cache->SaveDir = saveDataDir;
        cache->Journal = saveJournal;
        cache->Generation = gen;
        cache->Snapshot = mgr.WarmedSaveData.Snapshot;
        cache->Valid = true;
        return true;
    } catch (...) {
        return false;
    }
}

void InvalidateAutoSavestateShadowMirror() noexcept {
    auto& mgr = GlobalAutoSavestate();
    mgr.ShadowInvalidatePending.store(true, std::memory_order_release);
    std::unique_lock lock(mgr.JobMutex, std::try_to_lock);
    if (lock.owns_lock() && !mgr.HasJob && !mgr.HasWarmJob &&
        !mgr.HasWarmSaveDataJob && !mgr.Busy.load(std::memory_order_acquire)) {
        mgr.ShadowMirror.Invalidate();
        mgr.ShadowInvalidatePending.store(false, std::memory_order_release);
        lock.unlock();
        std::scoped_lock metricsLock(mgr.MetricsMutex);
        mgr.Metrics.ShadowMirrorValid = false;
    }
}

void TickAutoSavestateShadowMirror(const NativeA32Process& process,
                                   bool inPreSyncWindow) noexcept {
    try {
        auto& mgr = GlobalAutoSavestate();
        if (GlobalAsyncSavestate().IsPending() || mgr.IsPending()) {
            return;
        }
        {
            std::unique_lock lock(mgr.JobMutex, std::try_to_lock);
            if (!lock.owns_lock() || mgr.HasJob || mgr.HasWarmJob ||
                mgr.HasWarmSaveDataJob || mgr.IsPending()) {
                return;
            }
        }
        if (mgr.ShadowInvalidatePending.exchange(false, std::memory_order_acq_rel)) {
            mgr.ShadowMirror.Invalidate();
            std::scoped_lock metricsLock(mgr.MetricsMutex);
            mgr.Metrics.ShadowMirrorValid = false;
        }

        const auto& memory = process.Memory();
        const uint64_t cert = memory.GlobalWriteCertificateAcquire();
        if (cert == 0U) {
            if (mgr.ShadowMirror.Valid || mgr.ShadowMirror.Seeding) {
                mgr.ShadowMirror.Invalidate();
                std::scoped_lock metricsLock(mgr.MetricsMutex);
                mgr.Metrics.ShadowMirrorValid = false;
            }
            return;
        }

        std::vector<AutoSavestateShadowMirror::RegionKey> currentLayout;
        std::vector<std::span<const uint8_t>> currentSpans;
        uint64_t totalWritableBytes = 0U;
        (void)memory.ForEachRegionRawBytesWithoutMaterialize(
            [&](size_t, const NativeA32MemoryRegionInfo& info,
                std::span<const uint8_t> bytes) -> bool {
                const bool omitted = IsImmutableStaticCodeRegion(info);
                currentLayout.push_back(AutoSavestateShadowMirror::RegionKey{
                    info.BaseAddress,
                    bytes.size(),
                    info.Writable,
                    info.Executable,
                    omitted,
                    bytes.data(),
                });
                currentSpans.push_back(bytes);
                if (!omitted && !bytes.empty()) {
                    totalWritableBytes += bytes.size();
                }
                return true;
            });

        if (currentLayout.empty() || totalWritableBytes == 0U ||
            totalWritableBytes > kDefaultMaxAutoSavestateStagingBytes) {
            return;
        }

        // Only mirror into slabs already pre-allocated and demand-touched off
        // Core 0 (never trigger multi-megabyte allocation/page-fault stalls here).
        if (mgr.StagingSnapshot.Regions.size() != currentLayout.size()) {
            return;
        }
        for (size_t i = 0U; i < currentLayout.size(); ++i) {
            const auto& key = currentLayout[i];
            if (key.Omitted || key.Size == 0U) {
                continue;
            }
            if (mgr.StagingSnapshot.Regions[i].NonZeroPageBytes.capacity() <
                key.Size) {
                return;
            }
        }

        if (!mgr.ShadowMirror.Valid) {
            if (!mgr.ShadowMirror.Seeding ||
                mgr.ShadowMirror.BoundMemory != &memory ||
                mgr.ShadowMirror.Layout != currentLayout ||
                cert < mgr.ShadowMirror.SeedStartGen) {
                for (size_t i = 0U; i < currentLayout.size(); ++i) {
                    const auto& key = currentLayout[i];
                    auto& dst = mgr.StagingSnapshot.Regions[i];
                    dst.RegionSize = key.Size;
                    dst.PackedSegmentCount = 0U;
                    dst.Bitset.clear();
                    dst.RegionHash64 = 0U;
                    if (key.Omitted || key.Size == 0U) {
                        dst.ReadOnlyOmitted = key.Omitted && key.Size > 0U;
                        dst.RawUnpacked = false;
                        dst.NonZeroPageBytes.SetSizeWithoutRealloc(0U);
                    } else {
                        dst.ReadOnlyOmitted = false;
                        dst.RawUnpacked = true;
                        if (!dst.NonZeroPageBytes.ReserveAndResize(key.Size)) {
                            mgr.ShadowMirror.Invalidate();
                            return;
                        }
                    }
                }
                mgr.ShadowMirror.BoundMemory = &memory;
                mgr.ShadowMirror.Layout = std::move(currentLayout);
                mgr.ShadowMirror.Valid = false;
                mgr.ShadowMirror.BaseGen = 0U;
                mgr.ShadowMirror.Seeding = true;
                mgr.ShadowMirror.SeedStartGen = cert;
                mgr.ShadowMirror.SeedSafeGen = cert;
                mgr.ShadowMirror.SeedRegionIdx = 0U;
                mgr.ShadowMirror.SeedPageIdx = 0U;
                mgr.ShadowMirror.SweepActive = false;
                if (!mgr.ShadowMirror.ResetPageSync()) {
                    mgr.ShadowMirror.Invalidate();
                    return;
                }
            }

            const size_t pageBudget = inPreSyncWindow
                                          ? kShadowSeedPreSyncPagesPerFrame
                                          : kShadowSeedPagesPerFrame;
            size_t pagesCopied = 0U;
            while (mgr.ShadowMirror.SeedRegionIdx < mgr.ShadowMirror.Layout.size() &&
                   pagesCopied < pageBudget) {
                const size_t rIdx = mgr.ShadowMirror.SeedRegionIdx;
                const auto& key = mgr.ShadowMirror.Layout[rIdx];
                if (key.Omitted || key.Size == 0U) {
                    ++mgr.ShadowMirror.SeedRegionIdx;
                    mgr.ShadowMirror.SeedPageIdx = 0U;
                    continue;
                }
                const size_t pageCount =
                    ((key.Size - 1U) / kStateV4PageSize) + 1U;
                uint8_t* const dstBase =
                    mgr.StagingSnapshot.Regions[rIdx].NonZeroPageBytes.data();
                const uint8_t* const srcBase = currentSpans[rIdx].data();
                while (mgr.ShadowMirror.SeedPageIdx < pageCount &&
                       pagesCopied < pageBudget) {
                    const size_t p = mgr.ShadowMirror.SeedPageIdx;
                    const size_t pageStart = p * kStateV4PageSize;
                    const size_t pageLen =
                        std::min<size_t>(kStateV4PageSize, key.Size - pageStart);
                    bool anyDeferred = false;
                    uint64_t minDeferredGen = 0U;
                    // Read before the copy (see PageSyncedGen).
                    const uint64_t genBefore = QueryV4PageWriteGen(
                        memory, key.BaseAddress, pageStart, pageLen,
                        anyDeferred, minDeferredGen);
                    if (anyDeferred) {
                        if (minDeferredGen == 0U) {
                            mgr.ShadowMirror.Invalidate();
                            return;
                        }
                        mgr.ShadowMirror.SeedSafeGen = std::min(
                            mgr.ShadowMirror.SeedSafeGen, minDeferredGen - 1U);
                    } else {
                        StreamCopyPageNonTemporal(dstBase + pageStart,
                                                  srcBase + pageStart, pageLen);
                        mgr.ShadowMirror.NoteSynced(rIdx, p, genBefore);
                        ++pagesCopied;
                    }
                    ++mgr.ShadowMirror.SeedPageIdx;
                }
                if (mgr.ShadowMirror.SeedPageIdx >= pageCount) {
                    ++mgr.ShadowMirror.SeedRegionIdx;
                    mgr.ShadowMirror.SeedPageIdx = 0U;
                }
            }
#if defined(__aarch64__)
            if (pagesCopied > 0U) {
                asm volatile("dmb ishst" ::: "memory");
            }
#endif
            const bool completed =
                mgr.ShadowMirror.SeedRegionIdx >= mgr.ShadowMirror.Layout.size();
            if (completed) {
                mgr.ShadowMirror.Seeding = false;
                mgr.ShadowMirror.Valid = true;
                mgr.ShadowMirror.BaseGen = mgr.ShadowMirror.SeedSafeGen;
                mgr.ShadowMirror.PreSyncReady = true;
            }
            {
                std::scoped_lock metricsLock(mgr.MetricsMutex);
                ++mgr.Metrics.ShadowSeedSlices;
                mgr.Metrics.ShadowMirrorValid = mgr.ShadowMirror.Valid;
            }
            return;
        }

        // ShadowMirror is valid: verify layout and certificate monotonicity.
        if (mgr.ShadowMirror.BoundMemory != &memory ||
            mgr.ShadowMirror.Layout != currentLayout ||
            cert < mgr.ShadowMirror.BaseGen) {
            mgr.ShadowMirror.Invalidate();
            std::scoped_lock metricsLock(mgr.MetricsMutex);
            mgr.Metrics.ShadowMirrorValid = false;
            return;
        }
        if (!mgr.ShadowMirror.PageSyncMatchesLayout() &&
            !mgr.ShadowMirror.ResetPageSync()) {
            mgr.ShadowMirror.Invalidate();
            std::scoped_lock metricsLock(mgr.MetricsMutex);
            mgr.Metrics.ShadowMirrorValid = false;
            return;
        }
        if (!inPreSyncWindow) {
            mgr.ShadowMirror.SweepActive = false;
            return;
        }
        if (!mgr.ShadowMirror.SweepActive) {
            if (cert == mgr.ShadowMirror.BaseGen && !memory.HasDeferredWrites()) {
                mgr.ShadowMirror.PreSyncReady = true;
                return;
            }
            // A new sweep keeps PreSyncReady: with per-page synced
            // generations a capture in the middle of a sweep copies only the
            // pages written since their own last copy, so a completed sweep
            // stays good until the next capture.
            mgr.ShadowMirror.SweepActive = true;
            mgr.ShadowMirror.SweepStartGen = cert;
            mgr.ShadowMirror.SweepSafeGen = cert;
            mgr.ShadowMirror.SweepRegionIdx = 0U;
            mgr.ShadowMirror.SweepPageIdx = 0U;
        }

        const uint64_t baseGen = mgr.ShadowMirror.BaseGen;
        const bool hasDeferred = memory.HasDeferredWrites();
        size_t dirtyCopied = 0U;
        size_t dirtyBytes = 0U;
        // Strict byte budget: a page is copied only if it still fits.
        const auto budgetLeft = [&]() noexcept {
            return dirtyBytes + kStateV4PageSize <= kShadowPreSyncDirtyBytesPerFrame;
        };
        while (mgr.ShadowMirror.SweepRegionIdx < mgr.ShadowMirror.Layout.size() &&
               budgetLeft()) {
            const size_t rIdx = mgr.ShadowMirror.SweepRegionIdx;
            const auto& key = mgr.ShadowMirror.Layout[rIdx];
            if (key.Omitted || key.Size == 0U) {
                ++mgr.ShadowMirror.SweepRegionIdx;
                mgr.ShadowMirror.SweepPageIdx = 0U;
                continue;
            }
            const size_t pageCount = ((key.Size - 1U) / kStateV4PageSize) + 1U;
            uint8_t* const dstBase =
                mgr.StagingSnapshot.Regions[rIdx].NonZeroPageBytes.data();
            const uint8_t* const srcBase = currentSpans[rIdx].data();
            const bool aligned =
                (key.BaseAddress & kGuestPageMask) == 0U;
            const size_t baseGuestPage =
                static_cast<size_t>(key.BaseAddress) >>
                kGuestPageShift;
            while (mgr.ShadowMirror.SweepPageIdx < pageCount && budgetLeft()) {
                const size_t p = mgr.ShadowMirror.SweepPageIdx;
                const size_t pageStart = p * kStateV4PageSize;
                const size_t pageLen =
                    std::min<size_t>(kStateV4PageSize, key.Size - pageStart);
                const uint64_t inMirrorGen =
                    std::max(baseGen, mgr.ShadowMirror.SyncedGenOf(rIdx, p));
                if (aligned && !hasDeferred) {
                    // Read before the copy (see PageSyncedGen).
                    const uint64_t genBefore =
                        memory.GuestPageWriteGeneration(baseGuestPage + p);
                    if (genBefore > inMirrorGen) {
                        StreamCopyPageNonTemporal(dstBase + pageStart,
                                                  srcBase + pageStart, pageLen);
                        mgr.ShadowMirror.NoteSynced(rIdx, p, genBefore);
                        ++dirtyCopied;
                        dirtyBytes += pageLen;
                    }
                } else {
                    bool anyDeferred = false;
                    uint64_t minDeferredGen = 0U;
                    const uint64_t pageGen = QueryV4PageWriteGen(
                        memory, key.BaseAddress, pageStart, pageLen,
                        anyDeferred, minDeferredGen);
                    if (anyDeferred) {
                        if (minDeferredGen == 0U) {
                            mgr.ShadowMirror.Invalidate();
                            std::scoped_lock metricsLock(mgr.MetricsMutex);
                            mgr.Metrics.ShadowMirrorValid = false;
                            return;
                        }
                        mgr.ShadowMirror.SweepSafeGen = std::min(
                            mgr.ShadowMirror.SweepSafeGen, minDeferredGen - 1U);
                    } else if (pageGen > inMirrorGen) {
                        StreamCopyPageNonTemporal(dstBase + pageStart,
                                                  srcBase + pageStart, pageLen);
                        mgr.ShadowMirror.NoteSynced(rIdx, p, pageGen);
                        ++dirtyCopied;
                        dirtyBytes += pageLen;
                    }
                }
                ++mgr.ShadowMirror.SweepPageIdx;
            }
            if (mgr.ShadowMirror.SweepPageIdx >= pageCount) {
                ++mgr.ShadowMirror.SweepRegionIdx;
                mgr.ShadowMirror.SweepPageIdx = 0U;
            }
        }
#if defined(__aarch64__)
        if (dirtyCopied > 0U) {
            asm volatile("dmb ishst" ::: "memory");
        }
#endif
        if (mgr.ShadowMirror.SweepRegionIdx >= mgr.ShadowMirror.Layout.size()) {
            mgr.ShadowMirror.SweepActive = false;
            mgr.ShadowMirror.PreSyncReady = true;
            if (mgr.ShadowMirror.SweepSafeGen > mgr.ShadowMirror.BaseGen) {
                mgr.ShadowMirror.BaseGen = mgr.ShadowMirror.SweepSafeGen;
            }
        }
        {
            std::scoped_lock metricsLock(mgr.MetricsMutex);
            ++mgr.Metrics.ShadowPreSyncSlices;
            mgr.Metrics.ShadowPreSyncPagesCopied += dirtyCopied;
            mgr.Metrics.ShadowPreSyncBytesCopied += dirtyBytes;
            mgr.Metrics.LastPreSyncSliceBytes = dirtyBytes;
            mgr.Metrics.MaxPreSyncSliceBytes =
                std::max<uint64_t>(mgr.Metrics.MaxPreSyncSliceBytes, dirtyBytes);
            mgr.Metrics.ShadowMirrorValid = mgr.ShadowMirror.Valid;
        }
    } catch (...) {
    }
}

bool IsAutoSavestateShadowMirrorReadyForLowLatencyCapture(
    const NativeA32Process& process) noexcept {
    auto& mgr = GlobalAutoSavestate();
    if (GlobalAsyncSavestate().IsPending() || mgr.IsPending()) {
        return false;
    }
    std::unique_lock lock(mgr.JobMutex, std::try_to_lock);
    if (!lock.owns_lock() || mgr.HasJob || mgr.HasWarmJob ||
        mgr.HasWarmSaveDataJob || mgr.IsPending()) {
        return false;
    }
    if (mgr.ShadowInvalidatePending.load(std::memory_order_acquire)) {
        return false;
    }
    const auto& memory = process.Memory();
    const uint64_t cert = memory.GlobalWriteCertificateAcquire();
    if (cert == 0U) {
        return true; // Write tracking inactive: do not defer indefinitely.
    }
    // A sweep in progress does not make the mirror unready once one has
    // completed since the last capture (per-page synced generations).
    return mgr.ShadowMirror.Valid && !mgr.ShadowMirror.Seeding &&
           mgr.ShadowMirror.PreSyncReady &&
           mgr.ShadowMirror.BoundMemory == &memory &&
           cert >= mgr.ShadowMirror.BaseGen;
}

size_t CaptureSavestateNonZeroPagesSegmentedForTest(std::span<const uint8_t> bytes,
                                                    unsigned helpers,
                                                    std::vector<uint8_t>& bitset,
                                                    std::vector<uint8_t>& packed) {
    UninitializedByteSlab slab;
    if (!slab.Allocate(bytes.size())) {
        packed.clear();
        return 0U;
    }
    std::vector<PackedByteSegment> segments;
    size_t segCount = 0U;
    const size_t total = CaptureNonZeroPagesParallelSegmented(
        bytes, bitset, slab.data(), segments, segCount, helpers);
    packed.clear();
    packed.reserve(total);
    for (size_t i = 0U; i < segCount; ++i) {
        packed.insert(packed.end(),
                      slab.data() + segments[i].Offset,
                      slab.data() + segments[i].Offset + segments[i].Length);
    }
    return total;
}

size_t CaptureSavestateNonZeroPagesForTest(std::span<const uint8_t> bytes,
                                           bool parallel, unsigned helpers,
                                           std::vector<uint8_t>& bitset,
                                           std::vector<uint8_t>& packed) {
    packed.assign(bytes.size(), 0xA5U);
    size_t written = 0U;
    if (parallel) {
        written = CaptureNonZeroPagesParallel(bytes, bitset, packed.data(), helpers);
    } else {
        const size_t pageSize = kStateV4PageSize;
        const size_t pageCount = bytes.empty() ? 0U : ((bytes.size() - 1U) / pageSize) + 1U;
        bitset.assign((pageCount + 7U) / 8U, 0U);
        for (size_t page = 0U; page < pageCount; ++page) {
            const size_t pageStart = page * pageSize;
            const size_t pageLen = std::min(pageSize, bytes.size() - pageStart);
            if (!IsAllZeroPage(bytes.subspan(pageStart, pageLen))) {
                bitset[page >> 3U] |= static_cast<uint8_t>(1U << (page & 7U));
                std::memcpy(packed.data() + written, bytes.data() + pageStart, pageLen);
                written += pageLen;
            }
        }
    }
    packed.resize(written);
    return written;
}

bool SaveNativeA32StateFastStreaming(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result,
    std::string* error) {
    const ScopedSwitchFastLoadBoost fastLoadBoost(true);
    (void)JoinPendingAsyncSavestate();
    GlobalHotSavestateCache().Invalidate(path);
    InvalidateHotRawSavestateCache(path);
    try {
        if (result != nullptr) {
            *result = {};
        }
        if (path.empty()) {
            SetError(error, "savestate output path is empty");
            return false;
        }
        if (!submissionQueue.IsQuiescent()) {
            SetError(error,
                     "savestate requires a quiescent native PICA boundary");
            return false;
        }
        const auto captureStarted = std::chrono::steady_clock::now();
        CapturedV4SavestateSnapshot snapshot;
        if (!CaptureV4SavestateSnapshot(compatibility, runtime, process, host,
                                        picaFrontend, submissionQueue, dspHle,
                                        snapshot, error)) {
            return false;
        }
        const double captureSeconds = SecondsSince(captureStarted);
        const uint64_t payloadBytes =
            snapshot.MetaRawSize + snapshot.TotalRawRamBytes;

        auto sharedSnapshot = std::make_shared<const CapturedV4SavestateSnapshot>(
            std::move(snapshot));
        const bool canRawCache =
            SnapshotStoredRamBytes(*sharedSnapshot) <= kMaxHotRawSavestateBytes;

        uint64_t fileBytes = 0U;
        uint64_t semanticFingerprint = 0U;
        double encodeSeconds = 0.0;
        double ioSeconds = 0.0;
        if (!FlushV4SavestateSnapshotToDisk(
                path, *sharedSnapshot, /*tickHangWatch=*/true,
                /*cacheCompressedFile=*/!canRawCache, &fileBytes,
                &semanticFingerprint, &encodeSeconds, &ioSeconds, error)) {
            return false;
        }
        if (canRawCache) {
            GlobalHotRawSavestateCache().StoreFlushed(
                path, std::move(sharedSnapshot),
                /*onlyIfMatchingPending=*/false);
            GlobalHotSavestateCache().Invalidate(path);
        }
        HangWatch::Advance();
        if (result != nullptr) {
            result->PayloadBytes = payloadBytes;
            result->FileBytes = fileBytes;
            result->SemanticFingerprint = semanticFingerprint;
            result->CaptureSeconds = captureSeconds;
            result->EncodeSeconds = encodeSeconds;
            result->IoSeconds = ioSeconds;
        }
        return true;
    } catch (const std::exception& exception) {
        SetError(error,
                 std::string("savestate capture failed: ") + exception.what());
        return false;
    }
}

bool SaveNativeA32StateFastStreamingAsync(
    const std::filesystem::path& path,
    const NativeA32SavestateCompatibility& compatibility,
    const NativeA32SavestateRuntimeState& runtime,
    const NativeA32Process& process,
    const NativeA32CtrHostServices& host,
    const Sm3dlNativePicaFrontend& picaFrontend,
    const Sm3dlNativePicaSubmissionQueue& submissionQueue,
    const NativeA32DspHle& dspHle,
    NativeA32SavestateIoResult* result,
    std::string* error) {
    const ScopedSwitchFastLoadBoost fastLoadBoost(true);
    (void)JoinPendingAsyncSavestate();
    GlobalHotSavestateCache().Invalidate(path);
    InvalidateHotRawSavestateCache(path);
    try {
        if (result != nullptr) {
            *result = {};
        }
        if (path.empty()) {
            SetError(error, "savestate output path is empty");
            return false;
        }
        if (!submissionQueue.IsQuiescent()) {
            SetError(error,
                     "savestate requires a quiescent native PICA boundary");
            return false;
        }
        const auto captureStarted = std::chrono::steady_clock::now();
        CapturedV4SavestateSnapshot snapshot;
        if (!CaptureV4SavestateSnapshot(compatibility, runtime, process, host,
                                        picaFrontend, submissionQueue, dspHle,
                                        snapshot, error,
                                        /*deferMetaEncode=*/true)) {
            return false;
        }
        const double captureSeconds = SecondsSince(captureStarted);
        const uint64_t payloadBytes =
            snapshot.MetaRawSize + snapshot.TotalRawRamBytes;
        const uint64_t initialFingerprint = snapshot.MetaHash64;

        auto sharedSnapshot = std::make_shared<const CapturedV4SavestateSnapshot>(
            std::move(snapshot));
        const bool rawCached =
            GlobalHotRawSavestateCache().StorePending(path, sharedSnapshot);
        GlobalAsyncSavestate().Launch(
            [path, sharedSnapshot, rawCached](std::string* workerError) -> bool {
                const bool flushed = FlushV4SavestateSnapshotToDisk(
                    path, *sharedSnapshot, /*tickHangWatch=*/false,
                    /*cacheCompressedFile=*/!rawCached, nullptr, nullptr,
                    nullptr, nullptr, workerError);
                if (flushed) {
                    if (rawCached) {
                        (void)GlobalHotRawSavestateCache().StoreFlushed(
                            path, sharedSnapshot,
                            /*onlyIfMatchingPending=*/true);
                        GlobalHotSavestateCache().Invalidate(path);
                    }
                } else if (rawCached) {
                    GlobalHotRawSavestateCache().InvalidateIfMatching(
                        path, sharedSnapshot);
                }
                return flushed;
            });
        if (result != nullptr) {
            result->PayloadBytes = payloadBytes;
            result->FileBytes = 0U;
            result->SemanticFingerprint = initialFingerprint;
            result->CaptureSeconds = captureSeconds;
        }
        return true;
    } catch (const std::exception& exception) {
        SetError(error,
                 std::string("savestate async capture failed: ") +
                     exception.what());
        return false;
    }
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
    NativeA32SavestateIoResult* result,
    std::string* error) {
#if defined(__SWITCH__)
    return SaveNativeA32StateFastStreaming(
        path, compatibility, runtime, process, host, picaFrontend,
        submissionQueue, dspHle, result, error);
#else
    (void)JoinPendingAsyncSavestate();
    GlobalHotSavestateCache().Invalidate(path);
    InvalidateHotRawSavestateCache(path);
    try {
        if (result != nullptr) {
            *result = {};
        }
        if (path.empty()) {
            SetError(error, "savestate output path is empty");
            return false;
        }
        if (!submissionQueue.IsQuiescent()) {
            SetError(error,
                     "savestate requires a quiescent native PICA boundary");
            return false;
        }
        const auto captureStarted = std::chrono::steady_clock::now();
        nlohmann::json document;
        if (!BuildSavestateDocument(compatibility, runtime, process, host,
                                    picaFrontend, submissionQueue, dspHle,
                                    /*includeMemoryBytes=*/true, document,
                                    error)) {
            return false;
        }
        const double captureSeconds = SecondsSince(captureStarted);
        const auto encodeStarted = std::chrono::steady_clock::now();
        // Normalize host-local write_generation before the single msgpack pass
        // so semanticFingerprint is computed directly from documentBytes
        // without encoding a second ~100 MiB buffer.
        document.at("process").at("memory").at("write_generation") = 1U;
        HangWatch::Advance();
        std::vector<uint8_t> documentBytes =
            nlohmann::json::to_msgpack(document);
        // Release the full JSON DOM immediately before allocating the Zstd
        // compression buffer so both never stay live simultaneously.
        document = nlohmann::json();
        if (documentBytes.empty() ||
            documentBytes.size() > kMaximumStatePayloadBytes) {
            SetError(error, "savestate payload exceeds the supported size");
            return false;
        }
        const uint64_t uncompressedPayloadBytes = documentBytes.size();
        const uint64_t semanticFingerprint = Fnv1a64(documentBytes);
        HangWatch::Advance();
        std::vector<uint8_t> payload(ZSTD_compressBound(documentBytes.size()));
        const size_t compressedSize = ZSTD_compress(
            payload.data(), payload.size(), documentBytes.data(),
            documentBytes.size(), kStateCompressionLevel);
        std::vector<uint8_t>{}.swap(documentBytes);
        HangWatch::Advance();
        if (ZSTD_isError(compressedSize) != 0U) {
            SetError(error, std::string("savestate compression failed: ") +
                                ZSTD_getErrorName(compressedSize));
            return false;
        }
        payload.resize(compressedSize);
        payload.shrink_to_fit();
        const double encodeSeconds = SecondsSince(encodeStarted);

        std::vector<uint8_t> header;
        header.reserve(kStateHeaderSize);
        header.insert(header.end(), kStateMagic.begin(), kStateMagic.end());
        AppendLittleEndian(header, kStateContainerVersion);
        AppendLittleEndian(header, kStateHeaderSize);
        AppendLittleEndian(header, static_cast<uint64_t>(payload.size()));
        AppendLittleEndian(header, Fnv1a64(payload));
        AppendLittleEndian(header, uncompressedPayloadBytes);
        if (header.size() != kStateHeaderSize) {
            SetError(error, "internal savestate header size mismatch");
            return false;
        }

        const auto ioStarted = std::chrono::steady_clock::now();
        HangWatch::Advance();
        std::error_code directoryError;
        if (!path.parent_path().empty()) {
            std::filesystem::create_directories(path.parent_path(),
                                                directoryError);
        }
        if (directoryError) {
            SetError(error, "could not create savestate directory: " +
                                directoryError.message());
            return false;
        }
        auto temporary = path;
        temporary += ".tmp";
        {
            std::ofstream output(temporary,
                                 std::ios::binary | std::ios::trunc);
            if (!output ||
                !output.write(reinterpret_cast<const char*>(header.data()),
                              static_cast<std::streamsize>(header.size())) ||
                !output.write(reinterpret_cast<const char*>(payload.data()),
                              static_cast<std::streamsize>(payload.size()))) {
                SetError(error, "could not write savestate file");
                return false;
            }
            output.flush();
            if (!output) {
                SetError(error, "could not flush savestate file");
                return false;
            }
        }
        HangWatch::Advance();
        if (!ReplaceStateFile(temporary, path, error)) {
            std::error_code cleanupError;
            std::filesystem::remove(temporary, cleanupError);
            return false;
        }
        HangWatch::Advance();
        if (result != nullptr) {
            result->PayloadBytes = uncompressedPayloadBytes;
            result->FileBytes = header.size() + payload.size();
            result->SemanticFingerprint = semanticFingerprint;
            result->CaptureSeconds = captureSeconds;
            result->EncodeSeconds = encodeSeconds;
            result->IoSeconds = SecondsSince(ioStarted);
        }
        return true;
    } catch (const std::exception& exception) {
        SetError(error,
                 std::string("savestate capture failed: ") +
                     exception.what());
        return false;
    }
#endif
}

} // namespace Sm3dlNativeGame
