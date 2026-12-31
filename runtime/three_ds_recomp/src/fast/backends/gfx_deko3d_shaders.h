#pragma once
// deko3d shaders (Switch): precompiled DKSH from shadercache/deko3d.pack
// (tools/sm3dl/deko3d_shader_pack.py), loaded into code memory at first use.
//
// Shaders compiled on the console (SM3DL_HAVE_UAM, config/shader_compile on
// unless it starts with 0; the owner's choice of 2026-12-06 for a public
// build that ships no game-derived pack): a stage no pack holds is compiled
// with UAM (deko3d's compiler built for the Switch, uam_api.h) and kept in
// shadercache/compiled/<key>.dksh, so each stage is compiled once per card.
// A blocking lookup (vertex stages, the uber fragment programs) compiles at
// once on the calling thread; a non-blocking one (specialized fragment
// stages) queues the text for a low-priority worker thread and reports it
// pending, so the draw uses the uber program until TakeCompiled returns it.
//
// Without the compiler, a stage missing from the pack makes the program
// unavailable (the draw then uses the parametric uber fragment program, or
// is skipped and counted), and its GLSL text is saved to
// shadercache/failed/{vert,frag}_<key>.glsl (also when a compile on the
// console fails), outside logs/ because testers share logs/ publicly.

#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d_compile_order.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "gfx_deko3d_device.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Fast::Deko3d {

struct ShaderStoreStats {
    uint64_t PackEntries = 0;
    uint64_t Loaded = 0;
    uint64_t Missing = 0;      // distinct texts not in the pack
    uint64_t CodeBytes = 0;
    uint64_t LoadFailures = 0;
    uint64_t Compiled = 0;       // compiled on the console this run
    uint64_t CompileFailures = 0;
    uint64_t CompileNanoseconds = 0;
    uint64_t BlockingCompiles = 0;
    uint64_t BlockingWaitNanoseconds = 0;
    uint64_t BlockingWaitMaxNanoseconds = 0;
    uint64_t BlockingTimeouts = 0; // a limited wait ended before the compile (config/shader_compile_vertex wait)
    uint64_t CachedLoads = 0;    // read from shadercache/compiled
    uint64_t ScratchStages = 0;  // loaded stages reporting non-zero per-warp local scratch
    uint32_t MaxScratchBytes = 0;
};

class ShaderStore {
  public:
    static constexpr uint32_t kCodeBytes = 4U << 20;

    bool Init(Device& device);
    void Shutdown() noexcept;

    // The shader of a stage text, or nullptr when no pack has it (then
    // compiled: at once when `block`, else queued with *pending set; without
    // the compiler recorded once for offline compilation). *keyOut gets the
    // text's key. A blocking lookup waits at most waitLimitNs; when that
    // passes first it returns nullptr with *pending set, and the compile stays
    // first in line (TakeCompiled/WaitCompiled return it later).
    const DkShader* Find(ShaderStage stage, std::string_view text, bool block = true, bool* pending = nullptr,
                         uint64_t* keyOut = nullptr, uint64_t waitLimitNs = kUnlimitedWaitNs);
    // Looks up an already-ready stage (loaded RAM, pack, or compiled cache)
    // without queueing compilation or recording a miss.
    const DkShader* FindReadyKey(ShaderStage stage, uint64_t key);
    // Like Find, except when the primary stage misses both pack and compiled
    // cache and `fallbackKey` is already ready: if `allowCompile` is true,
    // queues the primary stage asynchronously (never blocking) and returns the
    // ready fallback immediately with `*pending = true` and `*usedFallbackOut = true`;
    // if `allowCompile` is false (optional optimization variants), returns the
    // ready fallback immediately with `*pending = false` and `*usedFallbackOut = true`
    // without queueing compilation or recording a miss (or nullptr if neither is ready).
    const DkShader* FindWithFallback(ShaderStage stage, std::string_view text, uint64_t fallbackKey, bool block = true,
                                     bool* pending = nullptr, uint64_t* keyOut = nullptr,
                                     uint64_t waitLimitNs = kUnlimitedWaitNs, bool* usedFallbackOut = nullptr,
                                     bool allowCompile = true);
    // An already computed key (internal shaders embedded in the binary).
    const DkShader* FindKey(ShaderStage stage, uint64_t key, std::string_view textForRecord, bool block = true,
                            bool* pending = nullptr, uint64_t waitLimitNs = kUnlimitedWaitNs);
    // Warm metadata lookup/persistence (shadercache/stage_meta.v1.cache) mapping
    // canonical PICA shader identity -> (dkshKey, usedUniformBytes) so warm runs
    // skip GLSL 4.3 translation and uniform-trim scanning for packed/cached stages.
    [[nodiscard]] bool LookupStageMeta(ShaderStage stage, uint64_t canonicalHash, uint32_t canonicalLength,
                                       uint64_t& dkshKeyOut, size_t& usedUniformBytesOut) const noexcept;
    [[nodiscard]] bool HasReadyKey(ShaderStage stage, uint64_t key) const noexcept;
    [[nodiscard]] bool HasReadyKeyThreadSafe(ShaderStage stage, uint64_t key) const noexcept;
    [[nodiscard]] bool IsCompileFailedThreadSafe(uint64_t key) const noexcept;
    [[nodiscard]] OptionalVertexStageStatus ProbeOrQueueTranslatedStage(ShaderStage stage,
                                                                        std::string_view translatedText,
                                                                        uint64_t& keyOut) noexcept;
    void RecordStageMeta(ShaderStage stage, uint64_t canonicalHash, uint32_t canonicalLength, uint64_t dkshKey,
                         size_t usedUniformBytes);
    // Warm PICA state-key -> (dkshKey, usedUniformBytes, stageFlags) persistence
    // (shadercache/shader_state_map.v1.cache) and lock-free boot-snapshot lookup.
    [[nodiscard]] bool LookupWarmStateSnapshot(ShaderStage stage, uint64_t stateKey, uint16_t dialectFlags,
                                               uint64_t& dkshKeyOut, uint32_t& usedUniformBytesOut,
                                               uint8_t& stageFlagsOut) const noexcept;
    void RecordShaderStateMap(ShaderStage stage, uint64_t stateKey, uint16_t dialectFlags, uint64_t dkshKey,
                              size_t usedUniformBytes, uint8_t stageFlags);
    // A stage queued by a non-blocking lookup: loaded and returned once the
    // worker compiled it; nullptr while it is compiling, and *failed set
    // when it could not be compiled.
    const DkShader* TakeCompiled(uint64_t key, bool* failed);
    // Like TakeCompiled, but promotes the stage to Blocking, boosts the worker
    // priority while waiting, and blocks until the stage finishes compiling
    // or waitLimitNs passes (then nullptr with *failed false: still compiling).
    const DkShader* WaitCompiled(uint64_t key, bool* failed, uint64_t waitLimitNs = kUnlimitedWaitNs);
    [[nodiscard]] bool PendingUsesUber() const noexcept { return mPendingUsesUber; }
    [[nodiscard]] bool CompileAlwaysBlocks() const noexcept { return mCompileAlwaysBlocks; }

    // A DKSH built into the binary (the scanout), loaded once under `key`.
    const DkShader* Embedded(uint64_t key, std::span<const uint8_t> dksh);

    // True once after new code was written: the caller issues
    // dkCmdBufBarrier(DkBarrier_None, DkInvalidateFlags_Shader) before the
    // next draw that might use it.
    [[nodiscard]] bool HasCodeWritten() const noexcept { return mCodeWritten; }
    bool TakeCodeWritten() noexcept {
        const bool written = mCodeWritten;
        mCodeWritten = false;
        return written;
    }

    // Notifies the background shader preload worker of the current presented
    // host frame so microSD preloads wait until title startup settles.
    void NotifyHostFrame(uint64_t hostFrame) noexcept;

    [[nodiscard]] bool CompileActive() const noexcept { return mCompileActive.load(std::memory_order_relaxed); }

    [[nodiscard]] const ShaderStoreStats& Stats() const noexcept {
        // The compile counters are updated on the worker thread too.
        mStats.Compiled = mCompiled.load(std::memory_order_relaxed);
        mStats.CompileFailures = mCompileFailures.load(std::memory_order_relaxed);
        mStats.CompileNanoseconds = mCompileNanoseconds.load(std::memory_order_relaxed);
        return mStats;
    }

  private:
    const DkShader* Load(uint64_t key, std::span<const uint8_t> dksh);
    void RecordMissing(ShaderStage stage, uint64_t key, std::string_view text);
    const DkShader* CompileOrQueue(ShaderStage stage, uint64_t key, std::string_view text, bool block,
                                   bool* pending, uint64_t waitLimitNs);
    // Waits on mJobFinished (lock held) until key is compiled or failed, the
    // worker stops, or waitLimitNs passes. False only when the limit passed.
    bool WaitForJobLocked(std::unique_lock<std::mutex>& lock, uint64_t key, uint64_t waitLimitNs);
    bool CompileNow(ShaderStage stage, uint64_t key, std::string_view text, std::vector<uint8_t>& dksh);
    void CompileWorker();

    struct CompileJob {
        ShaderStage Stage = ShaderStage::Vertex;
        uint64_t Key = 0;
        std::string Text;
        bool Blocking = false;        // a lookup waits for it: always compiled first
        bool PriorityVertex = false;  // vertex stages unlock many fragment stages
    };
    struct PendingDiskWrite {
        uint64_t Key = 0;
        std::vector<uint8_t> Dksh;
    };
    struct PendingPreload {
        uint64_t Key = 0;
        std::string Path;
    };
    void BoostWorkerForWaitLocked(bool boost) noexcept;
    void LoadCompiledPack();
    void CompactCompiledPackOnShutdown() noexcept;
    static void CompileWorkerEntry(void* self);
    bool mCompileEnabled = false;
    // config/shader_compile: "block" = every compile blocks the draw; "skip" =
    // a draw whose specialized stage is compiling is skipped until ready;
    // "uber" or anything else (default) = draw immediately with the ready
    // precompiled parametric uber program while the specialized stage compiles.
    bool mCompileAlwaysBlocks = false;
    bool mPendingUsesUber = true;
    // config/shader_compile_order (B50): the worker takes the queued stage that the most
    // skipped draws have asked for (mAwaited, counted in TakeCompiled), so large surfaces
    // appear before rare effects; "fifo" or "0" in the file: first in, first out. The
    // default since 2026-12-08 20:17: a first start in the emulator skipped 3,346 draws
    // with it against 12,894 without (same build, same 112 shaders). A blocking request is
    // always taken first.
    bool mCompileMostAwaitedFirst = true;
    std::unordered_map<uint64_t, uint32_t> mAwaited; // guarded by mJobMutex
    std::unordered_set<uint64_t> mCachedKeys; // shadercache/compiled at start, plus what this run wrote
    std::unordered_set<uint64_t> mBootCachedKeys; // immutable boot snapshot for lock-free warm state lookups
    mutable std::mutex mJobMutex;
    std::condition_variable mJobReady;
    std::deque<CompileJob> mJobs;
    std::deque<PendingDiskWrite> mPendingDiskWrites;
    std::deque<PendingPreload> mPendingPreloads;
    std::vector<uint8_t> mPendingStageMetaWrite;
    std::vector<uint8_t> mPendingStateMapWrite;
    StageMetaCache mStageMetaCache;
    ShaderStateMapCache mStateMapCache;
    ShaderStateMapCache mWarmStateMapSnapshot; // immutable after Init() for lock-free plan-thread reads
    uint32_t mStageMetaUnsavedCount = 0U;
    bool mStageMetaDirty = false;
    uint32_t mStateMapUnsavedCount = 0U;
    bool mStateMapDirty = false;
    bool mFastMathV8Configured = true;
    bool mFastMathV9Configured = true;
    bool mFastMathV10Configured = true;
    bool mFastMathV11Configured = true;
    size_t mPreloadTargetCount = 0U;
    size_t mPreloadDoneCount = 0U;
    size_t mPreloadDoneBytes = 0U;
    std::chrono::steady_clock::time_point mPreloadStart{};
    std::atomic<uint64_t> mHostFrame{0U};
    std::atomic<bool> mPreloadDeferReleased{false};
    std::unordered_map<uint64_t, std::vector<uint8_t>> mCompiledDone;
    std::unordered_set<uint64_t> mRuntimeReadyKeys; // guarded by mJobMutex: compiled/loaded this session
    std::unordered_set<uint64_t> mQueued;
    std::unordered_set<uint64_t> mCompileFailed;
    std::atomic<uint32_t> mCompiledDoneCount{0U};
    std::atomic<uint32_t> mRuntimeReadyCount{0U};
    std::atomic<uint32_t> mCompileFailedCount{0U};
    uint32_t mBlockingWaiters = 0;
    bool mStopWorker = false;
    // Every compile runs on this one thread: its 4 MiB stack (mesa's GLSL
    // compiler recurses deeply; libnx gives std::thread a small stack), a
    // blocking lookup waits for it (mJobFinished).
    std::condition_variable mJobFinished;
    void* mWorkerThread = nullptr; // libnx Thread*
    bool mWorkerStarted = false;

    DkMemBlock mCode = nullptr;
    uint32_t mCodeUsed = 0;
    bool mCodeWritten = false;
    ShaderPackIndex mPack;
    ShaderPackIndex mCompiledPack; // companion DKP1 pack of console-compiled stages (capped at 24 MiB)
    ShaderPackIndex mPackOther; // comparison cycle: the other arithmetic mode's pack
    bool mFastConfigured = false;
    bool mPackOtherTried = false; // loaded at start (cycle) or when the settings menu turns the mode
    std::unordered_map<uint64_t, std::unique_ptr<DkShader>> mLoaded;
    std::unordered_set<uint64_t> mMissing;
    mutable ShaderStoreStats mStats{};
    std::atomic<uint64_t> mCompiled{0};
    std::atomic<uint64_t> mCompileFailures{0};
    std::atomic<uint64_t> mCompileNanoseconds{0};
    std::atomic<bool> mCompileActive{false};
};

} // namespace Fast::Deko3d
#endif
