// deko3d shaders (Switch). See gfx_deko3d_shaders.h.
#if defined(__SWITCH__)
#include "gfx_deko3d_shaders.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_compile_order.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/gfx_deko3d_shader_cache_stamp.h"
#include "fast/backends/pica_ab_cycle.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <chrono>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(SM3DL_HAVE_UAM)
#include <switch.h>
#include "uam_api.h"
#endif

namespace Fast::Deko3d {
namespace {
std::string ExactPackPath() { return SwitchPath("shadercache/deko3d.pack"); }
// The pack of the fast fragment arithmetic (config/shader_fast, read the same
// way by the fragment emitter: TevExpressions::FragmentFastMath). Its keys
// are those of the fast texts, so the two packs are not interchangeable.
std::string FastPackPath() { return SwitchPath("shadercache/deko3d-fast.pack"); }
std::string FastSwitchPath() { return SwitchPath("config/shader_fast"); }
// Outside logs/: testers attach logs/ to public bug reports, and these texts
// are generated from the game's shader programs.
std::string MissingDirectory() { return SwitchPath("shadercache/failed"); }
std::string CompiledDirectory() { return SwitchPath("shadercache/compiled"); }
std::string StageMetaCachePath() { return SwitchPath("shadercache/stage_meta.v1.cache"); }
std::string CompileSwitchPath() { return SwitchPath("config/shader_compile"); }
std::string CompileOrderPath() { return SwitchPath("config/shader_compile_order"); }

std::string CompiledPath(uint64_t key) {
    char name[40];
    std::snprintf(name, sizeof(name), "/%016llx.dksh", static_cast<unsigned long long>(key));
    return CompiledDirectory() + name;
}

// In-memory preload cache for shadercache/compiled/*.dksh (capped at 24 MiB) so
// runtime first-draw shader loads hit RAM without synchronous microSD stalls.
CompiledDkshRamCache gCompiledRamCache;

[[maybe_unused]] bool IsHexKeyPrefix(std::string_view text) noexcept {
    if (text.size() != 16U) {
        return false;
    }
    for (const char c : text) {
        const bool isHex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!isHex) {
            return false;
        }
    }
    return true;
}

std::vector<uint8_t> ReadWholeFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return {};
    const auto size = file.tellg();
    if (size <= 0) return {};
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) return {};
    return bytes;
}

bool WriteAtomicBytes(const std::string& path, std::span<const uint8_t> bytes) {
    const std::string temporary = path + ".tmp";
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        if (!file) return false;
        if (!bytes.empty()) {
            file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        file.close();
        if (!file) {
            std::error_code removeError;
            std::filesystem::remove(temporary, removeError);
            return false;
        }
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error == std::errc::file_exists) {
        std::error_code removeError;
        std::filesystem::remove(path, removeError);
        error.clear();
        std::filesystem::rename(temporary, path, error);
    }
    if (error) {
        std::error_code removeError;
        std::filesystem::remove(temporary, removeError);
        return false;
    }
    return true;
}

// Written under a temporary name and renamed, so a stop while writing never
// leaves a short file that would be read as a shader.
bool WriteCompiled(uint64_t key, const std::vector<uint8_t>& dksh) {
    return WriteAtomicBytes(CompiledPath(key), dksh);
}

bool ReadPackBuffered(const std::string& path, std::vector<uint8_t>& outBytes) {
    outBytes.clear();
    std::vector<char> ioBuf(1024U * 1024U);
    std::ifstream file;
    file.rdbuf()->pubsetbuf(ioBuf.data(), static_cast<std::streamsize>(ioBuf.size()));
    file.open(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return false;
    }
    const std::streamoff sz = file.tellg();
    if (sz <= 0) {
        return false;
    }
    outBytes.resize(static_cast<size_t>(sz));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), static_cast<std::streamsize>(outBytes.size()))) {
        outBytes.clear();
        return false;
    }
    return true;
}

struct ShaderPackPrefetchState {
    std::mutex Mutex;
    std::string Path;
    std::vector<uint8_t> Bytes;
    uintmax_t FileSize = 0U;
    std::filesystem::file_time_type WriteTime{};
    double ReadMs = 0.0;
    bool Ready = false;
    std::thread Worker;

    ~ShaderPackPrefetchState() {
        if (Worker.joinable()) {
            Worker.join();
        }
    }
};

ShaderPackPrefetchState& PackPrefetch() noexcept {
    static ShaderPackPrefetchState state;
    return state;
}

bool TakePrefetchedPack(const std::string& path, std::vector<uint8_t>& outBytes, double& readMsOut) {
    outBytes.clear();
    readMsOut = 0.0;
    auto& state = PackPrefetch();
    std::thread worker;
    {
        std::lock_guard lock(state.Mutex);
        worker = std::move(state.Worker);
    }
    if (worker.joinable()) {
        worker.join();
    }
    std::lock_guard lock(state.Mutex);
    if (!state.Ready || state.Path != path || state.Bytes.empty()) {
        return false;
    }
    // Verify the pack file was not rebuilt after prefetch started (for example
    // by RunSwitchShaderPrecompileIfNeeded on a recipe upgrade).
    std::error_code ec;
    const uintmax_t curSize = std::filesystem::file_size(path, ec);
    const auto curTime = !ec ? std::filesystem::last_write_time(path, ec) : std::filesystem::file_time_type{};
    if (ec || curSize != state.FileSize || curTime != state.WriteTime) {
        state.Bytes.clear();
        state.Ready = false;
        return false;
    }
    outBytes = std::move(state.Bytes);
    readMsOut = state.ReadMs;
    state.Bytes.clear();
    state.Ready = false;
    return true;
}

void LoadPack(const char* path, ShaderPackIndex& pack) {
    std::vector<uint8_t> bytes;
    double readMs = 0.0;
    bool prefetched = TakePrefetchedPack(path, bytes, readMs);
    if (!prefetched) {
        const auto started = std::chrono::steady_clock::now();
        if (!ReadPackBuffered(path, bytes)) {
            Log("shaders: %s not found or could not be read (every program of it will be missing)", path);
            return;
        }
        readMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    }
    // The card's read speed (MiB/s) also tells how long the homebrew loader
    // took to read the program file before the program started.
    const double mib = static_cast<double>(bytes.size()) / (1024.0 * 1024.0);
    Log("shaders: read %.1f MiB in %.0f ms (%.1f MiB/s)%s", mib, readMs, readMs > 0.0 ? mib * 1000.0 / readMs : 0.0,
        prefetched ? " [prefetched]" : "");
    std::string error;
    if (!pack.Parse(std::move(bytes), &error)) {
        Log("shaders: %s rejected: %s", path, error.c_str());
    }
}

} // namespace

bool ShaderCompilerOnConsole() noexcept {
#if defined(SM3DL_HAVE_UAM)
    static const bool enabled = [] {
        const std::string path = CompileSwitchPath();
        if (std::FILE* flag = std::fopen(path.c_str(), "rb")) {
            const int first = std::fgetc(flag);
            std::fclose(flag);
            return first != '0';
        }
        return true;
    }();
    return enabled;
#else
    return false;
#endif
}

const char* ShaderCompilerIdentity() noexcept {
#if defined(SM3DL_HAVE_UAM) && defined(SM3DL_UAM_IDENTITY)
    return SM3DL_UAM_IDENTITY;
#else
    return "";
#endif
}

bool CompileGlslStageToDksh(ShaderStage stage, std::string_view glsl, std::vector<uint8_t>& outDksh) {
#if defined(SM3DL_HAVE_UAM)
    outDksh.clear();
    if (glsl.empty()) return false;
    const std::string nulTerminated(glsl);
    void* dksh = nullptr;
    size_t size = 0;
    const int ok = uam_compile_dksh(stage == ShaderStage::Vertex ? 0 : 4, nulTerminated.c_str(), &dksh, &size);
    if (ok == 0 || dksh == nullptr || size == 0U) {
        if (dksh != nullptr) uam_free(dksh);
        return false;
    }
    outDksh.assign(static_cast<const uint8_t*>(dksh), static_cast<const uint8_t*>(dksh) + size);
    uam_free(dksh);
    return true;
#else
    (void)stage;
    (void)glsl;
    outDksh.clear();
    return false;
#endif
}

bool ShaderStore::Init(Device& device) {
    mCode = device.MakeBlock(kCodeBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached |
                                             DkMemBlockFlags_Code,
                             "shader code");
    if (mCode == nullptr) {
        return false;
    }
    // On unless config/shader_fast starts with '0' (the default since 2026-12-08;
    // TevExpressions::FragmentFastMathConfigured decides the same way).
    bool fast = true;
    if (std::ifstream flag(FastSwitchPath()); flag) {
        char first = '1';
        flag.get(first);
        fast = first != '0';
    }
    mFastConfigured = fast;
    const std::string packPath = fast ? FastPackPath() : ExactPackPath();
    Log("shaders: fragment arithmetic %s, pack %s", fast ? "fast" : "exact", packPath.c_str());
    LoadPack(packPath.c_str(), mPack);
    // The comparison cycle (pica_ab_cycle.h) generates texts of the other
    // arithmetic mode while its "shader" variant is active: their stages
    // come from the other pack (the keys of the two packs do not overlap,
    // a key is the hash of the text).
    if (PicaAbCycle::GetConfig().Enabled && PicaAbCycle::GetConfig().UsesShader) {
        const std::string otherPath = fast ? ExactPackPath() : FastPackPath();
        LoadPack(otherPath.c_str(), mPackOther);
        Log("shaders: comparison cycle, second pack %s with %zu stages", otherPath.c_str(), mPackOther.Count());
        mPackOtherTried = true;
    }
    mStats.PackEntries = mPack.Count();
    Log("shaders: %zu precompiled stages in the pack", mPack.Count());
    mStageMetaCache.Clear();
    mStageMetaUnsavedCount = 0U;
    mStageMetaDirty = false;
    {
        const std::vector<uint8_t> metaBytes = ReadWholeFile(StageMetaCachePath());
        if (!metaBytes.empty() &&
            mStageMetaCache.Deserialize(metaBytes, mFastConfigured, static_cast<uint32_t>(mPack.Count()))) {
            Log("shaders: loaded %zu cached stage metadata entries", mStageMetaCache.Count());
            // Eagerly copy warm packed stages into GPU code memory at boot
            // (capped at half the 4 MiB code heap) so first-frame and cutscene
            // shader bursts hit mLoaded in O(1) without runtime prog_ms spikes.
            const auto preloadStart = std::chrono::steady_clock::now();
            size_t preloadedCount = 0U;
            constexpr uint32_t kMaxPreloadCodeBytes = kCodeBytes / 2U;
            mStageMetaCache.ForEachStageKey([&](ShaderStage stage, uint64_t dkshKey) {
                if (mCodeUsed >= kMaxPreloadCodeBytes || mLoaded.count(dkshKey) != 0U) {
                    return;
                }
                ShaderStage packedStage = stage;
                const auto dksh = mPack.Find(dkshKey, &packedStage);
                if (!dksh.empty() && packedStage == stage &&
                    static_cast<uint64_t>(mCodeUsed) + dksh.size() <= kMaxPreloadCodeBytes) {
                    if (Load(dkshKey, dksh) != nullptr) {
                        ++preloadedCount;
                    }
                }
            });
            if (preloadedCount != 0U) {
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - preloadStart).count();
                Log("shaders: preloaded %zu warm pack stages into code memory (%u KiB) in %.2f ms",
                    preloadedCount, mCodeUsed >> 10, ms);
            }
        }
    }
#if defined(SM3DL_HAVE_UAM)
    mCompileEnabled = ShaderCompilerOnConsole();
    if (std::ifstream flag(CompileSwitchPath()); flag) {
        std::string word;
        flag >> word;
        mCompileAlwaysBlocks = word == "block";
        mPendingUsesUber = word == "uber";
    }
    if (std::ifstream order(CompileOrderPath()); order) {
        std::string word;
        order >> word;
        mCompileMostAwaitedFirst = !(word == "fifo" || word == "0");
    }
    Log("shaders: compile order %s", mCompileMostAwaitedFirst ? "most awaited first" : "first in, first out");
    gCompiledRamCache.Clear();
    if (mCompileEnabled) {
        const std::string compiledDir = CompiledDirectory();
        std::error_code error;
        std::filesystem::create_directories(compiledDir, error);
#if defined(SM3DL_UAM_IDENTITY)
        if (const auto reset = ResetCompiledCacheForCompiler(compiledDir, SM3DL_UAM_IDENTITY); reset.Changed) {
            Log("shaders: compiler %s: removed %zu stages another compiler made", SM3DL_UAM_IDENTITY, reset.Removed);
        }
#endif
        mPendingPreloads.clear();
        mPreloadTargetCount = 0U;
        mPreloadDoneCount = 0U;
        mPreloadDoneBytes = 0U;
        mPreloadStart = std::chrono::steady_clock::now();
        size_t plannedPreloadBytes = 0U;
        const size_t maxPreloadBytes = gCompiledRamCache.MaxBytes();
        std::vector<std::filesystem::path> leftovers;
        for (const auto& entry : std::filesystem::directory_iterator(compiledDir, error)) {
            const std::string name = entry.path().filename().string();
            // A write the program did not finish (closed from the HOME menu,
            // power lost): never renamed, never read; removed below.
            if (name.size() == 25U && name.substr(16) == ".dksh.tmp") {
                leftovers.push_back(entry.path());
                continue;
            }
            if (name.size() != 21U || name.substr(16) != ".dksh" || !IsHexKeyPrefix(std::string_view(name).substr(0, 16))) {
                continue;
            }
            const uint64_t key = std::strtoull(name.substr(0, 16).c_str(), nullptr, 16);
            mCachedKeys.insert(key);
            if (plannedPreloadBytes < maxPreloadBytes) {
                std::error_code sizeError;
                const uintmax_t fileBytes = entry.file_size(sizeError);
                const bool sizeFits =
                    sizeError || (fileBytes > 0U && fileBytes <= maxPreloadBytes - plannedPreloadBytes);
                if (sizeFits) {
                    mPendingPreloads.push_back({key, entry.path().string()});
                    if (!sizeError) {
                        plannedPreloadBytes += static_cast<size_t>(fileBytes);
                    }
                }
            }
        }
        mPreloadTargetCount = mPendingPreloads.size();
        for (const auto& leftover : leftovers) {
            std::error_code removeError;
            std::filesystem::remove(leftover, removeError);
        }
        if (!leftovers.empty()) {
            Log("shaders: removed %zu unfinished cache files", leftovers.size());
        }
        if (mPreloadTargetCount != 0U) {
            Log("shaders: queued %zu/%zu cached stages for background RAM preload", mPreloadTargetCount,
                mCachedKeys.size());
        }
        auto* thread = new Thread{};
        // Priority 0x3B (the game's threads run at 0x2B-0x2E and Horizon does
        // not time-slice between priorities): compiles use the time the game
        // leaves, except when a draw waits for one (a blocking lookup).
        // Cores 1 and 2 (ideal core 1, matching service threads): stays off
        // core 0 so the game thread (0x2C) never preempts a compile while it
        // holds newlib's global malloc lock, and prefers core 1 away from the
        // render thread pinned on core 2.
        if (R_SUCCEEDED(threadCreate(thread, &ShaderStore::CompileWorkerEntry, this, nullptr, 4U << 20, 0x3B, 1)) &&
            R_SUCCEEDED(svcSetThreadCoreMask(thread->handle, 1, 0x6)) && R_SUCCEEDED(threadStart(thread))) {
            mWorkerThread = thread;
            mWorkerStarted = true;
        } else {
            delete thread;
            mCompileEnabled = false;
            Log("shaders: the compile thread could not start; console compiler off");
        }
        Log("shaders: compiled on the console when missing (%zu already in %s)", mCachedKeys.size(),
            compiledDir.c_str());
    } else {
        Log("shaders: console compiler off (config/shader_compile)");
    }
#endif
    return true;
}

void ShaderStore::BoostWorkerForWaitLocked(bool boost) noexcept {
#if defined(SM3DL_HAVE_UAM)
    if (mWorkerThread == nullptr) return;
    auto* thread = static_cast<Thread*>(mWorkerThread);
    // Horizon does not time-slice across priorities: while the render thread
    // waits (capped to the per-frame budget in Wait mode), boost the compile
    // worker from 0x3B to 0x2D so it runs immediately without preempting the
    // Audio (0x2B) or Game (0x2C) threads.
    (void)svcSetThreadPriority(thread->handle, boost ? 0x2D : 0x3B);
#else
    (void)boost;
#endif
}

void ShaderStore::Shutdown() noexcept {
    if (mStageMetaDirty && mStageMetaCache.Count() != 0U) {
        auto serialized = mStageMetaCache.Serialize(mFastConfigured, static_cast<uint32_t>(mPack.Count()));
        mStageMetaDirty = false;
        mStageMetaUnsavedCount = 0U;
        if (mWorkerStarted) {
            std::lock_guard lock(mJobMutex);
            mPendingStageMetaWrite = std::move(serialized);
        } else {
            (void)WriteAtomicBytes(StageMetaCachePath(), serialized);
        }
    }
#if defined(SM3DL_HAVE_UAM)
    if (mWorkerStarted) {
        {
            std::lock_guard lock(mJobMutex);
            mStopWorker = true;
        }
        mJobReady.notify_all();
        mJobFinished.notify_all();
        auto* thread = static_cast<Thread*>(mWorkerThread);
        threadWaitForExit(thread);
        threadClose(thread);
        delete thread;
        mWorkerThread = nullptr;
        mWorkerStarted = false;
    }
#endif
    mStageMetaCache.Clear();
    gCompiledRamCache.Clear();
    mLoaded.clear();
    if (mCode != nullptr) {
        dkMemBlockDestroy(mCode);
        mCode = nullptr;
    }
    mCodeUsed = 0;
}

bool ShaderStore::LookupStageMeta(ShaderStage stage, uint64_t canonicalHash, uint32_t canonicalLength,
                                  uint64_t& dkshKeyOut, size_t& usedUniformBytesOut) const noexcept {
    return mStageMetaCache.Find(stage, canonicalHash, canonicalLength, dkshKeyOut, usedUniformBytesOut);
}

bool ShaderStore::HasReadyKey(ShaderStage stage, uint64_t key) const noexcept {
    if (mLoaded.count(key) != 0U) {
        return true;
    }
    ShaderStage packedStage = stage;
    if (!mPack.Find(key, &packedStage).empty() && packedStage == stage) {
        return true;
    }
    if (mPackOther.Count() != 0U && !mPackOther.Find(key, &packedStage).empty() && packedStage == stage) {
        return true;
    }
    return mCompileEnabled && mCachedKeys.count(key) != 0U;
}

void ShaderStore::RecordStageMeta(ShaderStage stage, uint64_t canonicalHash, uint32_t canonicalLength,
                                  uint64_t dkshKey, size_t usedUniformBytes) {
    if (!mStageMetaCache.Insert(stage, canonicalHash, canonicalLength, dkshKey, usedUniformBytes)) {
        return;
    }
    mStageMetaDirty = true;
    ++mStageMetaUnsavedCount;
    // Periodically persist in the background on the compile worker so even a
    // HOME-menu exit retains warm stage metadata without blocking the render thread.
    // Batch at 64 entries so new-area / cutscene bursts never serialize mid-frame.
    constexpr uint32_t kFlushBatch = 64U;
    if (mWorkerStarted && mStageMetaUnsavedCount >= kFlushBatch) {
        auto serialized = mStageMetaCache.Serialize(mFastConfigured, static_cast<uint32_t>(mPack.Count()));
        mStageMetaDirty = false;
        mStageMetaUnsavedCount = 0U;
        {
            std::lock_guard lock(mJobMutex);
            mPendingStageMetaWrite = std::move(serialized);
        }
        mJobReady.notify_one();
    }
}

const DkShader* ShaderStore::Find(ShaderStage stage, std::string_view text, bool block, bool* pending,
                                  uint64_t* keyOut, uint64_t waitLimitNs) {
    const uint64_t key = ShaderTextKey(stage, text);
    if (keyOut != nullptr) *keyOut = key;
    return FindKey(stage, key, text, block, pending, waitLimitNs);
}

const DkShader* ShaderStore::FindReadyKey(ShaderStage stage, uint64_t key) {
    if (key == 0U) {
        return nullptr;
    }
    if (const auto found = mLoaded.find(key); found != mLoaded.end()) {
        return found->second.get();
    }
    ShaderStage packedStage = stage;
    auto dksh = mPack.Find(key, &packedStage);
    if (dksh.empty() && !mPackOtherTried &&
        (PicaAbCycle::gState.MenuTouched.load(std::memory_order_relaxed) & PicaAbCycle::kShader) != 0U) {
        mPackOtherTried = true;
        const std::string otherPath = mFastConfigured ? ExactPackPath() : FastPackPath();
        LoadPack(otherPath.c_str(), mPackOther);
        Log("shaders: settings menu, second pack %s with %zu stages", otherPath.c_str(), mPackOther.Count());
    }
    if (dksh.empty() && mPackOther.Count() != 0U) {
        dksh = mPackOther.Find(key, &packedStage);
    }
    if (!dksh.empty() && packedStage == stage) {
        return Load(key, dksh);
    }
    if (mCompileEnabled && mCachedKeys.count(key) != 0U) {
        std::vector<uint8_t> cached;
        if (!gCompiledRamCache.Take(key, cached)) {
            cached = ReadWholeFile(CompiledPath(key));
        }
        if (const DkShader* shader = cached.empty() ? nullptr : Load(key, cached); shader != nullptr) {
            ++mStats.CachedLoads;
            return shader;
        }
        mCachedKeys.erase(key);
    }
    return nullptr;
}

const DkShader* ShaderStore::FindWithFallback(ShaderStage stage, std::string_view text, uint64_t fallbackKey,
                                              bool block, bool* pending, uint64_t* keyOut, uint64_t waitLimitNs,
                                              bool* usedFallbackOut) {
    if (pending != nullptr) *pending = false;
    if (usedFallbackOut != nullptr) *usedFallbackOut = false;
    const uint64_t key = ShaderTextKey(stage, text);
    if (keyOut != nullptr) *keyOut = key;
    if (const DkShader* primary = FindReadyKey(stage, key); primary != nullptr) {
        return primary;
    }
    if (fallbackKey != 0U && fallbackKey != key) {
        if (const DkShader* fallback = FindReadyKey(stage, fallbackKey); fallback != nullptr) {
            if (mCompileEnabled && !text.empty()) {
                std::vector<uint8_t> doneDksh;
                bool compileFailed = false;
                {
                    std::lock_guard lock(mJobMutex);
                    if (const auto done = mCompiledDone.find(key); done != mCompiledDone.end()) {
                        doneDksh = std::move(done->second);
                        mCompiledDone.erase(done);
                        mQueued.erase(key);
                    } else if (mCompileFailed.count(key) != 0U) {
                        compileFailed = true;
                    } else if (mQueued.insert(key).second) {
                        mJobs.push_back({stage, key, std::string(text), false, stage == ShaderStage::Vertex});
                        mJobReady.notify_one();
                    }
                }
                if (!doneDksh.empty()) {
                    if (const DkShader* compiled = Load(key, doneDksh); compiled != nullptr) {
                        mCachedKeys.insert(key);
                        return compiled;
                    }
                }
                if (usedFallbackOut != nullptr) *usedFallbackOut = true;
                if (compileFailed) {
                    RecordMissing(stage, key, text);
                    return fallback;
                }
                if (pending != nullptr) *pending = true;
                return fallback;
            }
            RecordMissing(stage, key, text);
            if (usedFallbackOut != nullptr) *usedFallbackOut = true;
            return fallback;
        }
    }
    return FindKey(stage, key, text, block, pending, waitLimitNs);
}

const DkShader* ShaderStore::FindKey(ShaderStage stage, uint64_t key, std::string_view textForRecord, bool block,
                                     bool* pending, uint64_t waitLimitNs) {
    if (pending != nullptr) *pending = false;
    if (const auto found = mLoaded.find(key); found != mLoaded.end()) {
        return found->second.get();
    }
    ShaderStage packedStage = stage;
    auto dksh = mPack.Find(key, &packedStage);
    if (dksh.empty() && !mPackOtherTried &&
        (PicaAbCycle::gState.MenuTouched.load(std::memory_order_relaxed) & PicaAbCycle::kShader) != 0U) {
        // The settings menu turned the arithmetic mode: the texts of the
        // other mode come from the other pack, read once now (a pause of
        // about a second while the SD card is read).
        mPackOtherTried = true;
        const std::string otherPath = mFastConfigured ? ExactPackPath() : FastPackPath();
        LoadPack(otherPath.c_str(), mPackOther);
        Log("shaders: settings menu, second pack %s with %zu stages", otherPath.c_str(), mPackOther.Count());
    }
    if (dksh.empty() && mPackOther.Count() != 0U) {
        dksh = mPackOther.Find(key, &packedStage);
    }
    if (dksh.empty() || packedStage != stage) {
        if (mCompileEnabled && !textForRecord.empty()) {
            return CompileOrQueue(stage, key, textForRecord, block, pending, waitLimitNs);
        }
        RecordMissing(stage, key, textForRecord);
        return nullptr;
    }
    return Load(key, dksh);
}

// A stage no pack holds: from shadercache/compiled when an earlier run
// compiled it; else compiled now (block) or queued for the worker.
bool ShaderStore::WaitForJobLocked(std::unique_lock<std::mutex>& lock, uint64_t key, uint64_t waitLimitNs) {
    const auto ready = [&] {
        return mStopWorker || mCompileFailed.count(key) != 0U || mCompiledDone.count(key) != 0U;
    };
    if (waitLimitNs == kUnlimitedWaitNs) {
        mJobFinished.wait(lock, ready);
        return true;
    }
    return mJobFinished.wait_for(lock, std::chrono::nanoseconds(static_cast<int64_t>(waitLimitNs)), ready);
}

const DkShader* ShaderStore::CompileOrQueue(ShaderStage stage, uint64_t key, std::string_view text, bool block,
                                            bool* pending, uint64_t waitLimitNs) {
    if (mCompileAlwaysBlocks) {
        block = true;
        waitLimitNs = kUnlimitedWaitNs;
    }
    if (mCachedKeys.count(key) != 0U) {
        std::vector<uint8_t> cached;
        if (!gCompiledRamCache.Take(key, cached)) {
            cached = ReadWholeFile(CompiledPath(key));
        }
        if (const DkShader* shader = cached.empty() ? nullptr : Load(key, cached); shader != nullptr) {
            ++mStats.CachedLoads;
            return shader;
        }
        mCachedKeys.erase(key); // unreadable or refused: compiled again
    }
    if (block) {
        // On the worker (its stack), at the front of the queue; this thread
        // waits for it with worker priority boosted (B50).
        std::vector<uint8_t> dksh;
        bool waited = false;
        bool timedOut = false;
        const auto waitStart = std::chrono::steady_clock::now();
        {
            std::unique_lock lock(mJobMutex);
            const bool alreadyReady = mCompileFailed.count(key) != 0U || mCompiledDone.count(key) != 0U;
            if (!alreadyReady) {
                if (mQueued.insert(key).second) {
                    mJobs.push_front({stage, key, std::string(text), true, stage == ShaderStage::Vertex});
                } else {
                    // Already queued by a non-blocking lookup: move it to the front.
                    for (auto it = mJobs.begin(); it != mJobs.end(); ++it) {
                        if (it->Key == key) {
                            CompileJob job = std::move(*it);
                            job.Blocking = true;
                            mJobs.erase(it);
                            mJobs.push_front(std::move(job));
                            break;
                        }
                    }
                }
                if (mBlockingWaiters++ == 0U) {
                    BoostWorkerForWaitLocked(true);
                }
                mJobReady.notify_one();
                waited = true;
                // A limit that passes leaves the job queued, first in line
                // (Blocking), for TakeCompiled/WaitCompiled to collect.
                timedOut = !WaitForJobLocked(lock, key, waitLimitNs);
                if (--mBlockingWaiters == 0U) {
                    BoostWorkerForWaitLocked(false);
                }
            }
            if (const auto done = mCompiledDone.find(key); !timedOut && done != mCompiledDone.end()) {
                dksh = std::move(done->second);
                mCompiledDone.erase(done);
                mQueued.erase(key);
            }
        }
        if (waited) {
            const auto waitedNs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waitStart)
                    .count());
            mStats.BlockingWaitNanoseconds += waitedNs;
            if (waitedNs > mStats.BlockingWaitMaxNanoseconds) {
                mStats.BlockingWaitMaxNanoseconds = waitedNs;
            }
        }
        if (timedOut) {
            ++mStats.BlockingTimeouts;
            if (pending != nullptr) *pending = true;
            return nullptr;
        }
        if (dksh.empty()) {
            RecordMissing(stage, key, text);
            return nullptr;
        }
        if (waited) {
            ++mStats.BlockingCompiles;
        }
        const DkShader* shader = Load(key, dksh);
        if (shader != nullptr) {
            mCachedKeys.insert(key);
        }
        return shader;
    }
    std::lock_guard lock(mJobMutex);
    if (mCompileFailed.count(key) != 0U) {
        RecordMissing(stage, key, text);
        return nullptr;
    }
    if (mQueued.insert(key).second) {
        mJobs.push_back({stage, key, std::string(text), false, stage == ShaderStage::Vertex});
        mJobReady.notify_one();
    }
    if (pending != nullptr) *pending = true;
    return nullptr;
}

const DkShader* ShaderStore::TakeCompiled(uint64_t key, bool* failed) {
    if (failed != nullptr) *failed = false;
    if (const auto found = mLoaded.find(key); found != mLoaded.end()) return found->second.get();
    std::vector<uint8_t> dksh;
    {
        std::lock_guard lock(mJobMutex);
        if (mCompileFailed.count(key) != 0U) {
            if (failed != nullptr) *failed = true;
            return nullptr;
        }
        const auto done = mCompiledDone.find(key);
        if (done == mCompiledDone.end()) {
            // Still compiling or queued: one more draw waits for it.
            if (mCompileMostAwaitedFirst) ++mAwaited[key];
            return nullptr;
        }
        dksh = std::move(done->second);
        mCompiledDone.erase(done);
        mQueued.erase(key);
    }
    const DkShader* shader = Load(key, dksh);
    if (shader != nullptr) {
        mCachedKeys.insert(key);
    } else if (failed != nullptr) {
        *failed = true;
    }
    return shader;
}

const DkShader* ShaderStore::WaitCompiled(uint64_t key, bool* failed, uint64_t waitLimitNs) {
    if (failed != nullptr) *failed = false;
    if (const auto found = mLoaded.find(key); found != mLoaded.end()) return found->second.get();
    std::vector<uint8_t> dksh;
    bool waited = false;
    const auto waitStart = std::chrono::steady_clock::now();
    {
        std::unique_lock lock(mJobMutex);
        if (mCompileFailed.count(key) == 0U && mCompiledDone.count(key) == 0U && mQueued.count(key) != 0U) {
            for (auto it = mJobs.begin(); it != mJobs.end(); ++it) {
                if (it->Key == key) {
                    CompileJob job = std::move(*it);
                    job.Blocking = true;
                    mJobs.erase(it);
                    mJobs.push_front(std::move(job));
                    break;
                }
            }
            if (mBlockingWaiters++ == 0U) {
                BoostWorkerForWaitLocked(true);
            }
            mJobReady.notify_one();
            waited = true;
            const bool finished = WaitForJobLocked(lock, key, waitLimitNs);
            if (--mBlockingWaiters == 0U) {
                BoostWorkerForWaitLocked(false);
            }
            if (!finished) {
                // Still compiling: stays first in line; the caller skips the draw.
                const auto waitedNs = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waitStart)
                        .count());
                mStats.BlockingWaitNanoseconds += waitedNs;
                if (waitedNs > mStats.BlockingWaitMaxNanoseconds) {
                    mStats.BlockingWaitMaxNanoseconds = waitedNs;
                }
                ++mStats.BlockingTimeouts;
                return nullptr;
            }
        }
        if (mCompileFailed.count(key) != 0U) {
            if (failed != nullptr) *failed = true;
            return nullptr;
        }
        const auto done = mCompiledDone.find(key);
        if (done == mCompiledDone.end()) {
            if (failed != nullptr) *failed = true;
            return nullptr;
        }
        dksh = std::move(done->second);
        mCompiledDone.erase(done);
        mQueued.erase(key);
    }
    if (waited) {
        const auto waitedNs = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waitStart).count());
        mStats.BlockingWaitNanoseconds += waitedNs;
        if (waitedNs > mStats.BlockingWaitMaxNanoseconds) {
            mStats.BlockingWaitMaxNanoseconds = waitedNs;
        }
        ++mStats.BlockingCompiles;
    }
    const DkShader* shader = Load(key, dksh);
    if (shader != nullptr) {
        mCachedKeys.insert(key);
    } else if (failed != nullptr) {
        *failed = true;
    }
    return shader;
}

bool ShaderStore::CompileNow(ShaderStage stage, uint64_t key, std::string_view text, std::vector<uint8_t>& out) {
#if defined(SM3DL_HAVE_UAM)
    const std::string nulTerminated(text);
    const auto started = std::chrono::steady_clock::now();
    void* dksh = nullptr;
    size_t size = 0;
    int result = 0;
    {
        std::lock_guard lock(mUamMutex);
        mCompileActive.store(true, std::memory_order_relaxed);
        result = uam_compile_dksh(stage == ShaderStage::Vertex ? 0 : 4, nulTerminated.c_str(), &dksh, &size);
        mCompileActive.store(false, std::memory_order_relaxed);
    }
    const auto nanoseconds = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
    if (result == 0 || dksh == nullptr) {
        if (mCompileFailures.fetch_add(1U, std::memory_order_relaxed) < 10U) {
            Log("shaders: %s %016llx could not be compiled on the console",
                stage == ShaderStage::Vertex ? "vertex" : "fragment", static_cast<unsigned long long>(key));
        }
        return false;
    }
    out.assign(static_cast<const uint8_t*>(dksh), static_cast<const uint8_t*>(dksh) + size);
    uam_free(dksh);
    const uint64_t compiled = mCompiled.fetch_add(1U, std::memory_order_relaxed) + 1U;
    mCompileNanoseconds.fetch_add(nanoseconds, std::memory_order_relaxed);
    if (compiled <= 20U) {
        Log("shaders: %s %016llx compiled on the console in %.0f ms (%zu bytes)",
            stage == ShaderStage::Vertex ? "vertex" : "fragment", static_cast<unsigned long long>(key),
            static_cast<double>(nanoseconds) / 1.0e6, size);
    }
    return true;
#else
    (void)stage;
    (void)key;
    (void)text;
    (void)out;
    return false;
#endif
}

void ShaderStore::CompileWorkerEntry(void* self) {
    static_cast<ShaderStore*>(self)->CompileWorker();
}

void ShaderStore::CompileWorker() {
    for (;;) {
        CompileJob job;
        PendingDiskWrite diskWrite;
        PendingPreload preload;
        std::vector<uint8_t> stageMetaWrite;
        bool doDiskWrite = false;
        bool doPreload = false;
        bool doStageMetaWrite = false;
        bool preloadLast = false;
        {
            std::unique_lock lock(mJobMutex);
            mJobReady.wait(lock, [this] {
                return mStopWorker || !mJobs.empty() || !mPendingDiskWrites.empty() ||
                       !mPendingStageMetaWrite.empty() || !mPendingPreloads.empty();
            });
            const bool hasBlockingJob =
                std::any_of(mJobs.begin(), mJobs.end(), [](const CompileJob& j) { return j.Blocking; });
            if (mStopWorker) {
                if (!mPendingDiskWrites.empty()) {
                    diskWrite = std::move(mPendingDiskWrites.front());
                    mPendingDiskWrites.pop_front();
                    doDiskWrite = true;
                } else if (!mPendingStageMetaWrite.empty()) {
                    stageMetaWrite = std::move(mPendingStageMetaWrite);
                    mPendingStageMetaWrite.clear();
                    doStageMetaWrite = true;
                } else {
                    return;
                }
            } else if (ShouldDrainShaderDiskWrite(mJobs.size(), mPendingDiskWrites.size(), mBlockingWaiters,
                                                  hasBlockingJob, false)) {
                diskWrite = std::move(mPendingDiskWrites.front());
                mPendingDiskWrites.pop_front();
                doDiskWrite = true;
            } else if (!mJobs.empty()) {
                const auto pick = PickCompileJob(mJobs, mAwaited, mCompileMostAwaitedFirst);
                job = std::move(*pick);
                mJobs.erase(pick);
                mAwaited.erase(job.Key);
            } else if (!mPendingStageMetaWrite.empty()) {
                stageMetaWrite = std::move(mPendingStageMetaWrite);
                mPendingStageMetaWrite.clear();
                doStageMetaWrite = true;
            } else {
                preload = std::move(mPendingPreloads.front());
                mPendingPreloads.pop_front();
                doPreload = true;
                preloadLast = mPendingPreloads.empty();
            }
        }
        if (doStageMetaWrite) {
            std::error_code dirErr;
            std::filesystem::create_directories(SwitchPath("shadercache"), dirErr);
            (void)WriteAtomicBytes(StageMetaCachePath(), stageMetaWrite);
            continue;
        }
        if (doDiskWrite) {
            if (WriteCompiled(diskWrite.Key, diskWrite.Dksh)) {
                gCompiledRamCache.Put(diskWrite.Key, std::move(diskWrite.Dksh));
            } else {
                gCompiledRamCache.Erase(diskWrite.Key);
            }
            continue;
        }
        if (doPreload) {
            std::vector<uint8_t> bytes = ReadWholeFile(preload.Path);
            const size_t readBytes = bytes.size();
            if (!bytes.empty() && gCompiledRamCache.Put(preload.Key, std::move(bytes))) {
                ++mPreloadDoneCount;
                mPreloadDoneBytes += readBytes;
            }
            if (preloadLast && mPreloadTargetCount != 0U) {
                const double preloadMs =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mPreloadStart)
                        .count();
                Log("shaders: background-preloaded %zu/%zu cached stages into RAM (%.2f MiB) in %.0f ms",
                    mPreloadDoneCount, mPreloadTargetCount,
                    static_cast<double>(mPreloadDoneBytes) / (1024.0 * 1024.0), preloadMs);
            }
            continue;
        }
        std::vector<uint8_t> dksh;
        const bool compiled = CompileNow(job.Stage, job.Key, job.Text, dksh);
        {
            std::lock_guard lock(mJobMutex);
            mAwaited.erase(job.Key); // counts added while it compiled
            if (compiled) {
                // B50: Publish compiled DKSH to the render thread immediately;
                // defer FAT32 SD-card persistence until no blocking compile is active.
                mPendingDiskWrites.push_back({job.Key, dksh});
                mCompiledDone.emplace(job.Key, std::move(dksh));
            } else {
                mCompileFailed.insert(job.Key);
                mQueued.erase(job.Key);
            }
        }
        mJobFinished.notify_all();
    }
}

const DkShader* ShaderStore::Embedded(uint64_t key, std::span<const uint8_t> dksh) {
    if (const auto found = mLoaded.find(key); found != mLoaded.end()) {
        return found->second.get();
    }
    return Load(key, dksh);
}

// The whole DKSH (control section first) goes to code memory and the maker
// gets no separate control pointer, as Aurora's renderer loads them.
const DkShader* ShaderStore::Load(uint64_t key, std::span<const uint8_t> dksh) {
    // A shader using more scratch than the queue has takes the GPU down.
    const auto scratch = DkshPerWarpScratchBytes(dksh);
    if (!scratch.has_value() || *scratch > kPerWarpScratchBytes) {
        if (mStats.LoadFailures++ < 10U) {
            Log("shaders: %016llx needs %d bytes of scratch per warp (queue has %u): refused",
                static_cast<unsigned long long>(key), scratch.has_value() ? static_cast<int>(*scratch) : -1,
                kPerWarpScratchBytes);
        }
        return nullptr;
    }
    const uint32_t at = AlignUp(mCodeUsed, DK_SHADER_CODE_ALIGNMENT);
    if (static_cast<uint64_t>(at) + dksh.size() > kCodeBytes - DK_SHADER_CODE_UNUSABLE_SIZE) {
        if (mStats.LoadFailures++ < 10U) {
            Log("shaders: code memory full (%u KiB used)", mCodeUsed >> 10);
        }
        return nullptr;
    }
    std::memcpy(static_cast<uint8_t*>(dkMemBlockGetCpuAddr(mCode)) + at, dksh.data(), dksh.size());
    auto shader = std::make_unique<DkShader>();
    DkShaderMaker maker;
    dkShaderMakerDefaults(&maker, mCode, at);
    dkShaderInitialize(shader.get(), &maker);
    if (!dkShaderIsValid(shader.get())) {
        if (mStats.LoadFailures++ < 10U) {
            Log("shaders: %016llx (%zu bytes) is not a valid shader", static_cast<unsigned long long>(key),
                dksh.size());
        }
        return nullptr;
    }
    mCodeUsed = at + static_cast<uint32_t>(dksh.size());
    mStats.CodeBytes = mCodeUsed;
    ++mStats.Loaded;
    mCodeWritten = true;
    return mLoaded.emplace(key, std::move(shader)).first->second.get();
}

void ShaderStore::RecordMissing(ShaderStage stage, uint64_t key, std::string_view text) {
    if (!mMissing.insert(key).second) {
        return;
    }
    ++mStats.Missing;
    if (text.empty()) {
        return;
    }
    const std::string missingDir = MissingDirectory();
    std::error_code error;
    std::filesystem::create_directories(missingDir, error);
    char name[64];
    std::snprintf(name, sizeof(name), "/%s_%016llx.glsl", stage == ShaderStage::Vertex ? "vert" : "frag",
                  static_cast<unsigned long long>(key));
    const std::string path = missingDir + name;
    if (std::filesystem::exists(path, error)) {
        return;
    }
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (mStats.Missing <= 20U) {
        Log("shaders: %s %016llx not in the pack (saved for offline compilation)",
            stage == ShaderStage::Vertex ? "vertex" : "fragment", static_cast<unsigned long long>(key));
    }
}

} // namespace Fast::Deko3d

namespace Fast {

void Deko3dBeginPrefetchShaderPack() noexcept {
    if (!Deko3dRendererSelected()) {
        return;
    }
    try {
        bool fast = true;
        if (std::ifstream flag(Deko3d::FastSwitchPath()); flag) {
            char first = '1';
            flag.get(first);
            fast = first != '0';
        }
        const std::string packPath = fast ? Deko3d::FastPackPath() : Deko3d::ExactPackPath();
        std::error_code ec;
        const uintmax_t fileSize = std::filesystem::file_size(packPath, ec);
        if (ec || fileSize == 0U) {
            return;
        }
        const auto writeTime = std::filesystem::last_write_time(packPath, ec);
        if (ec) {
            return;
        }
        auto& state = Deko3d::PackPrefetch();
        std::thread prev;
        {
            std::lock_guard lock(state.Mutex);
            prev = std::move(state.Worker);
            state.Path = packPath;
            state.Bytes.clear();
            state.FileSize = fileSize;
            state.WriteTime = writeTime;
            state.ReadMs = 0.0;
            state.Ready = false;
        }
        if (prev.joinable()) {
            prev.join();
        }
        std::lock_guard lock(state.Mutex);
        state.Worker = std::thread([&state, packPath] {
            const auto started = std::chrono::steady_clock::now();
            std::vector<uint8_t> bytes;
            const bool ok = Deko3d::ReadPackBuffered(packPath, bytes);
            const double readMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            std::lock_guard innerLock(state.Mutex);
            if (ok) {
                state.Bytes = std::move(bytes);
                state.ReadMs = readMs;
                state.Ready = true;
            }
        });
    } catch (...) {
    }
}

void Deko3dShutdownPrefetchShaderPack() noexcept {
    auto& state = Deko3d::PackPrefetch();
    std::thread worker;
    {
        std::lock_guard lock(state.Mutex);
        worker = std::move(state.Worker);
    }
    if (worker.joinable()) {
        worker.join();
    }
    std::lock_guard lock(state.Mutex);
    state.Path.clear();
    state.Bytes.clear();
    state.Ready = false;
}

} // namespace Fast
#endif
