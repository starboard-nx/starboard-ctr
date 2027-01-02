// deko3d shaders (Switch). See gfx_deko3d_shaders.h.
#if defined(__SWITCH__)
#include "gfx_deko3d_shaders.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_compile_order.h"
#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/gfx_deko3d_programs.h"
#include "fast/backends/gfx_deko3d_shader_cache_stamp.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/renderer3ds/pica_gl_shader_dialect.h"
#include "gfx_opengl_pica_uniform_trim.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <chrono>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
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
// Outside logs/: testers attach logs/ to public bug reports, and these texts
// are generated from the game's shader programs.
std::string MissingDirectory() { return SwitchPath("shadercache/failed"); }
std::string CompiledDirectory() { return SwitchPath("shadercache/compiled"); }
[[maybe_unused]] std::string CompiledPackPath() { return SwitchPath("shadercache/deko3d-compiled.pack"); }
[[maybe_unused]] std::string CompiledPackStampPath() { return SwitchPath("shadercache/deko3d-compiled.stamp"); }
std::string StageMetaCachePath() { return SwitchPath("shadercache/stage_meta.v1.cache"); }
std::string ShaderStateMapCachePath() { return SwitchPath("shadercache/shader_state_map.v1.cache"); }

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

bool ReadPackBuffered(const std::string& path, std::vector<uint8_t>& outBytes, size_t maxBytes = 0U) {
    outBytes.clear();
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return false;
    }
    const uint64_t rawSize = static_cast<uint64_t>(st.st_size);
    if (maxBytes != 0U && rawSize > maxBytes) {
        ::close(fd);
        return false;
    }
    const size_t total = static_cast<size_t>(rawSize);
    outBytes.resize(total);
    size_t offset = 0U;
    constexpr size_t kChunkBytes = 2U * 1024U * 1024U;
    while (offset < total) {
        const size_t toRead = std::min(kChunkBytes, total - offset);
        const ssize_t got = ::read(fd, outBytes.data() + offset, toRead);
        if (got <= 0) {
            ::close(fd);
            outBytes.clear();
            return false;
        }
        offset += static_cast<size_t>(got);
    }
    ::close(fd);
    return true;
}

struct PrefetchedCompiledDirEntry {
    uint64_t Key = 0U;
    std::string Path;
};

struct ShaderStartupPrefetchBundle {
    bool HasStageMeta = false;
    std::vector<uint8_t> StageMetaBytes;
    bool HasStateMap = false;
    std::vector<uint8_t> StateMapBytes;
    bool HasCompiledPack = false;
    bool CompiledPackLoadedFromDisk = false;
    ShaderPackIndex CompiledPack;
    size_t CompiledPackBytes = 0U;
    double CompiledPackMs = 0.0;
#if defined(SM3DL_HAVE_UAM) && defined(SM3DL_UAM_IDENTITY)
    bool HasCompiledReset = false;
    CompiledCacheReset CompiledReset{};
#endif
    bool CompiledDirScanned = false;
    bool CompiledDirExisted = false;
    std::vector<PrefetchedCompiledDirEntry> CompiledDirEntries;
    std::vector<std::string> CompiledDirLeftovers;
};

struct ShaderPackPrefetchState {
    std::mutex Mutex;
    std::string Path;
    std::string RootDir;
    bool CompileEnabled = false;
    ShaderPackIndex ParsedPack;
    ShaderStartupPrefetchBundle Bundle;
    std::string ParseError;
    size_t ByteSize = 0U;
    uint64_t FileSize = 0U;
    int64_t WriteSec = 0;
    int64_t WriteNsec = 0;
    double ReadMs = 0.0;
    double ParseMs = 0.0;
    bool Ready = false;
    bool ParsedOk = false;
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

bool TakePrefetchedPack(const std::string& path, ShaderPackIndex& packOut, size_t& byteSizeOut,
                        double& readMsOut, double& parseMsOut, std::string& parseErrorOut, bool& parsedOkOut,
                        ShaderStartupPrefetchBundle* bundleOut = nullptr) {
    byteSizeOut = 0U;
    readMsOut = 0.0;
    parseMsOut = 0.0;
    parseErrorOut.clear();
    parsedOkOut = false;
    if (bundleOut != nullptr) {
        *bundleOut = {};
    }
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
    if (!state.Ready || state.Path != path || state.RootDir != SwitchRootDir() || state.ByteSize == 0U) {
        return false;
    }
    // Verify the pack file was not rebuilt after prefetch started (for example
    // by RunSwitchShaderPrecompileIfNeeded on a recipe upgrade) using one stat().
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || static_cast<uint64_t>(st.st_size) != state.FileSize ||
        static_cast<int64_t>(st.st_mtime) != state.WriteSec ||
        static_cast<int64_t>(st.st_mtim.tv_nsec) != state.WriteNsec) {
        state.ParsedPack = {};
        state.Bundle = {};
        state.ByteSize = 0U;
        state.Ready = false;
        return false;
    }
    packOut = std::move(state.ParsedPack);
    if (bundleOut != nullptr) {
        *bundleOut = std::move(state.Bundle);
    }
    byteSizeOut = state.ByteSize;
    readMsOut = state.ReadMs;
    parseMsOut = state.ParseMs;
    parseErrorOut = std::move(state.ParseError);
    parsedOkOut = state.ParsedOk;
    state.ParsedPack = {};
    state.Bundle = {};
    state.ByteSize = 0U;
    state.Ready = false;
    return true;
}

void LoadPack(const char* path, ShaderPackIndex& pack, ShaderStartupPrefetchBundle* bundleOut = nullptr) {
    size_t byteSize = 0U;
    double readMs = 0.0;
    double parseMs = 0.0;
    std::string parseError;
    bool parsedOk = false;
    if (TakePrefetchedPack(path, pack, byteSize, readMs, parseMs, parseError, parsedOk, bundleOut)) {
        const double mib = static_cast<double>(byteSize) / (1024.0 * 1024.0);
        Log("shaders: read %.1f MiB in %.0f ms (%.1f MiB/s), parsed %.1f ms [prefetched]",
            mib, readMs, readMs > 0.0 ? mib * 1000.0 / readMs : 0.0, parseMs);
        if (!parsedOk) {
            Log("shaders: %s rejected: %s", path, parseError.c_str());
        }
        return;
    }
    std::vector<uint8_t> bytes;
    const auto started = std::chrono::steady_clock::now();
    if (!ReadPackBuffered(path, bytes)) {
        Log("shaders: %s not found or could not be read (every program of it will be missing)", path);
        return;
    }
    readMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    const double mib = static_cast<double>(bytes.size()) / (1024.0 * 1024.0);
    Log("shaders: read %.1f MiB in %.0f ms (%.1f MiB/s)", mib, readMs, readMs > 0.0 ? mib * 1000.0 / readMs : 0.0);
    std::string error;
    if (!pack.Parse(std::move(bytes), &error)) {
        Log("shaders: %s rejected: %s", path, error.c_str());
    }
}

[[nodiscard]] std::string_view FirstAsciiToken(std::string_view text) noexcept {
    size_t begin = 0U;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    size_t end = begin;
    while (end < text.size() && !std::isspace(static_cast<unsigned char>(text[end]))) {
        ++end;
    }
    return text.substr(begin, end - begin);
}

// Process-wide lock that serializes opportunistic background UAM compiles
// (BackgroundShaderPackUpgrader via TryCompileGlslStageToDkshBackground) with
// each other. uam_compile_dksh itself is thread-safe (uam-switch-perf.patch;
// boot precompile already runs it on several cores without this lock), so the
// demand compile in ShaderStore::CompileNow does not take it: it raises
// LiveUamCompileDemand instead, which keeps new background compiles from
// starting, and never waits for one already in flight. Never taken by the
// Deko3D render or game threads.
std::mutex& GlobalUamCompileMutex() noexcept {
    static std::mutex m;
    return m;
}
std::atomic<uint32_t>& LiveUamCompileDemand() noexcept {
    static std::atomic<uint32_t> demand{0U};
    return demand;
}
std::atomic<ShaderStore*>& ActiveWarmShaderStore() noexcept {
    static std::atomic<ShaderStore*> store{nullptr};
    return store;
}

} // namespace

bool ShaderCompilerOnConsole() noexcept {
#if defined(SM3DL_HAVE_UAM)
    static const bool enabled = [] {
        const auto line = ReadConfigFirstLineCached("shader_compile");
        return !line.has_value() || line->empty() || (*line)[0] != '0';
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
    // uam_compile_dksh is internally thread-safe (uam-switch-perf.patch), so boot
    // precompile workers run concurrently across all 3 application cores without
    // serializing on GlobalUamCompileMutex().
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

bool TryCompileGlslStageToDkshBackground(ShaderStage stage, std::string_view glsl, std::vector<uint8_t>& outDksh,
                                         bool& outBusy) {
    outDksh.clear();
    outBusy = false;
#if defined(SM3DL_HAVE_UAM)
    if (glsl.empty()) return false;
    if (LiveUamCompileDemand().load(std::memory_order_acquire) != 0U) {
        outBusy = true;
        return false;
    }
    std::unique_lock<std::mutex> lock(GlobalUamCompileMutex(), std::try_to_lock);
    if (!lock.owns_lock()) {
        outBusy = true;
        return false;
    }
    if (LiveUamCompileDemand().load(std::memory_order_acquire) != 0U) {
        outBusy = true;
        return false;
    }
    const std::string nulTerminated(glsl);
    void* dksh = nullptr;
    size_t size = 0;
    const int ok = uam_compile_dksh(stage == ShaderStage::Vertex ? 0 : 4, nulTerminated.c_str(), &dksh, &size);
    lock.unlock();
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
    return false;
#endif
}

bool IsLiveShaderCompileBusy() noexcept {
    return LiveUamCompileDemand().load(std::memory_order_acquire) != 0U;
}

bool LookupWarmShaderState(ShaderStage stage, uint64_t stateKey, uint16_t dialectFlags, uint64_t& dkshKeyOut,
                           uint32_t& usedUniformBytesOut, uint8_t& stageFlagsOut) noexcept {
    const ShaderStore* store = ActiveWarmShaderStore().load(std::memory_order_acquire);
    if (store == nullptr) {
        return false;
    }
    return store->LookupWarmStateSnapshot(stage, stateKey, dialectFlags, dkshKeyOut, usedUniformBytesOut,
                                          stageFlagsOut);
}

bool HasReadyShaderKey(ShaderStage stage, uint64_t dkshKey) noexcept {
    const ShaderStore* store = ActiveWarmShaderStore().load(std::memory_order_acquire);
    if (store == nullptr || dkshKey == 0U) {
        return false;
    }
    return store->HasReadyKeyThreadSafe(stage, dkshKey);
}

bool IsShaderKeyCompileFailed(uint64_t dkshKey) noexcept {
    const ShaderStore* store = ActiveWarmShaderStore().load(std::memory_order_acquire);
    if (store == nullptr || dkshKey == 0U) {
        return false;
    }
    return store->IsCompileFailedThreadSafe(dkshKey);
}

OptionalVertexStageStatus ProbeOrQueueOptionalVertexStage(
    std::string_view canonicalGlsl, uint64_t /*stateKey*/, uint16_t /*dialectFlags*/,
    uint64_t& dkshKeyOut, uint32_t& usedUniformBytesOut) noexcept {
    dkshKeyOut = 0U;
    usedUniformBytesOut = 0U;
    ShaderStore* store = ActiveWarmShaderStore().load(std::memory_order_acquire);
    if (store == nullptr || canonicalGlsl.empty()) {
        return OptionalVertexStageStatus::Unavailable;
    }
    try {
        std::string translated;
        std::string error;
        if (!Renderer3ds::TranslatePicaShaderToOpenGl43(canonicalGlsl, translated, &error)) {
            return OptionalVertexStageStatus::Failed;
        }
        const size_t usedBytes = PicaGlUniformTrim::VertexUsedBytes(translated);
        if (usedBytes > UINT32_MAX) {
            return OptionalVertexStageStatus::Failed;
        }
        usedUniformBytesOut = static_cast<uint32_t>(usedBytes);
        return store->ProbeOrQueueTranslatedStage(ShaderStage::Vertex, translated, dkshKeyOut);
    } catch (...) {
        return OptionalVertexStageStatus::Unavailable;
    }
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
    if (const auto line = ReadConfigFirstLineCached("shader_fast"); line.has_value() && !line->empty()) {
        fast = (*line)[0] != '0';
    }
    mFastConfigured = fast;
    mFastMathV8Configured = fast && ActiveFragmentFastMathV8();
    mFastMathV9Configured = mFastMathV8Configured && ActiveFragmentFastMathV9();
    mFastMathV10Configured = mFastMathV9Configured && ActiveFragmentFastMathV10();
    mFastMathV11Configured = mFastMathV10Configured && ActiveFragmentFastMathV11();
    const std::string packPath = fast ? FastPackPath() : ExactPackPath();
    Log("shaders: fragment arithmetic %s, pack %s", fast ? "fast" : "exact", packPath.c_str());
    ShaderStartupPrefetchBundle prefetchedBundle{};
    LoadPack(packPath.c_str(), mPack, &prefetchedBundle);
    // The comparison cycle (pica_ab_cycle.h) generates texts of the other
    // arithmetic mode while its "shader" variant is active: their stages
    // come from the other pack (the keys of the two packs do not overlap,
    // a key is the hash of the text).
    if (PicaAbCycle::GetConfig().Enabled && PicaAbCycle::GetConfig().UsesShader) {
        const std::string otherPath = fast ? ExactPackPath() : FastPackPath();
        LoadPack(otherPath.c_str(), mPackOther, nullptr);
        Log("shaders: comparison cycle, second pack %s with %zu stages", otherPath.c_str(), mPackOther.Count());
        mPackOtherTried = true;
    }
    mStats.PackEntries = mPack.Count();
    Log("shaders: %zu precompiled stages in the pack", mPack.Count());
    mCompiledPack.Clear();
#if defined(SM3DL_HAVE_UAM)
    mCompileEnabled = ShaderCompilerOnConsole();
    if (mCompileEnabled && prefetchedBundle.HasCompiledPack) {
        mCompiledPack = std::move(prefetchedBundle.CompiledPack);
        if (prefetchedBundle.CompiledPackLoadedFromDisk) {
            Log("shaders: loaded compiled pack %zu stages (%.2f MiB) in %.1f ms [prefetched]",
                mCompiledPack.Count(), static_cast<double>(prefetchedBundle.CompiledPackBytes) / (1024.0 * 1024.0),
                prefetchedBundle.CompiledPackMs);
        }
    } else {
        LoadCompiledPack();
    }
#endif
    mStageMetaCache.Clear();
    mStateMapCache.Clear();
    mWarmStateMapSnapshot.Clear();
    mBootCachedKeys.clear();
    mRuntimeReadyKeys.clear();
    mCompiledDoneCount.store(0U, std::memory_order_relaxed);
    mRuntimeReadyCount.store(0U, std::memory_order_relaxed);
    mCompileFailedCount.store(0U, std::memory_order_relaxed);
    mStageMetaUnsavedCount = 0U;
    mStageMetaDirty = false;
    mStateMapUnsavedCount = 0U;
    mStateMapDirty = false;
    {
        const std::vector<uint8_t> metaBytes = prefetchedBundle.HasStageMeta
                                                   ? std::move(prefetchedBundle.StageMetaBytes)
                                                   : ReadWholeFile(StageMetaCachePath());
        const auto preloadStart = std::chrono::steady_clock::now();
        size_t preloadedCount = 0U;
        constexpr uint32_t kMaxPreloadCodeBytes = kCodeBytes / 2U;
        const auto preloadStageKey = [&](ShaderStage stage, uint64_t dkshKey) {
            if (mCodeUsed >= kMaxPreloadCodeBytes || mLoaded.count(dkshKey) != 0U) {
                return;
            }
            ShaderStage packedStage = stage;
            auto dksh = mPack.Find(dkshKey, &packedStage);
            if (dksh.empty() && mCompiledPack.Count() != 0U) {
                dksh = mCompiledPack.Find(dkshKey, &packedStage);
            }
            if (!dksh.empty() && packedStage == stage &&
                static_cast<uint64_t>(mCodeUsed) + dksh.size() <= kMaxPreloadCodeBytes) {
                if (Load(dkshKey, dksh) != nullptr) {
                    ++preloadedCount;
                }
            }
        };
        if (!metaBytes.empty() &&
            mStageMetaCache.Deserialize(metaBytes, mFastConfigured, static_cast<uint32_t>(mPack.Count()))) {
            Log("shaders: loaded %zu cached stage metadata entries", mStageMetaCache.Count());
            mStageMetaCache.ForEachStageKey(preloadStageKey);
        }
        const std::vector<uint8_t> stateMapBytes = prefetchedBundle.HasStateMap
                                                       ? std::move(prefetchedBundle.StateMapBytes)
                                                       : ReadWholeFile(ShaderStateMapCachePath());
        bool stateMapPackCountMatched = false;
        if (!stateMapBytes.empty() &&
            mStateMapCache.Deserialize(stateMapBytes, ShaderCompilerIdentity(), mFastConfigured, mFastMathV8Configured,
                                       static_cast<uint32_t>(mPack.Count()), mFastMathV9Configured,
                                       /*allowPackCountMismatch=*/true, &stateMapPackCountMatched,
                                       mFastMathV10Configured, mFastMathV11Configured)) {
            if (!stateMapPackCountMatched) {
                const size_t pruned = mStateMapCache.RetainIf([&](ShaderStage, uint64_t dkshKey) {
                    return !mPack.Find(dkshKey).empty() || !mCompiledPack.Find(dkshKey).empty();
                });
                if (mStateMapCache.Count() != 0U) {
                    mStateMapDirty = true;
                }
                Log("shaders: migrated %zu cached state-map entries across pack update (pruned %zu, fast=%d v8=%d v9=%d v10=%d v11=%d)",
                    mStateMapCache.Count(), pruned, mFastConfigured ? 1 : 0, mFastMathV8Configured ? 1 : 0,
                    mFastMathV9Configured ? 1 : 0, mFastMathV10Configured ? 1 : 0, mFastMathV11Configured ? 1 : 0);
            } else {
                Log("shaders: loaded %zu cached state-map entries (fast=%d v8=%d v9=%d v10=%d v11=%d)",
                    mStateMapCache.Count(), mFastConfigured ? 1 : 0, mFastMathV8Configured ? 1 : 0,
                    mFastMathV9Configured ? 1 : 0, mFastMathV10Configured ? 1 : 0, mFastMathV11Configured ? 1 : 0);
            }
            mStateMapCache.ForEachStageKey(preloadStageKey);
            mWarmStateMapSnapshot = mStateMapCache;
        }
        if (preloadedCount != 0U) {
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - preloadStart).count();
            Log("shaders: preloaded %zu warm pack stages into code memory (%u KiB) in %.2f ms",
                preloadedCount, mCodeUsed >> 10, ms);
        }
    }
#if defined(SM3DL_HAVE_UAM)
    PendingFragmentPolicy pendingPolicy = PendingFragmentPolicy::Uber;
    if (const auto snap = ReadConfigFileSnapshot("shader_compile"); snap.Readable()) {
        pendingPolicy = ParsePendingFragmentPolicy(FirstAsciiToken(snap.Content));
    }
    mCompileAlwaysBlocks = pendingPolicy == PendingFragmentPolicy::Block;
    mPendingUsesUber = pendingPolicy == PendingFragmentPolicy::Uber;
    Log("shaders: pending fragment policy %s",
        mCompileAlwaysBlocks ? "block" : (mPendingUsesUber ? "uber" : "skip"));
    if (const auto snap = ReadConfigFileSnapshot("shader_compile_order"); snap.Readable()) {
        const std::string_view word = FirstAsciiToken(snap.Content);
        mCompileMostAwaitedFirst = !(word == "fifo" || word == "0");
    }
    Log("shaders: compile order %s", mCompileMostAwaitedFirst ? "most awaited first" : "first in, first out");
    gCompiledRamCache.Clear();
    if (mCompileEnabled) {
        const std::string compiledDir = CompiledDirectory();
        mPendingPreloads.clear();
        mPreloadTargetCount = 0U;
        mPreloadDoneCount = 0U;
        mPreloadDoneBytes = 0U;
        mPreloadStart = std::chrono::steady_clock::now();
        std::vector<std::string> leftovers;
        size_t skippedPackCovered = 0U;
        if (prefetchedBundle.CompiledDirScanned && prefetchedBundle.CompiledDirExisted) {
#if defined(SM3DL_UAM_IDENTITY)
            if (prefetchedBundle.HasCompiledReset) {
                const auto& reset = prefetchedBundle.CompiledReset;
                if (reset.Adopted) {
                    Log("shaders: compiler %s: adopted cached stages from sibling precompile stamp (removed %zu invalid)",
                        SM3DL_UAM_IDENTITY, reset.Removed);
                } else if (reset.Changed) {
                    if (reset.Reason == CompiledCacheResetReason::MissingStamp) {
                        Log("shaders: compiler %s: removed %zu stages (missing compiler stamp in compiled/)",
                            SM3DL_UAM_IDENTITY, reset.Removed);
                    } else {
                        Log("shaders: compiler %s: removed %zu stages made by compiler %s", SM3DL_UAM_IDENTITY,
                            reset.Removed,
                            reset.PreviousIdentity.empty() ? "unknown" : reset.PreviousIdentity.c_str());
                    }
                }
            }
#endif
            for (auto& entry : prefetchedBundle.CompiledDirEntries) {
                if (!mPack.Find(entry.Key).empty() || !mCompiledPack.Find(entry.Key).empty()) {
                    ++skippedPackCovered;
                    continue;
                }
                mCachedKeys.insert(entry.Key);
                mPendingPreloads.push_back({entry.Key, std::move(entry.Path)});
            }
            leftovers = std::move(prefetchedBundle.CompiledDirLeftovers);
        } else {
            std::error_code error;
            std::filesystem::create_directories(compiledDir, error);
#if defined(SM3DL_UAM_IDENTITY)
            const auto reset = ResetCompiledCacheForCompiler(compiledDir, SM3DL_UAM_IDENTITY);
            if (reset.Adopted) {
                Log("shaders: compiler %s: adopted cached stages from sibling precompile stamp (removed %zu invalid)",
                    SM3DL_UAM_IDENTITY, reset.Removed);
            } else if (reset.Changed) {
                if (reset.Reason == CompiledCacheResetReason::MissingStamp) {
                    Log("shaders: compiler %s: removed %zu stages (missing compiler stamp in compiled/)",
                        SM3DL_UAM_IDENTITY, reset.Removed);
                } else {
                    Log("shaders: compiler %s: removed %zu stages made by compiler %s", SM3DL_UAM_IDENTITY,
                        reset.Removed,
                        reset.PreviousIdentity.empty() ? "unknown" : reset.PreviousIdentity.c_str());
                }
            }
#endif
            // Scan compiled/ with POSIX opendir/readdir without per-file stat():
            // eliminates hundreds of synchronous Horizon FAT32 stat IPCs at boot.
            // Skip keys already present in the in-RAM shader pack so upgraded packs
            // never trigger redundant microSD background reads during boot/title loads.
            if (DIR* dir = ::opendir(compiledDir.c_str())) {
                while (const dirent* ent = ::readdir(dir)) {
                    const char* rawName = ent->d_name;
                    if (rawName == nullptr) {
                        continue;
                    }
                    const std::string_view name(rawName);
                    // A write the program did not finish (closed from the HOME menu,
                    // power lost): never renamed, never read; removed below.
                    if (name.size() == 25U && name.substr(16) == ".dksh.tmp") {
                        leftovers.push_back(compiledDir + "/" + std::string(name));
                        continue;
                    }
                    uint64_t key = 0U;
                    if (!ParseCompiledStageFileKey(name, key)) {
                        continue;
                    }
                    if (!mPack.Find(key).empty() || !mCompiledPack.Find(key).empty()) {
                        ++skippedPackCovered;
                        continue;
                    }
                    mCachedKeys.insert(key);
                    mPendingPreloads.push_back({key, compiledDir + "/" + std::string(name)});
                }
                ::closedir(dir);
            }
        }
        mPreloadTargetCount = mPendingPreloads.size();
        for (const auto& leftover : leftovers) {
            (void)std::remove(leftover.c_str());
        }
        if (!leftovers.empty()) {
            Log("shaders: removed %zu unfinished cache files", leftovers.size());
        }
        if (mPreloadTargetCount != 0U || skippedPackCovered != 0U) {
            Log("shaders: queued %zu/%zu cached stages for background RAM preload (skipped %zu already in pack)",
                mPreloadTargetCount, mCachedKeys.size(), skippedPackCovered);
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
    mBootCachedKeys = mCachedKeys;
#endif
    ActiveWarmShaderStore().store(this, std::memory_order_release);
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
    ActiveWarmShaderStore().store(nullptr, std::memory_order_release);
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
    if (mStateMapDirty && mStateMapCache.Count() != 0U) {
        auto serialized = mStateMapCache.Serialize(ShaderCompilerIdentity(), mFastConfigured, mFastMathV8Configured,
                                                   static_cast<uint32_t>(mPack.Count()), mFastMathV9Configured,
                                                   mFastMathV10Configured, mFastMathV11Configured);
        mStateMapDirty = false;
        mStateMapUnsavedCount = 0U;
        if (mWorkerStarted) {
            std::lock_guard lock(mJobMutex);
            mPendingStateMapWrite = std::move(serialized);
        } else {
            (void)WriteAtomicBytes(ShaderStateMapCachePath(), serialized);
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
    CompactCompiledPackOnShutdown();
#endif
    if (mStats.ScratchStages > 0U) {
        Log("shaders: local scratch summary: stages=%llu max_bytes_per_warp=%u",
            static_cast<unsigned long long>(mStats.ScratchStages), mStats.MaxScratchBytes);
    }
    mStageMetaCache.Clear();
    mStateMapCache.Clear();
    mWarmStateMapSnapshot.Clear();
    mBootCachedKeys.clear();
    mRuntimeReadyKeys.clear();
    mCompiledDoneCount.store(0U, std::memory_order_relaxed);
    mRuntimeReadyCount.store(0U, std::memory_order_relaxed);
    mCompileFailedCount.store(0U, std::memory_order_relaxed);
    gCompiledRamCache.Clear();
    mCompiledPack.Clear();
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

void ShaderStore::LoadCompiledPack() {
#if defined(SM3DL_HAVE_UAM) && defined(SM3DL_UAM_IDENTITY)
    if (!mCompileEnabled) {
        return;
    }
    const std::string_view cleanIdentity = TrimStampAsciiWhitespace(SM3DL_UAM_IDENTITY);
    if (cleanIdentity.empty()) {
        return;
    }
    const std::string packPath = CompiledPackPath();
    const std::string stampPath = CompiledPackStampPath();
    std::error_code ec;
    std::filesystem::remove(packPath + ".tmp", ec);
    std::filesystem::remove(stampPath + ".tmp", ec);

    std::string stampIdentity;
    const bool hasStamp = ReadCompilerStampFile(stampPath, stampIdentity);
    const bool stampMatches = hasStamp && stampIdentity == cleanIdentity;
    if (!stampMatches) {
        if (std::filesystem::exists(packPath, ec)) {
            std::filesystem::remove(packPath, ec);
            std::filesystem::remove(stampPath, ec);
            Log("shaders: removed stale compiled pack (compiler mismatch or missing stamp)");
        }
        return;
    }
    if (!std::filesystem::exists(packPath, ec)) {
        return;
    }

    const auto started = std::chrono::steady_clock::now();
    std::vector<uint8_t> bytes;
    if (!ReadPackBuffered(packPath, bytes, kCompiledShaderPackMaxBytes)) {
        Log("shaders: compiled pack %s unreadable or over %zu MiB limit; removing",
            packPath.c_str(), kCompiledShaderPackMaxBytes >> 20);
        std::filesystem::remove(packPath, ec);
        return;
    }
    const size_t byteSize = bytes.size();
    std::string parseError;
    if (!mCompiledPack.Parse(std::move(bytes), &parseError)) {
        Log("shaders: compiled pack %s rejected (%s); removing", packPath.c_str(), parseError.c_str());
        std::filesystem::remove(packPath, ec);
        return;
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    Log("shaders: loaded compiled pack %zu stages (%.2f MiB) in %.1f ms",
        mCompiledPack.Count(), static_cast<double>(byteSize) / (1024.0 * 1024.0), ms);
#endif
}

void ShaderStore::CompactCompiledPackOnShutdown() noexcept {
#if defined(SM3DL_HAVE_UAM) && defined(SM3DL_UAM_IDENTITY)
    if (!mCompileEnabled) {
        return;
    }
    const std::string_view cleanIdentity = TrimStampAsciiWhitespace(SM3DL_UAM_IDENTITY);
    if (cleanIdentity.empty()) {
        return;
    }
    try {
        const auto started = std::chrono::steady_clock::now();
        const std::string compiledDir = CompiledDirectory();
        struct LooseFileRef {
            uint64_t Key = 0U;
            std::string Path;
        };
        std::vector<LooseFileRef> newLooseFiles;
        std::vector<LooseFileRef> redundantLooseFiles;
        if (DIR* dir = ::opendir(compiledDir.c_str())) {
            while (const dirent* ent = ::readdir(dir)) {
                const char* rawName = ent->d_name;
                if (rawName == nullptr) {
                    continue;
                }
                uint64_t key = 0U;
                if (!ParseCompiledStageFileKey(std::string_view(rawName), key)) {
                    continue;
                }
                if (!mPack.Find(key).empty()) {
                    continue;
                }
                if (!mCompiledPack.Find(key).empty()) {
                    redundantLooseFiles.push_back(LooseFileRef{key, compiledDir + "/" + std::string(rawName)});
                    continue;
                }
                if (newLooseFiles.size() < kCompiledShaderPackMaxCompactPerShutdown) {
                    newLooseFiles.push_back(LooseFileRef{key, compiledDir + "/" + std::string(rawName)});
                }
            }
            ::closedir(dir);
        }

        size_t prunableExisting = 0U;
        size_t keptExistingBytes = 16U;
        for (const ShaderPackEntry& entry : mCompiledPack.Entries()) {
            if (!mPack.Find(entry.Key).empty()) {
                ++prunableExisting;
            } else {
                keptExistingBytes += sizeof(ShaderPackEntry) + static_cast<size_t>(entry.Size);
            }
        }

        const std::string packPath = CompiledPackPath();
        const std::string stampPath = CompiledPackStampPath();
        if (newLooseFiles.empty() && prunableExisting == 0U) {
            if (!redundantLooseFiles.empty()) {
                std::string verifyIdentity;
                if (ReadCompilerStampFile(stampPath, verifyIdentity) && verifyIdentity == cleanIdentity) {
                    for (const LooseFileRef& ref : redundantLooseFiles) {
                        (void)std::remove(ref.Path.c_str());
                    }
                }
            }
            return;
        }

        std::vector<CompiledPackLooseBlob> looseBlobs;
        looseBlobs.reserve(newLooseFiles.size());
        size_t approxBytes = keptExistingBytes;
        for (const LooseFileRef& ref : newLooseFiles) {
            if (approxBytes + sizeof(ShaderPackEntry) >= kCompiledShaderPackMaxBytes) {
                break;
            }
            const size_t maxBlob = kCompiledShaderPackMaxBytes - approxBytes - sizeof(ShaderPackEntry);
            std::vector<uint8_t> dksh;
            if (!ReadPackBuffered(ref.Path, dksh, maxBlob)) {
                continue;
            }
            approxBytes += sizeof(ShaderPackEntry) + dksh.size();
            looseBlobs.push_back(CompiledPackLooseBlob{ref.Key, std::move(dksh)});
        }

        std::vector<uint8_t> packBytes;
        std::vector<uint64_t> compactedKeys;
        CompiledPackBuildStats buildStats{};
        if (!BuildCompiledShaderPackBytes(mPack, mCompiledPack, looseBlobs, packBytes, &compactedKeys, &buildStats,
                                          kCompiledShaderPackMaxBytes)) {
            return;
        }

        if (buildStats.TotalEntries == 0U) {
            if (mCompiledPack.Count() != 0U) {
                std::error_code ec;
                std::filesystem::remove(packPath, ec);
                std::filesystem::remove(stampPath, ec);
                Log("shaders: removed empty compiled pack (all stages now in main pack)");
            }
            return;
        }

        if (buildStats.AddedFromLoose == 0U && prunableExisting == 0U) {
            return;
        }

        std::error_code dirErr;
        std::filesystem::create_directories(SwitchPath("shadercache"), dirErr);
        if (!WriteAtomicBytes(packPath, packBytes)) {
            Log("shaders: compiled pack compaction write failed (keeping loose stages intact)");
            return;
        }
        WriteCompilerStampFile(stampPath, cleanIdentity);
        std::string verifyIdentity;
        if (!ReadCompilerStampFile(stampPath, verifyIdentity) || verifyIdentity != cleanIdentity) {
            Log("shaders: compiled pack stamp write failed (keeping loose stages intact)");
            return;
        }

        std::unordered_set<uint64_t> compactedSet(compactedKeys.begin(), compactedKeys.end());
        size_t removedLoose = 0U;
        for (const LooseFileRef& ref : newLooseFiles) {
            if (compactedSet.count(ref.Key) != 0U && std::remove(ref.Path.c_str()) == 0) {
                ++removedLoose;
            }
        }
        ShaderPackIndex verifyPack;
        if (!redundantLooseFiles.empty() && verifyPack.Parse(std::move(packBytes), nullptr)) {
            for (const LooseFileRef& ref : redundantLooseFiles) {
                if (!verifyPack.Find(ref.Key).empty() && std::remove(ref.Path.c_str()) == 0) {
                    ++removedLoose;
                }
            }
        }
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        Log("shaders: compacted %zu loose stage(s) into deko3d-compiled.pack (%zu total, %.2f MiB, unlinked %zu) in %.0f ms",
            buildStats.AddedFromLoose, buildStats.TotalEntries,
            static_cast<double>(buildStats.TotalBytes) / (1024.0 * 1024.0), removedLoose, ms);
    } catch (...) {
    }
#endif
}

bool ShaderStore::HasReadyKey(ShaderStage stage, uint64_t key) const noexcept {
    if (key == 0U) {
        return false;
    }
    if (mLoaded.count(key) != 0U) {
        return true;
    }
    ShaderStage packedStage = stage;
    if (!mPack.Find(key, &packedStage).empty() && packedStage == stage) {
        return true;
    }
    if (mCompiledPack.Count() != 0U && !mCompiledPack.Find(key, &packedStage).empty() && packedStage == stage) {
        return true;
    }
    if (mPackOther.Count() != 0U && !mPackOther.Find(key, &packedStage).empty() && packedStage == stage) {
        return true;
    }
    if (mCompileEnabled && mCachedKeys.count(key) != 0U) {
        return true;
    }
    if (mRuntimeReadyCount.load(std::memory_order_acquire) != 0U) {
        std::lock_guard lock(mJobMutex);
        if (mRuntimeReadyKeys.count(key) != 0U) {
            return true;
        }
    }
    return false;
}

bool ShaderStore::HasReadyKeyThreadSafe(ShaderStage stage, uint64_t key) const noexcept {
    if (key == 0U) {
        return false;
    }
    ShaderStage packedStage = stage;
    if (!mPack.Find(key, &packedStage).empty() && packedStage == stage) {
        return true;
    }
    if (mCompiledPack.Count() != 0U && !mCompiledPack.Find(key, &packedStage).empty() && packedStage == stage) {
        return true;
    }
    if (mCompileEnabled && mBootCachedKeys.count(key) != 0U) {
        return true;
    }
    if (mRuntimeReadyCount.load(std::memory_order_acquire) != 0U) {
        std::lock_guard lock(mJobMutex);
        if (mRuntimeReadyKeys.count(key) != 0U) {
            return true;
        }
    }
    return false;
}

bool ShaderStore::IsCompileFailedThreadSafe(uint64_t key) const noexcept {
    if (key == 0U || mCompileFailedCount.load(std::memory_order_acquire) == 0U) {
        return false;
    }
    std::lock_guard lock(mJobMutex);
    return mCompileFailed.count(key) != 0U;
}

OptionalVertexStageStatus ShaderStore::ProbeOrQueueTranslatedStage(
    ShaderStage stage, std::string_view translatedText, uint64_t& keyOut) noexcept {
    keyOut = 0U;
    if (translatedText.empty()) {
        return OptionalVertexStageStatus::Unavailable;
    }
    const uint64_t key = ShaderTextKey(stage, translatedText);
    keyOut = key;
    if (HasReadyKeyThreadSafe(stage, key)) {
        return OptionalVertexStageStatus::Ready;
    }
    if (!mCompileEnabled) {
        return OptionalVertexStageStatus::Unavailable;
    }
    try {
        std::lock_guard lock(mJobMutex);
        if (mRuntimeReadyKeys.count(key) != 0U || mCompiledDone.count(key) != 0U) {
            return OptionalVertexStageStatus::Ready;
        }
        if (mCompileFailed.count(key) != 0U) {
            return OptionalVertexStageStatus::Failed;
        }
        if (mQueued.insert(key).second) {
            mJobs.push_back({stage, key, std::string(translatedText), false, stage == ShaderStage::Vertex});
            mJobReady.notify_one();
        }
        return OptionalVertexStageStatus::Pending;
    } catch (...) {
        return OptionalVertexStageStatus::Unavailable;
    }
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

bool ShaderStore::LookupWarmStateSnapshot(ShaderStage stage, uint64_t stateKey, uint16_t dialectFlags,
                                          uint64_t& dkshKeyOut, uint32_t& usedUniformBytesOut,
                                          uint8_t& stageFlagsOut) const noexcept {
    if (!mWarmStateMapSnapshot.Find(stage, stateKey, dialectFlags, dkshKeyOut, usedUniformBytesOut, stageFlagsOut)) {
        return false;
    }
    ShaderStage packedStage = stage;
    if (!mPack.Find(dkshKeyOut, &packedStage).empty() && packedStage == stage) {
        return true;
    }
    if (mCompiledPack.Count() != 0U && !mCompiledPack.Find(dkshKeyOut, &packedStage).empty() && packedStage == stage) {
        return true;
    }
    if (mCompileEnabled && mBootCachedKeys.count(dkshKeyOut) != 0U) {
        return true;
    }
    return false;
}

void ShaderStore::RecordShaderStateMap(ShaderStage stage, uint64_t stateKey, uint16_t dialectFlags, uint64_t dkshKey,
                                       size_t usedUniformBytes, uint8_t stageFlags) {
    if (!mStateMapCache.Insert(stage, stateKey, dialectFlags, dkshKey, usedUniformBytes, stageFlags)) {
        return;
    }
    mStateMapDirty = true;
    ++mStateMapUnsavedCount;
    constexpr uint32_t kFlushBatch = 64U;
    if (mWorkerStarted && mStateMapUnsavedCount >= kFlushBatch) {
        auto serialized = mStateMapCache.Serialize(ShaderCompilerIdentity(), mFastConfigured, mFastMathV8Configured,
                                                   static_cast<uint32_t>(mPack.Count()), mFastMathV9Configured,
                                                   mFastMathV10Configured, mFastMathV11Configured);
        mStateMapDirty = false;
        mStateMapUnsavedCount = 0U;
        {
            std::lock_guard lock(mJobMutex);
            mPendingStateMapWrite = std::move(serialized);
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
    if (dksh.empty() && mCompiledPack.Count() != 0U) {
        dksh = mCompiledPack.Find(key, &packedStage);
    }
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
    if (mCompileEnabled && mCompiledDoneCount.load(std::memory_order_acquire) != 0U) {
        std::vector<uint8_t> doneDksh;
        {
            std::lock_guard lock(mJobMutex);
            if (const auto done = mCompiledDone.find(key); done != mCompiledDone.end()) {
                doneDksh = std::move(done->second);
                mCompiledDone.erase(done);
                mQueued.erase(key);
                mCompiledDoneCount.store(static_cast<uint32_t>(mCompiledDone.size()), std::memory_order_release);
            }
        }
        if (!doneDksh.empty()) {
            if (const DkShader* compiled = Load(key, doneDksh); compiled != nullptr) {
                mCachedKeys.insert(key);
                return compiled;
            }
            // Loading failed (e.g. code heap full): clear readiness and mark
            // failed so callers do not repeatedly retry a permanently unloaded key.
            std::lock_guard lock(mJobMutex);
            if (mRuntimeReadyKeys.erase(key) != 0U) {
                mRuntimeReadyCount.store(static_cast<uint32_t>(mRuntimeReadyKeys.size()), std::memory_order_release);
            }
            if (mCompileFailed.insert(key).second) {
                mCompileFailedCount.store(static_cast<uint32_t>(mCompileFailed.size()), std::memory_order_release);
            }
        }
    }
    return nullptr;
}

const DkShader* ShaderStore::FindWithFallback(ShaderStage stage, std::string_view text, uint64_t fallbackKey,
                                              bool block, bool* pending, uint64_t* keyOut, uint64_t waitLimitNs,
                                              bool* usedFallbackOut, bool allowCompile) {
    if (pending != nullptr) *pending = false;
    if (usedFallbackOut != nullptr) *usedFallbackOut = false;
    const uint64_t key = ShaderTextKey(stage, text);
    if (keyOut != nullptr) *keyOut = key;
    if (const DkShader* primary = FindReadyKey(stage, key); primary != nullptr) {
        return primary;
    }
    if (fallbackKey != 0U && fallbackKey != key) {
        if (const DkShader* fallback = FindReadyKey(stage, fallbackKey); fallback != nullptr) {
            if (!allowCompile) {
                if (usedFallbackOut != nullptr) *usedFallbackOut = true;
                return fallback;
            }
            if (mCompileEnabled && !text.empty()) {
                std::vector<uint8_t> doneDksh;
                bool compileFailed = false;
                {
                    std::lock_guard lock(mJobMutex);
                    if (const auto done = mCompiledDone.find(key); done != mCompiledDone.end()) {
                        doneDksh = std::move(done->second);
                        mCompiledDone.erase(done);
                        mQueued.erase(key);
                        mCompiledDoneCount.store(static_cast<uint32_t>(mCompiledDone.size()),
                                                 std::memory_order_release);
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
    if (!allowCompile) {
        return nullptr;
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
    if (dksh.empty() && mCompiledPack.Count() != 0U) {
        dksh = mCompiledPack.Find(key, &packedStage);
    }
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
                mCompiledDoneCount.store(static_cast<uint32_t>(mCompiledDone.size()), std::memory_order_release);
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
        mCompiledDoneCount.store(static_cast<uint32_t>(mCompiledDone.size()), std::memory_order_release);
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
        mCompiledDoneCount.store(static_cast<uint32_t>(mCompiledDone.size()), std::memory_order_release);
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
        struct DemandGuard {
            DemandGuard() noexcept { LiveUamCompileDemand().fetch_add(1U, std::memory_order_acq_rel); }
            ~DemandGuard() { LiveUamCompileDemand().fetch_sub(1U, std::memory_order_acq_rel); }
        } demandGuard;
        // No GlobalUamCompileMutex here: a background upgrade compile that
        // already holds it would make this demand compile (and the render
        // thread blocked in WaitCompiled on it) wait for that whole compile.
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

void ShaderStore::NotifyHostFrame(uint64_t hostFrame) noexcept {
    mHostFrame.store(hostFrame, std::memory_order_relaxed);
    if (hostFrame >= kShaderPreloadDeferHostFrames &&
        !mPreloadDeferReleased.exchange(true, std::memory_order_acq_rel)) {
        mJobReady.notify_one();
    }
}

void ShaderStore::CompileWorkerEntry(void* self) {
    static_cast<ShaderStore*>(self)->CompileWorker();
}

void ShaderStore::CompileWorker() {
    bool preloadStarted = false;
    for (;;) {
        CompileJob job;
        PendingDiskWrite diskWrite;
        PendingPreload preload;
        std::vector<uint8_t> stageMetaWrite;
        std::vector<uint8_t> stateMapWrite;
        bool doDiskWrite = false;
        bool doPreload = false;
        bool doStageMetaWrite = false;
        bool doStateMapWrite = false;
        bool preloadLast = false;
        {
            std::unique_lock lock(mJobMutex);
            mJobReady.wait(lock, [this] {
                const bool preloadReady =
                    !mPendingPreloads.empty() &&
                    mHostFrame.load(std::memory_order_relaxed) >= kShaderPreloadDeferHostFrames;
                return mStopWorker || !mJobs.empty() || !mPendingDiskWrites.empty() ||
                       !mPendingStageMetaWrite.empty() || !mPendingStateMapWrite.empty() ||
                       preloadReady;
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
                } else if (!mPendingStateMapWrite.empty()) {
                    stateMapWrite = std::move(mPendingStateMapWrite);
                    mPendingStateMapWrite.clear();
                    doStateMapWrite = true;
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
            } else if (!mPendingStateMapWrite.empty()) {
                stateMapWrite = std::move(mPendingStateMapWrite);
                mPendingStateMapWrite.clear();
                doStateMapWrite = true;
            } else if (ShouldRunShaderBackgroundPreload(
                           mHostFrame.load(std::memory_order_relaxed), !mJobs.empty(),
                           !mPendingDiskWrites.empty(),
                           !mPendingStageMetaWrite.empty() || !mPendingStateMapWrite.empty(),
                           mPendingPreloads.size())) {
                preload = std::move(mPendingPreloads.front());
                mPendingPreloads.pop_front();
                doPreload = true;
                preloadLast = mPendingPreloads.empty();
            } else {
                continue;
            }
        }
        if (doStageMetaWrite) {
            std::error_code dirErr;
            std::filesystem::create_directories(SwitchPath("shadercache"), dirErr);
            (void)WriteAtomicBytes(StageMetaCachePath(), stageMetaWrite);
            continue;
        }
        if (doStateMapWrite) {
            std::error_code dirErr;
            std::filesystem::create_directories(SwitchPath("shadercache"), dirErr);
            (void)WriteAtomicBytes(ShaderStateMapCachePath(), stateMapWrite);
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
            if (!preloadStarted) {
                preloadStarted = true;
                mPreloadStart = std::chrono::steady_clock::now();
            }
            if (mPreloadDoneBytes < gCompiledRamCache.MaxBytes()) {
                std::vector<uint8_t> bytes = ReadWholeFile(preload.Path);
                const size_t readBytes = bytes.size();
                if (!bytes.empty() && gCompiledRamCache.Put(preload.Key, std::move(bytes))) {
                    ++mPreloadDoneCount;
                    mPreloadDoneBytes += readBytes;
                }
            }
            if (preloadLast && mPreloadTargetCount != 0U) {
                const double preloadMs =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mPreloadStart)
                        .count();
                Log("shaders: background-preloaded %zu/%zu cached stages into RAM (%.2f MiB) in %.0f ms",
                    mPreloadDoneCount, mPreloadTargetCount,
                    static_cast<double>(mPreloadDoneBytes) / (1024.0 * 1024.0), preloadMs);
            } else {
                // Pace background microSD reads with an interruptible 2 ms yield
                // so real compile jobs or shutdown wake immediately without SD contention.
                std::unique_lock lock(mJobMutex);
                mJobReady.wait_for(lock, std::chrono::milliseconds(kShaderPreloadInterFileYieldMs), [this] {
                    return mStopWorker || !mJobs.empty() || !mPendingDiskWrites.empty() ||
                           !mPendingStageMetaWrite.empty() || !mPendingStateMapWrite.empty();
                });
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
                mCompiledDoneCount.store(static_cast<uint32_t>(mCompiledDone.size()), std::memory_order_release);
                if (mRuntimeReadyKeys.insert(job.Key).second) {
                    mRuntimeReadyCount.store(static_cast<uint32_t>(mRuntimeReadyKeys.size()),
                                             std::memory_order_release);
                }
            } else {
                if (mCompileFailed.insert(job.Key).second) {
                    mCompileFailedCount.store(static_cast<uint32_t>(mCompileFailed.size()),
                                              std::memory_order_release);
                }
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
    if (*scratch > 0U) {
        ++mStats.ScratchStages;
        if (*scratch > mStats.MaxScratchBytes) {
            mStats.MaxScratchBytes = *scratch;
        }
        if (mStats.ScratchStages <= 8U) {
            Log("shaders: warning %016llx uses %u bytes/warp local scratch memory",
                static_cast<unsigned long long>(key), *scratch);
        }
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
    {
        std::lock_guard lock(mJobMutex);
        if (mRuntimeReadyKeys.insert(key).second) {
            mRuntimeReadyCount.store(static_cast<uint32_t>(mRuntimeReadyKeys.size()), std::memory_order_release);
        }
    }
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
        if (const auto line = Deko3d::ReadConfigFirstLineCached("shader_fast"); line.has_value() && !line->empty()) {
            fast = (*line)[0] != '0';
        }
        const std::string packPath = fast ? Deko3d::FastPackPath() : Deko3d::ExactPackPath();
        struct stat st{};
        if (::stat(packPath.c_str(), &st) != 0 || st.st_size <= 0) {
            return;
        }
        const uint64_t fileSize = static_cast<uint64_t>(st.st_size);
        const int64_t writeSec = static_cast<int64_t>(st.st_mtime);
        const int64_t writeNsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
        const std::string rootDir(Deko3d::SwitchRootDir());
        const bool compileEnabled = Deko3d::ShaderCompilerOnConsole();
        const std::string stageMetaPath = Deko3d::StageMetaCachePath();
        const std::string stateMapPath = Deko3d::ShaderStateMapCachePath();
        const std::string compiledPackPath = Deko3d::CompiledPackPath();
        const std::string compiledStampPath = Deko3d::CompiledPackStampPath();
        const std::string compiledDir = Deko3d::CompiledDirectory();
        auto& state = Deko3d::PackPrefetch();
        std::thread prev;
        {
            std::lock_guard lock(state.Mutex);
            prev = std::move(state.Worker);
        }
        if (prev.joinable()) {
            prev.join();
        }
        std::lock_guard lock(state.Mutex);
        state.Path = packPath;
        state.RootDir = rootDir;
        state.CompileEnabled = compileEnabled;
        state.ParsedPack = {};
        state.Bundle = {};
        state.ParseError.clear();
        state.ByteSize = 0U;
        state.FileSize = fileSize;
        state.WriteSec = writeSec;
        state.WriteNsec = writeNsec;
        state.ReadMs = 0.0;
        state.ParseMs = 0.0;
        state.Ready = false;
        state.ParsedOk = false;
        state.Worker = std::thread([&state, packPath, compileEnabled, stageMetaPath, stateMapPath,
                                    compiledPackPath, compiledStampPath, compiledDir] {
            const auto started = std::chrono::steady_clock::now();
            std::vector<uint8_t> bytes;
            const bool ok = Deko3d::ReadPackBuffered(packPath, bytes);
            const auto afterRead = std::chrono::steady_clock::now();
            const double readMs =
                std::chrono::duration<double, std::milli>(afterRead - started).count();
            if (!ok || bytes.empty()) {
                return;
            }
            const size_t byteSize = bytes.size();
            Deko3d::ShaderPackIndex parsed;
            std::string parseError;
            const bool parsedOk = parsed.Parse(std::move(bytes), &parseError);
            const double parseMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - afterRead).count();
            Deko3d::ShaderStartupPrefetchBundle bundle{};
            if (parsedOk) {
                bundle.StageMetaBytes = Deko3d::ReadWholeFile(stageMetaPath);
                bundle.HasStageMeta = true;
                bundle.StateMapBytes = Deko3d::ReadWholeFile(stateMapPath);
                bundle.HasStateMap = true;
#if defined(SM3DL_HAVE_UAM) && defined(SM3DL_UAM_IDENTITY)
                if (compileEnabled) {
                    const std::string_view cleanIdentity = Deko3d::TrimStampAsciiWhitespace(SM3DL_UAM_IDENTITY);
                    if (!cleanIdentity.empty()) {
                        std::error_code ec;
                        std::filesystem::remove(compiledPackPath + ".tmp", ec);
                        std::filesystem::remove(compiledStampPath + ".tmp", ec);
                        std::string stampIdentity;
                        const bool hasStamp = Deko3d::ReadCompilerStampFile(compiledStampPath, stampIdentity);
                        if (hasStamp && stampIdentity == cleanIdentity) {
                            struct stat cSt{};
                            if (::stat(compiledPackPath.c_str(), &cSt) != 0) {
                                if (errno == ENOENT) {
                                    bundle.HasCompiledPack = true;
                                    bundle.CompiledPackLoadedFromDisk = false;
                                }
                            } else {
                                const auto cStarted = std::chrono::steady_clock::now();
                                std::vector<uint8_t> cBytes;
                                if (Deko3d::ReadPackBuffered(compiledPackPath, cBytes,
                                                             Deko3d::kCompiledShaderPackMaxBytes)) {
                                    const size_t cByteSize = cBytes.size();
                                    std::string cErr;
                                    if (bundle.CompiledPack.Parse(std::move(cBytes), &cErr)) {
                                        bundle.HasCompiledPack = true;
                                        bundle.CompiledPackLoadedFromDisk = true;
                                        bundle.CompiledPackBytes = cByteSize;
                                        bundle.CompiledPackMs = std::chrono::duration<double, std::milli>(
                                                                    std::chrono::steady_clock::now() - cStarted)
                                                                    .count();
                                    }
                                }
                            }
                        }
                    }
                    std::error_code dirEc;
                    const bool dirExists = std::filesystem::is_directory(compiledDir, dirEc) && !dirEc;
                    if (dirExists) {
                        bundle.CompiledReset =
                            Deko3d::ResetCompiledCacheForCompiler(compiledDir, SM3DL_UAM_IDENTITY);
                        bundle.HasCompiledReset = true;
                        if (DIR* dir = ::opendir(compiledDir.c_str())) {
                            while (const dirent* ent = ::readdir(dir)) {
                                const char* rawName = ent->d_name;
                                if (rawName == nullptr) {
                                    continue;
                                }
                                const std::string_view name(rawName);
                                if (name.size() == 25U && name.substr(16) == ".dksh.tmp") {
                                    bundle.CompiledDirLeftovers.push_back(compiledDir + "/" + std::string(name));
                                    continue;
                                }
                                uint64_t key = 0U;
                                if (!Deko3d::ParseCompiledStageFileKey(name, key)) {
                                    continue;
                                }
                                bundle.CompiledDirEntries.push_back({key, compiledDir + "/" + std::string(name)});
                            }
                            ::closedir(dir);
                            bundle.CompiledDirExisted = true;
                            bundle.CompiledDirScanned = true;
                        }
                    }
                }
#else
                (void)compileEnabled;
                (void)compiledPackPath;
                (void)compiledStampPath;
                (void)compiledDir;
#endif
            }
            std::lock_guard innerLock(state.Mutex);
            state.ParsedPack = std::move(parsed);
            state.Bundle = std::move(bundle);
            state.ParseError = std::move(parseError);
            state.ByteSize = byteSize;
            state.ReadMs = readMs;
            state.ParseMs = parseMs;
            state.ParsedOk = parsedOk;
            state.Ready = true;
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
    state.RootDir.clear();
    state.CompileEnabled = false;
    state.ParsedPack = {};
    state.Bundle = {};
    state.ParseError.clear();
    state.ByteSize = 0U;
    state.Ready = false;
    state.ParsedOk = false;
}

} // namespace Fast
#endif
