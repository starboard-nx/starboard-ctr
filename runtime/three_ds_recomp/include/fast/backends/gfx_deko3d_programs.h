#pragma once

// Program choice of the deko3d backend for a PICA draw (package 3,
// docs/DEKO3D_PROGRESSO.md). Pure code, tested on the host
// (sm3dl_deko3d_backend_tests).
//
// Each stage is resolved once per canonical source identity: the canonical
// text is translated to GLSL 4.3 (the text the GL backend gives Mesa), keyed
// with ShaderTextKey and looked up in shadercache/deko3d.pack. A miss is
// remembered too, so a draw never translates or hashes a text twice. The draw
// then uses the specialized fragment program when the pack has it, else the
// parametric (uber) program the draw carries (hybrid preparation), else it is
// skipped and counted. Nothing is ever compiled on the render thread.

#include "fast/backends/pica_ab_cycle.h"
#include "fast/renderer3ds/pica_shader_source_identity.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>

namespace Fast::Deko3d {

enum class PicaProgramPick : uint8_t {
    Specialized, // vertex + specialized fragment from the pack
    Uber,        // vertex + the draw's parametric fragment program
    NoVertex,    // the pack lacks the vertex program: skip
    NoFragment,  // neither fragment program is available: skip
};

[[nodiscard]] constexpr PicaProgramPick PickPicaProgram(bool vertex, bool specializedFragment,
                                                        bool uberFragment) noexcept {
    if (!vertex) {
        return PicaProgramPick::NoVertex;
    }
    if (specializedFragment) {
        return PicaProgramPick::Specialized;
    }
    return uberFragment ? PicaProgramPick::Uber : PicaProgramPick::NoFragment;
}

struct PicaProgramPickCounters {
    uint64_t Specialized = 0;
    uint64_t Uber = 0;
    uint64_t NoVertex = 0;
    uint64_t NoFragment = 0;

    void Count(PicaProgramPick pick) noexcept {
        switch (pick) {
            case PicaProgramPick::Specialized: ++Specialized; break;
            case PicaProgramPick::Uber: ++Uber; break;
            case PicaProgramPick::NoVertex: ++NoVertex; break;
            case PicaProgramPick::NoFragment: ++NoFragment; break;
        }
    }
};

struct PicaShaderIdentityHash {
    size_t operator()(const Renderer3ds::PicaShaderSourceIdentity& identity) const noexcept {
        return static_cast<size_t>(identity.Id ^ (identity.SecondaryHash * 0x9E3779B97F4A7C15ULL) ^ identity.Size);
    }
};

template <typename T> struct PicaStageEntry {
    const T* Shader = nullptr;
    size_t UsedUniformBytes = static_cast<size_t>(-1);
    // Being compiled (deko3d: the console compiler's worker has the text):
    // not cached, so a later lookup can take the compiled stage.
    bool Pending = false;
};

// Stage resolutions by canonical source identity. T is the shader object
// (DkShader on the console); nullptr results are cached as misses.
template <typename T> class PicaStageCache {
  public:
    // resolve() runs only the first time an identity is seen.
    template <typename Resolve>
    const T* Get(const Renderer3ds::PicaShaderSourceIdentity& identity, Resolve&& resolve) {
        return GetEntry(identity, [&]() -> PicaStageEntry<T> { return {resolve(), static_cast<size_t>(-1)}; }).Shader;
    }

    template <typename ResolveEntry>
    PicaStageEntry<T> GetEntry(const Renderer3ds::PicaShaderSourceIdentity& identity, ResolveEntry&& resolve) {
        if (mL1 == nullptr) [[unlikely]] {
            mL1 = std::make_unique<std::array<L1Entry, kL1Size>>();
        }
        L1Entry& l1 = (*mL1)[L1Slot(identity)];
        if (l1.Valid && l1.Key == identity) {
            return l1.Value;
        }
        if (const auto found = mStages.find(identity); found != mStages.end()) {
            l1 = {true, identity, found->second};
            return found->second;
        }
        ++mResolutions;
        const PicaStageEntry<T> entry = resolve();
        if (entry.Pending) return entry;
        mStages.emplace(identity, entry);
        l1 = {true, identity, entry};
        return entry;
    }

    // A stage that finished compiling after its lookup reported it pending.
    void Insert(const Renderer3ds::PicaShaderSourceIdentity& identity, const PicaStageEntry<T>& entry) {
        mStages.insert_or_assign(identity, entry);
        if (mL1 != nullptr) {
            L1Entry& l1 = (*mL1)[L1Slot(identity)];
            if (l1.Valid && l1.Key == identity) l1.Value = entry;
        }
    }

    void Clear() noexcept {
        mStages.clear();
        if (mL1 != nullptr) {
            for (auto& l1 : *mL1) {
                l1.Valid = false;
            }
        }
    }

    [[nodiscard]] size_t Size() const noexcept {
        return mStages.size();
    }
    [[nodiscard]] uint64_t Resolutions() const noexcept {
        return mResolutions;
    }

  private:
    static constexpr size_t kL1Size = 256;
    static constexpr size_t kL1LegacySize = 32;

    struct L1Entry {
        bool Valid = false;
        Renderer3ds::PicaShaderSourceIdentity Key{};
        PicaStageEntry<T> Value{};
    };

    [[nodiscard]] static size_t L1Slot(const Renderer3ds::PicaShaderSourceIdentity& identity) noexcept {
        const size_t mask = PicaAbCycle::UseNewCaches() ? (kL1Size - 1U) : (kL1LegacySize - 1U);
        return static_cast<size_t>((identity.Id ^ (identity.Id >> 16U) ^ (identity.SecondaryHash >> 8U)) & mask);
    }

    std::unique_ptr<std::array<L1Entry, kL1Size>> mL1;
    std::unordered_map<Renderer3ds::PicaShaderSourceIdentity, PicaStageEntry<T>, PicaShaderIdentityHash> mStages;
    uint64_t mResolutions = 0;
};

template <typename T> struct PicaPendingStage {
    uint64_t Key = 0;
    size_t UsedUniformBytes = static_cast<size_t>(-1);
    const T* FallbackShader = nullptr;
    size_t FallbackUsedUniformBytes = static_cast<size_t>(-1);
};

// Resolves a stage through `cache` and `pendingStages`, returning a ready
// FallbackShader immediately (never blocking, never skipping draws) while the
// primary stage compiles asynchronously in the background, and hot-swapping to
// the primary shader as soon as it completes.
template <typename T, typename PendingMap, typename PollPending, typename ResolveFresh>
PicaStageEntry<T> ResolvePicaStageWithFallback(
    PicaStageCache<T>& cache, PendingMap& pendingStages,
    const Renderer3ds::PicaShaderSourceIdentity& identity,
    bool block, uint64_t waitLimitNs,
    PollPending&& pollPending, ResolveFresh&& resolveFresh) {
    if (!pendingStages.empty()) {
        if (const auto pending = pendingStages.find(identity); pending != pendingStages.end()) {
            const bool hasFallback = pending->second.FallbackShader != nullptr;
            bool failed = false;
            const T* shader = pollPending(
                pending->second.Key,
                hasFallback ? false : block,
                hasFallback ? uint64_t{0U} : waitLimitNs,
                &failed);
            if (shader == nullptr && !failed) {
                if (hasFallback) {
                    return {pending->second.FallbackShader, pending->second.FallbackUsedUniformBytes, true};
                }
                return {nullptr, pending->second.UsedUniformBytes, true};
            }
            const T* resolved = shader != nullptr ? shader : pending->second.FallbackShader;
            const size_t usedBytes = shader != nullptr
                                         ? pending->second.UsedUniformBytes
                                         : pending->second.FallbackUsedUniformBytes;
            const PicaStageEntry<T> entry{resolved, usedBytes, false};
            cache.Insert(identity, entry);
            pendingStages.erase(pending);
            return entry;
        }
    }
    return cache.GetEntry(identity, [&]() -> PicaStageEntry<T> {
        PicaPendingStage<T> pendingInfo{};
        const PicaStageEntry<T> entry = resolveFresh(pendingInfo);
        if (entry.Pending && pendingInfo.Key != 0U) {
            pendingStages.insert_or_assign(identity, pendingInfo);
        }
        return entry;
    });
}

template <typename T, typename PendingMap, typename TakeCompiledFn>
void DrainPendingPicaStages(PicaStageCache<T>& cache, PendingMap& pendingStages,
                            TakeCompiledFn&& takeCompiled) {
    for (auto it = pendingStages.begin(); it != pendingStages.end();) {
        bool failed = false;
        const T* shader = takeCompiled(it->second.Key, &failed);
        if (shader != nullptr || failed) {
            const T* resolved = shader != nullptr ? shader : it->second.FallbackShader;
            const size_t usedBytes = shader != nullptr
                                         ? it->second.UsedUniformBytes
                                         : it->second.FallbackUsedUniformBytes;
            cache.Insert(it->first, {resolved, usedBytes, false});
            it = pendingStages.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace Fast::Deko3d
