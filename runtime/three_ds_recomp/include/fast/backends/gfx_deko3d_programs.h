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
#include <string_view>
#include <unordered_map>

namespace Fast::Deko3d {

enum class PendingFragmentPolicy : uint8_t {
    Uber = 0,  // Default: render immediately with ready precompiled uber while specialized compiles
    Skip = 1,  // Legacy opt-in ("skip"): skip draws until specialized finishes compiling
    Block = 2, // Opt-in ("block"): wait synchronously for every specialized compile
};

[[nodiscard]] constexpr PendingFragmentPolicy ParsePendingFragmentPolicy(std::string_view word) noexcept {
    if (word == "block") {
        return PendingFragmentPolicy::Block;
    }
    if (word == "skip") {
        return PendingFragmentPolicy::Skip;
    }
    return PendingFragmentPolicy::Uber;
}

[[nodiscard]] constexpr bool IsPostGapFirstSceneFrame(uint64_t currentFrame, uint64_t lastDrawFrame) noexcept {
    constexpr uint64_t kSceneGapHostFrames = 4U; // >66 ms with zero PICA draws (safe for 60/30/20 Hz cadence)
    return lastDrawFrame == ~uint64_t{0} ||
           (currentFrame > lastDrawFrame && (currentFrame - lastDrawFrame) > kSceneGapHostFrames);
}

[[nodiscard]] constexpr bool ShouldSyncSpecializedFragment(bool mustComplete, bool compileAlwaysBlocks,
                                                           bool transitionShaderSync,
                                                           bool firstSceneFrame) noexcept {
    return mustComplete || compileAlwaysBlocks || transitionShaderSync || firstSceneFrame;
}

enum class PicaProgramPick : uint8_t {
    Specialized, // vertex + specialized fragment from the pack
    Uber,        // vertex + the draw's parametric fragment program
    NoVertex,    // the pack lacks the vertex program: skip
    NoFragment,  // neither fragment program is available: skip
};

// Binding and uniform hygiene across cold-compile uber fallback draws and
// cut-short async compile waits:
// - Uber fallback draws disable fragment uniform trimming so the parametric
//   shader always receives the complete TEV/lighting/control/proctex UBO.
// - Entering or leaving an uber fallback draw, skipping a draw while a stage
//   compiles, or cutting short a blocking wait forces fresh shader, fragment
//   UBO, texture, and lighting LUT bindings so stale cached descriptors or
//   uniform sizes never bleed across draws.
struct PicaUberFallbackStatePlan {
    bool ForceRebindBindings = false;
    bool DisableFragmentUniformTrim = false;
    bool InvalidateProgramL1 = false;
    bool NextLastDrawUsedUber = false;
};

[[nodiscard]] constexpr PicaUberFallbackStatePlan PlanPicaUberFallbackState(
    PicaProgramPick pick, bool lastDrawUsedUber, bool blockingTimeoutOccurred, bool drawSkipped) noexcept {
    const bool isUber = !drawSkipped && pick == PicaProgramPick::Uber;
    const bool forceRebind = isUber || lastDrawUsedUber || blockingTimeoutOccurred || drawSkipped;
    return {
        forceRebind,
        isUber,
        blockingTimeoutOccurred,
        drawSkipped ? lastDrawUsedUber : isUber,
    };
}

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
    // Canonical fragment stage flags (kShaderStageFlagNoDiscard,
    // kShaderStageFlagNoFragDepth, kShaderStageFlagNoImageStore); 0 for vertex
    // stages or unknown.
    uint8_t StageFlags = 0U;
    // True when a pre-canonicalization fallback vertex stage (ignoring
    // canonicalize_normquat) is bound in place of a canonicalizing primary
    // vertex stage (e.g. older v2..v11 shader packs).
    bool UsedPreCanonFallback = false;
    // True when any generic fallback shader was bound in place of the requested
    // primary stage (e.g. while an optional bool-specialized or position-only
    // vertex stage compiles asynchronously or failed to compile).
    bool UsedFallback = false;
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
    uint8_t StageFlags = 0U;
    uint8_t FallbackStageFlags = 0U;
    bool FallbackUsedPreCanon = false;
    // Deferred persistence metadata: recorded into stage_meta / shader_state_map
    // ONLY after background compilation succeeds (never while pending or failed).
    uint64_t CanonicalMetaHash = 0U;
    uint32_t CanonicalMetaSize = 0U;
    uint64_t StateKey = 0U;
    uint16_t DialectFlags = 0U;
    bool RecordOnCompile = false;
};

struct NoOpPicaStageCompiledCallback {
    template <typename T>
    constexpr void operator()(const PicaPendingStage<T>&) const noexcept {}
};

// Resolves a stage through `cache` and `pendingStages`, returning a ready
// FallbackShader immediately (never blocking, never skipping draws) while the
// primary stage compiles asynchronously in the background, and hot-swapping to
// the primary shader as soon as it completes.
template <typename T, typename PendingMap, typename PollPending, typename ResolveFresh,
          typename OnCompiled = NoOpPicaStageCompiledCallback>
PicaStageEntry<T> ResolvePicaStageWithFallback(
    PicaStageCache<T>& cache, PendingMap& pendingStages,
    const Renderer3ds::PicaShaderSourceIdentity& identity,
    bool block, uint64_t waitLimitNs,
    PollPending&& pollPending, ResolveFresh&& resolveFresh,
    OnCompiled&& onCompiled = {}) {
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
                    return {pending->second.FallbackShader, pending->second.FallbackUsedUniformBytes, true,
                            pending->second.FallbackStageFlags, pending->second.FallbackUsedPreCanon, true};
                }
                return {nullptr, pending->second.UsedUniformBytes, true, pending->second.StageFlags, false, false};
            }
            if (shader != nullptr && pending->second.RecordOnCompile) {
                onCompiled(pending->second);
            }
            const bool usedFallback = shader == nullptr && hasFallback;
            const T* resolved = shader != nullptr ? shader : pending->second.FallbackShader;
            const size_t usedBytes = shader != nullptr
                                         ? pending->second.UsedUniformBytes
                                         : pending->second.FallbackUsedUniformBytes;
            const uint8_t flags = shader != nullptr
                                      ? pending->second.StageFlags
                                      : pending->second.FallbackStageFlags;
            const bool usedPreCanonFallback =
                shader != nullptr ? false : pending->second.FallbackUsedPreCanon;
            const PicaStageEntry<T> entry{resolved, usedBytes, false, flags, usedPreCanonFallback, usedFallback};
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

template <typename T, typename PendingMap, typename TakeCompiledFn,
          typename OnCompiled = NoOpPicaStageCompiledCallback>
void DrainPendingPicaStages(PicaStageCache<T>& cache, PendingMap& pendingStages,
                            TakeCompiledFn&& takeCompiled,
                            OnCompiled&& onCompiled = {}) {
    for (auto it = pendingStages.begin(); it != pendingStages.end();) {
        bool failed = false;
        const T* shader = takeCompiled(it->second.Key, &failed);
        if (shader != nullptr || failed) {
            if (shader != nullptr && it->second.RecordOnCompile) {
                onCompiled(it->second);
            }
            const bool usedFallback = shader == nullptr && it->second.FallbackShader != nullptr;
            const T* resolved = shader != nullptr ? shader : it->second.FallbackShader;
            const size_t usedBytes = shader != nullptr
                                         ? it->second.UsedUniformBytes
                                         : it->second.FallbackUsedUniformBytes;
            const uint8_t flags = shader != nullptr
                                      ? it->second.StageFlags
                                      : it->second.FallbackStageFlags;
            const bool usedPreCanonFallback =
                shader != nullptr ? false : it->second.FallbackUsedPreCanon;
            cache.Insert(it->first, {resolved, usedBytes, false, flags, usedPreCanonFallback, usedFallback});
            it = pendingStages.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace Fast::Deko3d
