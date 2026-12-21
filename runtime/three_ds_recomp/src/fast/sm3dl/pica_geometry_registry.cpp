#include "fast/sm3dl/pica_geometry_registry.h"
#include "fast/backends/pica_ab_cycle.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace Fast::Sm3dl {
namespace {

constexpr uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

template <typename Value> inline void HashValue(uint64_t& hash, const Value& value) noexcept {
    static_assert(std::is_trivially_copyable_v<Value>);
    if constexpr (sizeof(Value) == 1U) {
        uint8_t byte = 0;
        std::memcpy(&byte, &value, 1U);
        hash = (hash ^ byte) * kFnvPrime;
    } else if constexpr (std::endian::native == std::endian::little && sizeof(Value) == 2U) {
        uint16_t word = 0;
        std::memcpy(&word, &value, 2U);
        hash = (hash ^ (word & 0xFFU)) * kFnvPrime;
        hash = (hash ^ (word >> 8U)) * kFnvPrime;
    } else if constexpr (std::endian::native == std::endian::little && sizeof(Value) == 4U) {
        uint32_t word = 0;
        std::memcpy(&word, &value, 4U);
        hash = (hash ^ (word & 0xFFU)) * kFnvPrime;
        hash = (hash ^ ((word >> 8U) & 0xFFU)) * kFnvPrime;
        hash = (hash ^ ((word >> 16U) & 0xFFU)) * kFnvPrime;
        hash = (hash ^ (word >> 24U)) * kFnvPrime;
    } else if constexpr (std::endian::native == std::endian::little && sizeof(Value) == 8U) {
        uint64_t word = 0;
        std::memcpy(&word, &value, 8U);
        hash = (hash ^ (word & 0xFFU)) * kFnvPrime;
        hash = (hash ^ ((word >> 8U) & 0xFFU)) * kFnvPrime;
        hash = (hash ^ ((word >> 16U) & 0xFFU)) * kFnvPrime;
        hash = (hash ^ ((word >> 24U) & 0xFFU)) * kFnvPrime;
        hash = (hash ^ ((word >> 32U) & 0xFFU)) * kFnvPrime;
        hash = (hash ^ ((word >> 40U) & 0xFFU)) * kFnvPrime;
        hash = (hash ^ ((word >> 48U) & 0xFFU)) * kFnvPrime;
        hash = (hash ^ (word >> 56U)) * kFnvPrime;
    } else {
        const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
        for (size_t index = 0; index < sizeof(Value); ++index) {
            hash = (hash ^ bytes[index]) * kFnvPrime;
        }
    }
}

bool AlignCursor(size_t& cursor, size_t alignment, uint64_t& offset) noexcept {
    if (alignment == 0U || cursor > std::numeric_limits<size_t>::max() - (alignment - 1U)) {
        return false;
    }
    const size_t aligned = (cursor + alignment - 1U) & ~(alignment - 1U);
    cursor = aligned;
    offset = aligned;
    return true;
}

bool AdvanceCursor(size_t& cursor, size_t bytes, size_t alignment, uint64_t& offset) noexcept {
    if (!AlignCursor(cursor, alignment, offset) ||
        bytes > std::numeric_limits<size_t>::max() - cursor) {
        return false;
    }
    cursor += bytes;
    return true;
}

uint64_t StructuralSignature(const PicaGeometryRequest& request) {
    uint64_t hash = kFnvOffset;
    HashValue(hash, request.Indexed);
    HashValue(hash, request.IndicesAre16Bit);
    HashValue(hash, request.VertexCount);
    HashValue(hash, request.BuildPackedStreams);
    for (const auto& stream : request.VertexStreams) {
        HashValue(hash, stream.Binding.Binding);
        HashValue(hash, stream.Binding.ByteStride);
        HashValue(hash, stream.Binding.PerInstance);
        HashValue(hash, stream.Bytes.size());
    }
    for (const auto& attribute : request.VertexAttributes) {
        HashValue(hash, attribute.Location);
        HashValue(hash, attribute.Binding);
        HashValue(hash, attribute.Scalar);
        HashValue(hash, attribute.ComponentCount);
        HashValue(hash, attribute.ByteOffset);
    }
    HashValue(hash, request.IndexBytes.size());
    return hash == 0U ? 1U : hash;
}

bool BuildPreparedGeometry(const PicaGeometryRequest& request, uint64_t structuralSignature,
                           PicaPreparedGeometry& prepared) {
    prepared = {};
    prepared.Identity = request.Identity;
    prepared.ContentVersion = request.ContentVersion;
    prepared.StructuralSignature = structuralSignature;
    prepared.LastUsedFrame = request.FrameId;
    prepared.Indexed = request.Indexed;
    prepared.VertexOrIndexCount = request.VertexCount;

    size_t totalBytes = 0U;
    prepared.SourceBindings.reserve(request.VertexStreams.size());
    for (const auto& stream : request.VertexStreams) {
        if (stream.Binding.ByteStride == 0U || stream.Bytes.empty()) {
            return false;
        }
        uint64_t offset = 0U;
        if (!AdvanceCursor(totalBytes, stream.Bytes.size(), 16U, offset)) {
            return false;
        }
        prepared.SourceBindings.push_back(
            { stream.Binding.Binding, offset, stream.Bytes.size(), stream.Binding.ByteStride });
    }

    std::vector<PicaNriPackedVertexStream> packedStreams;
    if (request.BuildPackedStreams) {
        prepared.PackedValid = BuildPicaNriPackedVertexStreams(request.VertexStreams, request.VertexAttributes,
                                                               packedStreams, &prepared.PackedError);
        if (prepared.PackedValid) {
            prepared.PackedBindings.reserve(packedStreams.size());
            for (const auto& stream : packedStreams) {
                uint64_t offset = 0U;
                if (!AdvanceCursor(totalBytes, stream.Bytes.size(), 16U, offset)) {
                    return false;
                }
                prepared.PackedBindings.push_back({ stream.Binding, offset, stream.Bytes.size(), stream.ByteStride });
            }
        }
    }

    if (!request.Indexed) {
        if (request.VertexCount == 0U) {
            return false;
        }
    } else {
        const size_t indexSize = request.IndicesAre16Bit ? 2U : 1U;
        if (request.IndexBytes.empty() || request.IndexBytes.size() % indexSize != 0U) {
            return false;
        }
        if (!AlignCursor(totalBytes, 4U, prepared.IndexOffset)) {
            return false;
        }
        if (request.IndicesAre16Bit) {
            if (request.IndexBytes.size() > std::numeric_limits<size_t>::max() - totalBytes) {
                return false;
            }
            totalBytes += request.IndexBytes.size();
        } else {
            if (request.IndexBytes.size() >
                (std::numeric_limits<size_t>::max() - totalBytes) / sizeof(uint16_t)) {
                return false;
            }
            totalBytes += request.IndexBytes.size() * sizeof(uint16_t);
        }
        const size_t indexCount = request.IndexBytes.size() / indexSize;
        if (indexCount == 0U || indexCount > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        prepared.VertexOrIndexCount = static_cast<uint32_t>(indexCount);
    }

    prepared.PayloadBytes = totalBytes;
    if (request.SkipPayload && !request.BuildPackedStreams) {
        return true;
    }

    // Single exact-sized allocation eliminates incremental vector reallocations
    // across multi-stream meshes during region-crossing upload bursts.
    prepared.Payload.resize(totalBytes);
    uint8_t* const dst = prepared.Payload.data();
    for (size_t i = 0U; i < request.VertexStreams.size(); ++i) {
        const auto& bytes = request.VertexStreams[i].Bytes;
        std::memcpy(dst + prepared.SourceBindings[i].Offset, bytes.data(), bytes.size());
    }
    if (request.BuildPackedStreams && prepared.PackedValid) {
        for (size_t i = 0U; i < packedStreams.size(); ++i) {
            const auto& bytes = packedStreams[i].Bytes;
            if (!bytes.empty()) {
                std::memcpy(dst + prepared.PackedBindings[i].Offset, bytes.data(), bytes.size());
            }
        }
    }
    if (request.Indexed) {
        if (request.IndicesAre16Bit) {
            std::memcpy(dst + prepared.IndexOffset, request.IndexBytes.data(), request.IndexBytes.size());
        } else {
            auto* dstIndices = reinterpret_cast<uint16_t*>(dst + prepared.IndexOffset);
            const uint8_t* srcIndices = request.IndexBytes.data();
            const size_t count = request.IndexBytes.size();
            for (size_t index = 0U; index < count; ++index) {
                dstIndices[index] = srcIndices[index];
            }
        }
    }
    return true;
}

} // namespace

struct PicaGeometryRegistry::Impl {
    static constexpr size_t kL1Slots = 256U;
    static constexpr size_t kL1LegacySlots = 64U;
    struct EntryNode {
        PicaPreparedGeometry Geometry;
        uint64_t Identity = 0U;
        EntryNode* LruPrev = nullptr;
        EntryNode* LruNext = nullptr;
    };
    struct L1Slot {
        uint64_t Identity = 0U;
        EntryNode* Node = nullptr;
    };

    explicit Impl(size_t capacity) : Capacity(std::max<size_t>(capacity, 1U)) {
    }

    static size_t L1RawHash(uint64_t identity) noexcept {
        return static_cast<size_t>(identity ^ (identity >> 16U) ^ (identity >> 32U));
    }

    static size_t L1Index(uint64_t identity) noexcept {
        const size_t mask = PicaAbCycle::UseNewCaches() ? (kL1Slots - 1U) : (kL1LegacySlots - 1U);
        return L1RawHash(identity) & mask;
    }

    void InvalidateL1Entry(uint64_t identity) noexcept {
        const size_t h = L1RawHash(identity);
        auto& wideSlot = L1[h & (kL1Slots - 1U)];
        if (wideSlot.Identity == identity) {
            wideSlot = {};
        }
        auto& legacySlot = L1[h & (kL1LegacySlots - 1U)];
        if (legacySlot.Identity == identity) {
            legacySlot = {};
        }
    }

    void ObserveFrameId(uint64_t frameId) noexcept {
        if (HasMaxFrameId && frameId < MaxFrameId) {
            LruMonotonic = false;
        } else {
            MaxFrameId = frameId;
            HasMaxFrameId = true;
        }
    }

    void UnlinkLru(EntryNode* node) noexcept {
        if (node->LruPrev != nullptr) {
            node->LruPrev->LruNext = node->LruNext;
        } else if (LruHead == node) {
            LruHead = node->LruNext;
        }
        if (node->LruNext != nullptr) {
            node->LruNext->LruPrev = node->LruPrev;
        } else if (LruTail == node) {
            LruTail = node->LruPrev;
        }
        node->LruPrev = nullptr;
        node->LruNext = nullptr;
    }

    void AppendLruTail(EntryNode* node) noexcept {
        node->LruPrev = LruTail;
        node->LruNext = nullptr;
        if (LruTail != nullptr) {
            LruTail->LruNext = node;
        } else {
            LruHead = node;
        }
        LruTail = node;
    }

    void TouchLru(EntryNode* node, uint64_t frameId) noexcept {
        ObserveFrameId(frameId);
        node->Geometry.LastUsedFrame = frameId;
        if (LruTail == node) {
            return;
        }
        UnlinkLru(node);
        AppendLruTail(node);
    }

    size_t Capacity = 1U;
    std::unordered_map<uint64_t, EntryNode> Entries;
    EntryNode* LruHead = nullptr;
    EntryNode* LruTail = nullptr;
    uint64_t MaxFrameId = 0U;
    bool HasMaxFrameId = false;
    bool LruMonotonic = true;
    std::array<L1Slot, kL1Slots> L1{};
    PicaPreparedGeometry Transient;
    std::vector<uint64_t> EvictedIdentities;
    PicaGeometryRegistryStats Statistics;
};

PicaGeometryRegistry::PicaGeometryRegistry(size_t capacity) : mImpl(std::make_unique<Impl>(capacity)) {
}

PicaGeometryRegistry::~PicaGeometryRegistry() = default;

PicaGeometryResolveResult PicaGeometryRegistry::Resolve(const PicaGeometryRequest& request) {
    const uint64_t structuralSignature = StructuralSignature(request);
    const bool cacheable = request.IdentityAvailable && request.Identity != 0U && request.ContentVersion != 0U;
    if (!cacheable) {
        ++mImpl->Statistics.DynamicBuilds;
        if (!BuildPreparedGeometry(request, structuralSignature, mImpl->Transient)) {
            return {};
        }
        if (request.BuildPackedStreams && !mImpl->Transient.PackedValid) {
            ++mImpl->Statistics.PackedBuildFailures;
        }
        return { &mImpl->Transient, false, false };
    }

    auto& l1Slot = mImpl->L1[Impl::L1Index(request.Identity)];
    if (l1Slot.Identity == request.Identity && l1Slot.Node != nullptr &&
        l1Slot.Node->Geometry.ContentVersion == request.ContentVersion &&
        l1Slot.Node->Geometry.StructuralSignature == structuralSignature) {
        mImpl->TouchLru(l1Slot.Node, request.FrameId);
        ++mImpl->Statistics.Hits;
        mImpl->Statistics.Entries = mImpl->Entries.size();
        return { &l1Slot.Node->Geometry, true, true };
    }

    auto found = mImpl->Entries.find(request.Identity);
    if (found != mImpl->Entries.end() && found->second.Geometry.ContentVersion == request.ContentVersion &&
        found->second.Geometry.StructuralSignature == structuralSignature) {
        mImpl->TouchLru(&found->second, request.FrameId);
        l1Slot = { request.Identity, &found->second };
        ++mImpl->Statistics.Hits;
        mImpl->Statistics.Entries = mImpl->Entries.size();
        return { &found->second.Geometry, true, true };
    }

    PicaPreparedGeometry prepared;
    if (!BuildPreparedGeometry(request, structuralSignature, prepared)) {
        return {};
    }
    if (request.BuildPackedStreams && !prepared.PackedValid) {
        ++mImpl->Statistics.PackedBuildFailures;
    }
    ++mImpl->Statistics.Misses;
    if (found != mImpl->Entries.end()) {
        ++mImpl->Statistics.Updates;
        found->second.Geometry = std::move(prepared);
        mImpl->TouchLru(&found->second, request.FrameId);
    } else {
        if (mImpl->Entries.size() >= mImpl->Capacity) {
            if (mImpl->LruMonotonic && mImpl->LruHead != nullptr) {
                Impl::EntryNode* oldest = mImpl->LruHead;
                const uint64_t evictedId = oldest->Identity;
                mImpl->UnlinkLru(oldest);
                mImpl->InvalidateL1Entry(evictedId);
                mImpl->EvictedIdentities.push_back(evictedId);
                mImpl->Entries.erase(evictedId);
                ++mImpl->Statistics.Evictions;
            } else {
                const auto oldest = std::min_element(
                    mImpl->Entries.begin(), mImpl->Entries.end(), [](const auto& left, const auto& right) {
                        return left.second.Geometry.LastUsedFrame < right.second.Geometry.LastUsedFrame;
                    });
                if (oldest != mImpl->Entries.end()) {
                    const uint64_t evictedId = oldest->first;
                    mImpl->UnlinkLru(&oldest->second);
                    mImpl->InvalidateL1Entry(evictedId);
                    mImpl->EvictedIdentities.push_back(evictedId);
                    mImpl->Entries.erase(oldest);
                    ++mImpl->Statistics.Evictions;
                }
            }
        }
        Impl::EntryNode node;
        node.Geometry = std::move(prepared);
        node.Identity = request.Identity;
        found = mImpl->Entries.emplace(request.Identity, std::move(node)).first;
        mImpl->ObserveFrameId(request.FrameId);
        mImpl->AppendLruTail(&found->second);
    }
    mImpl->L1[Impl::L1Index(request.Identity)] = { request.Identity, &found->second };
    mImpl->Statistics.Entries = mImpl->Entries.size();
    return { &found->second.Geometry, false, true };
}

bool PicaGeometryRegistry::TouchHit(uint64_t identity, uint64_t contentVersion, uint64_t frameId) {
    if (identity == 0U || contentVersion == 0U) {
        return false;
    }
    auto& l1Slot = mImpl->L1[Impl::L1Index(identity)];
    if (l1Slot.Identity == identity && l1Slot.Node != nullptr) {
        if (l1Slot.Node->Geometry.ContentVersion != contentVersion) {
            return false;
        }
        mImpl->TouchLru(l1Slot.Node, frameId);
        ++mImpl->Statistics.Hits;
        mImpl->Statistics.Entries = mImpl->Entries.size();
        return true;
    }
    auto found = mImpl->Entries.find(identity);
    if (found == mImpl->Entries.end() || found->second.Geometry.ContentVersion != contentVersion) {
        return false;
    }
    mImpl->TouchLru(&found->second, frameId);
    l1Slot = { identity, &found->second };
    ++mImpl->Statistics.Hits;
    mImpl->Statistics.Entries = mImpl->Entries.size();
    return true;
}

void PicaGeometryRegistry::ReleasePayload(uint64_t identity) {
    if (identity == 0U) {
        return;
    }
    const auto found = mImpl->Entries.find(identity);
    if (found != mImpl->Entries.end() && !found->second.Geometry.Payload.empty()) {
        std::vector<uint8_t>().swap(found->second.Geometry.Payload);
    }
}

size_t PicaGeometryRegistry::EvictOldest(size_t maxCount, uint64_t currentFrame, uint64_t minIdleFrames) {
    size_t evicted = 0U;
    if (maxCount == 0U || mImpl->Entries.empty()) {
        return 0U;
    }
    if (mImpl->LruMonotonic) {
        while (evicted < maxCount && mImpl->LruHead != nullptr) {
            Impl::EntryNode* oldest = mImpl->LruHead;
            const uint64_t idle = currentFrame > oldest->Geometry.LastUsedFrame
                                      ? (currentFrame - oldest->Geometry.LastUsedFrame)
                                      : 0U;
            if (idle < minIdleFrames) {
                break;
            }
            const uint64_t evictedId = oldest->Identity;
            mImpl->UnlinkLru(oldest);
            mImpl->InvalidateL1Entry(evictedId);
            mImpl->EvictedIdentities.push_back(evictedId);
            mImpl->Entries.erase(evictedId);
            ++mImpl->Statistics.Evictions;
            ++evicted;
        }
    } else {
        while (evicted < maxCount && !mImpl->Entries.empty()) {
            const auto oldest = std::min_element(
                mImpl->Entries.begin(), mImpl->Entries.end(), [](const auto& left, const auto& right) {
                    return left.second.Geometry.LastUsedFrame < right.second.Geometry.LastUsedFrame;
                });
            const uint64_t idle = currentFrame > oldest->second.Geometry.LastUsedFrame
                                      ? (currentFrame - oldest->second.Geometry.LastUsedFrame)
                                      : 0U;
            if (idle < minIdleFrames) {
                break;
            }
            const uint64_t evictedId = oldest->first;
            mImpl->UnlinkLru(&oldest->second);
            mImpl->InvalidateL1Entry(evictedId);
            mImpl->EvictedIdentities.push_back(evictedId);
            mImpl->Entries.erase(oldest);
            ++mImpl->Statistics.Evictions;
            ++evicted;
        }
    }
    mImpl->Statistics.Entries = mImpl->Entries.size();
    return evicted;
}

std::vector<uint64_t> PicaGeometryRegistry::TakeEvictedIdentities() {
    auto evicted = std::move(mImpl->EvictedIdentities);
    mImpl->EvictedIdentities.clear();
    return evicted;
}

PicaGeometryRegistryStats PicaGeometryRegistry::Stats() const {
    auto stats = mImpl->Statistics;
    stats.Entries = mImpl->Entries.size();
    return stats;
}

void PicaGeometryRegistry::Clear() {
    mImpl->Entries.clear();
    mImpl->LruHead = nullptr;
    mImpl->LruTail = nullptr;
    mImpl->MaxFrameId = 0U;
    mImpl->HasMaxFrameId = false;
    mImpl->LruMonotonic = true;
    mImpl->L1.fill({});
    mImpl->Transient = {};
    mImpl->EvictedIdentities.clear();
    mImpl->Statistics = {};
}

} // namespace Fast::Sm3dl
