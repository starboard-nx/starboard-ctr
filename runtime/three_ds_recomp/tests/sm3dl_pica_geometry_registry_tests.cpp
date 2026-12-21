#include "fast/sm3dl/pica_geometry_registry.h"

#include <gtest/gtest.h>

#include <array>

namespace {

Fast::Sm3dl::PicaGeometryRequest BuildRequest(uint64_t identity, uint64_t version, std::span<const uint8_t> indices,
                                              std::span<const Fast::Sm3dl::PicaNriSourceVertexStream> streams,
                                              std::span<const Fast::Sm3dl::PicaNriSourceVertexAttribute> attributes) {
    return {
        identity, version, true, 7U, streams, attributes, indices, true, false, 3U, true,
    };
}

TEST(Sm3dlPicaGeometryRegistry, ReusesPackedPayloadAndExpandsEightBitIndicesOnce) {
    const std::array<float, 9> vertexValues{ 0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F };
    const auto vertexBytes =
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(vertexValues.data()), sizeof(vertexValues));
    const std::array<uint8_t, 3> indices{ 0U, 2U, 1U };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexStream, 1> streams{ {
        { { 0U, 3U * sizeof(float), false }, vertexBytes },
    } };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexAttribute, 1> attributes{ {
        { 0U, 0U, Fast::Sm3dl::PicaNriVertexScalar::Float, 3U, 0U },
    } };

    Fast::Sm3dl::PicaGeometryRegistry registry;
    const auto request = BuildRequest(31U, 41U, indices, streams, attributes);
    const auto first = registry.Resolve(request);
    ASSERT_NE(first.Geometry, nullptr);
    EXPECT_FALSE(first.CacheHit);
    EXPECT_TRUE(first.Cacheable);
    EXPECT_TRUE(first.Geometry->PackedValid);
    EXPECT_EQ(first.Geometry->SourceBindings.size(), 1U);
    EXPECT_EQ(first.Geometry->PackedBindings.size(), 1U);
    EXPECT_EQ(first.Geometry->PackedBindings[0].Stride, 4U * sizeof(float));
    EXPECT_EQ(first.Geometry->VertexOrIndexCount, 3U);
    EXPECT_EQ(first.Geometry->Payload.size() - first.Geometry->IndexOffset, indices.size() * sizeof(uint16_t));

    const auto second = registry.Resolve(request);
    ASSERT_NE(second.Geometry, nullptr);
    EXPECT_TRUE(second.CacheHit);
    EXPECT_EQ(first.Geometry, second.Geometry);
    const auto stats = registry.Stats();
    EXPECT_EQ(stats.Hits, 1U);
    EXPECT_EQ(stats.Misses, 1U);
    EXPECT_EQ(stats.Entries, 1U);
}

TEST(Sm3dlPicaGeometryRegistry, ContentVersionUpdatesInPlaceAndCapacityEvictsByIdentity) {
    const std::array<float, 3> vertexValues{ 0.0F, 1.0F, 2.0F };
    const auto vertexBytes =
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(vertexValues.data()), sizeof(vertexValues));
    const std::array<uint8_t, 1> indices{ 0U };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexStream, 1> streams{ {
        { { 0U, 3U * sizeof(float), false }, vertexBytes },
    } };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexAttribute, 1> attributes{ {
        { 0U, 0U, Fast::Sm3dl::PicaNriVertexScalar::Float, 3U, 0U },
    } };

    Fast::Sm3dl::PicaGeometryRegistry registry(1U);
    auto request = BuildRequest(3U, 5U, indices, streams, attributes);
    ASSERT_NE(registry.Resolve(request).Geometry, nullptr);
    request.ContentVersion = 6U;
    ASSERT_NE(registry.Resolve(request).Geometry, nullptr);
    EXPECT_EQ(registry.Stats().Updates, 1U);

    request.Identity = 4U;
    request.ContentVersion = 7U;
    ASSERT_NE(registry.Resolve(request).Geometry, nullptr);
    const auto evicted = registry.TakeEvictedIdentities();
    ASSERT_EQ(evicted.size(), 1U);
    EXPECT_EQ(evicted[0], 3U);
    EXPECT_EQ(registry.Stats().Evictions, 1U);

    request.IdentityAvailable = false;
    ASSERT_NE(registry.Resolve(request).Geometry, nullptr);
    EXPECT_EQ(registry.Stats().DynamicBuilds, 1U);
    EXPECT_EQ(registry.Stats().Entries, 1U);
}

TEST(Sm3dlPicaGeometryRegistry, TouchHitUpdatesStatsAndLruRetention) {
    const std::array<float, 3> vertexValues{ 0.0F, 1.0F, 2.0F };
    const auto vertexBytes =
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(vertexValues.data()), sizeof(vertexValues));
    const std::array<uint8_t, 1> indices{ 0U };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexStream, 1> streams{ {
        { { 0U, 3U * sizeof(float), false }, vertexBytes },
    } };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexAttribute, 1> attributes{ {
        { 0U, 0U, Fast::Sm3dl::PicaNriVertexScalar::Float, 3U, 0U },
    } };

    Fast::Sm3dl::PicaGeometryRegistry registry(2U);
    auto r1 = BuildRequest(10U, 100U, indices, streams, attributes);
    r1.FrameId = 1U;
    auto r2 = BuildRequest(20U, 200U, indices, streams, attributes);
    r2.FrameId = 2U;
    ASSERT_NE(registry.Resolve(r1).Geometry, nullptr);
    ASSERT_NE(registry.Resolve(r2).Geometry, nullptr);

    EXPECT_FALSE(registry.TouchHit(0U, 100U, 5U));
    EXPECT_FALSE(registry.TouchHit(10U, 0U, 5U));
    EXPECT_FALSE(registry.TouchHit(10U, 101U, 5U));
    EXPECT_FALSE(registry.TouchHit(99U, 100U, 5U));
    EXPECT_EQ(registry.Stats().Hits, 0U);

    // Touch entry 10 at frame 5 so entry 20 (frame 2) becomes the oldest.
    EXPECT_TRUE(registry.TouchHit(10U, 100U, 5U));
    EXPECT_EQ(registry.Stats().Hits, 1U);

    auto r3 = BuildRequest(30U, 300U, indices, streams, attributes);
    r3.FrameId = 6U;
    ASSERT_NE(registry.Resolve(r3).Geometry, nullptr);
    const auto evicted = registry.TakeEvictedIdentities();
    ASSERT_EQ(evicted.size(), 1U);
    EXPECT_EQ(evicted[0], 20U);
    EXPECT_TRUE(registry.TouchHit(10U, 100U, 7U));
    EXPECT_FALSE(registry.TouchHit(20U, 200U, 7U));
    EXPECT_EQ(registry.Stats().Hits, 2U);
}

TEST(Sm3dlPicaGeometryRegistry, O1LruEvictsOldestAcrossUpdatesHitsAndHighCapacity) {
    const std::array<float, 3> vertexValues{ 0.0F, 1.0F, 2.0F };
    const auto vertexBytes =
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(vertexValues.data()), sizeof(vertexValues));
    const std::array<uint8_t, 1> indices{ 0U };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexStream, 1> streams{ {
        { { 0U, 3U * sizeof(float), false }, vertexBytes },
    } };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexAttribute, 1> attributes{ {
        { 0U, 0U, Fast::Sm3dl::PicaNriVertexScalar::Float, 3U, 0U },
    } };

    // Verify LRU promotion on hit + in-place ContentVersion update + eviction order.
    Fast::Sm3dl::PicaGeometryRegistry registry(3U);
    auto req = BuildRequest(1U, 10U, indices, streams, attributes);
    req.FrameId = 1U;
    ASSERT_NE(registry.Resolve(req).Geometry, nullptr);
    req.Identity = 2U;
    req.ContentVersion = 20U;
    req.FrameId = 2U;
    ASSERT_NE(registry.Resolve(req).Geometry, nullptr);
    req.Identity = 3U;
    req.ContentVersion = 30U;
    req.FrameId = 3U;
    ASSERT_NE(registry.Resolve(req).Geometry, nullptr);

    // Promote 1 via in-place update and 2 via Resolve hit; 3 is now oldest.
    req.Identity = 1U;
    req.ContentVersion = 11U;
    req.FrameId = 4U;
    ASSERT_NE(registry.Resolve(req).Geometry, nullptr);
    req.Identity = 2U;
    req.ContentVersion = 20U;
    req.FrameId = 5U;
    EXPECT_TRUE(registry.Resolve(req).CacheHit);

    req.Identity = 4U;
    req.ContentVersion = 40U;
    req.FrameId = 6U;
    ASSERT_NE(registry.Resolve(req).Geometry, nullptr);
    const auto evicted1 = registry.TakeEvictedIdentities();
    ASSERT_EQ(evicted1.size(), 1U);
    EXPECT_EQ(evicted1[0], 3U);

    // Out-of-order FrameId fallback must still evict the smallest FrameId.
    Fast::Sm3dl::PicaGeometryRegistry nonMono(2U);
    auto m1 = BuildRequest(101U, 1U, indices, streams, attributes);
    m1.FrameId = 10U;
    auto m2 = BuildRequest(102U, 1U, indices, streams, attributes);
    m2.FrameId = 5U;
    auto m3 = BuildRequest(103U, 1U, indices, streams, attributes);
    m3.FrameId = 12U;
    ASSERT_NE(nonMono.Resolve(m1).Geometry, nullptr);
    ASSERT_NE(nonMono.Resolve(m2).Geometry, nullptr);
    ASSERT_NE(nonMono.Resolve(m3).Geometry, nullptr);
    const auto evictedNonMono = nonMono.TakeEvictedIdentities();
    ASSERT_EQ(evictedNonMono.size(), 1U);
    EXPECT_EQ(evictedNonMono[0], 102U);

    // High-capacity O(1) soak well past the old 2048 cap.
    Fast::Sm3dl::PicaGeometryRegistry large(4096U);
    for (uint64_t id = 1U; id <= 5000U; ++id) {
        auto r = BuildRequest(id, id, indices, streams, attributes);
        r.FrameId = id;
        r.BuildPackedStreams = false;
        ASSERT_NE(large.Resolve(r).Geometry, nullptr);
    }
    EXPECT_EQ(large.Stats().Entries, 4096U);
    EXPECT_EQ(large.Stats().Evictions, 904U);
    const auto largeEvicted = large.TakeEvictedIdentities();
    ASSERT_EQ(largeEvicted.size(), 904U);
    EXPECT_EQ(largeEvicted.front(), 1U);
    EXPECT_EQ(largeEvicted.back(), 904U);
}

TEST(Sm3dlPicaGeometryRegistry, ReleasePayloadFreesCpuBytesWhilePreservingMetadataAndIdleEvictionWorks) {
    const std::array<float, 9> vertexValues{ 0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F };
    const auto vertexBytes =
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(vertexValues.data()), sizeof(vertexValues));
    const std::array<uint8_t, 3> indices{ 0U, 1U, 2U };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexStream, 1> streams{ {
        { { 0U, 3U * sizeof(float), false }, vertexBytes },
    } };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexAttribute, 1> attributes{ {
        { 0U, 0U, Fast::Sm3dl::PicaNriVertexScalar::Float, 3U, 0U },
    } };

    Fast::Sm3dl::PicaGeometryRegistry registry(8U);
    auto r1 = BuildRequest(100U, 1U, indices, streams, attributes);
    r1.FrameId = 10U;
    r1.BuildPackedStreams = false;
    const auto res1 = registry.Resolve(r1);
    ASSERT_NE(res1.Geometry, nullptr);
    ASSERT_FALSE(res1.Geometry->Payload.empty());

    // ReleasePayload frees CPU staging vector capacity while keeping cache hits working.
    registry.ReleasePayload(100U);
    EXPECT_TRUE(res1.Geometry->Payload.empty());
    EXPECT_EQ(res1.Geometry->Payload.capacity(), 0U);
    EXPECT_TRUE(registry.TouchHit(100U, 1U, 10U));
    const auto hitAgain = registry.Resolve(r1);
    EXPECT_TRUE(hitAgain.CacheHit);
    EXPECT_EQ(hitAgain.Geometry, res1.Geometry);

    // ContentVersion bump rebuilds Payload cleanly.
    r1.ContentVersion = 2U;
    r1.FrameId = 15U;
    const auto updated = registry.Resolve(r1);
    EXPECT_FALSE(updated.CacheHit);
    EXPECT_FALSE(updated.Geometry->Payload.empty());
    registry.ReleasePayload(100U);

    // Add two more entries at newer frames and test EvictOldest idle threshold.
    auto r2 = BuildRequest(200U, 1U, indices, streams, attributes);
    r2.FrameId = 50U;
    r2.BuildPackedStreams = false;
    ASSERT_NE(registry.Resolve(r2).Geometry, nullptr);
    auto r3 = BuildRequest(300U, 1U, indices, streams, attributes);
    r3.FrameId = 150U;
    r3.BuildPackedStreams = false;
    ASSERT_NE(registry.Resolve(r3).Geometry, nullptr);

    // At frame 160 with minIdleFrames=120: id 100 (idle 145) qualifies, id 200 (idle 110) and id 300 (idle 10) do not.
    EXPECT_EQ(registry.EvictOldest(8U, 160U, 120U), 1U);
    const auto ev1 = registry.TakeEvictedIdentities();
    ASSERT_EQ(ev1.size(), 1U);
    EXPECT_EQ(ev1[0], 100U);
    EXPECT_EQ(registry.Stats().Entries, 2U);

    // At frame 200 with minIdleFrames=120: id 200 (idle 150) now qualifies, id 300 (idle 50) stays.
    EXPECT_EQ(registry.EvictOldest(8U, 200U, 120U), 1U);
    const auto ev2 = registry.TakeEvictedIdentities();
    ASSERT_EQ(ev2.size(), 1U);
    EXPECT_EQ(ev2[0], 200U);
    EXPECT_EQ(registry.Stats().Entries, 1U);
    EXPECT_TRUE(registry.TouchHit(300U, 1U, 200U));
}

TEST(Sm3dlPicaGeometryRegistry, SkipPayloadMatchesFullLayoutWithoutHeapAllocation) {
    const std::array<float, 6> posValues{ 0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F };
    const std::array<uint8_t, 5> colorValues{ 10U, 20U, 30U, 40U, 50U };
    const auto posBytes =
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(posValues.data()), sizeof(posValues));
    const auto colorBytes = std::span<const uint8_t>(colorValues.data(), colorValues.size());
    const std::array<uint8_t, 3> indices{ 0U, 1U, 2U };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexStream, 2> streams{ {
        { { 0U, 3U * sizeof(float), false }, posBytes },
        { { 1U, 1U, false }, colorBytes },
    } };
    const std::array<Fast::Sm3dl::PicaNriSourceVertexAttribute, 2> attributes{ {
        { 0U, 0U, Fast::Sm3dl::PicaNriVertexScalar::Float, 3U, 0U },
        { 1U, 1U, Fast::Sm3dl::PicaNriVertexScalar::UnsignedByte, 1U, 0U },
    } };

    Fast::Sm3dl::PicaGeometryRegistry fullReg;
    auto fullReq = BuildRequest(77U, 1U, indices, streams, attributes);
    fullReq.BuildPackedStreams = false;
    fullReq.SkipPayload = false;
    const auto fullRes = fullReg.Resolve(fullReq);
    ASSERT_NE(fullRes.Geometry, nullptr);
    EXPECT_EQ(fullRes.Geometry->PayloadBytes, fullRes.Geometry->Payload.size());
    EXPECT_GT(fullRes.Geometry->PayloadBytes, 0U);

    Fast::Sm3dl::PicaGeometryRegistry skipReg;
    auto skipReq = fullReq;
    skipReq.SkipPayload = true;
    const auto skipRes = skipReg.Resolve(skipReq);
    ASSERT_NE(skipRes.Geometry, nullptr);
    EXPECT_TRUE(skipRes.Geometry->Payload.empty());
    EXPECT_EQ(skipRes.Geometry->Payload.capacity(), 0U);
    EXPECT_EQ(skipRes.Geometry->PayloadBytes, fullRes.Geometry->PayloadBytes);
    EXPECT_EQ(skipRes.Geometry->IndexOffset, fullRes.Geometry->IndexOffset);
    EXPECT_EQ(skipRes.Geometry->VertexOrIndexCount, fullRes.Geometry->VertexOrIndexCount);
    ASSERT_EQ(skipRes.Geometry->SourceBindings.size(), fullRes.Geometry->SourceBindings.size());
    for (size_t i = 0U; i < skipRes.Geometry->SourceBindings.size(); ++i) {
        EXPECT_EQ(skipRes.Geometry->SourceBindings[i].Binding, fullRes.Geometry->SourceBindings[i].Binding);
        EXPECT_EQ(skipRes.Geometry->SourceBindings[i].Offset, fullRes.Geometry->SourceBindings[i].Offset);
        EXPECT_EQ(skipRes.Geometry->SourceBindings[i].Size, fullRes.Geometry->SourceBindings[i].Size);
        EXPECT_EQ(skipRes.Geometry->SourceBindings[i].Stride, fullRes.Geometry->SourceBindings[i].Stride);
    }
    EXPECT_EQ(skipRes.Geometry->StructuralSignature, fullRes.Geometry->StructuralSignature);
    EXPECT_TRUE(skipReg.TouchHit(77U, 1U, 8U));
}

} // namespace
