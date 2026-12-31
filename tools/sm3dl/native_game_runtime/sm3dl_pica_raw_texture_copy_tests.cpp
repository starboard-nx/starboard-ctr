// Host tests for the pure raw PICA TextureCopy rules shared by the OpenGL and
// deko3d backends (gfx_pica_raw_texture_copy.h). Does not open a GL context or
// touch Switch GPU APIs; the row-orientation check compares the simulated
// flipped capture + region blit against EncodePicaFramebuffer + raw byte copy
// + DecodePicaTextureRgba8.
#include "fast/backends/gfx_pica_raw_texture_copy.h"
#include "fast/renderer3ds/pica_framebuffer_encode.h"
#include "sm3dl/renderer/pica_texture_decode.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace Fast::PicaRawCopy;
using Fast::Renderer3ds::PicaDisplayTransferView;
using Fast::Renderer3ds::PicaRawCopySpan;
using Fast::Renderer3ds::PicaTextureCopyPins;
using Fast::Renderer3ds::PicaTextureCopyReference;
using Fast::Renderer3ds::PicaTextureView;

const char* gSection = "init";

void Require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "sm3dl_pica_raw_texture_copy_tests: [%s] FAIL: %s\n", gSection, message);
        std::exit(1);
    }
}

void TestConfigAndFormats() {
    gSection = "config_and_formats";
    Require(ParseGpuRawCopiesConfig(""), "empty file enables gpu_raw_copies");
    Require(ParseGpuRawCopiesConfig("  \r\n"), "whitespace-only file enables gpu_raw_copies");
    Require(ParseGpuRawCopiesConfig("1\n"), "1 enables gpu_raw_copies");
    Require(ParseGpuRawCopiesConfig("true"), "non-zero text enables gpu_raw_copies");
    Require(!ParseGpuRawCopiesConfig("0"), "0 disables gpu_raw_copies");
    Require(!ParseGpuRawCopiesConfig("  0\r\n"), "leading whitespace before 0 disables gpu_raw_copies");

    // GPUREG_COLORBUFFER_FORMAT (0x117 bits 16..18) matches PICA texture formats 0..4 directly:
    // 0 RGBA8, 1 RGB8, 2 RGBA5551, 3 RGB565, 4 RGBA4444.
    Require(FramebufferFormatMatchesTextureFormat(0U, 0U), "RGBA8 matches");
    Require(FramebufferFormatMatchesTextureFormat(1U, 1U), "RGB8 matches");
    Require(FramebufferFormatMatchesTextureFormat(2U, 2U), "framebuffer RGBA5551 (2) matches texture RGBA5551 (2)");
    Require(FramebufferFormatMatchesTextureFormat(3U, 3U), "framebuffer RGB565 (3) matches texture RGB565 (3)");
    Require(FramebufferFormatMatchesTextureFormat(4U, 4U), "RGBA4444 matches");
    Require(!FramebufferFormatMatchesTextureFormat(2U, 3U), "RGB5A1 and RGB565 do not cross-match");
    Require(!FramebufferFormatMatchesTextureFormat(3U, 2U), "RGB565 and RGB5A1 do not cross-match");
    Require(!FramebufferFormatMatchesTextureFormat(0U, 12U), "ETC1 never matches a framebuffer format");
    Require(FramebufferFormatCarriesAlpha(0U) && !FramebufferFormatCarriesAlpha(1U) &&
                FramebufferFormatCarriesAlpha(2U) && !FramebufferFormatCarriesAlpha(3U) &&
                FramebufferFormatCarriesAlpha(4U),
            "framebuffer alpha formats");
    Require(TextureFormatCarriesAlpha(0U) && !TextureFormatCarriesAlpha(1U) && TextureFormatCarriesAlpha(2U) &&
                !TextureFormatCarriesAlpha(3U) && TextureFormatCarriesAlpha(4U),
            "texture alpha formats");

    // Verify 16-bit framebuffer encode matches PICA texture decode for both RGB5A1 (2) and RGB565 (3).
    {
        std::vector<uint8_t> rgba(8U * 8U * 4U);
        for (size_t i = 0U; i < 64U; ++i) {
            rgba[i * 4U + 0U] = static_cast<uint8_t>((i * 4U) & 0xF8U);
            rgba[i * 4U + 1U] = static_cast<uint8_t>(((i * 7U) + 12U) & 0xFCU);
            rgba[i * 4U + 2U] = static_cast<uint8_t>(((i * 11U) + 24U) & 0xF8U);
            rgba[i * 4U + 3U] = (i & 1U) != 0U ? 255U : 0U;
        }
        for (const uint8_t fmt : {uint8_t{2U}, uint8_t{3U}}) {
            const auto encoded = Fast::Renderer3ds::EncodePicaFramebuffer(rgba, 8U, 8U, 8U, 8U, fmt);
            std::vector<uint8_t> decodedTex;
            std::string decErr;
            Require(Sm3dl::Renderer::DecodePicaTextureRgba8(fmt, 8U, 8U, encoded, decodedTex, &decErr),
                    "DecodePicaTextureRgba8 failed for 16-bit format");
            const auto decodedFb = Fast::Renderer3ds::DecodePicaFramebuffer(encoded, 8U, 8U, fmt);
            // EncodePicaFramebuffer flips rows vertically (memory row y = attachment row 7 - y).
            for (uint32_t y = 0U; y < 8U; ++y) {
                for (uint32_t x = 0U; x < 8U; ++x) {
                    const size_t texOff = (static_cast<size_t>(y) * 8U + x) * 4U;
                    const size_t fbOff = (static_cast<size_t>(7U - y) * 8U + x) * 4U;
                    Require(decodedTex[texOff + 0U] == decodedFb[fbOff + 0U] &&
                                decodedTex[texOff + 1U] == decodedFb[fbOff + 1U] &&
                                decodedTex[texOff + 2U] == decodedFb[fbOff + 2U] &&
                                decodedTex[texOff + 3U] == decodedFb[fbOff + 3U],
                            "16-bit framebuffer encode does not match PICA texture decode");
                }
            }
        }
    }
}

void TestSpanWalkAndWholeRowCoverage() {
    gSection = "spans_and_whole_rows";
    // Contiguous 240x400 RGBA8 copy: 384,000 bytes, InputWidth/InputHeight = 0.
    PicaDisplayTransferView linear{};
    linear.CompletionId = 10U;
    linear.RenderTargetNamespace = 2U;
    linear.InputPhysicalAddress = 0x18000080U;
    linear.OutputPhysicalAddress = 0x18100000U;
    linear.TextureCopyBytes = 240U * 400U * 4U;

    std::vector<PicaRawCopySpan> spans;
    uint64_t inputEnd = 0U;
    uint64_t outputEnd = 0U;
    std::string error;
    Require(WalkRawCopySpans(linear, spans, inputEnd, outputEnd, &error), "contiguous copy walks");
    Require(spans.size() == 1U && spans[0].ByteCount == 384000U, "one contiguous span");
    Require(inputEnd == 0x18000080ULL + 384000ULL && outputEnd == 0x18100000ULL + 384000ULL, "contiguous ends");
    Require(CoversWholeSourceRows(spans, 0x18000080U, 240U, 400U, 0U), "full 240x400 covers whole source rows");

    // 240x400 RGBA8 source written into the left 240 columns of a 256x512 tiled texture:
    // 50 tile-rows of 7680 bytes (480 * 16), output gap 512 bytes (32 * 16) per tile-row.
    PicaDisplayTransferView strided{};
    strided.CompletionId = 11U;
    strided.RenderTargetNamespace = 2U;
    strided.InputPhysicalAddress = 0x18000080U;
    strided.OutputPhysicalAddress = 0x18200000U;
    strided.InputWidth = 480U;
    strided.InputHeight = 0U;
    strided.OutputWidth = 480U;
    strided.OutputHeight = 32U;
    strided.TextureCopyBytes = 240U * 400U * 4U;
    Require(WalkRawCopySpans(strided, spans, inputEnd, outputEnd, &error), "strided 240->256 copy walks");
    Require(spans.size() == 50U, "50 tile-row spans");
    Require(CoversWholeSourceRows(spans, 0x18000080U, 240U, 400U, 0U),
            "strided destination still covers whole source rows after coalescing");

    // Lower-screen slice starting 80 lines into 240x400 (offset 76,800 bytes, 320 lines = 307,200 bytes).
    const std::vector<PicaRawCopySpan> subBand{{0x18000080U + 76800U, 0x18300000U, 307200U}};
    Require(CoversWholeSourceRows(subBand, 0x18000080U, 240U, 400U, 0U), "8-line aligned sub-band covers whole rows");

    // Partial row: 128 columns of 240 (4096 bytes per 8-row strip, gap 3584 bytes in source).
    PicaDisplayTransferView partialRow{};
    partialRow.CompletionId = 12U;
    partialRow.InputPhysicalAddress = 0x18000080U;
    partialRow.OutputPhysicalAddress = 0x18300000U;
    partialRow.InputWidth = 256U; // 4096 bytes
    partialRow.InputHeight = 224U; // 3584 bytes gap
    partialRow.OutputWidth = 256U;
    partialRow.OutputHeight = 0U;
    partialRow.TextureCopyBytes = 4096U * 16U;
    Require(WalkRawCopySpans(partialRow, spans, inputEnd, outputEnd, &error), "partial-row spans walk");
    Require(!CoversWholeSourceRows(spans, 0x18000080U, 240U, 400U, 0U), "partial-row copy rejected as whole-row");
    Require(CoversWholeSourceTiles(spans, 0x18000080U, 240U, 400U, 0U),
            "partial-row 8x8 tile-aligned copy accepted by CoversWholeSourceTiles");

    // Single 8x8 tile (256 bytes), unaligned tile start, and split-tile byte count.
    const std::vector<PicaRawCopySpan> oneTile{{0x18000080U, 0x18300000U, 256U}};
    Require(!CoversWholeSourceRows(oneTile, 0x18000080U, 240U, 400U, 0U), "single tile is not a whole row");
    Require(CoversWholeSourceTiles(oneTile, 0x18000080U, 240U, 400U, 0U), "single 8x8 tile covers whole tiles");
    const std::vector<PicaRawCopySpan> unaligned{{0x18000080U + 256U, 0x18300000U, 7680U}};
    Require(!CoversWholeSourceRows(unaligned, 0x18000080U, 240U, 400U, 0U), "unaligned start rejected");
    Require(CoversWholeSourceTiles(unaligned, 0x18000080U, 240U, 400U, 0U),
            "tile-aligned offset accepted as whole tiles");
    const std::vector<PicaRawCopySpan> splitTile{{0x18000080U + 64U, 0x18300000U, 256U}};
    Require(!CoversWholeSourceTiles(splitTile, 0x18000080U, 240U, 400U, 0U), "split-tile offset rejected");
    const std::vector<PicaRawCopySpan> partialTile{{0x18000080U, 0x18300000U, 128U}};
    Require(!CoversWholeSourceTiles(partialTile, 0x18000080U, 240U, 400U, 0U), "sub-tile byte count rejected");

    // Invalid transfer parameters.
    PicaDisplayTransferView bad = linear;
    bad.Present = true;
    Require(!WalkRawCopySpans(bad, spans, inputEnd, outputEnd, &error), "Present raw copy rejected");
    bad = linear;
    bad.CompletionId = 0U;
    Require(!WalkRawCopySpans(bad, spans, inputEnd, outputEnd, &error), "zero CompletionId rejected");
    bad = linear;
    bad.TextureCopyBytes = 8U; // rounds down to 0
    Require(!WalkRawCopySpans(bad, spans, inputEnd, outputEnd, &error), "sub-16-byte copy rejected");
    bad = linear;
    bad.InputHeight = 4U;
    bad.InputWidth = 0U;
    Require(!WalkRawCopySpans(bad, spans, inputEnd, outputEnd, &error), "zero strided width rejected");
    bad = linear;
    bad.InputPhysicalAddress = 0xFFFFFF00U;
    Require(!WalkRawCopySpans(bad, spans, inputEnd, outputEnd, &error), "32-bit wrap rejected");
}

void TestTargetSelection() {
    gSection = "target_selection";
    PicaDisplayTransferView copy{};
    copy.CompletionId = 20U;
    copy.RenderTargetNamespace = 2U;
    copy.InputPhysicalAddress = 0x18000080U;
    copy.OutputPhysicalAddress = 0x18200000U;
    copy.TextureCopyBytes = 240U * 400U * 4U;

    const std::vector<TargetCandidate> targets{
        {0U, 1U, 0x18000080U, 240U, 400U, 0U, 5U},
        {1U, 2U, 0x18000080U, 240U, 400U, 0U, 9U},
        {2U, 2U, 0x18100000U, 240U, 320U, 0U, 3U},
    };
    RawCopyPlan plan;
    std::string error;
    Require(PlanRawTextureCopy(copy, targets, false, plan, &error) && plan.SourceTargetIndex == 1U,
            "picks matching target in transfer namespace");

    // Cross-namespace fallback only when allowed (DependencyFlush in ns 1 when skipNativeReplay skipped ns 1).
    PicaDisplayTransferView flushCopy = copy;
    flushCopy.RenderTargetNamespace = 1U;
    const std::vector<TargetCandidate> visualOnly{
        {0U, 2U, 0x18000080U, 240U, 400U, 0U, 12U},
    };
    Require(!PlanRawTextureCopy(flushCopy, visualOnly, false, plan, &error),
            "cross-namespace source rejected without fallback");
    Require(PlanRawTextureCopy(flushCopy, visualOnly, true, plan, &error) && plan.SourceTargetIndex == 0U,
            "cross-namespace source allowed for MaterializeGuest fallback");

    // Ambiguous distinct colour targets in the same namespace.
    const std::vector<TargetCandidate> ambiguousTargets{
        {0U, 2U, 0x18000000U, 240U, 512U, 0U, 1U},
        {1U, 2U, 0x18000080U, 240U, 400U, 0U, 2U},
    };
    Require(!PlanRawTextureCopy(copy, ambiguousTargets, false, plan, &error) &&
                error.find("ambiguous") != std::string::npos,
            "overlapping distinct colour targets rejected as ambiguous");

    // Same colour buffer paired with two depth buffers: latest Version wins.
    const std::vector<TargetCandidate> sharedColor{
        {0U, 2U, 0x18000080U, 240U, 400U, 0U, 4U},
        {1U, 2U, 0x18000080U, 240U, 400U, 0U, 11U},
    };
    Require(PlanRawTextureCopy(copy, sharedColor, false, plan, &error) && plan.SourceTargetIndex == 1U,
            "same colour target with newer version wins");

    // Destination partially/incompatibly overlaps a stale colour attachment in
    // the same namespace: plans cleanly and retires the stale overlapping target
    // instead of failing.
    PicaDisplayTransferView aliasCopy = copy;
    aliasCopy.OutputPhysicalAddress = 0x18100000U + 1024U;
    Require(PlanRawTextureCopy(aliasCopy, targets, false, plan, &error) &&
                plan.SourceTargetIndex == 1U &&
                plan.DestinationUpdates.empty() &&
                plan.RetiredTargetIndices == std::vector<size_t>{2U},
            "incompatible destination overlap retires stale attachment cleanly");

    // Destination matches a compatible colour attachment (same format, copy
    // enclosed and tile-aligned): plans an in-place GPU attachment update with
    // zero retirements (e.g. screen capture copied into a live RTT).
    const std::vector<TargetCandidate> compatTargets{
        {0U, 2U, 0x18000080U, 240U, 400U, 0U, 9U},
        {1U, 2U, 0x18200000U, 240U, 400U, 0U, 5U},
    };
    Require(PlanRawTextureCopy(copy, compatTargets, false, plan, &error) &&
                plan.SourceTargetIndex == 0U &&
                plan.RetiredTargetIndices.empty() &&
                plan.DestinationUpdates.size() == 1U &&
                plan.DestinationUpdates[0].TargetIndex == 1U &&
                plan.DestinationUpdates[0].CoversWholeTarget &&
                !plan.DestinationUpdates[0].Regions.empty(),
            "compatible destination attachment plans in-place GPU update");

    // Format mismatch at the same destination address retires the old target
    // instead of attempting an incompatible in-place blit.
    const std::vector<TargetCandidate> formatMismatchTargets{
        {0U, 2U, 0x18000080U, 240U, 400U, 0U, 9U},
        {1U, 2U, 0x18200000U, 240U, 400U, 3U, 5U}, // RGB565 vs RGBA8
    };
    Require(PlanRawTextureCopy(copy, formatMismatchTargets, false, plan, &error) &&
                plan.SourceTargetIndex == 0U &&
                plan.DestinationUpdates.empty() &&
                plan.RetiredTargetIndices == std::vector<size_t>{1U},
            "format-mismatched destination attachment is retired");

    // Self-copy (source == destination) plans an in-place update without retiring
    // source (backends capture an immutable snapshot before blitting back).
    PicaDisplayTransferView selfCopy = copy;
    selfCopy.OutputPhysicalAddress = selfCopy.InputPhysicalAddress;
    const std::vector<TargetCandidate> selfTargets{
        {0U, 2U, 0x18000080U, 240U, 400U, 0U, 9U},
    };
    Require(PlanRawTextureCopy(selfCopy, selfTargets, false, plan, &error) &&
                plan.SourceTargetIndex == 0U &&
                plan.RetiredTargetIndices.empty() &&
                plan.DestinationUpdates.size() == 1U &&
                plan.DestinationUpdates[0].TargetIndex == 0U &&
                plan.DestinationUpdates[0].CoversWholeTarget,
            "self-copy plans in-place update from immutable snapshot");

    // Sub-row tile-aligned copy out of a wider padded target (240x400 out of 512x400).
    PicaDisplayTransferView subRow{};
    subRow.CompletionId = 21U;
    subRow.RenderTargetNamespace = 2U;
    subRow.InputPhysicalAddress = 0x1829BFC0U;
    subRow.OutputPhysicalAddress = 0x18600000U;
    subRow.InputWidth = (240U * 8U * 4U) / 16U;
    subRow.InputHeight = ((512U - 240U) * 8U * 4U) / 16U;
    subRow.OutputWidth = (240U * 8U * 4U) / 16U;
    subRow.OutputHeight = (16U * 8U * 4U) / 16U;
    subRow.TextureCopyBytes = 240U * 400U * 4U;
    const std::vector<TargetCandidate> wideTargets{
        {0U, 2U, 0x1829BFC0U, 512U, 400U, 0U, 7U},
    };
    Require(PlanRawTextureCopy(subRow, wideTargets, false, plan, &error) && plan.SourceTargetIndex == 0U &&
                plan.Spans.size() == 50U,
            "sub-row tile-aligned copy from wider padded target plans cleanly");
}

void TestConsumerResolutionAndScaling() {
    gSection = "consumer_resolution";
    struct SurfaceEntry {
        CopySurfaceMeta Meta;
    };
    std::map<uint64_t, SurfaceEntry> surfaces;
    std::map<ProducerKey, uint64_t> producers;

    // 1. Direct 1:1 bind: 256x256 target at 2x scale (512x512) copied into 256x256 texture.
    {
        CopySurfaceMeta meta;
        meta.Identity = 1U;
        meta.Namespace = 2U;
        meta.CompletionId = 100U;
        meta.AfterDrawSubmissionId = 50U;
        meta.DestinationAddress = 0x18400000U;
        meta.SourceAddress = 0x18000000U;
        meta.SourceWidth = 256U;
        meta.SourceHeight = 256U;
        meta.SourceFormat = 0U;
        meta.ImageWidth = 512U;
        meta.ImageHeight = 512U;
        meta.Spans.push_back({0x18000000U, 0x18400000U, 256U * 256U * 4U});
        surfaces[1U] = {meta};
        producers[{2U, 100U, 50U}] = 1U;

        const std::array<PicaTextureCopyReference, 1> refs{{{100U, 50U, 0x18400000U, 256U * 256U * 4U}}};
        PicaTextureView view{};
        view.PhysicalAddress = 0x18400000U;
        view.Width = 256U;
        view.Height = 256U;
        view.NativeFormat = 0U;
        view.CopyReferences = refs;

        CopyConsumerResolution res;
        std::string error;
        const auto lookup = [&](const ProducerKey& key) -> const CopySurfaceMeta* {
            const auto it = producers.find(key);
            return it == producers.end() ? nullptr : &surfaces.at(it->second).Meta;
        };
        Require(ResolveCopyConsumer(view, 2U, 1U, lookup, res, &error), "1:1 copy consumer resolves");
        Require(res.DirectBind && res.DirectSurfaceIdentity == 1U, "1:1 surface uses DirectBind");
        Require(res.CoversDeclaredLayout && res.ImageWidth == 512U && res.ImageHeight == 512U, "1:1 scaled extent");
        Require(!ResolveCopyConsumer(view, 2U, 2U, lookup, res, &error), "mipmapped copy consumer rejected");
    }

    // 2. 240x400 target at 4.5x docked scale (1080x1800) strided into a 256x512 PICA texture.
    {
        PicaDisplayTransferView strided{};
        strided.CompletionId = 200U;
        strided.RenderTargetNamespace = 2U;
        strided.AfterDrawSubmissionId = 90U;
        strided.InputPhysicalAddress = 0x18000080U;
        strided.OutputPhysicalAddress = 0x18500000U;
        strided.InputWidth = 480U;
        strided.InputHeight = 0U;
        strided.OutputWidth = 480U;
        strided.OutputHeight = 32U;
        strided.TextureCopyBytes = 240U * 400U * 4U;

        CopySurfaceMeta meta;
        meta.Identity = 2U;
        meta.Namespace = 2U;
        meta.CompletionId = 200U;
        meta.AfterDrawSubmissionId = 90U;
        meta.DestinationAddress = 0x18500000U;
        meta.SourceAddress = 0x18000080U;
        meta.SourceWidth = 240U;
        meta.SourceHeight = 400U;
        meta.SourceFormat = 0U;
        meta.ImageWidth = 1080U;  // 240 * 4.5
        meta.ImageHeight = 1800U; // 400 * 4.5
        uint64_t inEnd = 0U, outEnd = 0U;
        Require(WalkRawCopySpans(strided, meta.Spans, inEnd, outEnd), "strided spans walk");
        surfaces[2U] = {meta};
        producers[{2U, 200U, 90U}] = 2U;

        std::vector<PicaTextureCopyReference> refs;
        for (const auto& span : meta.Spans) {
            refs.push_back({200U, 90U, span.DestinationAddress, span.ByteCount});
        }
        PicaTextureView view{};
        view.PhysicalAddress = 0x18500000U;
        view.Width = 256U;
        view.Height = 512U;
        view.NativeFormat = 0U;
        view.CopyReferences = refs;

        const auto lookup = [&](const ProducerKey& key) -> const CopySurfaceMeta* {
            const auto it = producers.find(key);
            return it == producers.end() ? nullptr : &surfaces.at(it->second).Meta;
        };
        CopyConsumerResolution res;
        std::string error;
        Require(ResolveCopyConsumer(view, 2U, 1U, lookup, res, &error), "240x400 -> 256x512 resolves");
        Require(!res.DirectBind, "padded power-of-two layout uses derived blit, not DirectBind");
        Require(!res.CoversDeclaredLayout, "240x400 inside 256x512 leaves uncovered padding");
        Require(res.ImageWidth == 1152U && res.ImageHeight == 2304U, "exact 4.5x derived extent 1152x2304");
        Require(res.Groups.size() == 1U && res.Groups[0].Regions.size() == 1U, "coalesced into single 240x400 region");
        const ScaledBlitRect rect = ScaleCopyRegion(res.Groups[0].Regions[0], meta, view.Width, view.Height,
                                                    res.ImageWidth, res.ImageHeight);
        Require(rect.SourceX0 == 0U && rect.SourceY0 == 0U && rect.SourceX1 == 1080U && rect.SourceY1 == 1800U &&
                    rect.DestinationX0 == 0U && rect.DestinationY0 == 0U && rect.DestinationX1 == 1080U &&
                    rect.DestinationY1 == 1800U,
                "4.5x docked blit copies 1080x1800 1:1 into top-left of 1152x2304");

        // ReferenceIdentity is independent of reference order.
        std::reverse(refs.begin(), refs.end());
        view.CopyReferences = refs;
        CopyConsumerResolution reversedRes;
        Require(ResolveCopyConsumer(view, 2U, 1U, lookup, reversedRes, &error) &&
                    reversedRes.ReferenceIdentity == res.ReferenceIdentity,
                "ReferenceIdentity is order-independent");
    }

    // 3. Multi-producer composition (three slices 2036, 2040, 2044 covering 256 + 128 + 16 = 400 rows).
    {
        const std::array<uint32_t, 3> sliceRows{256U, 128U, 16U};
        const std::array<uint64_t, 3> completionIds{2036U, 2040U, 2044U};
        uint32_t rowCursor = 0U;
        std::vector<PicaTextureCopyReference> allRefs;
        for (size_t i = 0U; i < 3U; ++i) {
            PicaDisplayTransferView slice{};
            slice.CompletionId = completionIds[i];
            slice.RenderTargetNamespace = 2U;
            slice.AfterDrawSubmissionId = 300U + i;
            slice.InputPhysicalAddress = 0x18000080U + rowCursor * 240U * 4U;
            slice.OutputPhysicalAddress = 0x18600000U + rowCursor * 256U * 4U;
            slice.InputWidth = 480U;
            slice.InputHeight = 0U;
            slice.OutputWidth = 480U;
            slice.OutputHeight = 32U;
            slice.TextureCopyBytes = 240U * sliceRows[i] * 4U;

            CopySurfaceMeta meta;
            meta.Identity = 10U + i;
            meta.Namespace = 2U;
            meta.CompletionId = completionIds[i];
            meta.AfterDrawSubmissionId = 300U + i;
            meta.DestinationAddress = slice.OutputPhysicalAddress;
            meta.SourceAddress = 0x18000080U;
            meta.SourceWidth = 240U;
            meta.SourceHeight = 400U;
            meta.SourceFormat = 0U;
            meta.ImageWidth = 720U;
            meta.ImageHeight = 1200U;
            uint64_t inEnd = 0U, outEnd = 0U;
            Require(WalkRawCopySpans(slice, meta.Spans, inEnd, outEnd), "slice spans walk");
            for (const auto& span : meta.Spans) {
                allRefs.push_back({completionIds[i], 300U + i, span.DestinationAddress, span.ByteCount});
            }
            surfaces[meta.Identity] = {meta};
            producers[{2U, completionIds[i], 300U + i}] = meta.Identity;
            rowCursor += sliceRows[i];
        }

        PicaTextureView view{};
        view.PhysicalAddress = 0x18600000U;
        view.Width = 256U;
        view.Height = 512U;
        view.NativeFormat = 0U;
        view.CopyReferences = allRefs;
        const auto lookup = [&](const ProducerKey& key) -> const CopySurfaceMeta* {
            const auto it = producers.find(key);
            return it == producers.end() ? nullptr : &surfaces.at(it->second).Meta;
        };
        CopyConsumerResolution res;
        std::string error;
        Require(ResolveCopyConsumer(view, 2U, 1U, lookup, res, &error), "three-slice multi-producer copy resolves");
        Require(res.Groups.size() == 3U && res.ImageWidth == 768U && res.ImageHeight == 1536U,
                "three groups at 3x scale");
    }

    // 4. Superseded 30 fps frame: copy captured only during DependencyFlush (ns 1), sampled in visual ns 2.
    {
        CopySurfaceMeta depMeta;
        depMeta.Identity = 30U;
        depMeta.Namespace = 1U;
        depMeta.CompletionId = 500U;
        depMeta.AfterDrawSubmissionId = 410U;
        depMeta.DestinationAddress = 0x18700000U;
        depMeta.SourceAddress = 0x18000000U;
        depMeta.SourceWidth = 256U;
        depMeta.SourceHeight = 256U;
        depMeta.SourceFormat = 0U;
        depMeta.ImageWidth = 512U;
        depMeta.ImageHeight = 512U;
        depMeta.Spans.push_back({0x18000000U, 0x18700000U, 256U * 256U * 4U});
        surfaces[30U] = {depMeta};
        producers[{1U, 500U, 410U}] = 30U;

        const auto fallbackLookup = [&](const ProducerKey& key) {
            return FindCopyProducerSurface(producers, surfaces, key);
        };
        const std::array<PicaTextureCopyReference, 1> refs{{{500U, 410U, 0x18700000U, 256U * 256U * 4U}}};
        PicaTextureView view{};
        view.PhysicalAddress = 0x18700000U;
        view.Width = 256U;
        view.Height = 256U;
        view.NativeFormat = 0U;
        view.CopyReferences = refs;

        CopyConsumerResolution res;
        Require(ResolveCopyConsumer(view, 2U, 1U, fallbackLookup, res) && res.DirectSurfaceIdentity == 30U,
                "visual namespace consumer falls back to DependencyFlush capture when frame was superseded");

        CopySurfaceMeta visMeta = depMeta;
        visMeta.Identity = 31U;
        visMeta.Namespace = 2U;
        surfaces[31U] = {visMeta};
        producers[{2U, 500U, 410U}] = 31U;
        Require(ResolveCopyConsumer(view, 2U, 1U, fallbackLookup, res) && res.DirectSurfaceIdentity == 31U,
                "consumer prefers its own namespace when both namespaces captured the copy");
    }
}

void TestRowOrientationAgainstNativeOracle() {
    gSection = "row_orientation_oracle";
    // Build a 16x24 RGBA8 attachment (window row 0 at bottom, row 23 at top)
    // and copy it with a 2-tile output gap into a 32x32 tiled PICA texture.
    constexpr uint32_t kSrcW = 16U;
    constexpr uint32_t kSrcH = 24U;
    constexpr uint32_t kDstW = 32U;
    constexpr uint32_t kDstH = 32U;

    std::vector<uint8_t> attachment(kSrcW * kSrcH * 4U);
    for (uint32_t wy = 0U; wy < kSrcH; ++wy) {
        for (uint32_t wx = 0U; wx < kSrcW; ++wx) {
            auto* px = attachment.data() + (wy * kSrcW + wx) * 4U;
            px[0] = static_cast<uint8_t>(wx * 11U + 3U);
            px[1] = static_cast<uint8_t>(wy * 9U + 7U);
            px[2] = static_cast<uint8_t>((wx ^ wy) * 5U);
            px[3] = 255U;
        }
    }

    // Native CPU path: encode attachment -> GSP strided TextureCopy -> decode texture.
    const std::vector<uint8_t> nativeSrc =
        Fast::Renderer3ds::EncodePicaFramebuffer(attachment, kSrcW, kSrcH, kSrcW, kSrcH, 0U);
    PicaDisplayTransferView copy{};
    copy.CompletionId = 1U;
    copy.RenderTargetNamespace = 2U;
    copy.AfterDrawSubmissionId = 1U;
    copy.InputPhysicalAddress = 0x18000000U;
    copy.OutputPhysicalAddress = 0x18100000U;
    copy.InputWidth = (kSrcW * 8U * 4U) / 16U;
    copy.InputHeight = 0U;
    copy.OutputWidth = (kSrcW * 8U * 4U) / 16U;
    copy.OutputHeight = ((kDstW - kSrcW) * 8U * 4U) / 16U;
    copy.TextureCopyBytes = kSrcW * kSrcH * 4U;

    std::vector<PicaRawCopySpan> spans;
    uint64_t inEnd = 0U, outEnd = 0U;
    Require(WalkRawCopySpans(copy, spans, inEnd, outEnd), "oracle copy spans walk");
    std::vector<uint8_t> nativeDst(kDstW * kDstH * 4U, 0U);
    for (const auto& span : spans) {
        std::memcpy(nativeDst.data() + (span.DestinationAddress - copy.OutputPhysicalAddress),
                    nativeSrc.data() + (span.SourceAddress - copy.InputPhysicalAddress), span.ByteCount);
    }
    std::vector<uint8_t> oracleDecoded;
    std::string decodeError;
    Require(Sm3dl::Renderer::DecodePicaTextureRgba8(0U, kDstW, kDstH, nativeDst, oracleDecoded, &decodeError),
            "oracle texture decodes");

    // GPU path: capture flips rows vertically (row y = attachment row kSrcH - 1 - y),
    // then blits each region unflipped into the derived texture.
    std::vector<uint8_t> copySurface(kSrcW * kSrcH * 4U);
    for (uint32_t y = 0U; y < kSrcH; ++y) {
        std::memcpy(copySurface.data() + y * kSrcW * 4U, attachment.data() + (kSrcH - 1U - y) * kSrcW * 4U,
                    kSrcW * 4U);
    }

    CopySurfaceMeta meta;
    meta.Identity = 1U;
    meta.Namespace = 2U;
    meta.CompletionId = 1U;
    meta.AfterDrawSubmissionId = 1U;
    meta.SourceAddress = copy.InputPhysicalAddress;
    meta.SourceWidth = kSrcW;
    meta.SourceHeight = kSrcH;
    meta.SourceFormat = 0U;
    meta.ImageWidth = kSrcW;
    meta.ImageHeight = kSrcH;
    meta.Spans = spans;

    std::vector<PicaTextureCopyReference> refs;
    for (const auto& span : spans) {
        refs.push_back({1U, 1U, span.DestinationAddress, span.ByteCount});
    }
    PicaTextureView view{};
    view.PhysicalAddress = copy.OutputPhysicalAddress;
    view.Width = kDstW;
    view.Height = kDstH;
    view.NativeFormat = 0U;
    view.CopyReferences = refs;

    CopyConsumerResolution res;
    Require(ResolveCopyConsumer(
                view, 2U, 1U, [&](const ProducerKey&) { return &meta; }, res),
            "GPU copy consumer resolves");
    std::vector<uint8_t> derived(kDstW * kDstH * 4U, 0U);
    for (const auto& region : res.Groups[0].Regions) {
        const ScaledBlitRect rect =
            ScaleCopyRegion(region, meta, view.Width, view.Height, res.ImageWidth, res.ImageHeight);
        const uint32_t w = rect.DestinationX1 - rect.DestinationX0;
        const uint32_t h = rect.DestinationY1 - rect.DestinationY0;
        for (uint32_t ry = 0U; ry < h; ++ry) {
            std::memcpy(derived.data() + ((rect.DestinationY0 + ry) * kDstW + rect.DestinationX0) * 4U,
                        copySurface.data() + ((rect.SourceY0 + ry) * kSrcW + rect.SourceX0) * 4U, w * 4U);
        }
    }
    Require(derived == oracleDecoded, "flipped capture + unflipped region blit matches native encode + decode pixel-for-pixel");

    // Sub-row oracle: copy a 16x24 tile-aligned sub-rectangle out of a 32x24 source target.
    {
        constexpr uint32_t kWideSrcW = 32U;
        std::vector<uint8_t> wideAttachment(kWideSrcW * kSrcH * 4U);
        for (uint32_t wy = 0U; wy < kSrcH; ++wy) {
            for (uint32_t wx = 0U; wx < kWideSrcW; ++wx) {
                auto* px = wideAttachment.data() + (wy * kWideSrcW + wx) * 4U;
                px[0] = static_cast<uint8_t>(wx * 7U + 5U);
                px[1] = static_cast<uint8_t>(wy * 13U + 11U);
                px[2] = static_cast<uint8_t>((wx + wy) * 3U);
                px[3] = 255U;
            }
        }
        const std::vector<uint8_t> wideNativeSrc =
            Fast::Renderer3ds::EncodePicaFramebuffer(wideAttachment, kWideSrcW, kSrcH, kWideSrcW, kSrcH, 0U);
        PicaDisplayTransferView subCopy{};
        subCopy.CompletionId = 2U;
        subCopy.RenderTargetNamespace = 2U;
        subCopy.AfterDrawSubmissionId = 2U;
        subCopy.InputPhysicalAddress = 0x18000000U;
        subCopy.OutputPhysicalAddress = 0x18100000U;
        subCopy.InputWidth = (kSrcW * 8U * 4U) / 16U;
        subCopy.InputHeight = ((kWideSrcW - kSrcW) * 8U * 4U) / 16U;
        subCopy.OutputWidth = (kSrcW * 8U * 4U) / 16U;
        subCopy.OutputHeight = ((kDstW - kSrcW) * 8U * 4U) / 16U;
        subCopy.TextureCopyBytes = kSrcW * kSrcH * 4U;

        const std::vector<TargetCandidate> wideCandidate{{0U, 2U, 0x18000000U, kWideSrcW, kSrcH, 0U, 1U}};
        RawCopyPlan subPlan;
        std::string planErr;
        Require(PlanRawTextureCopy(subCopy, wideCandidate, false, subPlan, &planErr),
                "sub-row oracle copy plans cleanly");
        std::vector<uint8_t> subNativeDst(kDstW * kDstH * 4U, 0U);
        for (const auto& span : subPlan.Spans) {
            std::memcpy(subNativeDst.data() + (span.DestinationAddress - subCopy.OutputPhysicalAddress),
                        wideNativeSrc.data() + (span.SourceAddress - subCopy.InputPhysicalAddress), span.ByteCount);
        }
        std::vector<uint8_t> subOracleDecoded;
        Require(Sm3dl::Renderer::DecodePicaTextureRgba8(0U, kDstW, kDstH, subNativeDst, subOracleDecoded, &decodeError),
                "sub-row oracle texture decodes");

        std::vector<uint8_t> wideCopySurface(kWideSrcW * kSrcH * 4U);
        for (uint32_t y = 0U; y < kSrcH; ++y) {
            std::memcpy(wideCopySurface.data() + y * kWideSrcW * 4U,
                        wideAttachment.data() + (kSrcH - 1U - y) * kWideSrcW * 4U, kWideSrcW * 4U);
        }
        CopySurfaceMeta subMeta;
        subMeta.Identity = 2U;
        subMeta.Namespace = 2U;
        subMeta.CompletionId = 2U;
        subMeta.AfterDrawSubmissionId = 2U;
        subMeta.SourceAddress = subCopy.InputPhysicalAddress;
        subMeta.SourceWidth = kWideSrcW;
        subMeta.SourceHeight = kSrcH;
        subMeta.SourceFormat = 0U;
        subMeta.ImageWidth = kWideSrcW;
        subMeta.ImageHeight = kSrcH;
        subMeta.Spans = subPlan.Spans;

        std::vector<PicaTextureCopyReference> subRefs;
        for (const auto& span : subPlan.Spans) {
            subRefs.push_back({2U, 2U, span.DestinationAddress, span.ByteCount});
        }
        PicaTextureView subView{};
        subView.PhysicalAddress = subCopy.OutputPhysicalAddress;
        subView.Width = kDstW;
        subView.Height = kDstH;
        subView.NativeFormat = 0U;
        subView.CopyReferences = subRefs;

        CopyConsumerResolution subRes;
        Require(ResolveCopyConsumer(
                    subView, 2U, 1U, [&](const ProducerKey&) { return &subMeta; }, subRes),
                "sub-row GPU copy consumer resolves");
        Require(subRes.Groups.size() == 1U && subRes.Groups[0].Regions.size() == 1U &&
                    subRes.Groups[0].Regions[0].Width == kSrcW && subRes.Groups[0].Regions[0].Height == kSrcH,
                "sub-row tiles coalesce into exact 16x24 region");
        std::vector<uint8_t> subDerived(kDstW * kDstH * 4U, 0U);
        for (const auto& region : subRes.Groups[0].Regions) {
            const ScaledBlitRect rect =
                ScaleCopyRegion(region, subMeta, subView.Width, subView.Height, subRes.ImageWidth, subRes.ImageHeight);
            const uint32_t w = rect.DestinationX1 - rect.DestinationX0;
            const uint32_t h = rect.DestinationY1 - rect.DestinationY0;
            for (uint32_t ry = 0U; ry < h; ++ry) {
                std::memcpy(subDerived.data() + ((rect.DestinationY0 + ry) * kDstW + rect.DestinationX0) * 4U,
                            wideCopySurface.data() + ((rect.SourceY0 + ry) * kWideSrcW + rect.SourceX0) * 4U, w * 4U);
            }
        }
        Require(subDerived == subOracleDecoded,
                "sub-row flipped capture + region blit matches native encode + decode pixel-for-pixel");

        // Destination render-target update oracle: copying a tile-aligned
        // sub-rect from wideAttachment (32x24) into an existing 32x32 render
        // target at OutputPhysicalAddress via ScaleCopyRegionToRenderTarget +
        // FlipY must leave the destination render target matching the native
        // byte-copied framebuffer pixel-for-pixel (preserving untouched rows).
        const std::vector<TargetCandidate> aliasDstCandidates{
            {0U, 2U, 0x18000000U, kWideSrcW, kSrcH, 0U, 1U},
            {1U, 2U, 0x18100000U, kDstW, kDstH, 0U, 2U},
        };
        RawCopyPlan aliasDstPlan;
        Require(PlanRawTextureCopy(subCopy, aliasDstCandidates, false, aliasDstPlan, &planErr) &&
                    aliasDstPlan.SourceTargetIndex == 0U &&
                    aliasDstPlan.RetiredTargetIndices.empty() &&
                    aliasDstPlan.DestinationUpdates.size() == 1U &&
                    aliasDstPlan.DestinationUpdates[0].TargetIndex == 1U &&
                    !aliasDstPlan.DestinationUpdates[0].CoversWholeTarget,
                "sub-row copy into existing destination attachment plans in-place update");
        std::vector<uint8_t> dstAttachment(kDstW * kDstH * 4U, 0U);
        for (const auto& region : aliasDstPlan.DestinationUpdates[0].Regions) {
            const ScaledBlitRect rect = ScaleCopyRegionToRenderTarget(
                region, subMeta, kDstW, kDstH, kDstW, kDstH);
            const uint32_t w = rect.DestinationX1 - rect.DestinationX0;
            const uint32_t h = rect.DestinationY1 - rect.DestinationY0;
            // Blit from flipped copy surface into render target with FlipY.
            for (uint32_t ry = 0U; ry < h; ++ry) {
                const uint32_t srcY = rect.SourceY0 + ry;
                const uint32_t dstY = rect.DestinationY1 - 1U - ry;
                std::memcpy(dstAttachment.data() + (dstY * kDstW + rect.DestinationX0) * 4U,
                            wideCopySurface.data() + (srcY * kWideSrcW + rect.SourceX0) * 4U, w * 4U);
            }
        }
        // Flip dstAttachment to native memory row order to compare with subOracleDecoded.
        std::vector<uint8_t> dstNativeOrder(kDstW * kDstH * 4U, 0U);
        for (uint32_t y = 0U; y < kDstH; ++y) {
            std::memcpy(dstNativeOrder.data() + y * kDstW * 4U,
                        dstAttachment.data() + (kDstH - 1U - y) * kDstW * 4U, kDstW * 4U);
        }
        Require(dstNativeOrder == subOracleDecoded,
                "in-place destination attachment update (ScaleCopyRegionToRenderTarget + FlipY) matches native oracle");
    }
}

void TestPinAndRetireRules() {
    gSection = "pin_and_retire";
    struct FakeSurface {
        CopySurfaceMeta Meta;
    };
    std::map<uint64_t, FakeSurface> surfaces;
    std::map<std::pair<uint64_t, uint32_t>, std::pair<uint64_t, bool>> latest;
    PicaTextureCopyPins pins;

    auto addSurface = [&](uint64_t id, uint64_t ns, uint64_t completionId, uint32_t dst, uint64_t capturedFrame,
                          uint64_t usedFrame) {
        CopySurfaceMeta m;
        m.Identity = id;
        m.Namespace = ns;
        m.CompletionId = completionId;
        m.DestinationAddress = dst;
        m.CapturedFrame = capturedFrame;
        m.LastUsedFrame = usedFrame;
        surfaces[id] = {m};
        latest[{ns, dst}] = {completionId, false};
    };

    // Before pins are declared, the latest copy at (ns, dst) stays; superseded ones retire once completed.
    addSurface(1U, 2U, 100U, 0x18200000U, 5U, 5U);
    addSurface(2U, 2U, 101U, 0x18200000U, 8U, 8U);
    std::vector<uint64_t> retired;
    CollectRetiredCopySurfaces(surfaces, pins, latest, 7U, retired);
    Require(retired == std::vector<uint64_t>{1U}, "superseded surface older than completedFrame retires");
    surfaces.erase(1U);
    CollectRetiredCopySurfaces(surfaces, pins, latest, 20U, retired);
    Require(retired.empty(), "latest surface at destination stays before pins are declared");

    // Explicit pins supersede conservative destination retention and cover versions captured after declaration.
    const std::array<PicaTextureCopyReference, 1> retained{{{2040U, 10U, 0x18200000U, 64U}}};
    pins.Declare(retained);
    addSurface(3U, 1U, 2040U, 0x18200000U, 10U, 10U);
    addSurface(4U, 2U, 2040U, 0x18200000U, 11U, 11U); // captured after Declare, same CompletionId
    addSurface(5U, 2U, 2044U, 0x18300000U, 12U, 15U); // unpinned, but LastUsedFrame == 15

    CollectRetiredCopySurfaces(surfaces, pins, latest, 14U, retired);
    Require(retired == std::vector<uint64_t>{2U},
            "surface 2 left pin set; pinned 3 & 4 stay across namespaces; 5 stays while in flight (used frame 15)");
    surfaces.erase(2U);

    CollectRetiredCopySurfaces(surfaces, pins, latest, 15U, retired);
    Require(retired == std::vector<uint64_t>{5U}, "surface 5 retires once frame 15 completes");
    surfaces.erase(5U);

    // Empty pin set unpins everything; surfaces retire once completed.
    pins.Declare({});
    CollectRetiredCopySurfaces(surfaces, pins, latest, 10U, retired);
    Require(retired == std::vector<uint64_t>{3U}, "surface 4 (captured frame 11) stays when completedFrame is 10");
    CollectRetiredCopySurfaces(surfaces, pins, latest, 11U, retired);
    Require((retired == std::vector<uint64_t>{3U, 4U}), "both unpinned surfaces retire once frame 11 completes");
}

void TestMaterializedSpanReadback() {
    // Strided 240x400 RGB565 copy into a 256x512 destination (outWidth=240*16, outGap=16*16):
    // matches a screen-fade TextureCopy -> B2L DisplayTransfer layout.
    PicaDisplayTransferView xfer{};
    xfer.RenderTargetNamespace = 2U;
    xfer.CompletionId = 500U;
    xfer.AfterDrawSubmissionId = 900U;
    xfer.InputPhysicalAddress = 0x180BB880U;
    xfer.OutputPhysicalAddress = 0x18200000U;
    xfer.InputWidth = 0U;
    xfer.InputHeight = 0U;
    xfer.OutputWidth = 240U;
    xfer.OutputHeight = 16U;
    xfer.TextureCopyBytes = 240U * 400U * 2U;
    std::vector<PicaRawCopySpan> spans;
    uint64_t inEnd = 0U, outEnd = 0U;
    Require(WalkRawCopySpans(xfer, spans, inEnd, outEnd), "walk strided 240x400->256x512 spans");
    Require(spans.size() == 50U, "240x400 RGB565 splits into 50 tile-row spans of 3840 bytes");

    CopySurfaceMeta meta{};
    meta.Identity = 77U;
    meta.Namespace = 2U;
    meta.CompletionId = 500U;
    meta.AfterDrawSubmissionId = 900U;
    meta.DestinationAddress = 0x18200000U;
    meta.SourceAddress = 0x180BB880U;
    meta.SourceWidth = 240U;
    meta.SourceHeight = 400U;
    meta.SourceFormat = 3U; // RGB565
    meta.Spans = spans;

    std::vector<uint8_t> materialized(240U * 400U * 2U);
    for (size_t i = 0U; i < materialized.size(); ++i) {
        materialized[i] = static_cast<uint8_t>((i * 131U + 17U) & 0xFFU);
    }

    // Read row 0 and row 19 (strided by 3840 + 256 = 4096 bytes each).
    std::vector<uint8_t> row0(3840U, 0U);
    Require(ReadMaterializedCopySpanBytes(meta, materialized, 0x18200000U, row0) &&
                std::equal(row0.begin(), row0.end(), materialized.begin()),
            "row 0 readback matches materialized bytes");

    std::vector<uint8_t> row19(3840U, 0U);
    Require(ReadMaterializedCopySpanBytes(meta, materialized, 0x18200000U + 19U * 4096U, row19) &&
                std::equal(row19.begin(), row19.end(), materialized.begin() + 19 * 3840),
            "strided row 19 readback maps across output gaps accurately");

    // Address inside the 256-byte output gap between rows fails cleanly.
    std::array<uint8_t, 16> gapBytes{};
    Require(!ReadMaterializedCopySpanBytes(meta, materialized, 0x18200000U + 3840U, gapBytes),
            "out-of-span gap address is rejected cleanly");

    // FindCopyProducerIdentity prefers exact namespace and falls back across namespaces.
    struct DummySurface {
        CopySurfaceMeta Meta;
    };
    std::map<ProducerKey, uint64_t> producers;
    std::map<uint64_t, DummySurface> surfaces;
    producers[{2U, 500U, 900U}] = 77U;
    surfaces[77U] = {meta};
    Require(FindCopyProducerIdentity(producers, surfaces, ProducerKey{2U, 500U, 900U}) == 77U,
            "exact namespace lookup finds producer identity");
    Require(FindCopyProducerIdentity(producers, surfaces, ProducerKey{1U, 500U, 900U}) == 77U,
            "cross-namespace fallback finds producer identity");
    Require(!FindCopyProducerIdentity(producers, surfaces, ProducerKey{2U, 501U, 900U}).has_value(),
            "unknown completion returns nullopt");
}

void TestCopyDisplayTransferPlan() {
    gSection = "copy display transfer plan";
    const std::array<PicaTextureCopyReference, 1> refs{{{7U, 3U, 0x18000000U, 240U * 400U * 4U}}};
    PicaDisplayTransferView view;
    view.InputPhysicalAddress = 0x18000000U;
    view.OutputPhysicalAddress = 0x18100000U;
    view.InputWidth = 240U;
    view.InputHeight = 400U;
    view.Flags = 0x01000020U | (2U << 8U) | (2U << 12U); // 2x1, GX RGB565, tiled -> tiled
    CopyDisplayTransferPlan plan;
    std::string error;
    Require(!PlanCopyDisplayTransfer(view, plan, &error), "a transfer without copy references was planned");
    view.InputCopyReferences = refs;
    Require(PlanCopyDisplayTransfer(view, plan, &error), "eligible 2x1 copy transfer was rejected");
    Require(plan.OutputWidth == 120U && plan.OutputHeight == 400U && plan.HorizontalShift == 1U &&
                plan.VerticalShift == 0U && plan.Linear,
            "2x1 downscale shape");
    Require(plan.FramebufferFormat == 3U && plan.Source.NativeFormat == 3U, "GX RGB565 maps to colorbuffer 3");
    Require(plan.Source.Width == 240U && plan.Source.Height == 400U &&
                plan.Source.PhysicalAddress == 0x18000000U && plan.Source.CopyReferences.size() == 1U,
            "source view carries the copy references");
    Require(plan.OutputSpan.SourceAddress == 0x18100000U && plan.OutputSpan.DestinationAddress == 0x18100000U &&
                plan.OutputSpan.ByteCount == 120U * 400U * 2U,
            "output surface describes itself 1:1");
    view.Flags = 0x02000020U; // 2x2 RGBA8
    Require(PlanCopyDisplayTransfer(view, plan, &error) && plan.OutputWidth == 120U && plan.OutputHeight == 200U &&
                plan.VerticalShift == 1U && plan.OutputSpan.ByteCount == 120U * 200U * 4U,
            "2x2 downscale shape");
    view.Flags = 0x00000020U;
    Require(PlanCopyDisplayTransfer(view, plan, &error) && !plan.Linear && !plan.InputLinear &&
                !plan.OutputLinear && plan.OutputWidth == 240U,
            "1:1 tiled->tiled transfer copies nearest");
    // Block-to-Linear (dontSwizzle=0, inputLinear=0): RGBA8 and RGB565 framebuffer capture.
    view.Flags = 0x00000000U;
    Require(PlanCopyDisplayTransfer(view, plan, &error) && !plan.InputLinear && plan.OutputLinear &&
                plan.FramebufferFormat == 0U && plan.OutputWidth == 240U && plan.OutputHeight == 400U,
            "B2L RGBA8 transfer must plan with OutputLinear=true");
    view.Flags = 0x00002200U;
    Require(PlanCopyDisplayTransfer(view, plan, &error) && !plan.InputLinear && plan.OutputLinear &&
                plan.FramebufferFormat == 3U && plan.OutputSpan.ByteCount == 240U * 400U * 2U,
            "B2L RGB565 transfer must plan with OutputLinear=true");
    // Linear-to-Block (dontSwizzle=0, inputLinear=1, scaling=0).
    view.Flags = 0x00002202U;
    Require(PlanCopyDisplayTransfer(view, plan, &error) && plan.InputLinear && !plan.OutputLinear &&
                plan.FramebufferFormat == 3U && !plan.Linear,
            "L2B RGB565 unscaled transfer must plan with InputLinear=true");
    // Flipped, linear-to-linear, scaled L2B, format-changing, and invalid scaling stay rejected.
    for (const uint32_t bad : {0x00000021U, 0x00000022U, 0x01002202U, 0x00001020U, 0x03000020U}) {
        view.Flags = bad;
        Require(!PlanCopyDisplayTransfer(view, plan, &error), "flipped/invalid/format-changing transfer was planned");
    }
    view.Flags = 0x01000020U;
    view.InputWidth = 8U; // 8 >> 1 is not tile aligned
    Require(!PlanCopyDisplayTransfer(view, plan, &error), "unaligned output was planned");
}

void TestSortedCopyReferenceIdentityAndMultiSpanFastPath() {
    gSection = "sorted_copy_ref_identity_and_multispan";
    PicaDisplayTransferView xfer{};
    xfer.RenderTargetNamespace = 2U;
    xfer.CompletionId = 700U;
    xfer.AfterDrawSubmissionId = 1200U;
    xfer.InputPhysicalAddress = 0x1808CA00U;
    xfer.OutputPhysicalAddress = 0x18148200U;
    xfer.OutputWidth = 480U; // 7680 B per tile-row (240x8x4)
    xfer.OutputHeight = 32U; // 512 B gap per tile-row
    xfer.TextureCopyBytes = 240U * 400U * 4U;
    std::vector<PicaRawCopySpan> spans;
    uint64_t inEnd = 0U, outEnd = 0U;
    Require(WalkRawCopySpans(xfer, spans, inEnd, outEnd) && spans.size() == 50U,
            "50-span RGBA8 240x400 -> 256x512 walk");

    CopySurfaceMeta meta{};
    meta.Identity = 99U;
    meta.Namespace = 2U;
    meta.CompletionId = 700U;
    meta.AfterDrawSubmissionId = 1200U;
    meta.DestinationAddress = xfer.OutputPhysicalAddress;
    meta.SourceAddress = xfer.InputPhysicalAddress;
    meta.SourceWidth = 240U;
    meta.SourceHeight = 400U;
    meta.SourceFormat = 0U;
    meta.ImageWidth = 1080U;
    meta.ImageHeight = 1920U;
    meta.Spans = spans;

    std::vector<PicaTextureCopyReference> sortedRefs;
    sortedRefs.reserve(spans.size());
    for (const auto& s : spans) {
        sortedRefs.push_back({700U, 1200U, s.DestinationAddress, s.ByteCount});
    }
    std::vector<PicaTextureCopyReference> reversedRefs(sortedRefs.rbegin(), sortedRefs.rend());

    PicaTextureView sortedView{};
    sortedView.PhysicalAddress = xfer.OutputPhysicalAddress;
    sortedView.Width = 256U;
    sortedView.Height = 512U;
    sortedView.NativeFormat = 0U;
    sortedView.CopyReferences = sortedRefs;

    PicaTextureView reversedView = sortedView;
    reversedView.CopyReferences = reversedRefs;

    const uint64_t idSorted = ComputeCopyReferenceIdentity(sortedView, 2U);
    const uint64_t idReversed = ComputeCopyReferenceIdentity(reversedView, 2U);
    Require(idSorted == idReversed && idSorted != 0U,
            "zero-alloc sorted ComputeCopyReferenceIdentity must match unsorted sort path identically");

    uint32_t surfaceLookups = 0U;
    CopyConsumerResolution res;
    std::string err;
    Require(ResolveCopyConsumer(
                sortedView, 2U, 1U,
                [&](const ProducerKey&) {
                    ++surfaceLookups;
                    return &meta;
                },
                res, &err),
            ("50-span ResolveCopyConsumer fast path failed: " + err).c_str());
    Require(surfaceLookups == 1U, "same-producer 50-span consumer should cache surface lookup to 1 call");
    Require(res.ReferenceIdentity == idSorted && !res.DirectBind &&
                res.Groups.size() == 1U && res.Groups[0].Regions.size() == 1U &&
                res.Groups[0].Regions[0].Width == 240U && res.Groups[0].Regions[0].Height == 400U,
            "50-span fast path must coalesce into exact 240x400 region");

    // Overlapping unsorted producer spans must still fail closed.
    CopySurfaceMeta overlapMeta = meta;
    overlapMeta.Spans = {spans[0], spans[0]};
    PicaTextureView singleRefView = sortedView;
    singleRefView.CopyReferences = std::span<const PicaTextureCopyReference>(sortedRefs.data(), 1U);
    CopyConsumerResolution badRes;
    std::string badErr;
    Require(!ResolveCopyConsumer(
                singleRefView, 2U, 1U, [&](const ProducerKey&) { return &overlapMeta; }, badRes, &badErr) &&
                badErr.find("overlaps multiple producer spans") != std::string::npos,
            "overlapping producer spans must still be rejected");
}

void TestPoTPaddedDirectBindAndLinearEncode() {
    gSection = "pot_padded_direct_bind_and_linear_encode";
    PicaDisplayTransferView xfer{};
    xfer.RenderTargetNamespace = 2U;
    xfer.CompletionId = 900U;
    xfer.AfterDrawSubmissionId = 1500U;
    xfer.InputPhysicalAddress = 0x1808CA00U;
    xfer.OutputPhysicalAddress = 0x18148200U;
    xfer.OutputWidth = 480U; // 7680 B per tile-row (240x8x4)
    xfer.OutputHeight = 32U; // 512 B gap per tile-row -> 256 stride
    xfer.TextureCopyBytes = 240U * 400U * 4U;

    const auto potPlan = PlanRawCopyPoTPadding(
        xfer, 0x1808CA00U, 240U, 400U, 0U, 1080U, 1800U, false);
    Require(potPlan.Enabled && potPlan.PaddedTextureWidth == 256U &&
                potPlan.PaddedTextureHeight == 512U &&
                potPlan.ContentImageWidth == 1080U && potPlan.ContentImageHeight == 1800U &&
                potPlan.PaddedImageWidth == 1152U && potPlan.PaddedImageHeight == 2304U,
            "240x400 strided copy must plan exact 256x512 PoT-padded capture");

    // Non-zero source offset, partial copy, or destination updates must fail closed.
    Require(!PlanRawCopyPoTPadding(xfer, 0x1808CA00U, 240U, 400U, 0U, 1080U, 1800U, true).Enabled,
            "destination-target update must reject PoT-padded DirectBind");
    auto partialXfer = xfer;
    partialXfer.TextureCopyBytes = 240U * 200U * 4U;
    Require(!PlanRawCopyPoTPadding(partialXfer, 0x1808CA00U, 240U, 400U, 0U, 1080U, 1800U, false).Enabled,
            "partial copy must reject PoT-padded DirectBind");
    auto offsetXfer = xfer;
    offsetXfer.InputPhysicalAddress += 64U;
    Require(!PlanRawCopyPoTPadding(offsetXfer, 0x1808CA00U, 240U, 400U, 0U, 1080U, 1800U, false).Enabled,
            "non-zero source offset must reject PoT-padded DirectBind");

    // Contiguous 256x400 -> 256x512 PoT height padding also plans cleanly.
    PicaDisplayTransferView hPadXfer{};
    hPadXfer.InputPhysicalAddress = 0x1808CA00U;
    hPadXfer.OutputPhysicalAddress = 0x18538A00U;
    hPadXfer.TextureCopyBytes = 256U * 400U * 4U;
    const auto hPadPlan = PlanRawCopyPoTPadding(
        hPadXfer, 0x1808CA00U, 256U, 400U, 0U, 768U, 1200U, false);
    Require(hPadPlan.Enabled && hPadPlan.PaddedTextureWidth == 256U &&
                hPadPlan.PaddedTextureHeight == 512U &&
                hPadPlan.PaddedImageWidth == 768U && hPadPlan.PaddedImageHeight == 1536U,
            "256x400 contiguous copy must plan 256x512 height-padded DirectBind");

    // ResolveCopyConsumer on a PoT-padded CopySurfaceMeta:
    // - 256x512 consumer -> DirectBind = true (paddedMatch)
    // - 240x400 consumer -> DirectBind = false (must crop ContentImageWidth x ContentImageHeight, never stretch!)
    // - 128x128 consumer -> DirectBind = false
    std::vector<PicaRawCopySpan> spans;
    uint64_t inEnd = 0U, outEnd = 0U;
    Require(WalkRawCopySpans(xfer, spans, inEnd, outEnd), "walk 240x400 strided spans");
    CopySurfaceMeta paddedMeta{};
    paddedMeta.Identity = 777U;
    paddedMeta.Namespace = 2U;
    paddedMeta.CompletionId = 900U;
    paddedMeta.AfterDrawSubmissionId = 1500U;
    paddedMeta.DestinationAddress = xfer.OutputPhysicalAddress;
    paddedMeta.SourceAddress = xfer.InputPhysicalAddress;
    paddedMeta.SourceWidth = 240U;
    paddedMeta.SourceHeight = 400U;
    paddedMeta.SourceFormat = 0U;
    paddedMeta.ImageWidth = potPlan.PaddedImageWidth;
    paddedMeta.ImageHeight = potPlan.PaddedImageHeight;
    paddedMeta.ContentImageWidth = potPlan.ContentImageWidth;
    paddedMeta.ContentImageHeight = potPlan.ContentImageHeight;
    paddedMeta.PaddedTextureWidth = potPlan.PaddedTextureWidth;
    paddedMeta.PaddedTextureHeight = potPlan.PaddedTextureHeight;
    paddedMeta.Spans = spans;

    std::vector<PicaTextureCopyReference> refs;
    for (const auto& s : spans) {
        refs.push_back({900U, 1500U, s.DestinationAddress, s.ByteCount});
    }
    PicaTextureView potView{};
    potView.PhysicalAddress = xfer.OutputPhysicalAddress;
    potView.Width = 256U;
    potView.Height = 512U;
    potView.NativeFormat = 0U;
    potView.CopyReferences = refs;
    CopyConsumerResolution potRes;
    std::string err;
    Require(ResolveCopyConsumer(potView, 2U, 1U, [&](const ProducerKey&) { return &paddedMeta; }, potRes, &err) &&
                potRes.DirectBind && potRes.DirectSurfaceIdentity == 777U,
            "256x512 consumer of PoT-padded 256x512 surface must take zero-copy DirectBind");

    // Consumer with non-zero destination offset must NOT DirectBind.
    PicaTextureView shiftedView = potView;
    shiftedView.PhysicalAddress -= 64U * 4U; // shifts destination by 1 tile (+8 X)
    CopyConsumerResolution shiftedRes;
    if (ResolveCopyConsumer(shiftedView, 2U, 1U, [&](const ProducerKey&) { return &paddedMeta; }, shiftedRes, &err)) {
        Require(!shiftedRes.DirectBind, "non-zero destination offset must not DirectBind");
    }

    // 240x400 consumer of a 256x512-padded surface must NOT DirectBind (would mis-scale UVs).
    PicaDisplayTransferView flat240Xfer{};
    flat240Xfer.RenderTargetNamespace = 2U;
    flat240Xfer.CompletionId = 901U;
    flat240Xfer.AfterDrawSubmissionId = 1501U;
    flat240Xfer.InputPhysicalAddress = 0x1808CA00U;
    flat240Xfer.OutputPhysicalAddress = 0x18248200U;
    flat240Xfer.TextureCopyBytes = 256U * 400U * 4U;
    std::vector<PicaRawCopySpan> flatSpans;
    Require(WalkRawCopySpans(flat240Xfer, flatSpans, inEnd, outEnd), "walk flat spans");
    CopySurfaceMeta hPaddedMeta = paddedMeta;
    hPaddedMeta.CompletionId = 901U;
    hPaddedMeta.AfterDrawSubmissionId = 1501U;
    hPaddedMeta.DestinationAddress = flat240Xfer.OutputPhysicalAddress;
    hPaddedMeta.SourceWidth = 256U;
    hPaddedMeta.SourceHeight = 400U;
    hPaddedMeta.ImageWidth = hPadPlan.PaddedImageWidth;
    hPaddedMeta.ImageHeight = hPadPlan.PaddedImageHeight;
    hPaddedMeta.ContentImageWidth = hPadPlan.ContentImageWidth;
    hPaddedMeta.ContentImageHeight = hPadPlan.ContentImageHeight;
    hPaddedMeta.PaddedTextureWidth = 256U;
    hPaddedMeta.PaddedTextureHeight = 512U;
    hPaddedMeta.Spans = flatSpans;
    const std::array<PicaTextureCopyReference, 1> flatRef{{{901U, 1501U, flat240Xfer.OutputPhysicalAddress, 256U * 400U * 4U}}};
    PicaTextureView exact256x400View{};
    exact256x400View.PhysicalAddress = flat240Xfer.OutputPhysicalAddress;
    exact256x400View.Width = 256U;
    exact256x400View.Height = 400U;
    exact256x400View.NativeFormat = 0U;
    exact256x400View.CopyReferences = flatRef;
    CopyConsumerResolution exactRes;
    Require(ResolveCopyConsumer(exact256x400View, 2U, 1U, [&](const ProducerKey&) { return &hPaddedMeta; }, exactRes, &err) &&
                !exactRes.DirectBind && exactRes.ImageWidth == 768U && exactRes.ImageHeight == 1200U,
            "unpadded 256x400 consumer of 256x512-padded surface must not DirectBind and must use ContentImage extent");

    // EncodePicaLinearFramebuffer: exact flipped row-major RGB565 and RGBA8 output.
    const std::array<uint8_t, 2U * 2U * 4U> rgba = {
        255U, 0U,   0U,   255U, // (0,0) red
        0U,   255U, 0U,   255U, // (1,0) green
        0U,   0U,   255U, 255U, // (0,1) blue
        255U, 255U, 255U, 128U, // (1,1) white/half-alpha
    };
    const std::vector<uint8_t> linearRgb565 =
        Fast::Renderer3ds::EncodePicaLinearFramebuffer(rgba, 2U, 2U, 2U, 2U, 3U);
    Require(linearRgb565.size() == 8U, "EncodePicaLinearFramebuffer RGB565 size");
    const auto rd16 = [&](size_t idx) {
        return static_cast<uint16_t>(linearRgb565[idx * 2U] | (uint16_t{linearRgb565[idx * 2U + 1U]} << 8U));
    };
    Require(rd16(0U) == 0x001FU && rd16(1U) == 0xFFFFU && rd16(2U) == 0xF800U && rd16(3U) == 0x07E0U,
            "EncodePicaLinearFramebuffer RGB565 pixels must be flipped row-major");
    const std::vector<uint8_t> linearRgba8 =
        Fast::Renderer3ds::EncodePicaLinearFramebuffer(rgba, 2U, 2U, 2U, 2U, 0U);
    Require(linearRgba8.size() == 16U &&
                linearRgba8[0] == 255U && linearRgba8[1] == 255U && linearRgba8[2] == 0U && linearRgba8[3] == 0U &&
                linearRgba8[4] == 128U && linearRgba8[5] == 255U && linearRgba8[6] == 255U && linearRgba8[7] == 255U &&
                linearRgba8[8] == 255U && linearRgba8[9] == 0U && linearRgba8[10] == 0U && linearRgba8[11] == 255U &&
                linearRgba8[12] == 255U && linearRgba8[13] == 0U && linearRgba8[14] == 255U && linearRgba8[15] == 0U,
            "EncodePicaLinearFramebuffer RGBA8 pixels must be ABGR byte-order flipped row-major");
}

void TestCrossNamespaceCopyConsumerFallback() {
    gSection = "cross_namespace_copy_consumer_fallback";
    struct SurfaceEntry {
        CopySurfaceMeta Meta;
    };
    std::map<uint64_t, SurfaceEntry> surfaces;
    std::map<ProducerKey, uint64_t> producers;

    const auto makeMeta = [](uint64_t id, uint64_t ns, uint64_t compId, uint64_t afterDraw,
                             uint32_t dstAddr, uint32_t srcAddr, uint32_t bytes) {
        CopySurfaceMeta meta{};
        meta.Identity = id;
        meta.Namespace = ns;
        meta.CompletionId = compId;
        meta.AfterDrawSubmissionId = afterDraw;
        meta.DestinationAddress = dstAddr;
        meta.SourceAddress = srcAddr;
        meta.SourceWidth = 256U;
        meta.SourceHeight = 256U;
        meta.SourceFormat = 0U;
        meta.ImageWidth = 512U;
        meta.ImageHeight = 512U;
        meta.Spans.push_back({srcAddr, dstAddr, bytes});
        return meta;
    };

    constexpr uint32_t kBytes = 256U * 256U * 4U;
    surfaces[10U] = {makeMeta(10U, 2U, 701U, 88U, 0x18500000U, 0x18000000U, kBytes)};
    producers[{2U, 701U, 88U}] = 10U;

    const std::array<PicaTextureCopyReference, 1> refs{{{701U, 88U, 0x18500000U, kBytes}}};
    PicaTextureView view{};
    view.PhysicalAddress = 0x18500000U;
    view.Width = 256U;
    view.Height = 256U;
    view.NativeFormat = 0U;
    view.CopyReferences = refs;

    // 1. Producer registered only in ns 2 (e.g. skipNativeReplay), consumer
    //    resolving in ns 1 (e.g. FlushNativeDependencies): falls back cleanly to
    //    ns 2 and reports resolvedNamespace = 2 with matching ReferenceIdentity.
    CopyConsumerResolution res;
    uint64_t resolvedNs = 0U;
    std::string err;
    Require(ResolveCopyConsumerWithNamespaceFallback(view, 1U, 1U, producers, surfaces, res, resolvedNs, &err),
            ("cross-namespace fallback failed: " + err).c_str());
    Require(resolvedNs == 2U && res.DirectBind && res.DirectSurfaceIdentity == 10U &&
                res.ReferenceIdentity == ComputeCopyReferenceIdentity(view, 2U),
            "unique cross-namespace fallback must resolve in producer namespace 2 with matching ReferenceIdentity");

    // 2. Ambiguous cross-namespace fallback (ns 2 and ns 3 both hold distinct
    //    surfaces for the same CompletionId/AfterDrawSubmissionId, queried from
    //    ns 1): fails closed in both ResolveCopyConsumerWithNamespaceFallback
    //    and FindCopyProducerIdentity.
    surfaces[11U] = {makeMeta(11U, 3U, 701U, 88U, 0x18500000U, 0x18000000U, kBytes)};
    producers[{3U, 701U, 88U}] = 11U;
    Require(!FindCopyProducerIdentity(producers, surfaces, ProducerKey{1U, 701U, 88U}).has_value(),
            "FindCopyProducerIdentity must reject ambiguous cross-namespace matches");
    Require(!ResolveCopyConsumerWithNamespaceFallback(view, 1U, 1U, producers, surfaces, res, resolvedNs, &err) &&
                err.find("ambiguous") != std::string::npos,
            "ResolveCopyConsumerWithNamespaceFallback must reject ambiguous multi-namespace fallback");

    // 3. Exact match in preferredNamespace always wins even when other namespaces exist.
    surfaces[12U] = {makeMeta(12U, 1U, 701U, 88U, 0x18500000U, 0x18000000U, kBytes)};
    producers[{1U, 701U, 88U}] = 12U;
    Require(ResolveCopyConsumerWithNamespaceFallback(view, 1U, 1U, producers, surfaces, res, resolvedNs, &err) &&
                resolvedNs == 1U && res.DirectSurfaceIdentity == 12U &&
                res.ReferenceIdentity == ComputeCopyReferenceIdentity(view, 1U),
            "exact preferredNamespace match must win over other namespaces");

    // 4. Mixed multi-producer across ns 1 and ns 2 (slice 0 in ns 1, slice 1
    //    uniquely in ns 2, queried from ns 1): resolves cleanly in ns 1.
    constexpr uint32_t kHalfBytes = 256U * 128U * 4U;
    CopySurfaceMeta slice0 = makeMeta(20U, 1U, 800U, 10U, 0x18600000U, 0x18000000U, kHalfBytes);
    CopySurfaceMeta slice1 = makeMeta(21U, 2U, 801U, 11U, 0x18600000U + kHalfBytes,
                                      0x18000000U + kHalfBytes, kHalfBytes);
    surfaces[20U] = {slice0};
    surfaces[21U] = {slice1};
    producers[{1U, 800U, 10U}] = 20U;
    producers[{2U, 801U, 11U}] = 21U;
    const std::array<PicaTextureCopyReference, 2> mixedRefs{{
        {800U, 10U, 0x18600000U, kHalfBytes},
        {801U, 11U, 0x18600000U + kHalfBytes, kHalfBytes},
    }};
    PicaTextureView mixedView = view;
    mixedView.PhysicalAddress = 0x18600000U;
    mixedView.CopyReferences = mixedRefs;
    Require(ResolveCopyConsumerWithNamespaceFallback(mixedView, 1U, 1U, producers, surfaces, res, resolvedNs, &err) &&
                resolvedNs == 1U && res.Groups.size() == 2U,
            "mixed multi-producer across preferredNamespace and unique fallback namespace must resolve");

    // 5. Unknown producer in all namespaces fails cleanly.
    const std::array<PicaTextureCopyReference, 1> missingRef{{{999U, 999U, 0x18500000U, kBytes}}};
    PicaTextureView missingView = view;
    missingView.CopyReferences = missingRef;
    Require(!ResolveCopyConsumerWithNamespaceFallback(missingView, 1U, 1U, producers, surfaces, res, resolvedNs, &err),
            "missing producer must fail cleanly");
}

void TestDirectTargetCopyDisplayTransferAndPoTDirectBind() {
    gSection = "direct_target_copy_display_transfer";
    PicaDisplayTransferView xfer{};
    xfer.RenderTargetNamespace = 2U;
    xfer.CompletionId = 1200U;
    xfer.AfterDrawSubmissionId = 42U;
    xfer.InputPhysicalAddress = 0x18237FC0U;
    xfer.OutputPhysicalAddress = 0x18381180U;
    xfer.InputWidth = 512U;
    xfer.InputHeight = 400U;
    xfer.OutputWidth = 256U;
    xfer.OutputHeight = 200U;
    xfer.Flags = 0x02000020U; // scaling=2 (2x2 box), dontSwizzle=1, RGBA8->RGBA8, flipY=0
    xfer.DirectTargetCopy = true;

    DirectTargetCopyDisplayTransferPlan plan{};
    std::string err;
    Require(PlanDirectTargetCopyDisplayTransfer(xfer, plan, &err),
            ("512x400->256x200 direct target copy plan failed: " + err).c_str());
    Require(plan.InputWidth == 512U && plan.InputHeight == 400U &&
                plan.OutputWidth == 256U && plan.OutputHeight == 200U &&
                plan.FramebufferFormat == 0U && plan.HorizontalShift == 1U &&
                plan.VerticalShift == 1U && !plan.FlipVertically && plan.Linear &&
                plan.OutputSpan.SourceAddress == 0x18381180U &&
                plan.OutputSpan.DestinationAddress == 0x18381180U &&
                plan.OutputSpan.ByteCount == 256U * 200U * 4U,
            "direct target copy plan fields mismatch for 512x400 -> 256x200 flags=0x02000020");

    // 2x1 horizontal downsample (scaling=1).
    PicaDisplayTransferView xferH = xfer;
    xferH.OutputWidth = 256U;
    xferH.OutputHeight = 400U;
    xferH.Flags = 0x01000020U;
    DirectTargetCopyDisplayTransferPlan planH{};
    Require(PlanDirectTargetCopyDisplayTransfer(xferH, planH, &err) &&
                planH.HorizontalShift == 1U && planH.VerticalShift == 0U &&
                planH.Linear && !planH.FlipVertically &&
                planH.OutputSpan.ByteCount == 256U * 400U * 4U,
            "direct target copy scaling=1 (2x1) plan mismatch");

    // 1:1 flipped copy (scaling=0, flipY=1).
    PicaDisplayTransferView xfer1 = xfer;
    xfer1.InputWidth = 256U;
    xfer1.InputHeight = 256U;
    xfer1.OutputWidth = 256U;
    xfer1.OutputHeight = 256U;
    xfer1.Flags = 0x00000021U;
    DirectTargetCopyDisplayTransferPlan plan1{};
    Require(PlanDirectTargetCopyDisplayTransfer(xfer1, plan1, &err) &&
                plan1.HorizontalShift == 0U && plan1.VerticalShift == 0U &&
                !plan1.Linear && plan1.FlipVertically &&
                plan1.OutputSpan.ByteCount == 256U * 256U * 4U,
            "direct target copy scaling=0 flipped plan mismatch");

    // Rejections: unmarked, raw copy conflict, LCD (dontSwizzle=0), linear input,
    // crop, textureCopy flag, format mismatch, non-tile-aligned dims, bad output size.
    auto expectReject = [&](const PicaDisplayTransferView& bad, const char* msg) {
        DirectTargetCopyDisplayTransferPlan rejected{};
        Require(!PlanDirectTargetCopyDisplayTransfer(bad, rejected, &err), msg);
    };
    {
        auto b = xfer;
        b.DirectTargetCopy = false;
        expectReject(b, "unmarked direct target copy must be rejected");
    }
    {
        auto b = xfer;
        b.TextureCopyBytes = 1024U;
        expectReject(b, "direct target copy with TextureCopyBytes must be rejected");
    }
    {
        auto b = xfer;
        b.Flags = 0x02000000U; // dontSwizzle=0
        expectReject(b, "non-dontSwizzle transfer must be rejected as direct target copy");
    }
    {
        auto b = xfer;
        b.Flags = 0x02000022U; // inputLinear=1
        expectReject(b, "linear-input transfer must be rejected as direct target copy");
    }
    {
        auto b = xfer;
        b.Flags = 0x02000024U; // cropInputLines=1
        expectReject(b, "cropped-input transfer must be rejected as direct target copy");
    }
    {
        auto b = xfer;
        b.Flags = 0x02000028U; // textureCopy=1
        expectReject(b, "textureCopy-bit transfer must be rejected as direct target copy");
    }
    {
        auto b = xfer;
        b.Flags = 0x02001020U; // RGBA8 -> RGB8 mismatch
        expectReject(b, "format-converting transfer must be rejected as direct target copy");
    }
    {
        auto b = xfer;
        b.OutputWidth = 128U;
        expectReject(b, "mismatched shifted output width must be rejected");
    }
    {
        auto b = xfer1;
        b.InputWidth = 250U;
        b.OutputWidth = 250U;
        expectReject(b, "non-tile-aligned direct target copy width must be rejected");
    }

    // Image layout planning:
    // 1. 512x400 -> 256x200 at 3x source (1536x1200): downsampled to compact native
    //    256x200 content inside 256x256 vertically PoT-padded image.
    const RawCopyPoTPaddingPlan potDown = PlanDirectTargetCopyImageLayout(plan, 1536U, 1200U);
    Require(potDown.Enabled && potDown.ContentImageWidth == 256U && potDown.ContentImageHeight == 200U &&
                potDown.PaddedImageWidth == 256U && potDown.PaddedImageHeight == 256U &&
                potDown.PaddedTextureWidth == 256U && potDown.PaddedTextureHeight == 256U,
            "512x400 -> 256x200 downsample must pad vertically to 256x256 for zero-copy DirectBind");

    // 2. 256x256 1:1 copy at 3x source (768x768): stays 768x768 with no padding needed.
    const RawCopyPoTPaddingPlan copy1to1 = PlanDirectTargetCopyImageLayout(plan1, 768U, 768U);
    Require(!copy1to1.Enabled && copy1to1.ContentImageWidth == 768U && copy1to1.ContentImageHeight == 768U &&
                copy1to1.PaddedImageWidth == 768U && copy1to1.PaddedImageHeight == 768U,
            "1:1 PoT direct target copy must preserve scaled source resolution without padding");

    // 3. 256x200 1:1 copy at 3x source (768x600): preserves 768x600 content in 768x768 PoT image.
    PicaDisplayTransferView xfer256x200 = xfer1;
    xfer256x200.InputWidth = 256U;
    xfer256x200.InputHeight = 200U;
    xfer256x200.OutputWidth = 256U;
    xfer256x200.OutputHeight = 200U;
    DirectTargetCopyDisplayTransferPlan plan256x200{};
    Require(PlanDirectTargetCopyDisplayTransfer(xfer256x200, plan256x200, &err), err.c_str());
    const RawCopyPoTPaddingPlan copy1to1Pot = PlanDirectTargetCopyImageLayout(plan256x200, 768U, 600U);
    Require(copy1to1Pot.Enabled && copy1to1Pot.ContentImageWidth == 768U && copy1to1Pot.ContentImageHeight == 600U &&
                copy1to1Pot.PaddedImageWidth == 768U && copy1to1Pot.PaddedImageHeight == 768U &&
                copy1to1Pot.PaddedTextureWidth == 256U && copy1to1Pot.PaddedTextureHeight == 256U,
            "1:1 256x200 direct target copy must preserve 3x content inside 768x768 PoT surface");

    // 4. Non-PoT width downsample (240x400 -> 120x200): stays compact 120x200 without PoT padding.
    PicaDisplayTransferView xferNonPot = xfer;
    xferNonPot.InputWidth = 240U;
    xferNonPot.InputHeight = 400U;
    xferNonPot.OutputWidth = 120U;
    xferNonPot.OutputHeight = 200U;
    DirectTargetCopyDisplayTransferPlan planNonPot{};
    Require(PlanDirectTargetCopyDisplayTransfer(xferNonPot, planNonPot, &err), err.c_str());
    const RawCopyPoTPaddingPlan noPotDown = PlanDirectTargetCopyImageLayout(planNonPot, 720U, 1200U);
    Require(!noPotDown.Enabled && noPotDown.ContentImageWidth == 120U && noPotDown.ContentImageHeight == 200U &&
                noPotDown.PaddedImageWidth == 120U && noPotDown.PaddedImageHeight == 200U,
            "non-PoT output width must not enable vertical PoT padding");

    // 5. Consumer resolution: a 256x256 RGBA8 sampler over the 256x200 PoT-padded
    //    direct target copy must hit zero-copy DirectBind.
    CopySurfaceMeta meta{};
    meta.Identity = 9001U;
    meta.Namespace = 2U;
    meta.CompletionId = xfer.CompletionId;
    meta.AfterDrawSubmissionId = xfer.AfterDrawSubmissionId;
    meta.DestinationAddress = xfer.OutputPhysicalAddress;
    meta.SourceAddress = xfer.OutputPhysicalAddress;
    meta.SourceWidth = plan.OutputWidth;
    meta.SourceHeight = plan.OutputHeight;
    meta.SourceFormat = plan.FramebufferFormat;
    meta.ImageWidth = potDown.PaddedImageWidth;
    meta.ImageHeight = potDown.PaddedImageHeight;
    meta.ContentImageWidth = potDown.ContentImageWidth;
    meta.ContentImageHeight = potDown.ContentImageHeight;
    meta.PaddedTextureWidth = potDown.PaddedTextureWidth;
    meta.PaddedTextureHeight = potDown.PaddedTextureHeight;
    meta.DirectTargetCopy = true;
    meta.Spans.push_back(plan.OutputSpan);

    // Wave 56: PoT-padded DirectTargetCopy skips the BaseHasNonZero CPU-decode
    // fallback (off-screen padding rows are never sampled), while non-DirectTargetCopy
    // TextureCopy surfaces and non-padded surfaces still honor BaseHasNonZero.
    CopySurfaceMeta nonDirectMeta = meta;
    nonDirectMeta.DirectTargetCopy = false;
    CopySurfaceMeta unpaddedDirectMeta = meta;
    unpaddedDirectMeta.ContentImageWidth = 0U;
    unpaddedDirectMeta.ContentImageHeight = 0U;
    unpaddedDirectMeta.PaddedTextureWidth = 0U;
    unpaddedDirectMeta.PaddedTextureHeight = 0U;
    Require(ShouldSkipCopyBaseNonZeroCheck(meta) &&
                !ShouldSkipCopyBaseNonZeroCheck(nonDirectMeta) &&
                !ShouldSkipCopyBaseNonZeroCheck(unpaddedDirectMeta),
            "ShouldSkipCopyBaseNonZeroCheck must trigger only for PoT-padded DirectTargetCopy surfaces");

    const std::array<PicaTextureCopyReference, 1> refs{{{
        xfer.CompletionId,
        xfer.AfterDrawSubmissionId,
        xfer.OutputPhysicalAddress,
        plan.OutputSpan.ByteCount,
    }}};
    PicaTextureView consumer256{};
    consumer256.PhysicalAddress = xfer.OutputPhysicalAddress;
    consumer256.Width = 256U;
    consumer256.Height = 256U;
    consumer256.NativeFormat = 0U;
    consumer256.CopyReferences = refs;
    CopyConsumerResolution res{};
    Require(ResolveCopyConsumer(consumer256, 2U, 1U, [&](const ProducerKey&) { return &meta; }, res, &err) &&
                res.DirectBind && res.DirectSurfaceIdentity == 9001U &&
                res.ImageWidth == 256U && res.ImageHeight == 256U,
            "256x256 consumer over 256x200 direct target copy must take zero-copy DirectBind");

    // A 128x128 consumer over the prefix resolves without DirectBind.
    const std::array<PicaTextureCopyReference, 1> smallRefs{{{
        xfer.CompletionId,
        xfer.AfterDrawSubmissionId,
        xfer.OutputPhysicalAddress,
        128U * 128U * 4U,
    }}};
    PicaTextureView consumer128 = consumer256;
    consumer128.Width = 128U;
    consumer128.Height = 128U;
    consumer128.CopyReferences = smallRefs;
    CopyConsumerResolution res128{};
    Require(ResolveCopyConsumer(consumer128, 2U, 1U, [&](const ProducerKey&) { return &meta; }, res128, &err) &&
                !res128.DirectBind,
            "smaller 128x128 consumer over 256x200 direct target copy must not DirectBind");

    // Wave 56C: DirectTargetCopy span readback (256x200x4 = 204,800 B) and
    // exact-namespace lookup when both ns 2 (presentation) and ns 3 (reduced)
    // hold a producer for the same CompletionId.
    std::vector<uint8_t> nativeBytes(plan.OutputSpan.ByteCount, uint8_t{0U});
    for (size_t i = 0U; i < nativeBytes.size(); ++i) {
        nativeBytes[i] = static_cast<uint8_t>((i * 131U + 17U) & 0xFFU);
    }
    std::vector<uint8_t> readBack(plan.OutputSpan.ByteCount, uint8_t{0U});
    Require(ReadMaterializedCopySpanBytes(meta, nativeBytes, xfer.OutputPhysicalAddress, readBack) &&
                readBack == nativeBytes,
            "ReadMaterializedCopySpanBytes must materialize full 256x200 DirectTargetCopy span");
    struct MultiNsSurface {
        CopySurfaceMeta Meta;
    };
    std::map<ProducerKey, uint64_t> producers;
    std::map<uint64_t, MultiNsSurface> surfaces;
    CopySurfaceMeta metaNs3 = meta;
    metaNs3.Identity = 9002U;
    metaNs3.Namespace = 3U;
    surfaces[9001U] = {meta};
    surfaces[9002U] = {metaNs3};
    producers[{2U, xfer.CompletionId, xfer.AfterDrawSubmissionId}] = 9001U;
    producers[{3U, xfer.CompletionId, xfer.AfterDrawSubmissionId}] = 9002U;
    Require(!FindCopyProducerIdentity(
                 producers, surfaces,
                 ProducerKey{1U, xfer.CompletionId, xfer.AfterDrawSubmissionId})
                 .has_value(),
            "querying ns 1 when ns 2 and ns 3 both hold the producer is ambiguous");
    Require(FindCopyProducerIdentity(
                producers, surfaces,
                ProducerKey{2U, xfer.CompletionId, xfer.AfterDrawSubmissionId}) == 9001U,
            "querying presentation ns 2 directly resolves uniquely even when ns 3 also holds a copy");
}

} // namespace

int main() {
    TestConfigAndFormats();
    TestSpanWalkAndWholeRowCoverage();
    TestTargetSelection();
    TestConsumerResolutionAndScaling();
    TestRowOrientationAgainstNativeOracle();
    TestPinAndRetireRules();
    TestMaterializedSpanReadback();
    TestCopyDisplayTransferPlan();
    TestSortedCopyReferenceIdentityAndMultiSpanFastPath();
    TestPoTPaddedDirectBindAndLinearEncode();
    TestCrossNamespaceCopyConsumerFallback();
    TestDirectTargetCopyDisplayTransferAndPoTDirectBind();
    std::puts("sm3dl_pica_raw_texture_copy_tests: ok");
    return 0;
}
