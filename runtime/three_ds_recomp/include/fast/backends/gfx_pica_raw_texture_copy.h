#pragma once
// Pure planning, lookup and retirement rules for GPU-backed raw PICA
// TextureCopy operations on the OpenGL and deko3d backends. Tested on the host
// without a GL context or Switch GPU in sm3dl_pica_raw_texture_copy_tests.

#include "fast/renderer3ds/pica_native_state.h"
#include "fast/renderer3ds/pica_render_backend.h"
#include "fast/renderer3ds/pica_texture_copy_pins.h"
#include "fast/renderer3ds/pica_texture_copy_plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace Fast::PicaRawCopy {

[[nodiscard]] constexpr uint32_t ColorBytesPerPixel(uint8_t framebufferFormat) noexcept {
    return framebufferFormat == 0U ? 4U : (framebufferFormat == 1U ? 3U : 2U);
}

// GPUREG_COLORBUFFER_FORMAT (0x117 bits 16..18) uses the same 0..4 encoding as
// PICA texture formats: 0 RGBA8, 1 RGB8, 2 RGBA5551, 3 RGB565, 4 RGBA4444.
// (Only GSP DisplayTransfer / LCD formats swap 2 and 3.)
[[nodiscard]] constexpr uint8_t TextureFormatFromFramebufferFormat(uint8_t framebufferFormat) noexcept {
    return framebufferFormat <= 4U ? framebufferFormat : 0xFFU;
}

[[nodiscard]] constexpr bool FramebufferFormatMatchesTextureFormat(uint8_t framebufferFormat,
                                                                   uint8_t textureFormat) noexcept {
    return TextureFormatFromFramebufferFormat(framebufferFormat) == textureFormat;
}

[[nodiscard]] constexpr bool FramebufferFormatCarriesAlpha(uint8_t framebufferFormat) noexcept {
    return framebufferFormat == 0U || framebufferFormat == 2U || framebufferFormat == 4U;
}

[[nodiscard]] constexpr bool TextureFormatCarriesAlpha(uint8_t textureFormat) noexcept {
    return textureFormat == 0U || textureFormat == 2U || textureFormat == 4U;
}

[[nodiscard]] constexpr std::optional<uint64_t> TextureBaseLevelBytes(uint8_t textureFormat, uint32_t width,
                                                                      uint32_t height) noexcept {
    if (width == 0U || height == 0U || width % 8U != 0U || height % 8U != 0U || textureFormat > 4U) {
        return std::nullopt;
    }
    const uint64_t bpp = textureFormat == 0U ? 4U : (textureFormat == 1U ? 3U : 2U);
    return uint64_t{width} * height * bpp;
}

// Config-file parser for sdmc:/switch/sm3dl/config/gpu_raw_copies: an empty
// file or any first non-space character other than '0' enables the option.
[[nodiscard]] constexpr bool ParseGpuRawCopiesConfig(std::string_view text) noexcept {
    for (const char ch : text) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            continue;
        }
        return ch != '0';
    }
    return true;
}

inline bool WalkRawCopySpans(const Renderer3ds::PicaDisplayTransferView& transfer,
                             std::vector<Renderer3ds::PicaRawCopySpan>& spans, uint64_t& inputEnd,
                             uint64_t& outputEnd, std::string* error = nullptr) {
    spans.clear();
    inputEnd = 0U;
    outputEnd = 0U;
    const auto fail = [&](const char* message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    if (transfer.TextureCopyBytes == 0U) {
        return fail("raw PICA copy has zero byte count");
    }
    if (transfer.Present) {
        return fail("raw PICA copy cannot present a scanout");
    }
    if (transfer.CompletionId == 0U) {
        return fail("raw PICA copy has no completion identity");
    }
    if (transfer.InputPhysicalAddress == 0U || transfer.OutputPhysicalAddress == 0U) {
        return fail("raw PICA copy has a null physical address");
    }
    const uint32_t size = transfer.TextureCopyBytes & ~15U;
    const uint32_t inputGap = uint32_t{transfer.InputHeight} * 16U;
    const uint32_t outputGap = uint32_t{transfer.OutputHeight} * 16U;
    const uint32_t inputWidth = inputGap == 0U ? size : uint32_t{transfer.InputWidth} * 16U;
    const uint32_t outputWidth = outputGap == 0U ? size : uint32_t{transfer.OutputWidth} * 16U;
    if (size == 0U || inputWidth == 0U || outputWidth == 0U) {
        return fail("raw PICA copy has zero size or strided width");
    }
    inputEnd = uint64_t{transfer.InputPhysicalAddress} + size + uint64_t{(size - 1U) / inputWidth} * inputGap;
    outputEnd = uint64_t{transfer.OutputPhysicalAddress} + size + uint64_t{(size - 1U) / outputWidth} * outputGap;
    if (inputEnd > (uint64_t{1} << 32U) || outputEnd > (uint64_t{1} << 32U)) {
        return fail("raw PICA copy wraps physical addresses");
    }
    uint64_t input = transfer.InputPhysicalAddress;
    uint64_t output = transfer.OutputPhysicalAddress;
    uint32_t left = size;
    uint32_t inputLeft = inputWidth;
    uint32_t outputLeft = outputWidth;
    while (left != 0U) {
        const uint32_t count = std::min({left, inputLeft, outputLeft});
        spans.push_back({static_cast<uint32_t>(input), static_cast<uint32_t>(output), count});
        left -= count;
        inputLeft -= count;
        outputLeft -= count;
        input += count;
        output += count;
        if (inputLeft == 0U) {
            input += inputGap;
            inputLeft = inputWidth;
        }
        if (outputLeft == 0U) {
            output += outputGap;
            outputLeft = outputWidth;
        }
    }
    return !spans.empty();
}

// On a 3DS tiled colour target (8x8 Morton tiles), each 8x8 tile occupies
// 64 * bpp contiguous bytes. Any coalesced span aligned to whole 8x8 tiles
// (including sub-row rectangles out of wider power-of-two padded targets)
// maps cleanly onto tiled blit regions via BuildPicaTiledTextureCopyRegions.
[[nodiscard]] inline bool CoversWholeSourceTiles(std::span<const Renderer3ds::PicaRawCopySpan> spans,
                                                 uint32_t sourceAddress, uint32_t sourceWidth, uint32_t sourceHeight,
                                                 uint8_t sourceColorFormat) noexcept {
    if (spans.empty() || sourceWidth == 0U || sourceHeight == 0U || sourceWidth % 8U != 0U ||
        sourceHeight % 8U != 0U || sourceColorFormat > 4U) {
        return false;
    }
    const uint64_t bpp = ColorBytesPerPixel(sourceColorFormat);
    const uint64_t tileBytes = uint64_t{64U} * bpp;
    const uint64_t sourceEnd = uint64_t{sourceAddress} + uint64_t{sourceWidth} * sourceHeight * bpp;
    if (tileBytes == 0U || sourceEnd > (uint64_t{1} << 32U)) {
        return false;
    }
    uint64_t runStart = spans.front().SourceAddress;
    uint64_t runEnd = runStart;
    for (const auto& span : spans) {
        if (span.ByteCount == 0U || span.SourceAddress < sourceAddress) {
            return false;
        }
        const uint64_t spanStart = span.SourceAddress;
        const uint64_t spanEnd = spanStart + span.ByteCount;
        if (spanEnd > sourceEnd || spanStart < runEnd) {
            return false;
        }
        if (spanStart == runEnd) {
            runEnd = spanEnd;
            continue;
        }
        if ((runStart - sourceAddress) % tileBytes != 0U || (runEnd - runStart) % tileBytes != 0U) {
            return false;
        }
        runStart = spanStart;
        runEnd = spanEnd;
    }
    return runEnd > runStart && (runStart - sourceAddress) % tileBytes == 0U &&
           (runEnd - runStart) % tileBytes == 0U;
}

// On a 3DS tiled colour target (8x8 Morton tiles), 8 native rows across the
// target's full width form one contiguous tile-row of Width * 8 * bpp bytes.
// Adjacent source spans are coalesced first so a strided destination
// (for example 240-wide rows written into a 256-wide texture with a 2-tile
// output gap per strip) still counts as covering whole source rows.
[[nodiscard]] inline bool CoversWholeSourceRows(std::span<const Renderer3ds::PicaRawCopySpan> spans,
                                                uint32_t sourceAddress, uint32_t sourceWidth, uint32_t sourceHeight,
                                                uint8_t sourceColorFormat) noexcept {
    if (spans.empty() || sourceWidth == 0U || sourceHeight == 0U || sourceWidth % 8U != 0U ||
        sourceHeight % 8U != 0U || sourceColorFormat > 4U) {
        return false;
    }
    const uint64_t bpp = ColorBytesPerPixel(sourceColorFormat);
    const uint64_t tileRowBytes = uint64_t{sourceWidth} * 8U * bpp;
    const uint64_t sourceEnd = uint64_t{sourceAddress} + uint64_t{sourceWidth} * sourceHeight * bpp;
    if (tileRowBytes == 0U || sourceEnd > (uint64_t{1} << 32U)) {
        return false;
    }
    uint64_t runStart = spans.front().SourceAddress;
    uint64_t runEnd = runStart;
    for (const auto& span : spans) {
        if (span.ByteCount == 0U || span.SourceAddress < sourceAddress) {
            return false;
        }
        const uint64_t spanStart = span.SourceAddress;
        const uint64_t spanEnd = spanStart + span.ByteCount;
        if (spanEnd > sourceEnd || spanStart < runEnd) {
            return false;
        }
        if (spanStart == runEnd) {
            runEnd = spanEnd;
            continue;
        }
        if ((runStart - sourceAddress) % tileRowBytes != 0U || (runEnd - runStart) % tileRowBytes != 0U) {
            return false;
        }
        runStart = spanStart;
        runEnd = spanEnd;
    }
    return runEnd > runStart && (runStart - sourceAddress) % tileRowBytes == 0U &&
           (runEnd - runStart) % tileRowBytes == 0U;
}

struct TargetCandidate {
    size_t Index = 0;
    uint64_t Namespace = 0;
    uint32_t ColorAddress = 0;
    uint16_t Width = 0;
    uint16_t Height = 0;
    uint8_t ColorFormat = 0;
    uint64_t Version = 0;
};

struct DestinationTargetUpdate {
    size_t TargetIndex = 0;
    std::vector<Renderer3ds::PicaTextureCopyRegion> Regions;
    bool CoversWholeTarget = false;
};

struct RawCopyPlan {
    size_t SourceTargetIndex = 0;
    std::vector<Renderer3ds::PicaRawCopySpan> Spans;
    uint64_t InputEnd = 0;
    uint64_t OutputEnd = 0;
    std::vector<DestinationTargetUpdate> DestinationUpdates;
    std::vector<size_t> RetiredTargetIndices;
};

inline bool PlanRawTextureCopy(const Renderer3ds::PicaDisplayTransferView& transfer,
                               std::span<const TargetCandidate> targets, bool allowCrossNamespaceFallback,
                               RawCopyPlan& out, std::string* error = nullptr) {
    out = {};
    const auto fail = [&](const char* message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    if (!WalkRawCopySpans(transfer, out.Spans, out.InputEnd, out.OutputEnd, error)) {
        return false;
    }

    const auto sameColourBuffer = [](const TargetCandidate& a, const TargetCandidate& b) {
        return a.ColorAddress == b.ColorAddress && a.Width == b.Width && a.Height == b.Height &&
               a.ColorFormat == b.ColorFormat;
    };
    const auto pickFromNamespace = [&](bool matchingNamespace, const TargetCandidate*& chosen, bool& ambiguous) {
        chosen = nullptr;
        ambiguous = false;
        for (const auto& candidate : targets) {
            const bool inNamespace = candidate.Namespace == transfer.RenderTargetNamespace;
            if (inNamespace != matchingNamespace) {
                continue;
            }
            if (candidate.Width == 0U || candidate.Height == 0U || candidate.ColorFormat > 4U) {
                continue;
            }
            const uint64_t bpp = ColorBytesPerPixel(candidate.ColorFormat);
            const uint64_t end = uint64_t{candidate.ColorAddress} + uint64_t{candidate.Width} * candidate.Height * bpp;
            if (transfer.InputPhysicalAddress < candidate.ColorAddress || out.InputEnd > end) {
                continue;
            }
            if (chosen == nullptr) {
                chosen = &candidate;
                continue;
            }
            if (!sameColourBuffer(*chosen, candidate)) {
                ambiguous = true;
                return;
            }
            if (candidate.Version > chosen->Version) {
                chosen = &candidate;
            }
        }
    };

    const TargetCandidate* source = nullptr;
    bool ambiguous = false;
    pickFromNamespace(true, source, ambiguous);
    if (!ambiguous && source == nullptr && allowCrossNamespaceFallback) {
        pickFromNamespace(false, source, ambiguous);
    }
    if (ambiguous) {
        return fail("raw PICA copy source ownership is ambiguous");
    }
    if (source == nullptr) {
        return fail("raw PICA copy has no coherent GPU source");
    }

    if (!CoversWholeSourceTiles(out.Spans, source->ColorAddress, source->Width, source->Height, source->ColorFormat)) {
        return fail("raw PICA copy does not cover whole 8x8 tiles of its source target");
    }

    const Renderer3ds::PicaTiledCopySurface sourceSurface{
        source->ColorAddress, source->Width, source->Height,
        ColorBytesPerPixel(source->ColorFormat), source->ColorFormat};
    for (const auto& candidate : targets) {
        if (candidate.Namespace != transfer.RenderTargetNamespace || candidate.Width == 0U ||
            candidate.Height == 0U || candidate.ColorFormat > 4U) {
            continue;
        }
        const uint64_t bpp = ColorBytesPerPixel(candidate.ColorFormat);
        const uint64_t end = uint64_t{candidate.ColorAddress} + uint64_t{candidate.Width} * candidate.Height * bpp;
        if (candidate.ColorAddress >= out.OutputEnd || end <= transfer.OutputPhysicalAddress) {
            continue;
        }
        bool updatedInPlace = false;
        if (candidate.ColorFormat == source->ColorFormat &&
            transfer.OutputPhysicalAddress >= candidate.ColorAddress &&
            out.OutputEnd <= end) {
            const Renderer3ds::PicaTiledCopySurface destinationSurface{
                candidate.ColorAddress, candidate.Width, candidate.Height,
                static_cast<uint32_t>(bpp), candidate.ColorFormat};
            std::vector<Renderer3ds::PicaTextureCopyRegion> regions;
            std::string regionError;
            if (Renderer3ds::BuildPicaTiledTextureCopyRegions(
                    out.Spans, sourceSurface, destinationSurface, regions, &regionError) &&
                !regions.empty()) {
                uint64_t coveredTexels = 0U;
                for (const auto& region : regions) {
                    coveredTexels += uint64_t{region.Width} * region.Height;
                }
                out.DestinationUpdates.push_back({
                    candidate.Index,
                    std::move(regions),
                    coveredTexels >= uint64_t{candidate.Width} * candidate.Height,
                });
                updatedInPlace = true;
            }
        }
        if (!updatedInPlace) {
            out.RetiredTargetIndices.push_back(candidate.Index);
        }
    }

    out.SourceTargetIndex = source->Index;
    if (error != nullptr) {
        error->clear();
    }
    return true;
}

// GSP DisplayTransfer formats swap 2 and 3 against GPUREG_COLORBUFFER_FORMAT.
[[nodiscard]] constexpr uint8_t FramebufferFormatFromTransferFormat(uint8_t transferFormat) noexcept {
    return transferFormat == 2U ? 3U : (transferFormat == 3U ? 2U : transferFormat);
}

// A tiled -> tiled display transfer whose source bytes are owned by copy
// producers (PicaDisplayTransferView::InputCopyReferences): the sampled view
// the copy-consumer resolver derives the source picture from, and the output
// copy surface (an optional 2x1 / 2x2 box downscale, run as a linear 2:1 GPU
// blit). The output surface describes itself: its tiled source is the
// transfer's output range, so consumers map onto it 1:1.
struct CopyDisplayTransferPlan {
    Renderer3ds::PicaTextureView Source;
    uint8_t FramebufferFormat = 0;
    uint32_t HorizontalShift = 0;
    uint32_t VerticalShift = 0;
    uint16_t OutputWidth = 0;
    uint16_t OutputHeight = 0;
    Renderer3ds::PicaRawCopySpan OutputSpan;
    bool Linear = false;
    bool InputLinear = false;
    bool OutputLinear = false;
};

inline bool PlanCopyDisplayTransfer(const Renderer3ds::PicaDisplayTransferView& transfer,
                                    CopyDisplayTransferPlan& out, std::string* error = nullptr) {
    out = {};
    const auto fail = [&](const char* message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    if (transfer.InputCopyReferences.empty()) {
        return fail("display transfer carries no input copy references");
    }
    const uint32_t flags = transfer.Flags;
    const bool flipVertically = (flags & 1U) != 0U;
    const bool inputLinear = (flags & 2U) != 0U;
    const bool cropInputLines = (flags & 4U) != 0U;
    const bool textureCopy = (flags & 8U) != 0U;
    const bool dontSwizzle = (flags & 0x20U) != 0U;
    const uint32_t inputFormat = (flags >> 8U) & 7U;
    const uint32_t outputFormat = (flags >> 12U) & 7U;
    const uint32_t scaling = (flags >> 24U) & 3U;
    const bool tiledToTiled = !inputLinear && dontSwizzle;
    const bool blockToLinear = !inputLinear && !dontSwizzle;
    const bool linearToBlock = inputLinear && !dontSwizzle && scaling == 0U;
    if (flipVertically || cropInputLines || textureCopy ||
        !(tiledToTiled || blockToLinear || linearToBlock) ||
        scaling > 2U || inputFormat > 4U || inputFormat != outputFormat) {
        return fail("only unflipped same-format tiled/B2L/L2B transfers run from copy producers");
    }
    out.HorizontalShift = scaling != 0U ? 1U : 0U;
    out.VerticalShift = scaling == 2U ? 1U : 0U;
    const uint32_t inputWidth = transfer.InputWidth;
    const uint32_t inputHeight = transfer.InputHeight;
    const uint32_t outputWidth = inputWidth >> out.HorizontalShift;
    const uint32_t outputHeight = inputHeight >> out.VerticalShift;
    if (inputWidth == 0U || inputHeight == 0U || (inputWidth & 7U) != 0U || (inputHeight & 7U) != 0U ||
        outputWidth == 0U || outputHeight == 0U || (outputWidth & 7U) != 0U || (outputHeight & 7U) != 0U) {
        return fail("copy display transfer extent is not tile aligned");
    }
    out.FramebufferFormat = FramebufferFormatFromTransferFormat(static_cast<uint8_t>(inputFormat));
    out.Source.Width = static_cast<uint16_t>(inputWidth);
    out.Source.Height = static_cast<uint16_t>(inputHeight);
    out.Source.NativeFormat = TextureFormatFromFramebufferFormat(out.FramebufferFormat);
    out.Source.PhysicalAddress = transfer.InputPhysicalAddress;
    out.Source.CopyReferences = transfer.InputCopyReferences;
    out.OutputWidth = static_cast<uint16_t>(outputWidth);
    out.OutputHeight = static_cast<uint16_t>(outputHeight);
    out.OutputSpan = {transfer.OutputPhysicalAddress, transfer.OutputPhysicalAddress,
                      outputWidth * outputHeight * ColorBytesPerPixel(out.FramebufferFormat)};
    out.Linear = scaling != 0U;
    out.InputLinear = inputLinear;
    out.OutputLinear = blockToLinear;
    if (error != nullptr) {
        error->clear();
    }
    return true;
}

// A tiled -> tiled display transfer (dontSwizzle=1, optional 2x1 / 2x2 box
// downscale) whose source is a live GPU color render target rather than a
// previous TextureCopy producer. The backend blits/downsamples directly from
// the live render target into a CopySurface registered at OutputPhysicalAddress.
struct DirectTargetCopyDisplayTransferPlan {
    uint8_t FramebufferFormat = 0;
    uint32_t HorizontalShift = 0;
    uint32_t VerticalShift = 0;
    uint16_t InputWidth = 0;
    uint16_t InputHeight = 0;
    uint16_t OutputWidth = 0;
    uint16_t OutputHeight = 0;
    Renderer3ds::PicaRawCopySpan OutputSpan;
    bool FlipVertically = false;
    bool Linear = false;
};

inline bool PlanDirectTargetCopyDisplayTransfer(const Renderer3ds::PicaDisplayTransferView& transfer,
                                                DirectTargetCopyDisplayTransferPlan& out,
                                                std::string* error = nullptr) {
    out = {};
    const auto fail = [&](const char* message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    if (!transfer.DirectTargetCopy) {
        return fail("display transfer is not marked as a direct target copy");
    }
    if (transfer.TextureCopyBytes != 0U || !transfer.InputCopyReferences.empty()) {
        return fail("direct target copy conflicts with raw/chained copy fields");
    }
    if (transfer.CompletionId == 0U || transfer.InputPhysicalAddress == 0U ||
        transfer.OutputPhysicalAddress == 0U || transfer.InputLineOffset != 0U) {
        return fail("direct target copy transfer is incomplete");
    }
    const uint32_t flags = transfer.Flags;
    const bool flipVertically = (flags & 1U) != 0U;
    const bool inputLinear = (flags & 2U) != 0U;
    const bool cropInputLines = (flags & 4U) != 0U;
    const bool textureCopy = (flags & 8U) != 0U;
    const bool dontSwizzle = (flags & 0x20U) != 0U;
    const uint32_t inputFormat = (flags >> 8U) & 7U;
    const uint32_t outputFormat = (flags >> 12U) & 7U;
    const uint32_t scaling = (flags >> 24U) & 3U;
    if (inputLinear || !dontSwizzle || cropInputLines || textureCopy ||
        scaling > 2U || inputFormat > 4U || inputFormat != outputFormat) {
        return fail("only same-format tiled-to-tiled transfers run as direct target copies");
    }
    out.HorizontalShift = scaling != 0U ? 1U : 0U;
    out.VerticalShift = scaling == 2U ? 1U : 0U;
    const uint32_t inputWidth = transfer.InputWidth;
    const uint32_t inputHeight = transfer.InputHeight;
    const uint32_t expectedOutW = inputWidth >> out.HorizontalShift;
    const uint32_t expectedOutH = inputHeight >> out.VerticalShift;
    if (inputWidth == 0U || inputHeight == 0U || (inputWidth & 7U) != 0U || (inputHeight & 7U) != 0U ||
        expectedOutW == 0U || expectedOutH == 0U || (expectedOutW & 7U) != 0U || (expectedOutH & 7U) != 0U ||
        transfer.OutputWidth != expectedOutW || transfer.OutputHeight != expectedOutH) {
        return fail("direct target copy display transfer extent is not tile aligned");
    }
    out.FramebufferFormat = FramebufferFormatFromTransferFormat(static_cast<uint8_t>(inputFormat));
    out.InputWidth = static_cast<uint16_t>(inputWidth);
    out.InputHeight = static_cast<uint16_t>(inputHeight);
    out.OutputWidth = static_cast<uint16_t>(expectedOutW);
    out.OutputHeight = static_cast<uint16_t>(expectedOutH);
    out.OutputSpan = {transfer.OutputPhysicalAddress, transfer.OutputPhysicalAddress,
                      expectedOutW * expectedOutH * ColorBytesPerPixel(out.FramebufferFormat)};
    out.FlipVertically = flipVertically;
    out.Linear = scaling != 0U;
    if (error != nullptr) {
        error->clear();
    }
    return true;
}

struct RawCopyPoTPaddingPlan {
    bool Enabled = false;
    uint16_t PaddedTextureWidth = 0;
    uint16_t PaddedTextureHeight = 0;
    uint32_t PaddedImageWidth = 0;
    uint32_t PaddedImageHeight = 0;
    uint32_t ContentImageWidth = 0;
    uint32_t ContentImageHeight = 0;
};

[[nodiscard]] constexpr bool IsPicaCopyPowerOfTwo(uint32_t v) noexcept {
    return v != 0U && (v & (v - 1U)) == 0U;
}

[[nodiscard]] constexpr uint32_t NextPicaCopyPowerOfTwo(uint32_t v) noexcept {
    if (v <= 8U) return 8U;
    uint32_t p = 8U;
    while (p < v && p < 1024U) {
        p <<= 1U;
    }
    return p;
}

// Plans the GPU copy-surface dimensions and optional vertical PoT padding for a
// DirectTargetCopyDisplayTransferPlan (e.g. a 256x200 downsample stored inside
// a 256x256 PICA texture, letting consumers take DirectBind with zero derived
// allocation or extra barrier). Downsamples cap at native output dimensions to
// keep bloom/glare pyramids lightweight on mobile GPUs; 1:1 copies preserve
// scaled source resolution.
[[nodiscard]] inline RawCopyPoTPaddingPlan PlanDirectTargetCopyImageLayout(
    const DirectTargetCopyDisplayTransferPlan& plan,
    uint32_t sourceContentImageWidth, uint32_t sourceContentImageHeight) noexcept {
    RawCopyPoTPaddingPlan out{};
    if (plan.OutputWidth == 0U || plan.OutputHeight == 0U ||
        sourceContentImageWidth == 0U || sourceContentImageHeight == 0U) {
        return out;
    }
    const bool isDownsample = (plan.HorizontalShift > 0U || plan.VerticalShift > 0U);
    const uint32_t scaledW = std::max<uint32_t>(1U, sourceContentImageWidth >> plan.HorizontalShift);
    const uint32_t scaledH = std::max<uint32_t>(1U, sourceContentImageHeight >> plan.VerticalShift);
    const uint32_t contentW = isDownsample ? std::min<uint32_t>(scaledW, plan.OutputWidth) : scaledW;
    const uint32_t contentH = isDownsample ? std::min<uint32_t>(scaledH, plan.OutputHeight) : scaledH;
    out.ContentImageWidth = contentW;
    out.ContentImageHeight = contentH;
    out.PaddedImageWidth = contentW;
    out.PaddedImageHeight = contentH;
    if (IsPicaCopyPowerOfTwo(plan.OutputWidth) && !IsPicaCopyPowerOfTwo(plan.OutputHeight)) {
        const uint32_t paddedH = NextPicaCopyPowerOfTwo(plan.OutputHeight);
        if (paddedH > plan.OutputHeight && paddedH <= 1024U && IsPicaCopyPowerOfTwo(paddedH)) {
            const uint64_t paddedImgH =
                (uint64_t{paddedH} * contentH + plan.OutputHeight - 1U) / plan.OutputHeight;
            if (paddedImgH >= contentH && paddedImgH <= 4096U) {
                out.Enabled = true;
                out.PaddedTextureWidth = plan.OutputWidth;
                out.PaddedTextureHeight = static_cast<uint16_t>(paddedH);
                out.PaddedImageWidth = contentW;
                out.PaddedImageHeight = static_cast<uint32_t>(paddedImgH);
            }
        }
    }
    return out;
}

// Plans zero-copy PoT-padded capture directly into PicaCopySurface when a full
// render target (e.g. 240x400) is copied into a larger power-of-two PICA
// texture layout (e.g. 256x512 via strided TextureCopy, or 256x400 -> 256x512).
// Capturing and edge-padding once at CaptureRawCopy time lets consumers take
// DirectBind with zero derived-image allocation, zero re-blit, and zero extra
// DkBarrier_Full, while staying 100% shader-ABI and wrap-mode compatible.
[[nodiscard]] inline RawCopyPoTPaddingPlan PlanRawCopyPoTPadding(
    const Renderer3ds::PicaDisplayTransferView& transfer,
    uint32_t sourceAddress, uint16_t sourceWidth, uint16_t sourceHeight, uint8_t sourceFormat,
    uint32_t contentImageWidth, uint32_t contentImageHeight,
    bool hasDestinationUpdates) noexcept {
    RawCopyPoTPaddingPlan plan{};
    if (hasDestinationUpdates || sourceWidth == 0U || sourceHeight == 0U ||
        contentImageWidth == 0U || contentImageHeight == 0U ||
        sourceFormat > 4U || (sourceWidth & 7U) != 0U || (sourceHeight & 7U) != 0U) {
        return plan;
    }
    const uint64_t bpp = ColorBytesPerPixel(sourceFormat);
    const uint64_t fullSourceBytes = uint64_t{sourceWidth} * sourceHeight * bpp;
    if (transfer.InputPhysicalAddress != sourceAddress ||
        transfer.TextureCopyBytes != fullSourceBytes ||
        transfer.InputHeight != 0U) {
        return plan;
    }
    const uint64_t tileRowBytes = uint64_t{sourceWidth} * 8U * bpp;
    uint32_t paddedW = 0U;
    uint32_t paddedH = 0U;
    if (transfer.OutputHeight != 0U) {
        const uint64_t stripBytes = uint64_t{transfer.OutputWidth} * 16U;
        const uint64_t gapBytes = uint64_t{transfer.OutputHeight} * 16U;
        if (stripBytes != tileRowBytes || (gapBytes % (8U * bpp)) != 0U) {
            return plan;
        }
        const uint64_t stridePx = uint64_t{sourceWidth} + gapBytes / (8U * bpp);
        if (stridePx <= sourceWidth || stridePx > 1024U || !IsPicaCopyPowerOfTwo(static_cast<uint32_t>(stridePx))) {
            return plan;
        }
        paddedW = static_cast<uint32_t>(stridePx);
        paddedH = NextPicaCopyPowerOfTwo(sourceHeight);
    } else if (IsPicaCopyPowerOfTwo(sourceWidth) && !IsPicaCopyPowerOfTwo(sourceHeight)) {
        paddedW = sourceWidth;
        paddedH = NextPicaCopyPowerOfTwo(sourceHeight);
    } else {
        return plan;
    }
    if ((paddedW == sourceWidth && paddedH == sourceHeight) ||
        paddedW > 1024U || paddedH > 1024U || !IsPicaCopyPowerOfTwo(paddedH)) {
        return plan;
    }
    const uint64_t scaledW = (uint64_t{paddedW} * contentImageWidth + sourceWidth - 1U) / sourceWidth;
    const uint64_t scaledH = (uint64_t{paddedH} * contentImageHeight + sourceHeight - 1U) / sourceHeight;
    if (scaledW < contentImageWidth || scaledH < contentImageHeight ||
        scaledW > 4096U || scaledH > 4096U) {
        return plan;
    }
    plan.Enabled = true;
    plan.PaddedTextureWidth = static_cast<uint16_t>(paddedW);
    plan.PaddedTextureHeight = static_cast<uint16_t>(paddedH);
    plan.PaddedImageWidth = static_cast<uint32_t>(scaledW);
    plan.PaddedImageHeight = static_cast<uint32_t>(scaledH);
    plan.ContentImageWidth = contentImageWidth;
    plan.ContentImageHeight = contentImageHeight;
    return plan;
}

struct ProducerKey {
    uint64_t Namespace = 0;
    uint64_t CompletionId = 0;
    uint64_t AfterDrawSubmissionId = 0;

    bool operator<(const ProducerKey& other) const noexcept {
        return std::tie(Namespace, CompletionId, AfterDrawSubmissionId) <
               std::tie(other.Namespace, other.CompletionId, other.AfterDrawSubmissionId);
    }
    bool operator==(const ProducerKey&) const = default;
};

struct CopySurfaceMeta {
    uint64_t Identity = 0;
    uint64_t Namespace = 0;
    uint64_t CompletionId = 0;
    uint64_t AfterDrawSubmissionId = 0;
    uint32_t DestinationAddress = 0;
    uint32_t SourceAddress = 0;
    uint16_t SourceWidth = 0;
    uint16_t SourceHeight = 0;
    uint8_t SourceFormat = 0;
    uint32_t ImageWidth = 0;
    uint32_t ImageHeight = 0;
    // When non-zero, this surface was captured directly into a PoT-padded
    // image (ImageWidth x ImageHeight) covering PaddedTextureWidth x
    // PaddedTextureHeight native texels, with the active source content in
    // [0..ContentImageWidth) x [0..ContentImageHeight).
    uint32_t ContentImageWidth = 0;
    uint32_t ContentImageHeight = 0;
    uint16_t PaddedTextureWidth = 0;
    uint16_t PaddedTextureHeight = 0;
    uint64_t CapturedFrame = 0;
    uint64_t LastUsedFrame = 0;
    // The source held a 3D scene that the 3D-only post pass had not run on
    // yet when this copy was taken (its target saw 3D draws and no post pass;
    // or, for a copy of a copy, its source surface was such a copy).
    bool Unprocessed3d = false;
    // True when produced by a Block-to-Linear DisplayTransfer so lazy CPU
    // readback encodes linear row-major pixels instead of 8x8 Morton tiles.
    bool OutputLinear = false;
    // True when produced by a full-target tiled-to-tiled DirectTargetCopy
    // DisplayTransfer whose trailing PoT padding rows are unreachable screen
    // padding already edge-clamped/cleared at capture time.
    bool DirectTargetCopy = false;
    std::vector<Renderer3ds::PicaRawCopySpan> Spans;

    [[nodiscard]] constexpr uint32_t EffectiveContentImageWidth() const noexcept {
        return ContentImageWidth != 0U ? ContentImageWidth : ImageWidth;
    }
    [[nodiscard]] constexpr uint32_t EffectiveContentImageHeight() const noexcept {
        return ContentImageHeight != 0U ? ContentImageHeight : ImageHeight;
    }
};

// Full-target DirectTargetCopy surfaces padded to a power-of-two height only
// pad unreachable out-of-frame rows already edge-clamped and cleared on the GPU;
// skipping the CPU NativeBytes non-zero check avoids per-frame derived-copy
// CPU decodes when stale VRAM bytes live past the active framebuffer height.
[[nodiscard]] constexpr bool ShouldSkipCopyBaseNonZeroCheck(const CopySurfaceMeta& meta) noexcept {
    return meta.DirectTargetCopy && meta.PaddedTextureWidth != 0U && meta.PaddedTextureHeight != 0U;
}

// Prefers the producer captured in key.Namespace; falls back to a unique
// capture of the same (CompletionId, AfterDrawSubmissionId) in another
// namespace when a superseded 30 fps frame ran DependencyFlush in namespace 1
// without replaying in the visual namespace (or vice versa under
// skipNativeReplay). Ambiguous matches across multiple other namespaces fail
// closed (std::nullopt).
template <typename ProducerMap, typename SurfaceMap>
[[nodiscard]] inline std::optional<uint64_t> FindCopyProducerIdentity(const ProducerMap& producers,
                                                                      const SurfaceMap& surfaces,
                                                                      const ProducerKey& key) {
    if (const auto exact = producers.find(key); exact != producers.end()) {
        if (surfaces.find(exact->second) != surfaces.end()) {
            return exact->second;
        }
    }
    std::optional<uint64_t> fallback;
    for (const auto& [candidateKey, identity] : producers) {
        if (candidateKey.CompletionId == key.CompletionId &&
            candidateKey.AfterDrawSubmissionId == key.AfterDrawSubmissionId &&
            surfaces.find(identity) != surfaces.end()) {
            if (fallback.has_value() && *fallback != identity) {
                return std::nullopt;
            }
            fallback = identity;
        }
    }
    return fallback;
}

template <typename ProducerMap, typename SurfaceMap>
[[nodiscard]] inline const CopySurfaceMeta* FindCopyProducerSurface(const ProducerMap& producers,
                                                                    const SurfaceMap& surfaces,
                                                                    const ProducerKey& key) {
    const auto identity = FindCopyProducerIdentity(producers, surfaces, key);
    if (!identity.has_value()) {
        return nullptr;
    }
    const auto surface = surfaces.find(*identity);
    return surface != surfaces.end() ? &surface->second.Meta : nullptr;
}

// Copies destination physical bytes from a materialized native-tiled copy
// surface buffer across its recorded raw-copy destination spans.
[[nodiscard]] inline bool ReadMaterializedCopySpanBytes(const CopySurfaceMeta& meta,
                                                        std::span<const uint8_t> materializedNativeBytes,
                                                        uint32_t physicalAddress,
                                                        std::span<uint8_t> destination) noexcept {
    size_t done = 0U;
    while (done < destination.size()) {
        const uint64_t current = uint64_t{physicalAddress} + done;
        const auto span = std::find_if(meta.Spans.begin(), meta.Spans.end(), [&](const auto& item) {
            return current >= item.DestinationAddress &&
                   current < uint64_t{item.DestinationAddress} + item.ByteCount;
        });
        if (span == meta.Spans.end()) {
            return false;
        }
        const size_t count = std::min(destination.size() - done,
                                      static_cast<size_t>(uint64_t{span->DestinationAddress} + span->ByteCount - current));
        if (span->SourceAddress < meta.SourceAddress) {
            return false;
        }
        const uint64_t offset =
            uint64_t{span->SourceAddress} - meta.SourceAddress + (current - span->DestinationAddress);
        if (offset + count > materializedNativeBytes.size()) {
            return false;
        }
        std::memcpy(destination.data() + done, materializedNativeBytes.data() + offset, count);
        done += count;
    }
    return true;
}

[[nodiscard]] inline uint64_t ComputeCopyReferenceIdentity(const Renderer3ds::PicaTextureView& texture,
                                                           uint64_t renderTargetNamespace) {
    uint64_t hash = 1469598103934665603ULL;
    const auto mix = [&hash](uint64_t value) {
        for (uint32_t byte = 0U; byte < 8U; ++byte) {
            hash ^= (value >> (byte * 8U)) & 0xFFULL;
            hash *= 1099511628211ULL;
        }
    };
    mix(renderTargetNamespace);
    mix(texture.PhysicalAddress);
    mix(texture.Width);
    mix(texture.Height);
    mix(texture.NativeFormat);
    bool alreadySorted = true;
    for (size_t i = 1U; i < texture.CopyReferences.size(); ++i) {
        const auto& prev = texture.CopyReferences[i - 1U];
        const auto& cur = texture.CopyReferences[i];
        if (std::tie(cur.CompletionId, cur.AfterDrawSubmissionId, cur.PhysicalAddress, cur.ByteCount) <
            std::tie(prev.CompletionId, prev.AfterDrawSubmissionId, prev.PhysicalAddress, prev.ByteCount)) {
            alreadySorted = false;
            break;
        }
    }
    if (alreadySorted) {
        for (const auto& reference : texture.CopyReferences) {
            mix(reference.CompletionId);
            mix(reference.AfterDrawSubmissionId);
            mix(reference.PhysicalAddress);
            mix(reference.ByteCount);
        }
    } else {
        std::vector<std::array<uint64_t, 4>> entries;
        entries.reserve(texture.CopyReferences.size());
        for (const auto& reference : texture.CopyReferences) {
            entries.push_back({reference.CompletionId, reference.AfterDrawSubmissionId, reference.PhysicalAddress,
                               reference.ByteCount});
        }
        std::sort(entries.begin(), entries.end());
        for (const auto& entry : entries) {
            for (const uint64_t value : entry) {
                mix(value);
            }
        }
    }
    return hash == 0U ? 1U : hash;
}

struct CopyRegionGroup {
    uint64_t SurfaceIdentity = 0;
    std::vector<Renderer3ds::PicaTextureCopyRegion> Regions;
};

struct CopyConsumerResolution {
    // True when the texture's whole layout comes 1:1 from one copy surface at
    // the same native dimensions, so the backend can bind that surface without
    // allocating a derived image.
    bool DirectBind = false;
    uint64_t DirectSurfaceIdentity = 0;
    uint64_t ReferenceIdentity = 0;
    uint32_t ImageWidth = 0;
    uint32_t ImageHeight = 0;
    bool CoversDeclaredLayout = false;
    std::vector<CopyRegionGroup> Groups;
};

// True when any copy surface a resolved consumer reads holds an unprocessed
// 3D scene (CopySurfaceMeta::Unprocessed3d). surfaces maps a surface identity
// to an object with a CopySurfaceMeta member Meta; missing surfaces count as
// processed.
template <typename SurfaceMap>
[[nodiscard]] inline bool CopyResolutionCarriesUnprocessed3d(const CopyConsumerResolution& resolution,
                                                             const SurfaceMap& surfaces) {
    const auto unprocessed = [&](uint64_t identity) {
        const auto hit = surfaces.find(identity);
        return hit != surfaces.end() && hit->second.Meta.Unprocessed3d;
    };
    if (resolution.DirectBind) {
        return unprocessed(resolution.DirectSurfaceIdentity);
    }
    return std::any_of(resolution.Groups.begin(), resolution.Groups.end(),
                       [&](const CopyRegionGroup& group) { return unprocessed(group.SurfaceIdentity); });
}

struct ScaledBlitRect {
    uint32_t SourceX0 = 0;
    uint32_t SourceY0 = 0;
    uint32_t SourceX1 = 0;
    uint32_t SourceY1 = 0;
    uint32_t DestinationX0 = 0;
    uint32_t DestinationY0 = 0;
    uint32_t DestinationX1 = 0;
    uint32_t DestinationY1 = 0;
};

// Maps a native-memory region onto a copy surface that was captured with its
// rows already flipped into native memory order (row 0 = top window row).
[[nodiscard]] inline ScaledBlitRect ScaleCopyRegion(const Renderer3ds::PicaTextureCopyRegion& region,
                                                    const CopySurfaceMeta& surface, uint32_t destinationNativeWidth,
                                                    uint32_t destinationNativeHeight, uint32_t destinationImageWidth,
                                                    uint32_t destinationImageHeight) noexcept {
    const auto scaleEdge = [](uint32_t edge, uint32_t imageExtent, uint32_t nativeExtent) -> uint32_t {
        if (nativeExtent == 0U) {
            return 0U;
        }
        const uint64_t scaled = (uint64_t{edge} * imageExtent + nativeExtent / 2U) / nativeExtent;
        return static_cast<uint32_t>(std::min<uint64_t>(scaled, imageExtent));
    };
    ScaledBlitRect rect;
    const uint32_t srcContentW = surface.EffectiveContentImageWidth();
    const uint32_t srcContentH = surface.EffectiveContentImageHeight();
    rect.SourceX0 = scaleEdge(region.SourceX, srcContentW, surface.SourceWidth);
    rect.SourceY0 = scaleEdge(region.SourceY, srcContentH, surface.SourceHeight);
    rect.SourceX1 = scaleEdge(region.SourceX + region.Width, srcContentW, surface.SourceWidth);
    rect.SourceY1 = scaleEdge(region.SourceY + region.Height, srcContentH, surface.SourceHeight);
    rect.DestinationX0 = scaleEdge(region.DestinationX, destinationImageWidth, destinationNativeWidth);
    rect.DestinationY0 = scaleEdge(region.DestinationY, destinationImageHeight, destinationNativeHeight);
    rect.DestinationX1 = scaleEdge(region.DestinationX + region.Width, destinationImageWidth, destinationNativeWidth);
    rect.DestinationY1 = scaleEdge(region.DestinationY + region.Height, destinationImageHeight, destinationNativeHeight);
    return rect;
}

// Maps a native-memory region from a flipped copy surface (row 0 = native
// memory row 0) back into a destination render target (render-target Y
// orientation, row 0 = native memory row Height - 1). Caller blits with FlipY.
[[nodiscard]] inline ScaledBlitRect ScaleCopyRegionToRenderTarget(
    const Renderer3ds::PicaTextureCopyRegion& region, const CopySurfaceMeta& surface,
    uint32_t destinationNativeWidth, uint32_t destinationNativeHeight, uint32_t destinationImageWidth,
    uint32_t destinationImageHeight) noexcept {
    ScaledBlitRect rect = ScaleCopyRegion(region, surface, destinationNativeWidth, destinationNativeHeight,
                                          destinationImageWidth, destinationImageHeight);
    const uint32_t rtY0 = destinationImageHeight - rect.DestinationY1;
    const uint32_t rtY1 = destinationImageHeight - rect.DestinationY0;
    rect.DestinationY0 = rtY0;
    rect.DestinationY1 = rtY1;
    return rect;
}

template <typename FindSurfaceFn>
inline bool ResolveCopyConsumer(const Renderer3ds::PicaTextureView& texture, uint64_t renderTargetNamespace,
                                uint32_t mipLevels, FindSurfaceFn&& findSurface, CopyConsumerResolution& out,
                                std::string* error = nullptr) {
    out = {};
    const auto fail = [&](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    if (texture.CopyReferences.empty()) {
        return fail("texture view carries no copy references");
    }
    if (texture.Width == 0U || texture.Height == 0U) {
        return fail("copied texture has zero extent");
    }
    if (mipLevels != 1U) {
        return fail("mipmapped copied texture is unsupported");
    }
    const auto encodedBytes = TextureBaseLevelBytes(texture.NativeFormat, texture.Width, texture.Height);
    if (!encodedBytes.has_value() || *encodedBytes == 0U) {
        return fail("copied texture has an unsupported format or alignment");
    }

    std::vector<std::vector<Renderer3ds::PicaRawCopySpan>> groupedSpans;
    std::vector<const CopySurfaceMeta*> groupedSurfaces;
    std::vector<bool> groupedSpansStrictlySorted;
    std::vector<size_t> groupedNextSpanHint;
    uint64_t cachedCompletionId = 0U;
    uint64_t cachedAfterDrawId = 0U;
    const CopySurfaceMeta* cachedCandidate = nullptr;
    size_t cachedGroupIndex = 0U;
    bool hasCachedProducer = false;
    for (const auto& reference : texture.CopyReferences) {
        if (reference.ByteCount == 0U || reference.PhysicalAddress < texture.PhysicalAddress ||
            uint64_t{reference.PhysicalAddress} + reference.ByteCount >
                uint64_t{texture.PhysicalAddress} + *encodedBytes) {
            return fail("copy reference lies outside the sampled texture");
        }
        const CopySurfaceMeta* candidate = nullptr;
        size_t groupIndex = 0U;
        if (hasCachedProducer && reference.CompletionId == cachedCompletionId &&
            reference.AfterDrawSubmissionId == cachedAfterDrawId) {
            candidate = cachedCandidate;
            groupIndex = cachedGroupIndex;
        } else {
            candidate =
                findSurface(ProducerKey{renderTargetNamespace, reference.CompletionId, reference.AfterDrawSubmissionId});
            if (candidate == nullptr) {
                return fail("copy producer version is not registered in this namespace");
            }
            if (candidate->ImageWidth == 0U || candidate->ImageHeight == 0U || candidate->SourceWidth == 0U ||
                candidate->SourceHeight == 0U) {
                return fail("copy producer surface has no captured image");
            }
            if (!FramebufferFormatMatchesTextureFormat(candidate->SourceFormat, texture.NativeFormat)) {
                return fail("copied texture format differs from its source target");
            }
            const auto existing = std::find(groupedSurfaces.begin(), groupedSurfaces.end(), candidate);
            if (existing == groupedSurfaces.end()) {
                groupIndex = out.Groups.size();
                out.Groups.push_back({candidate->Identity, {}});
                groupedSpans.emplace_back();
                if (groupIndex == 0U) {
                    groupedSpans.back().reserve(texture.CopyReferences.size());
                }
                groupedSurfaces.push_back(candidate);
                bool strictlySorted = true;
                for (size_t i = 1U; i < candidate->Spans.size(); ++i) {
                    const uint64_t prevEnd =
                        uint64_t{candidate->Spans[i - 1U].DestinationAddress} + candidate->Spans[i - 1U].ByteCount;
                    if (candidate->Spans[i].DestinationAddress < prevEnd) {
                        strictlySorted = false;
                        break;
                    }
                }
                groupedSpansStrictlySorted.push_back(strictlySorted);
                groupedNextSpanHint.push_back(0U);
            } else {
                groupIndex = static_cast<size_t>(std::distance(groupedSurfaces.begin(), existing));
            }
            cachedCompletionId = reference.CompletionId;
            cachedAfterDrawId = reference.AfterDrawSubmissionId;
            cachedCandidate = candidate;
            cachedGroupIndex = groupIndex;
            hasCachedProducer = true;
        }
        Renderer3ds::PicaRawCopySpan mapped{};
        bool matchedSpan = false;
        const uint64_t refEnd = uint64_t{reference.PhysicalAddress} + reference.ByteCount;
        if (groupedSpansStrictlySorted[groupIndex] && !candidate->Spans.empty()) {
            const auto& spans = candidate->Spans;
            size_t hint = groupedNextSpanHint[groupIndex];
            const auto matchesAt = [&](size_t idx) noexcept -> bool {
                const auto& span = spans[idx];
                return reference.PhysicalAddress >= span.DestinationAddress &&
                       refEnd <= uint64_t{span.DestinationAddress} + span.ByteCount;
            };
            size_t matchedIdx = spans.size();
            if (hint < spans.size() && matchesAt(hint)) {
                matchedIdx = hint;
            } else {
                const auto it = std::lower_bound(
                    spans.begin(), spans.end(), reference.PhysicalAddress,
                    [](const Renderer3ds::PicaRawCopySpan& span, uint32_t addr) {
                        return uint64_t{span.DestinationAddress} + span.ByteCount <= addr;
                    });
                if (it != spans.end()) {
                    const size_t idx = static_cast<size_t>(it - spans.begin());
                    if (matchesAt(idx)) {
                        matchedIdx = idx;
                    }
                }
            }
            if (matchedIdx < spans.size()) {
                const auto& span = spans[matchedIdx];
                mapped.SourceAddress = span.SourceAddress + (reference.PhysicalAddress - span.DestinationAddress);
                mapped.DestinationAddress = reference.PhysicalAddress;
                mapped.ByteCount = reference.ByteCount;
                matchedSpan = true;
                groupedNextSpanHint[groupIndex] =
                    (refEnd == uint64_t{span.DestinationAddress} + span.ByteCount) ? (matchedIdx + 1U) : matchedIdx;
            }
        } else {
            for (const auto& span : candidate->Spans) {
                if (reference.PhysicalAddress < span.DestinationAddress ||
                    refEnd > uint64_t{span.DestinationAddress} + span.ByteCount) {
                    continue;
                }
                if (matchedSpan) {
                    return fail("copy reference overlaps multiple producer spans");
                }
                mapped.SourceAddress = span.SourceAddress + (reference.PhysicalAddress - span.DestinationAddress);
                mapped.DestinationAddress = reference.PhysicalAddress;
                mapped.ByteCount = reference.ByteCount;
                matchedSpan = true;
            }
        }
        if (!matchedSpan) {
            return fail("copy reference does not lie in a producer span");
        }
        groupedSpans[groupIndex].push_back(mapped);
    }

    uint32_t imageWidth = texture.Width;
    uint32_t imageHeight = texture.Height;
    uint64_t coveredTexels = 0U;
    for (size_t index = 0U; index < out.Groups.size(); ++index) {
        const CopySurfaceMeta& producer = *groupedSurfaces[index];
        const uint32_t bpp = ColorBytesPerPixel(producer.SourceFormat);
        const Renderer3ds::PicaTiledCopySurface source{producer.SourceAddress, producer.SourceWidth,
                                                       producer.SourceHeight, bpp, producer.SourceFormat};
        const Renderer3ds::PicaTiledCopySurface destination{texture.PhysicalAddress, texture.Width, texture.Height,
                                                            bpp, producer.SourceFormat};
        const auto byDest = [](const auto& a, const auto& b) { return a.DestinationAddress < b.DestinationAddress; };
        if (!std::is_sorted(groupedSpans[index].begin(), groupedSpans[index].end(), byDest)) {
            std::sort(groupedSpans[index].begin(), groupedSpans[index].end(), byDest);
        }
        std::vector<Renderer3ds::PicaTextureCopyRegion> regions;
        std::string planError;
        if (!Renderer3ds::BuildPicaTiledTextureCopyRegions(groupedSpans[index], source, destination, regions,
                                                           &planError) ||
            regions.empty()) {
            return fail("copy spans do not map onto tiled regions: " + planError);
        }
        for (const auto& region : regions) {
            coveredTexels += uint64_t{region.Width} * region.Height;
        }
        out.Groups[index].Regions = std::move(regions);
        const uint64_t scaledWidth =
            (uint64_t{texture.Width} * producer.EffectiveContentImageWidth() + producer.SourceWidth - 1U) /
            producer.SourceWidth;
        const uint64_t scaledHeight =
            (uint64_t{texture.Height} * producer.EffectiveContentImageHeight() + producer.SourceHeight - 1U) /
            producer.SourceHeight;
        imageWidth = std::max(imageWidth, static_cast<uint32_t>(scaledWidth));
        imageHeight = std::max(imageHeight, static_cast<uint32_t>(scaledHeight));
    }

    out.ReferenceIdentity = ComputeCopyReferenceIdentity(texture, renderTargetNamespace);
    out.ImageWidth = imageWidth;
    out.ImageHeight = imageHeight;
    out.CoversDeclaredLayout = coveredTexels >= uint64_t{texture.Width} * texture.Height;

    if (out.Groups.size() == 1U && out.Groups.front().Regions.size() == 1U) {
        const CopySurfaceMeta& onlySurface = *groupedSurfaces.front();
        const auto& region = out.Groups.front().Regions.front();
        const bool isPaddedSurface =
            onlySurface.PaddedTextureWidth != 0U && onlySurface.PaddedTextureHeight != 0U;
        const bool exactMatch =
            !isPaddedSurface &&
            texture.Width == onlySurface.SourceWidth && texture.Height == onlySurface.SourceHeight;
        const bool paddedMatch =
            isPaddedSurface &&
            texture.Width == onlySurface.PaddedTextureWidth &&
            texture.Height == onlySurface.PaddedTextureHeight;
        if (region.SourceX == 0U && region.SourceY == 0U && region.DestinationX == 0U && region.DestinationY == 0U &&
            region.Width == onlySurface.SourceWidth && region.Height == onlySurface.SourceHeight &&
            (exactMatch || paddedMatch)) {
            out.DirectBind = true;
            out.DirectSurfaceIdentity = onlySurface.Identity;
        }
    }
    if (error != nullptr) {
        error->clear();
    }
    return true;
}

// Resolves a copy consumer preferring preferredNamespace; when a reference is
// missing in preferredNamespace (for example skipNativeReplay registered the
// producer in namespace 2 while DependencyFlush runs in namespace 1), falls
// back to the unique matching (CompletionId, AfterDrawSubmissionId) producer
// namespace and reports that namespace in resolvedNamespace so downstream
// derived-copy lookup (ResolveCopyTexture) matches ReferenceIdentity exactly.
template <typename ProducerMap, typename SurfaceMap>
inline bool ResolveCopyConsumerWithNamespaceFallback(
    const Renderer3ds::PicaTextureView& texture, uint64_t preferredNamespace, uint32_t mipLevels,
    const ProducerMap& producers, const SurfaceMap& surfaces, CopyConsumerResolution& out,
    uint64_t& resolvedNamespace, std::string* error = nullptr) {
    out = {};
    resolvedNamespace = preferredNamespace;
    const auto findExactSurface = [&](const ProducerKey& key) -> const CopySurfaceMeta* {
        const auto exact = producers.find(key);
        if (exact == producers.end()) {
            return nullptr;
        }
        const auto surface = surfaces.find(exact->second);
        return surface != surfaces.end() ? &surface->second.Meta : nullptr;
    };
    std::string primaryError;
    if (ResolveCopyConsumer(texture, preferredNamespace, mipLevels, findExactSurface, out, &primaryError)) {
        if (error != nullptr) {
            error->clear();
        }
        return true;
    }
    if (texture.CopyReferences.empty()) {
        if (error != nullptr) {
            *error = primaryError;
        }
        return false;
    }

    const auto& firstRef = texture.CopyReferences.front();
    std::vector<uint64_t> candidateNamespaces;
    for (const auto& [candidateKey, identity] : producers) {
        if (candidateKey.Namespace == preferredNamespace ||
            candidateKey.CompletionId != firstRef.CompletionId ||
            candidateKey.AfterDrawSubmissionId != firstRef.AfterDrawSubmissionId ||
            surfaces.find(identity) == surfaces.end()) {
            continue;
        }
        if (std::find(candidateNamespaces.begin(), candidateNamespaces.end(), candidateKey.Namespace) ==
            candidateNamespaces.end()) {
            candidateNamespaces.push_back(candidateKey.Namespace);
        }
    }

    std::optional<uint64_t> uniqueFallbackNs;
    bool ambiguousFallback = false;
    for (const uint64_t candidateNs : candidateNamespaces) {
        bool coversAll = true;
        for (const auto& ref : texture.CopyReferences) {
            if (findExactSurface(ProducerKey{candidateNs, ref.CompletionId, ref.AfterDrawSubmissionId}) == nullptr) {
                coversAll = false;
                break;
            }
        }
        if (!coversAll) {
            continue;
        }
        if (uniqueFallbackNs.has_value()) {
            ambiguousFallback = true;
            break;
        }
        uniqueFallbackNs = candidateNs;
    }
    if (ambiguousFallback) {
        if (error != nullptr) {
            *error = "copy producer cross-namespace fallback is ambiguous";
        }
        return false;
    }
    if (uniqueFallbackNs.has_value()) {
        std::string fallbackError;
        if (ResolveCopyConsumer(texture, *uniqueFallbackNs, mipLevels, findExactSurface, out, &fallbackError)) {
            resolvedNamespace = *uniqueFallbackNs;
            if (error != nullptr) {
                error->clear();
            }
            return true;
        }
        if (error != nullptr) {
            *error = fallbackError;
        }
        return false;
    }

    const auto findFallbackSurface = [&](const ProducerKey& key) -> const CopySurfaceMeta* {
        return FindCopyProducerSurface(producers, surfaces, key);
    };
    std::string mixedError;
    if (ResolveCopyConsumer(texture, preferredNamespace, mipLevels, findFallbackSurface, out, &mixedError)) {
        resolvedNamespace = preferredNamespace;
        if (error != nullptr) {
            error->clear();
        }
        return true;
    }
    if (error != nullptr) {
        *error = primaryError.empty() ? mixedError : primaryError;
    }
    return false;
}

// Collects the identities of copy surfaces that are older than completedFrame,
// were not used after completedFrame, and are no longer retained by explicit
// pins (or, before any pin declaration, are no longer the latest copy at their
// destination address in their namespace).
template <typename SurfaceMap>
inline void CollectRetiredCopySurfaces(
    const SurfaceMap& surfaces, const Renderer3ds::PicaTextureCopyPins& pins,
    const std::map<std::pair<uint64_t, uint32_t>, std::pair<uint64_t, bool>>& latestByDestination,
    uint64_t completedFrame, std::vector<uint64_t>& retired) {
    retired.clear();
    for (const auto& [identity, entry] : surfaces) {
        const CopySurfaceMeta& meta = entry.Meta;
        if (meta.CapturedFrame > completedFrame || meta.LastUsedFrame > completedFrame) {
            continue;
        }
        if (pins.Declared()) {
            if (pins.Retains(meta.CompletionId)) {
                continue;
            }
        } else {
            const auto current = latestByDestination.find({meta.Namespace, meta.DestinationAddress});
            if (current != latestByDestination.end() && current->second.first == meta.CompletionId) {
                continue;
            }
        }
        retired.push_back(identity);
    }
}

} // namespace Fast::PicaRawCopy
