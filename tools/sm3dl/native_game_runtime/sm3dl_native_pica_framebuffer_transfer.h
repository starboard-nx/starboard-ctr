#pragma once

// The display transfer that fills a screen's framebuffer.
//
// The renderer keeps the latest display transfer of each output address and
// shows, for each screen, the one that wrote its framebuffer. Most titles
// transfer exactly into the framebuffer (such as SM3DL), but a
// framebuffer may also start inside a transfer's output: some titles
// transfer 416 lines of 256 pixels to 0x1F000000 with the top framebuffer
// starting 16 lines (0x2000 bytes) later, at 0x1F002000.

#include "sm3dl_native_pica_submission.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace Sm3dlNativeGame {

// Visible LCD sub-rectangle (in post-scaling display transfer output pixels,
// portrait layout) for a GSP framebuffer located inside a padded display
// transfer output. All zeros mean the transfer already matches the screen and
// needs no scanout crop.
struct Sm3dlFramebufferScanoutCrop {
    uint16_t X = 0;
    uint16_t Y = 0;
    uint16_t Width = 0;
    uint16_t Height = 0;

    [[nodiscard]] constexpr bool Active() const noexcept {
        return Width != 0U && Height != 0U;
    }

    constexpr bool operator==(const Sm3dlFramebufferScanoutCrop&) const noexcept = default;
};

// Computes the LCD crop rectangle when a display transfer writes a padded
// buffer (for example 256x416 or 256x320) or when the GSP framebuffer begins
// at a non-zero column offset inside the transfer's output.
[[nodiscard]] constexpr Sm3dlFramebufferScanoutCrop ComputeSm3dlFramebufferScanoutCrop(
    const Sm3dlPicaDisplayTransfer& transfer, uint32_t framebufferAddress,
    uint16_t lcdPortraitWidth, uint16_t lcdPortraitHeight) noexcept {
    if (transfer.TextureCopyBytes != 0U || lcdPortraitWidth == 0U || lcdPortraitHeight == 0U) {
        return {};
    }
    uint32_t outWidth = transfer.OutputSize & 0xFFFFU;
    uint32_t outHeight = transfer.OutputSize >> 16U;
    const uint32_t scaling = (transfer.Flags >> 24U) & 3U;
    if (scaling != 0U) outWidth /= 2U;
    if (scaling == 2U) outHeight /= 2U;
    constexpr std::array<uint32_t, 8> kPixelBytes{4U, 3U, 2U, 2U, 2U, 0U, 0U, 0U};
    const uint32_t pixelBytes = kPixelBytes[(transfer.Flags >> 12U) & 7U];
    if (outWidth == 0U || outHeight == 0U || pixelBytes == 0U ||
        framebufferAddress < transfer.OutputAddress) {
        return {};
    }
    const uint64_t byteOffset = static_cast<uint64_t>(framebufferAddress - transfer.OutputAddress);
    const uint64_t colStride = static_cast<uint64_t>(outWidth) * pixelBytes;
    if (byteOffset >= colStride * outHeight) {
        return {};
    }
    const uint64_t startCol = byteOffset / colStride;
    const uint64_t remBytes = byteOffset % colStride;
    if ((remBytes % pixelBytes) != 0U) {
        return {};
    }
    const uint64_t startPixel = remBytes / pixelBytes;
    if (startPixel >= outWidth || startCol >= outHeight) {
        return {};
    }
    const uint32_t remainingWidth = outWidth - static_cast<uint32_t>(startPixel);
    const uint32_t remainingHeight = outHeight - static_cast<uint32_t>(startCol);
    // Preserve 800-column double-horizontal (wide) mode on the top LCD.
    const uint32_t effectiveLcdHeight =
        remainingHeight >= static_cast<uint32_t>(lcdPortraitHeight) * 2U
            ? static_cast<uint32_t>(lcdPortraitHeight) * 2U
            : static_cast<uint32_t>(lcdPortraitHeight);
    const uint32_t cropWidth = std::min<uint32_t>(remainingWidth, lcdPortraitWidth);
    const uint32_t cropHeight = std::min<uint32_t>(remainingHeight, effectiveLcdHeight);
    if (startPixel == 0U && startCol == 0U && cropWidth == outWidth && cropHeight == outHeight) {
        return {};
    }
    return {static_cast<uint16_t>(startPixel), static_cast<uint16_t>(startCol),
            static_cast<uint16_t>(cropWidth), static_cast<uint16_t>(cropHeight)};
}

inline void ApplySm3dlFramebufferScanoutCrop(Sm3dlPicaDisplayTransferSubmission& submission,
                                            uint32_t framebufferAddress,
                                            uint16_t lcdPortraitWidth,
                                            uint16_t lcdPortraitHeight) noexcept {
    const auto crop = ComputeSm3dlFramebufferScanoutCrop(
        submission.Transfer, framebufferAddress, lcdPortraitWidth, lcdPortraitHeight);
    submission.ScanoutCropX = crop.X;
    submission.ScanoutCropY = crop.Y;
    submission.ScanoutCropWidth = crop.Width;
    submission.ScanoutCropHeight = crop.Height;
}

// Applies a landscape [cropLeft..cropRight, cropTop..cropBottom] sub-rectangle
// (320x240 lower-screen pixels, origin top-left) onto `submission.ScanoutCrop*`
// in portrait display-transfer coordinates, composing cleanly with any padded
// framebuffer crop already applied by ApplySm3dlFramebufferScanoutCrop.
inline void ApplyCornerMinimapScanoutCrop(Sm3dlPicaDisplayTransferSubmission& submission,
                                          uint16_t cropLeft, uint16_t cropTop,
                                          uint16_t cropRight, uint16_t cropBottom) noexcept {
    if (cropRight <= cropLeft || cropBottom <= cropTop ||
        cropRight > 320U || cropBottom > 240U) {
        return;
    }
    uint32_t outWidth = submission.Transfer.OutputSize & 0xFFFFU;
    uint32_t outHeight = submission.Transfer.OutputSize >> 16U;
    const uint32_t scaling = (submission.Transfer.Flags >> 24U) & 3U;
    if (scaling != 0U) outWidth /= 2U;
    if (scaling == 2U) outHeight /= 2U;
    const uint32_t baseX =
        (submission.ScanoutCropWidth > 0U && submission.ScanoutCropHeight > 0U)
            ? submission.ScanoutCropX
            : 0U;
    const uint32_t baseY =
        (submission.ScanoutCropWidth > 0U && submission.ScanoutCropHeight > 0U)
            ? submission.ScanoutCropY
            : 0U;
    const uint32_t baseW =
        (submission.ScanoutCropWidth > 0U && submission.ScanoutCropHeight > 0U)
            ? submission.ScanoutCropWidth
            : (outWidth > 0U ? outWidth : 240U);
    const uint32_t baseH =
        (submission.ScanoutCropWidth > 0U && submission.ScanoutCropHeight > 0U)
            ? submission.ScanoutCropHeight
            : (outHeight > 0U ? outHeight : 320U);
    const uint32_t px0 = (static_cast<uint32_t>(240U - cropBottom) * baseW) / 240U;
    const uint32_t px1 = (static_cast<uint32_t>(240U - cropTop) * baseW) / 240U;
    const uint32_t py0 = (static_cast<uint32_t>(cropLeft) * baseH) / 320U;
    const uint32_t py1 = (static_cast<uint32_t>(cropRight) * baseH) / 320U;
    submission.ScanoutCropX = static_cast<uint16_t>(baseX + px0);
    submission.ScanoutCropY = static_cast<uint16_t>(baseY + py0);
    submission.ScanoutCropWidth = static_cast<uint16_t>(std::max<uint32_t>(1U, px1 - px0));
    submission.ScanoutCropHeight = static_cast<uint16_t>(std::max<uint32_t>(1U, py1 - py0));
}

// The same for a rectangle given in parts of a pixel, which may reach past
// the lower screen (the edge pixels repeat there): the exact rectangle goes
// to ScanoutSource*, and the whole pixels of the part on the screen to
// ScanoutCrop* for presenters that show only those. Nothing is applied to a
// rectangle that misses the screen.
inline void ApplyGlidingScanoutCrop(Sm3dlPicaDisplayTransferSubmission& submission,
                                    float cropLeft, float cropTop,
                                    float cropRight, float cropBottom) noexcept {
    if (!(cropRight > cropLeft) || !(cropBottom > cropTop) || !(cropLeft < 320.0F) || !(cropTop < 240.0F) ||
        !(cropRight > 0.0F) || !(cropBottom > 0.0F)) {
        return;
    }
    uint32_t outWidth = submission.Transfer.OutputSize & 0xFFFFU;
    uint32_t outHeight = submission.Transfer.OutputSize >> 16U;
    const uint32_t scaling = (submission.Transfer.Flags >> 24U) & 3U;
    if (scaling != 0U) outWidth /= 2U;
    if (scaling == 2U) outHeight /= 2U;
    const bool hasBase = submission.ScanoutCropWidth > 0U && submission.ScanoutCropHeight > 0U;
    const auto baseX = static_cast<float>(hasBase ? submission.ScanoutCropX : 0U);
    const auto baseY = static_cast<float>(hasBase ? submission.ScanoutCropY : 0U);
    const auto baseW = static_cast<float>(hasBase ? submission.ScanoutCropWidth : (outWidth > 0U ? outWidth : 240U));
    const auto baseH = static_cast<float>(hasBase ? submission.ScanoutCropHeight : (outHeight > 0U ? outHeight : 320U));
    submission.ScanoutSourceX = baseX + (240.0F - cropBottom) * baseW / 240.0F;
    submission.ScanoutSourceY = baseY + cropLeft * baseH / 320.0F;
    submission.ScanoutSourceWidth = (cropBottom - cropTop) * baseW / 240.0F;
    submission.ScanoutSourceHeight = (cropRight - cropLeft) * baseH / 320.0F;
    const float left = std::clamp(cropLeft, 0.0F, 319.0F);
    const float top = std::clamp(cropTop, 0.0F, 239.0F);
    const float right = std::clamp(cropRight, left + 1.0F, 320.0F);
    const float bottom = std::clamp(cropBottom, top + 1.0F, 240.0F);
    ApplyCornerMinimapScanoutCrop(submission, static_cast<uint16_t>(left + 0.5F), static_cast<uint16_t>(top + 0.5F),
                                  static_cast<uint16_t>(right + 0.5F), static_cast<uint16_t>(bottom + 0.5F));
}

// Bytes a display transfer writes: the output extent (halved by the 2:1
// scaling modes, flags bits 24-25) times the output format's pixel size
// (flags bits 12-14). 0 for a TextureCopy, whose extent is not a picture.
[[nodiscard]] constexpr uint64_t Sm3dlPicaDisplayTransferOutputBytes(
    const Sm3dlPicaDisplayTransfer& transfer) noexcept {
    if (transfer.TextureCopyBytes != 0U) return 0U;
    uint64_t width = transfer.OutputSize & 0xFFFFU;
    uint64_t height = transfer.OutputSize >> 16U;
    const uint32_t scaling = (transfer.Flags >> 24U) & 3U;
    if (scaling != 0U) width /= 2U;
    if (scaling == 2U) height /= 2U;
    // RGBA8, RGB8, RGB565, RGB5A1, RGBA4; other values are not formats.
    constexpr std::array<uint64_t, 8> kPixelBytes{4U, 3U, 2U, 2U, 2U, 0U, 0U, 0U};
    return width * height * kPixelBytes[(transfer.Flags >> 12U) & 7U];
}

// Whether `address` lies in the output of `transfer`.
[[nodiscard]] constexpr bool Sm3dlPicaDisplayTransferCovers(const Sm3dlPicaDisplayTransfer& transfer,
                                                            uint32_t address) noexcept {
    return address >= transfer.OutputAddress &&
           address - transfer.OutputAddress < Sm3dlPicaDisplayTransferOutputBytes(transfer);
}

// The transfer a framebuffer address shows, in `transfers` keyed by output
// address (std::map of Sm3dlPicaDisplayTransferSubmission): the one whose
// output starts there, else the one with the highest output address below
// it if its output contains the address; end() when there is none.
template <typename Transfers>
[[nodiscard]] typename Transfers::const_iterator FindSm3dlFramebufferTransfer(const Transfers& transfers,
                                                                             uint32_t address) {
    auto found = transfers.find(address);
    if (found != transfers.end() || address == 0U) return found;
    found = transfers.upper_bound(address);
    if (found == transfers.begin()) return transfers.end();
    --found;
    return Sm3dlPicaDisplayTransferCovers(found->second.Transfer, address) ? found : transfers.end();
}

struct MonotonicTopTransferSelection {
    Sm3dlPicaDisplayTransferSubmission Selection{};
    bool ShouldFinishFrame = false;
};

// Keeps top-screen transfer selection monotonic when a title flips ShownBuffer
// to its next swap buffer before that buffer's new DisplayTransfer completes
// (for example while CtrWidescreenFilter withholds the upper transfer to
// compose lower-screen HUD draws onto the upper target). Prevents stepping
// backwards to a stale Frame N-2 CompletionId and splitting a single composed
// guest frame across two FinishFrames() calls.
template <typename Transfers>
[[nodiscard]] MonotonicTopTransferSelection ResolveMonotonicTopTransferSelection(
    const Transfers& transfers, uint32_t matchedTopAddress,
    const Sm3dlPicaDisplayTransferSubmission& candidate, bool candidateWithheld,
    size_t pendingDrawCount, uint64_t lastSelectedTopTransferCompletionId,
    const std::optional<Sm3dlPicaDisplayTransferSubmission>& lastSelectedTopTransfer,
    std::span<const uint32_t> topDisplayOutputs) {
    if (candidateWithheld) {
        const Sm3dlPicaDisplayTransferSubmission* newestOther = nullptr;
        for (const auto& [outputAddr, entry] : transfers) {
            if (entry.Transfer.TextureCopyBytes != 0U) continue;
            if (Sm3dlPicaDisplayTransferCovers(entry.Transfer, matchedTopAddress)) continue;
            const uint32_t outHeight = entry.Transfer.OutputSize >> 16U;
            const bool knownTop =
                std::find(topDisplayOutputs.begin(), topDisplayOutputs.end(),
                          entry.OutputPhysicalAddress) != topDisplayOutputs.end();
            if (outHeight < 400U && !knownTop) continue;
            if (newestOther == nullptr || entry.CompletionId > newestOther->CompletionId) {
                newestOther = &entry;
            }
        }
        if (newestOther != nullptr &&
            newestOther->CompletionId > lastSelectedTopTransferCompletionId) {
            auto alt = *newestOther;
            const uint32_t offset =
                matchedTopAddress >= candidate.Transfer.OutputAddress
                    ? (matchedTopAddress - candidate.Transfer.OutputAddress)
                    : 0U;
            ApplySm3dlFramebufferScanoutCrop(
                alt, alt.Transfer.OutputAddress + offset, 240U, 400U);
            return {std::move(alt), true};
        }
        return {lastSelectedTopTransfer.value_or(candidate), false};
    }
    if (candidate.CompletionId > lastSelectedTopTransferCompletionId) {
        return {candidate, true};
    }
    if (candidate.CompletionId < lastSelectedTopTransferCompletionId &&
        pendingDrawCount > 0U && lastSelectedTopTransfer.has_value()) {
        return {*lastSelectedTopTransfer, false};
    }
    return {candidate, false};
}

template <typename Transfers>
[[nodiscard]] uint64_t ResolveMonotonicTopTransferCompletionId(
    const Transfers& transfers, uint32_t matchedTopAddress,
    const Sm3dlPicaDisplayTransferSubmission& candidate, bool candidateWithheld,
    uint64_t lastSelectedTopTransferCompletionId,
    std::span<const uint32_t> topDisplayOutputs) {
    if (candidateWithheld) {
        uint64_t best = lastSelectedTopTransferCompletionId;
        for (const auto& [outputAddr, entry] : transfers) {
            if (entry.Transfer.TextureCopyBytes != 0U) continue;
            if (Sm3dlPicaDisplayTransferCovers(entry.Transfer, matchedTopAddress)) continue;
            const uint32_t outHeight = entry.Transfer.OutputSize >> 16U;
            const bool knownTop =
                std::find(topDisplayOutputs.begin(), topDisplayOutputs.end(),
                          entry.OutputPhysicalAddress) != topDisplayOutputs.end();
            if (outHeight < 400U && !knownTop) continue;
            if (entry.CompletionId > best) {
                best = entry.CompletionId;
            }
        }
        return best;
    }
    return std::max(candidate.CompletionId, lastSelectedTopTransferCompletionId);
}

} // namespace Sm3dlNativeGame
