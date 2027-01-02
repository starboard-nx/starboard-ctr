#include "sm3dl_native_pica_submission.h"
#include "sm3dl_native_pica_cpu_framebuffer.h"
#include "sm3dl_native_pica_framebuffer_transfer.h"
#include "sm3dl_native_guest_wait_policy.h"
#include "sm3dl_native_a32_memory.h"
#include "fast/backends/pica_ab_cycle.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string_view>

namespace {

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "sm3dl_native_pica_submission_tests: " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) {
        Fail(message);
    }
}

} // namespace

void TestMovedScissor() {
    using namespace Sm3dlNativeGame;
    Sm3dlPicaViewportState lower;
    lower.HalfWidth = 120.0F;
    lower.HalfHeight = 160.0F;
    Sm3dlPicaScissorState guest;
    guest.Mode = Sm3dlPicaScissorMode::Include;
    guest.X2 = 239U;
    guest.Y2 = 319U;
    // The lower screen at 0.6 with its corner at (68, 204): 144 x 192.
    Sm3dlPicaViewportState placed;
    placed.HalfWidth = 72.0F;
    placed.HalfHeight = 96.0F;
    placed.CornerX = 68;
    placed.CornerY = 204;
    const auto moved = MoveSm3dlPicaScissor(guest, lower, placed);
    Require(moved.Mode == Sm3dlPicaScissorMode::Include && moved.X1 == 68U && moved.Y1 == 204U && moved.X2 == 211U &&
                moved.Y2 == 395U,
            "a full-screen scissor becomes the placed image of the screen");
    // A corner outside the target is cut at 0; fractions round outwards.
    placed.CornerX = -30;
    placed.HalfWidth = 90.5F;
    const auto cut = MoveSm3dlPicaScissor(guest, lower, placed);
    Require(cut.Mode == Sm3dlPicaScissorMode::Include && cut.X1 == 0U && cut.X2 == 150U,
            "negative corner cut at 0, far edge rounded outwards");
    // An image entirely outside the target, a disabled scissor and an
    // excluding one are not moved (the draw keeps today's behaviour).
    placed.CornerX = -400;
    Require(MoveSm3dlPicaScissor(guest, lower, placed).Mode == Sm3dlPicaScissorMode::Disabled, "image left of the target");
    placed.CornerX = 68;
    guest.Mode = Sm3dlPicaScissorMode::Disabled;
    Require(MoveSm3dlPicaScissor(guest, lower, placed).Mode == Sm3dlPicaScissorMode::Disabled, "disabled stays disabled");
    guest.Mode = Sm3dlPicaScissorMode::Exclude;
    Require(MoveSm3dlPicaScissor(guest, lower, placed).Mode == Sm3dlPicaScissorMode::Disabled, "exclude is not moved");
    // A partial scissor keeps its place relative to the viewport.
    guest.Mode = Sm3dlPicaScissorMode::Include;
    guest.X1 = 120U;
    guest.X2 = 239U;
    guest.Y1 = 0U;
    guest.Y2 = 159U;
    placed.HalfWidth = 72.0F;
    const auto part = MoveSm3dlPicaScissor(guest, lower, placed);
    Require(part.X1 == 140U && part.X2 == 211U && part.Y1 == 204U && part.Y2 == 299U, "partial scissor scaled and moved");
}

// The transfer whose output holds a framebuffer
// (sm3dl_native_pica_framebuffer_transfer.h).
void TestFramebufferTransfer() {
    using namespace Sm3dlNativeGame;
    const auto transfer = [](uint32_t output, uint32_t size, uint32_t flags, uint32_t copyBytes = 0U) {
        Sm3dlPicaDisplayTransferSubmission submission;
        submission.Transfer.OutputAddress = output;
        submission.Transfer.OutputSize = size;
        submission.Transfer.Flags = flags;
        submission.Transfer.TextureCopyBytes = copyBytes;
        return submission;
    };
    // Padded 256x416 RGB565 transfers: the top framebuffer starts 16
    // lines in (0x1F002000), the lower one at its transfer's output.
    std::map<uint32_t, Sm3dlPicaDisplayTransferSubmission> transfers;
    transfers[0x1F000000U] = transfer(0x1F000000U, 0x01A00100U, 0x00002200U);
    transfers[0x1F034000U] = transfer(0x1F034000U, 0x01A00100U, 0x00002200U);
    transfers[0x1F068000U] = transfer(0x1F068000U, 0x01400100U, 0x00002204U);
    Require(Sm3dlPicaDisplayTransferOutputBytes(transfers[0x1F000000U].Transfer) == 0x34000U,
            "a 256x416 RGB565 transfer writes 0x34000 bytes");
    const auto find = [&](uint32_t address) {
        const auto found = FindSm3dlFramebufferTransfer(transfers, address);
        return found == transfers.end() ? 0U : found->first;
    };
    Require(find(0x1F002000U) == 0x1F000000U && find(0x1F036000U) == 0x1F034000U,
            "a framebuffer 16 lines into a transfer's output was not found");
    Require(find(0x1F068000U) == 0x1F068000U, "a framebuffer at a transfer's output was not found");
    Require(find(0x1F0A8000U) == 0U && find(0x1EFFF000U) == 0U && find(0U) == 0U,
            "an address outside every output found a transfer");
    // The end of an output is outside it: 0x1F034000 is the next transfer.
    transfers.erase(0x1F034000U);
    Require(find(0x1F034000U) == 0U, "the first byte past an output was inside it");
    // A TextureCopy covers no picture; only an exact output match finds it.
    transfers[0x1F100000U] = transfer(0x1F100000U, 0x00000100U, 0U, 0x2000U);
    Require(find(0x1F100000U) == 0x1F100000U && find(0x1F100010U) == 0U,
            "a TextureCopy was found by range");
    // 2:1 (X) scaling halves the output: a 480x400 RGB8
    // transfer writes 240x400x3 bytes.
    const auto scaled = transfer(0x14370000U, 0x019001E0U, 0x01001000U);
    Require(Sm3dlPicaDisplayTransferOutputBytes(scaled.Transfer) == 240U * 400U * 3U &&
                Sm3dlPicaDisplayTransferCovers(scaled.Transfer, 0x14370000U + 240U * 400U * 3U - 1U) &&
                !Sm3dlPicaDisplayTransferCovers(scaled.Transfer, 0x14370000U + 240U * 400U * 3U),
            "a 2:1 scaled transfer's output size is wrong");
    // Scanout crop for padded transfer outputs and offset framebuffers.
    const auto exactTop = transfer(0x1F200000U, 0x019000F0U, 0x00002200U);
    Require(!ComputeSm3dlFramebufferScanoutCrop(exactTop.Transfer, 0x1F200000U, 240U, 400U).Active(),
            "an exact 240x400 transfer needs no scanout crop");
    const auto paddedTopCrop =
        ComputeSm3dlFramebufferScanoutCrop(transfers[0x1F000000U].Transfer, 0x1F002000U, 240U, 400U);
    Require(paddedTopCrop == Sm3dlFramebufferScanoutCrop{0U, 16U, 240U, 400U},
            "padded 256x416 top framebuffer at +16 columns must crop to (0, 16, 240, 400)");
    const auto paddedBottomCrop =
        ComputeSm3dlFramebufferScanoutCrop(transfers[0x1F068000U].Transfer, 0x1F068000U, 240U, 320U);
    Require(paddedBottomCrop == Sm3dlFramebufferScanoutCrop{0U, 0U, 240U, 320U},
            "padded 256x320 bottom framebuffer must crop to (0, 0, 240, 320)");
    Require(!ComputeSm3dlFramebufferScanoutCrop(scaled.Transfer, 0x14370000U, 240U, 400U).Active(),
            "a 2:1 scaled 480x400->240x400 transfer needs no scanout crop");
    const auto wideTop = transfer(0x1F300000U, 0x032000F0U, 0x00002200U);
    Require(!ComputeSm3dlFramebufferScanoutCrop(wideTop.Transfer, 0x1F300000U, 240U, 400U).Active(),
            "an 800-column wide-mode transfer must not be cropped to 400");
    Require(!ComputeSm3dlFramebufferScanoutCrop(transfers[0x1F100000U].Transfer, 0x1F100000U, 240U, 400U).Active(),
            "a TextureCopy produces no scanout crop");

    // Monotonic top-transfer selection: when CtrWidescreenFilter withholds a
    // double-buffered title's upper transfer and the guest immediately flips
    // ShownBuffer to that output (whose table entry still holds Frame N-2),
    // selection must not step backwards or split the frame.
    {
        auto topSub = [&](uint32_t outAddr, uint64_t compId) {
            auto sub = transfer(outAddr, 0x019000F0U, 0x00001000U);
            sub.OutputPhysicalAddress = outAddr;
            sub.CompletionId = compId;
            return sub;
        };
        std::map<uint32_t, Sm3dlPicaDisplayTransferSubmission> mmTransfers;
        mmTransfers[0x2014F630U] = topSub(0x2014F630U, 100U);
        mmTransfers[0x20109120U] = topSub(0x20109120U, 104U);
        // Lower-screen transfer with higher completion id must never be chosen as top.
        auto lowerSub = transfer(0x20195B40U, 0x014000F0U, 0x00001000U);
        lowerSub.OutputPhysicalAddress = 0x20195B40U;
        lowerSub.CompletionId = 105U;
        mmTransfers[0x20195B40U] = lowerSub;
        const std::array<uint32_t, 2> topOutputs{0x2014F630U, 0x20109120U};
        std::optional<Sm3dlPicaDisplayTransferSubmission> lastTop = mmTransfers[0x20109120U];
        uint64_t lastTopId = 104U;

        // 1. Frame N upper pass withheld for 0x2014F630; guest flipped early to 0x2014F630
        //    (stale CompletionId 100 < 104). Must hold lastTop (104) and NOT finish a split frame.
        const auto withheldRes = ResolveMonotonicTopTransferSelection(
            mmTransfers, 0x2014F630U, mmTransfers[0x2014F630U], /*candidateWithheld=*/true,
            /*pendingDrawCount=*/67U, lastTopId, lastTop, topOutputs);
        Require(!withheldRes.ShouldFinishFrame && withheldRes.Selection.CompletionId == 104U &&
                    withheldRes.Selection.OutputPhysicalAddress == 0x20109120U,
                "withheld upper transfer must hold previous top frame instead of stepping backwards");
        Require(ResolveMonotonicTopTransferCompletionId(
                    mmTransfers, 0x2014F630U, mmTransfers[0x2014F630U], true, lastTopId, topOutputs) == 104U,
                "withheld upper transfer must not report a step transition");

        // 2. Lower HUD pass finishes and releases Frame N to 0x2014F630 (CompletionId 108 > 104).
        mmTransfers[0x2014F630U] = topSub(0x2014F630U, 108U);
        const auto releasedRes = ResolveMonotonicTopTransferSelection(
            mmTransfers, 0x2014F630U, mmTransfers[0x2014F630U], /*candidateWithheld=*/false,
            /*pendingDrawCount=*/73U, lastTopId, lastTop, topOutputs);
        Require(releasedRes.ShouldFinishFrame && releasedRes.Selection.CompletionId == 108U &&
                    releasedRes.Selection.OutputPhysicalAddress == 0x2014F630U,
                "released composed upper transfer must advance and finish frame atomically");
        Require(ResolveMonotonicTopTransferCompletionId(
                    mmTransfers, 0x2014F630U, mmTransfers[0x2014F630U], false, lastTopId, topOutputs) == 108U,
                "released composed upper transfer must advance step completion id");

        // 3. Pair-mode two-refresh case: Refresh 0 finished Frame N into 0x2014F630 (108),
        //    Refresh 1 started Frame N+1 and withheld 0x20109120 (stale 104 == lastTopId).
        //    Must promote completed 0x2014F630 (108) without waiting an extra host frame.
        const auto pairRes = ResolveMonotonicTopTransferSelection(
            mmTransfers, 0x20109120U, mmTransfers[0x20109120U], /*candidateWithheld=*/true,
            /*pendingDrawCount=*/140U, lastTopId, lastTop, topOutputs);
        Require(pairRes.ShouldFinishFrame && pairRes.Selection.CompletionId == 108U &&
                    pairRes.Selection.OutputPhysicalAddress == 0x2014F630U,
                "pair-mode withheld next buffer must present the completed other top buffer immediately");
        Require(ResolveMonotonicTopTransferCompletionId(
                    mmTransfers, 0x20109120U, mmTransfers[0x20109120U], true, lastTopId, topOutputs) == 108U,
                "pair-mode completion id must report completed other top buffer");

        // 4. Non-withheld early swap back to stale 104 while 108 is active and draws are pending:
        //    must hold 108 without finishing.
        lastTopId = 108U;
        lastTop = mmTransfers[0x2014F630U];
        const auto earlySwapRes = ResolveMonotonicTopTransferSelection(
            mmTransfers, 0x20109120U, mmTransfers[0x20109120U], /*candidateWithheld=*/false,
            /*pendingDrawCount=*/12U, lastTopId, lastTop, topOutputs);
        Require(!earlySwapRes.ShouldFinishFrame && earlySwapRes.Selection.CompletionId == 108U,
                "non-withheld stale flip with pending draws must hold latest top frame");

        // 5. Static 0-draw buffer flip: must not finish a new frame, but may scan out candidate.
        const auto staticFlipRes = ResolveMonotonicTopTransferSelection(
            mmTransfers, 0x20109120U, mmTransfers[0x20109120U], /*candidateWithheld=*/false,
            /*pendingDrawCount=*/0U, lastTopId, lastTop, topOutputs);
        Require(!staticFlipRes.ShouldFinishFrame && staticFlipRes.Selection.CompletionId == 104U,
                "static 0-draw buffer toggle should not finish a frame");

        // 6. Stereo right-eye transfer with a higher completion ID must be excluded when
        //    the left-eye candidate is withheld (excludeAddress prevents presenting right eye).
        mmTransfers[0x20200000U] = topSub(0x20200000U, 120U);
        const auto stereoRes = ResolveMonotonicTopTransferSelection(
            mmTransfers, 0x20109120U, mmTransfers[0x20109120U], /*candidateWithheld=*/true,
            /*pendingDrawCount=*/50U, lastTopId, lastTop, topOutputs,
            /*excludeAddress=*/0x20200000U);
        Require(!stereoRes.ShouldFinishFrame && stereoRes.Selection.CompletionId == 108U &&
                    stereoRes.Selection.OutputPhysicalAddress == 0x2014F630U,
                "stereo right-eye transfer must not be promoted when left-eye buffer is withheld");
        Require(ResolveMonotonicTopTransferCompletionId(
                    mmTransfers, 0x20109120U, mmTransfers[0x20109120U], true, lastTopId,
                    topOutputs, /*excludeAddress=*/0x20200000U) == 108U,
                "stereo right-eye transfer must not advance monotonic completion id");

        // 7. Internal 240x400 VRAM capture transfer (e.g. 0x18381180, not in
        //    topOutputs) must NEVER be promoted when the real top buffer is withheld;
        //    promoting it splits composed frames into alternating HUD-off / thin_frame
        //    HUD-on frames.
        mmTransfers[0x18381180U] = topSub(0x18381180U, 130U);
        auto swizzledCapture = topSub(0x18300000U, 132U);
        swizzledCapture.Transfer.Flags |= 0x20U;
        mmTransfers[0x18300000U] = swizzledCapture;
        const auto vramCaptureRes = ResolveMonotonicTopTransferSelection(
            mmTransfers, 0x20109120U, mmTransfers[0x20109120U], /*candidateWithheld=*/true,
            /*pendingDrawCount=*/83U, lastTopId, lastTop, topOutputs);
        Require(!vramCaptureRes.ShouldFinishFrame && vramCaptureRes.Selection.CompletionId == 108U &&
                    vramCaptureRes.Selection.OutputPhysicalAddress == 0x2014F630U,
                "unknown 240x400 VRAM capture transfer must not hijack withheld top transfer");
        Require(ResolveMonotonicTopTransferCompletionId(
                    mmTransfers, 0x20109120U, mmTransfers[0x20109120U], true, lastTopId,
                    topOutputs) == 108U,
                "unknown 240x400 VRAM capture transfer must not advance completion id");
    }
}

void TestCpuFramebufferDecodeAndPlacement() {
    using namespace Sm3dlNativeGame;
    // Aspect-fit viewport placement (5:3 top screen in 16:9 / tall windows).
    const auto vp1080 = Sm3dlPlanCpuFramebufferViewport(1920U, 1080U, 400U, 240U);
    Require(vp1080.X == 60 && vp1080.Y == 0 && vp1080.Width == 1800 && vp1080.Height == 1080,
            "1080p aspect-fit viewport mismatch");
    const auto vp720 = Sm3dlPlanCpuFramebufferViewport(1280U, 720U, 400U, 240U);
    Require(vp720.X == 40 && vp720.Y == 0 && vp720.Width == 1200 && vp720.Height == 720,
            "720p aspect-fit viewport mismatch");
    const auto vpTall = Sm3dlPlanCpuFramebufferViewport(400U, 400U, 400U, 240U);
    Require(vpTall.X == 0 && vpTall.Y == 80 && vpTall.Width == 400 && vpTall.Height == 240,
            "tall-window letterbox viewport mismatch");

    // 2x2 column-major RGB565 with padded stride (8 bytes per column, 2 pixels = 4 bytes).
    // Column 0: y=0 (bottom-left) = red (0xF800), y=1 (top-left) = green (0x07E0)
    // Column 1: y=0 (bottom-right) = blue (0x001F), y=1 (top-right) = white (0xFFFF)
    NativeA32Memory mem;
    std::string err;
    Require(mem.MapRegion({"linear", 0x14000000U, 0x1000U, true, false, {}}, &err), err);
    const std::array<uint8_t, 12> rgb565Bytes{
        0x00, 0xF8, 0xE0, 0x07, 0xAA, 0xAA, 0xAA, 0xAA, // col 0 + 4B padding
        0x1F, 0x00, 0xFF, 0xFF                          // col 1
    };
    Require(mem.WriteBytes(0x14000100U, rgb565Bytes), "cannot write rgb565 test fb");
    uint32_t addrLeft = 0x14000100U;
    uint32_t addrRight = 0x14000100U;
    const uint32_t stride = 8U;
    const uint32_t format = 0x122U; // RGB565 with upper flags set
    std::vector<uint8_t> raw;
    uint64_t fp1 = 0U;
    bool nonZero = false;
    Require(Sm3dlReadCpuFramebufferRaw(mem, addrLeft, addrRight, stride, format, 2U, 2U, raw, &fp1, &nonZero) && nonZero,
            "RGB565 CPU framebuffer read failed");
    std::vector<uint8_t> rgba;
    Require(Sm3dlDecodeCpuFramebufferRawToRgba8(raw, 2U, 2U, stride, format, rgba) &&
                rgba.size() == 16U,
            "RGB565 CPU framebuffer decode failed");
    // Row 0 (top): (0,0)=green, (1,0)=white
    Require(rgba[0] == 0U && rgba[1] == 255U && rgba[2] == 0U && rgba[3] == 255U,
            "top-left RGB565 pixel mismatch");
    Require(rgba[4] == 255U && rgba[5] == 255U && rgba[6] == 255U && rgba[7] == 255U,
            "top-right RGB565 pixel mismatch");
    // Row 1 (bottom): (0,1)=red, (1,1)=blue
    Require(rgba[8] == 255U && rgba[9] == 0U && rgba[10] == 0U && rgba[11] == 255U,
            "bottom-left RGB565 pixel mismatch");
    Require(rgba[12] == 0U && rgba[13] == 0U && rgba[14] == 255U && rgba[15] == 255U,
            "bottom-right RGB565 pixel mismatch");

    // AddressLeft unmapped falls back to AddressRight; both unmapped returns false.
    addrLeft = 0x19000000U;
    uint64_t fp2 = 0U;
    Require(Sm3dlReadCpuFramebufferRaw(mem, addrLeft, addrRight, stride, format, 2U, 2U, raw, &fp2) && fp2 == fp1,
            "AddressRight fallback failed");
    addrRight = 0x19000000U;
    Require(!Sm3dlReadCpuFramebufferRaw(mem, addrLeft, addrRight, stride, format, 2U, 2U, raw),
            "unmapped CPU framebuffer should fail cleanly");

    // Verify RGBA8 (0), BGR8 (1), RGB5A1 (3), RGBA4 (4) single-pixel decodes.
    const std::array<uint8_t, 4> rgba8Src{0x00, 0x33, 0x66, 0x99}; // A,B,G,R
    Require(Sm3dlDecodeCpuFramebufferRawToRgba8(rgba8Src, 1U, 1U, 4U, 0U, rgba) &&
                rgba[0] == 0x99U && rgba[1] == 0x66U && rgba[2] == 0x33U && rgba[3] == 0xFFU,
            "RGBA8 CPU framebuffer decode mismatch");
    const std::array<uint8_t, 3> bgr8Src{0x11, 0x22, 0x33}; // B,G,R
    Require(Sm3dlDecodeCpuFramebufferRawToRgba8(bgr8Src, 1U, 1U, 3U, 1U, rgba) &&
                rgba[0] == 0x33U && rgba[1] == 0x22U && rgba[2] == 0x11U && rgba[3] == 0xFFU,
            "BGR8 CPU framebuffer decode mismatch");
    const std::array<uint8_t, 2> rgb5a1Src{0x00, 0xF8}; // R=31,G=0,B=0,A=0 -> opaque red
    Require(Sm3dlDecodeCpuFramebufferRawToRgba8(rgb5a1Src, 1U, 1U, 2U, 3U, rgba) &&
                rgba[0] == 0xFFU && rgba[1] == 0x00U && rgba[2] == 0x00U && rgba[3] == 0xFFU,
            "RGB5A1 CPU framebuffer decode mismatch");
    const std::array<uint8_t, 2> rgba4Src{0xF0, 0x0F}; // R=0,G=15,B=15,A=0 -> opaque cyan
    Require(Sm3dlDecodeCpuFramebufferRawToRgba8(rgba4Src, 1U, 1U, 2U, 4U, rgba) &&
                rgba[0] == 0x00U && rgba[1] == 0xFFU && rgba[2] == 0xFFU && rgba[3] == 0xFFU,
            "RGBA4 CPU framebuffer decode mismatch");
}

void TestGlidingScanoutCrop() {
    // A rectangle in parts of a pixel: the exact rectangle is kept beside
    // the whole-pixel crop, in the transfer's portrait coordinates.
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission whole{};
    whole.Transfer.OutputSize = 240U | (320U << 16U);
    Sm3dlNativeGame::ApplyGlidingScanoutCrop(whole, 100.0F, 60.0F, 200.0F, 140.0F);
    Require(whole.ScanoutCropX == 100U && whole.ScanoutCropY == 100U && whole.ScanoutCropWidth == 80U &&
                whole.ScanoutCropHeight == 100U && whole.ScanoutSourceX == 100.0F && whole.ScanoutSourceY == 100.0F &&
                whole.ScanoutSourceWidth == 80.0F && whole.ScanoutSourceHeight == 100.0F,
            "a gliding crop on whole pixels is the plain crop");
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission half{};
    half.Transfer.OutputSize = 240U | (320U << 16U);
    Sm3dlNativeGame::ApplyGlidingScanoutCrop(half, 100.5F, 60.25F, 200.5F, 140.25F);
    Require(half.ScanoutSourceX == 99.75F && half.ScanoutSourceY == 100.5F && half.ScanoutSourceWidth == 80.0F &&
                half.ScanoutSourceHeight == 100.0F && half.ScanoutCropWidth == 80U && half.ScanoutCropHeight == 100U,
            "a gliding crop keeps its size wherever it starts");
    // Reaching past the screen: the exact rectangle is kept, the whole-pixel
    // crop is the part on the screen.
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission past{};
    past.Transfer.OutputSize = 240U | (320U << 16U);
    Sm3dlNativeGame::ApplyGlidingScanoutCrop(past, 100.0F, -26.0F, 184.0F, 58.0F);
    Require(past.ScanoutSourceX == 182.0F && past.ScanoutSourceWidth == 84.0F && past.ScanoutSourceY == 100.0F &&
                past.ScanoutSourceHeight == 84.0F && past.ScanoutCropX == 182U && past.ScanoutCropWidth == 58U,
            "a gliding crop past the screen keeps its rectangle and crops the part on the screen");
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission padded{};
    padded.Transfer.OutputSize = 256U | (416U << 16U);
    padded.ScanoutCropX = 0U;
    padded.ScanoutCropY = 16U;
    padded.ScanoutCropWidth = 240U;
    padded.ScanoutCropHeight = 320U;
    Sm3dlNativeGame::ApplyGlidingScanoutCrop(padded, 100.5F, 60.0F, 200.5F, 140.0F);
    Require(padded.ScanoutSourceY == 116.5F && padded.ScanoutSourceX == 100.0F && padded.ScanoutCropY == 117U,
            "a gliding crop composes with a padded transfer's own crop");
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission missed{};
    missed.Transfer.OutputSize = 240U | (320U << 16U);
    Sm3dlNativeGame::ApplyGlidingScanoutCrop(missed, 330.0F, 60.0F, 400.0F, 140.0F);
    Require(missed.ScanoutCropWidth == 0U && missed.ScanoutSourceWidth == 0.0F,
            "a rectangle that misses the lower screen is not applied");
}

int main() {
    TestGlidingScanoutCrop();
    TestMovedScissor();
    TestFramebufferTransfer();
    TestCpuFramebufferDecodeAndPlacement();
    Sm3dlNativeGame::NativeA32Memory memory;
    std::string error;
    Require(memory.MapRegion({"linear", 0x14000000U, 0x2000U, true, false, {}},
                             &error),
            error);
    constexpr std::array<uint8_t, 3> indices{2U, 5U, 3U};
    Require(memory.WriteBytes(0x14000080U, indices),
            "cannot write synthetic index buffer");
    std::array<uint8_t, 24> vertices{};
    for (size_t index = 0; index < vertices.size(); ++index) {
        vertices[index] = static_cast<uint8_t>(index + 1U);
    }
    Require(memory.WriteBytes(0x14000100U, vertices),
            "cannot write synthetic vertex buffer");
    std::array<uint8_t, 256> texture{};
    texture.front() = 0x12U;
    Require(memory.WriteBytes(0x14000A00U, texture),
            "cannot write synthetic texture payload");
    std::array<uint8_t, 1280> mipTexture{};
    std::fill(mipTexture.begin(), mipTexture.begin() + 1024U, 0x31U);
    std::fill(mipTexture.begin() + 1024U, mipTexture.end(), 0x72U);
    Require(memory.WriteBytes(0x14000B00U, mipTexture),
            "cannot write synthetic native mip chain");

    Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView physicalMemory(
        memory, {{0x20000000U, 0x14000000U, 0x2000U}});
    Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue queue(
        std::move(physicalMemory), true);
    std::uint32_t transformedTextures = 0U;
    queue.SetTexturePayloadTransform(
        [&](const Sm3dlNativeGame::Sm3dlPicaTextureState& state,
            std::span<std::uint8_t> payload) {
            Require(state.PhysicalAddress == 0x20000A00U &&
                        state.Width == 8U && state.Height == 8U &&
                        state.Format == 0U && payload.size() == texture.size(),
                    "texture transform did not receive decoded PICA identity");
            payload.front() = 0xA5U;
            ++transformedTextures;
        });
    Sm3dlNativeGame::Sm3dlPicaDrawPacket packet{};
    packet.Indexed = true;
    packet.Registers[0x200] = 0x04000000U;
    packet.Registers[0x201] = 0x00000003U;
    packet.Registers[0x202] = 0x00000000U;
    packet.Registers[0x203] = 0x00000100U;
    packet.Registers[0x205] = 0x10040000U;
    packet.Registers[0x227] = 0x00000080U;
    packet.Registers[0x228] = 3U;
    packet.Registers[0x11D] = 0x04000040U;
    packet.Registers[0x080] = 1U;
    packet.Registers[0x082] = (8U << 16U) | 8U;
    packet.Registers[0x085] = 0x04000140U;
    packet.Registers[0x08E] = 0U;
    Require(queue.SubmitDrawPacket(packet, &error), error);
    Require(queue.PendingDraws().size() == 1U,
            "draw submission was not queued");
    const auto& submission = queue.PendingDraws()[0];
    Require(
        submission.Id == 1U && submission.MinimumVertexIndex == 2U &&
            submission.MaximumVertexIndex == 5U && transformedTextures == 1U &&
            submission.Resources.size() == 3U &&
            submission.Resources[0].Kind ==
                Sm3dlNativeGame::Sm3dlPicaResourceKind::IndexBuffer &&
            std::equal(submission.Resources[0].ResolvedBytes().begin(),
                       submission.Resources[0].ResolvedBytes().end(),
                       indices.begin(), indices.end()) &&
            submission.Resources[0].ContentVersionAvailable &&
            submission.Resources[1].Kind ==
                Sm3dlNativeGame::Sm3dlPicaResourceKind::VertexLoader &&
            submission.Resources[1].PhysicalAddress == 0x20000108U &&
            submission.Resources[1].FirstElement == 2U &&
            submission.Resources[1].ResolvedBytes().size() == 16U &&
            submission.Resources[1].ResolvedBytes().front() == 9U &&
            submission.Resources[1].ResolvedBytes().back() == 24U &&
            submission.Resources[1].ContentVersionAvailable &&
            submission.Resources[2].Kind ==
                Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture &&
            submission.Resources[2].PhysicalAddress == 0x20000A00U &&
            submission.Resources[2].ResolvedBytes().size() == texture.size() &&
            submission.Resources[2].ResolvedBytes().front() == 0xA5U &&
            submission.Resources[2].ContentHashAvailable,
        "draw resources were not snapshotted at native submission time");
    const auto taken = queue.TakePendingDraws();
    Require(taken.size() == 1U && queue.PendingDraws().empty(),
            "draw submission queue did not drain");

    Require(queue.SubmitInterruptAfterGpuWork(
                Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d, &error),
            error);
    Require(queue.PendingCompletions().size() == 1U &&
                queue.PendingCompletions()[0].Id == 1U &&
                queue.PendingCompletions()[0].AfterDrawSubmissionId ==
                    taken[0].Id &&
                queue.PendingCompletions()[0].Interrupt ==
                    Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d,
            "PICA completion was not ordered after the captured draw");
    const auto completions = queue.TakePendingCompletions();
    Require(completions.size() == 1U && queue.PendingCompletions().empty(),
            "PICA completion queue did not drain");

    bool deferredToGpu = false;
    Require(queue.SubmitDisplayTransfer(
                {0x14000200U, 0x14000300U, 0x00100010U, 0x00100010U, 0U},
                &deferredToGpu, &error),
            error);
    Require(deferredToGpu && queue.PendingDisplayTransfers().size() == 1U &&
                queue.PendingDisplayTransfers()[0].CompletionId == 2U &&
                queue.PendingDisplayTransfers()[0].InputPhysicalAddress ==
                    0x20000200U &&
                queue.PendingDisplayTransfers()[0].OutputPhysicalAddress ==
                    0x20000300U &&
                queue.PendingDisplayTransfers()[0].AfterDrawSubmissionId ==
                    taken[0].Id,
            "GPU-backed display transfer was not captured by physical address");
    const auto transfers = queue.TakePendingDisplayTransfers();
    Require(transfers.size() == 1U &&
                queue.PendingDisplayTransfers().empty(),
            "PICA display transfer queue did not drain");

    Require(queue.SubmitDisplayTransfer(
                {0x14000400U, 0x14000500U, 0x00100010U, 0x00100010U, 0U},
                &deferredToGpu, &error) &&
                !deferredToGpu,
            "non-render-target transfer must remain on the CTR CPU path");

    Sm3dlNativeGame::Sm3dlPicaMemoryFillCommand fillCommand;
    fillCommand.Fills[0] =
        {0x14000600U, 0x14000700U, 0xAABBCCDDU, 0x0201U};
    fillCommand.Fills[1] =
        {0x14000800U, 0x14000900U, 0x00112233U, 0x0101U};
    Require(queue.SubmitMemoryFill(fillCommand, &deferredToGpu, &error) &&
                deferredToGpu && queue.PendingMemoryFills().size() == 2U,
            "mapped dual PICA memory fill was not deferred to the GPU");
    const auto& fills = queue.PendingMemoryFills();
    Require(fills[0].BeforeDrawSubmissionId == 2U &&
                fills[0].StartPhysicalAddress == 0x20000600U &&
                fills[0].EndPhysicalAddress == 0x20000700U &&
                fills[0].CompletionId == 0U &&
                !fills[0].Interrupt.has_value() &&
                fills[1].CompletionId == 3U &&
                fills[1].Interrupt ==
                    Sm3dlNativeGame::Sm3dlPicaInterruptId::Psc0,
            "dual PICA memory fill ordering or PSC0 completion is wrong");
    const auto takenFills = queue.TakePendingMemoryFills();
    Require(takenFills.size() == 2U && queue.PendingMemoryFills().empty(),
            "PICA memory fill queue did not drain");

    Require(queue.SubmitDrawPacket(packet, &error), error);
    Require(queue.SubmitInterruptAfterGpuWork(
                Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d, &error),
            error);
    Require(queue.SubmitDisplayTransfer(
                {0x14000200U, 0x14000300U, 0x00100010U, 0x00100010U, 0U},
                &deferredToGpu, &error) && deferredToGpu,
            error);
    Require(queue.SubmitMemoryFill(fillCommand, &deferredToGpu, &error) &&
                deferredToGpu,
            error);
    auto batch = queue.TakePendingBatch();
    Require(batch.Draws.size() == 1U && batch.Completions.size() == 1U &&
                batch.DisplayTransfers.size() == 1U &&
                batch.MemoryFills.size() == 2U && queue.IsQuiescent(),
            "atomic PICA submission batch did not drain every queue");

    queue.SetRuntimeProfilingEnabled(true);
    Require(queue.SubmitDrawPacket(packet, &error), error);
    const auto cachedIndices =
        queue.PendingDraws().front().Resources[0].SharedBytes;
    const auto cachedVertices =
        queue.PendingDraws().front().Resources[1].SharedBytes;
    const uint64_t cachedVertexVersion =
        queue.PendingDraws().front().Resources[1].ContentVersion;
    const auto cachedTexture =
        queue.PendingDraws().front().Resources.back().SharedBytes;
    const uint64_t cachedHash =
        queue.PendingDraws().front().Resources.back().ContentHash;
    Require(cachedTexture != nullptr && transformedTextures == 1U,
            "unchanged native texture did not reuse its immutable snapshot");
    queue.TakePendingDraws();

    constexpr std::array<uint8_t, 1> changedVertexByte{0x6DU};
    Require(memory.WriteBytes(0x14000109U, changedVertexByte),
            "cannot mutate synthetic vertex payload");
    constexpr std::array<uint8_t, 1> changedTextureByte{0x7EU};
    Require(memory.WriteBytes(0x14000A01U, changedTextureByte),
            "cannot mutate synthetic texture payload");
    Require(queue.SubmitDrawPacket(packet, &error), error);
    const auto& changedResource =
        queue.PendingDraws().front().Resources.back();
    const auto &changedVertexResource =
        queue.PendingDraws().front().Resources[1];
    const uint64_t changedIndexVersion =
        queue.PendingDraws().front().Resources[0].ContentVersion;
    const uint64_t changedVertexVersion =
        changedVertexResource.ContentVersion;
    const uint64_t changedTextureHash = changedResource.ContentHash;
    Require(queue.PendingDraws().front().Resources[0].SharedBytes ==
                    cachedIndices &&
                changedVertexResource.SharedBytes != cachedVertices &&
                changedVertexResource.ResolvedBytes()[1] == 0x6DU &&
                changedVertexResource.ContentVersion != cachedVertexVersion &&
                changedResource.SharedBytes != cachedTexture &&
                changedResource.ResolvedBytes()[1] == 0x7EU &&
                changedResource.ContentHash != cachedHash &&
                transformedTextures == 2U,
            "native geometry or texture snapshot versioning is incorrect");
    queue.TakePendingDraws();

    const auto savedSubmissionState = queue.CaptureState();
    Require(savedSubmissionState.at("format") ==
                "sm3dl_native_pica_submission_state_v4" &&
                !savedSubmissionState.at("geometry_snapshot_cache").empty() &&
                !savedSubmissionState.at("texture_snapshot_cache").empty(),
            "portable PICA snapshot caches were not captured");
    Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView snapshottedMemory(
        memory, {{0x20000000U, 0x14000000U, 0x2000U}});
    Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue snapshottedQueue(
        std::move(snapshottedMemory), true);
    Require(snapshottedQueue.RestoreState(savedSubmissionState, &error),
            error);
    constexpr std::array<uint32_t, 1> restoredGpuTargets{0x20000200U};
    snapshottedQueue.RestoreGpuColorRenderTargetOwnership(
        restoredGpuTargets);
    deferredToGpu = false;
    bool snapshottedCpuCopySuppressed = true;
    Require(snapshottedQueue.SubmitDisplayTransfer(
                {0x14000200U, 0x14000300U, 0x00100010U,
                 0x00100010U, 0U},
                &deferredToGpu, &error,
                &snapshottedCpuCopySuppressed) &&
                deferredToGpu && !snapshottedCpuCopySuppressed &&
                snapshottedQueue.PendingDisplayTransfers().size() == 1U,
            "restored GPU snapshot did not reacquire transfer ownership");

    Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView restoredMemory(
        memory, {{0x20000000U, 0x14000000U, 0x2000U}});
    Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue restoredQueue(
        std::move(restoredMemory), true);
    restoredQueue.SetTexturePayloadTransform(
        [](const Sm3dlNativeGame::Sm3dlPicaTextureState&,
           std::span<std::uint8_t> payload) { payload.front() = 0xA5U; });
    Require(restoredQueue.RestoreState(savedSubmissionState, &error), error);
    deferredToGpu = true;
    bool cpuCopySuppressed = false;
    Require(restoredQueue.SubmitDisplayTransfer(
                {0x14000200U, 0x14000300U, 0x00100010U, 0x00100010U, 0U},
                &deferredToGpu, &error, &cpuCopySuppressed) &&
                !deferredToGpu &&
                cpuCopySuppressed &&
                restoredQueue.PendingDisplayTransfers().empty(),
            "restored host-only render target was treated as live GPU state");
    Require(restoredQueue.SubmitDrawPacket(packet, &error), error);
    const auto& restoredDraw = restoredQueue.PendingDraws().front();
    Require(restoredDraw.Resources[0].ContentVersion ==
                    changedIndexVersion &&
                restoredDraw.Resources[1].ContentVersion ==
                    changedVertexVersion &&
                restoredDraw.Resources.back().ContentHash ==
                    changedTextureHash &&
                restoredQueue.PendingDisplayTransfers().size() == 1U &&
                !restoredQueue.PendingDisplayTransfers()[0].SignalInterrupt,
            "restored cache identities or display transfer replay diverged");
    restoredQueue.TakePendingDraws();
    restoredQueue.TakePendingDisplayTransfers();
    cpuCopySuppressed = true;
    Require(restoredQueue.SubmitDisplayTransfer(
                {0x14000200U, 0x14000300U, 0x00100010U, 0x00100010U, 0U},
                &deferredToGpu, &error, &cpuCopySuppressed) &&
                deferredToGpu &&
                !cpuCopySuppressed &&
                restoredQueue.PendingDisplayTransfers().size() == 1U &&
                restoredQueue.PendingDisplayTransfers()[0].SignalInterrupt,
            "post-restore draw did not re-establish GPU transfer ownership");

    Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView mipMemory(
        memory, {{0x20000000U, 0x14000000U, 0x2000U}});
    Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue mipQueue(
        std::move(mipMemory), true);
    auto mipPacket = packet;
    mipPacket.Registers[0x082] = (16U << 16U) | 16U;
    mipPacket.Registers[0x083] =
        (1U << 1U) | (1U << 2U) | (1U << 24U);
    mipPacket.Registers[0x084] =
        0x1F00U | (1U << 16U) | (1U << 24U);
    mipPacket.Registers[0x085] = 0x04000160U;
    Require(mipQueue.SubmitDrawPacket(mipPacket, &error), error);
    const auto& mipDraw = mipQueue.PendingDraws().front();
    const auto& mipState = mipDraw.State.Textures[0];
    const auto& mipResource = mipDraw.Resources.back();
    Require(mipState.MipLinear && mipState.LodBiasRaw == -256 &&
                mipState.MinMipLevel == 1U &&
                mipState.MaxMipLevel == 1U &&
                Sm3dlNativeGame::Sm3dlPicaTextureMipLevelCount(mipState) ==
                    2U &&
                mipResource.ResolvedBytes().size() == mipTexture.size() &&
                mipResource.ResolvedBytes()[1023] == 0x31U &&
                mipResource.ResolvedBytes()[1024] == 0x72U,
            "native PICA mip chain was not captured as one texture resource");

    // An enabled unit without texels (zero size, format 14) is drawn as a
    // disabled unit (Azahar's null surface) instead of failing the draw.
    for (const uint32_t format : {0U, 14U}) {
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView emptyMemory(
            memory, {{0x20000000U, 0x14000000U, 0x2000U}});
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue emptyQueue(
            std::move(emptyMemory), true);
        auto emptyPacket = packet;
        emptyPacket.Registers[0x082] = format == 0U ? 0U : ((8U << 16U) | 8U);
        emptyPacket.Registers[0x08E] = format;
        Require(emptyQueue.SubmitDrawPacket(emptyPacket, &error), error);
        const auto& emptyDraw = emptyQueue.PendingDraws().front();
        Require(!emptyDraw.State.Textures[0].Enabled && emptyDraw.Resources.size() == 2U &&
                    emptyDraw.Resources.back().Kind !=
                        Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture &&
                    emptyQueue.InvalidTexturesDisabled() == 1U,
                "a texture without texels is drawn as a disabled unit");
    }
    // So is a texture whose texels lie outside mapped guest memory.
    {
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView unmappedMemory(
            memory, {{0x20000000U, 0x14000000U, 0x2000U}});
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue unmappedQueue(
            std::move(unmappedMemory), true);
        auto unmappedPacket = packet;
        unmappedPacket.Registers[0x085] = 0x20100000U >> 3U;
        Require(unmappedQueue.SubmitDrawPacket(unmappedPacket, &error), error);
        const auto& unmappedDraw = unmappedQueue.PendingDraws().front();
        Require(!unmappedDraw.State.Textures[0].Enabled && unmappedDraw.Resources.size() == 2U &&
                    unmappedDraw.Resources.back().Kind !=
                        Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture &&
                    unmappedQueue.InvalidTexturesDisabled() == 1U,
                "a texture outside mapped guest memory is drawn as a disabled unit");
    }
    // The shared font past the heap: physical 0x24000000 + n is guest
    // 0x18000000 + n (FCRAM's linear window), where APT:GetSharedFont maps it.
    {
        Require(memory.MapRegion({"shared_font", 0x18000000U, 0x1000U, true, false, {}},
                                 &error),
                error);
        Require(memory.WriteBytes(0x18000000U, texture), "cannot write shared font texels");
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView fontMemory(
            memory, {{0x20000000U, 0x14000000U, 0x2000U}});
        Require(fontMemory.Translate(0x24000010U, 16U) == std::optional<uint32_t>(0x18000010U) &&
                    !fontMemory.Translate(0x20100000U, 16U).has_value() &&
                    !fontMemory.Translate(0x27FFF000U, 0x2000U).has_value(),
                "FCRAM's linear window does not reach the shared font");
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue fontQueue(std::move(fontMemory), true);
        auto fontPacket = packet;
        fontPacket.Registers[0x085] = 0x24000000U >> 3U;
        Require(fontQueue.SubmitDrawPacket(fontPacket, &error), error);
        const auto& fontDraw = fontQueue.PendingDraws().front();
        Require(fontDraw.State.Textures[0].Enabled && fontQueue.InvalidTexturesDisabled() == 0U &&
                    fontDraw.Resources.back().Kind ==
                        Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture,
                "a texture in the shared font (physical 0x24000000) was not captured");
        // A heap seen elsewhere (not at 0x14000000) keeps its own size.
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView otherBase(
            memory, {{0x20000000U, 0x30000000U, 0x2000U}});
        Require(!otherBase.Translate(0x24000000U, 16U).has_value(),
                "a heap not at 0x14000000 was widened to the linear window");
    }

    const uint64_t baseHash =
        Sm3dlNativeGame::HashSm3dlPicaSnapshot(mipResource.ResolvedBytes().first(1024U));
    Require(mipResource.BaseLevelContentHashAvailable &&
                mipResource.BaseLevelContentHash == baseHash &&
                mipResource.ContentHash != baseHash,
            "snapshot did not version the base mip independently");
    const auto payload = mipResource.SharedBytes;
    mipQueue.TakePendingDraws();
    Require(mipQueue.SubmitDrawPacket(mipPacket, &error), error);
    Require(mipQueue.PendingDraws().front().Resources.back().SharedBytes == payload &&
                mipQueue.PendingDraws().front().Resources.back().BaseLevelContentHash == baseHash,
            "unchanged mip payload lost its cached base identity");
    mipQueue.TakePendingDraws();
    const auto mipSave = mipQueue.CaptureState();
    Require(mipQueue.RestoreState(mipSave, &error), error);
    Require(mipQueue.SubmitDrawPacket(mipPacket, &error), error);
    Require(mipQueue.PendingDraws().front().Resources.back().BaseLevelContentHash == baseHash,
            "savestate restore did not rebuild the derived mip identity");
    mipQueue.TakePendingDraws();
    const std::array<uint8_t, 1> changedBase{0x27U};
    Require(memory.WriteBytes(0x14000B00U, changedBase), "cannot change base mip");
    Require(mipQueue.SubmitDrawPacket(mipPacket, &error), error);
    Require(mipQueue.PendingDraws().front().Resources.back().BaseLevelContentHash != baseHash,
            "changed mip payload retained a stale base identity");

    Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue copyQueue(
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView(memory, {{0x20000000U, 0x14000000U, 0x2000U}}), true);
    copyQueue.BindGuestWriteObservation(
        [](uint32_t, size_t) { return true; });
    Require(copyQueue.SubmitDrawPacket(packet, &error), error);
    Sm3dlNativeGame::Sm3dlNativePicaFrontend copyFrontend(&copyQueue);
    const Sm3dlNativeGame::Sm3dlGspCommandPacket rawCopy{
        4U, {0x14000200U, 0x14000500U, 64U, 0U, 0x00010002U, 12U, 0U}};
    Require(copyFrontend.SubmitGspCommand(rawCopy, {}, &error, &deferredToGpu) &&
                deferredToGpu,
            error);
    const auto rawTransfers = copyQueue.TakePendingDisplayTransfers();
    Require(rawTransfers.size() == 1 && rawTransfers[0].Transfer.TextureCopyBytes == 64U &&
                rawTransfers[0].Transfer.InputSize == 0U && rawTransfers[0].Transfer.OutputSize == 0x00010002U &&
                rawTransfers[0].AfterDrawSubmissionId == copyQueue.PendingDraws().front().Id,
            "raw copy lost its operation or command ordering");
    // --- a 2x1 tiled display transfer out of a raw-copy-owned source stays on the GPU ---
    for (const bool gpuCopyTransfers : {false, true}) {
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue bloomQueue(
            Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView(memory, {{0x20000000U, 0x14000000U, 0x2000U}}), true);
        bloomQueue.BindGuestWriteObservation([](uint32_t, size_t) { return true; });
        bloomQueue.SetGpuRawCopyDisplayTransfers(gpuCopyTransfers);
        Require(bloomQueue.SubmitDrawPacket(packet, &error), error);
        bool bloomDeferred = false;
        Require(bloomQueue.SubmitDisplayTransfer({0x14000200U, 0x14000C00U, 0U, 0x00000020U, 12U, 512U},
                                                 &bloomDeferred, &error) &&
                    bloomDeferred,
                error);
        bloomDeferred = false;
        bool cpuSuppressed = false;
        Require(bloomQueue.SubmitDisplayTransfer({0x14000C00U, 0x14001400U, 0x00080010U, 0x00080010U, 0x01000020U, 0U},
                                                 &bloomDeferred, &error, &cpuSuppressed),
                error);
        const auto bloomTransfers = bloomQueue.TakePendingDisplayTransfers();
        const auto gpuTransfer =
            std::find_if(bloomTransfers.begin(), bloomTransfers.end(),
                         [](const auto& t) { return !t.InputCopyReferences.empty(); });
        if (!gpuCopyTransfers) {
            Require(gpuTransfer == bloomTransfers.end() && !cpuSuppressed,
                    "a copy-owned display transfer ran on the GPU while disabled");
            continue;
        }
        Require(gpuTransfer != bloomTransfers.end() && bloomDeferred && cpuSuppressed,
                "a copy-owned 2x1 display transfer must stay GPU-deferred with CPU copy suppressed");
        uint64_t covered = 0U;
        for (const auto& reference : gpuTransfer->InputCopyReferences) {
            covered += reference.ByteCount;
        }
        Require(gpuTransfer->InputPhysicalAddress == 0x20000C00U &&
                    gpuTransfer->OutputPhysicalAddress == 0x20001400U && gpuTransfer->SignalInterrupt &&
                    covered == 512U && gpuTransfer->InputCopyReferences.front().CompletionId == 1U,
                "GPU copy transfer lost its source producers or FIFO PPF completion flag");
    }
    // --- raw copy provenance: explicit producers through snapshot and restore ---
    const auto textureReferences =
        [](const Sm3dlNativeGame::Sm3dlPicaDrawSubmission& draw) {
            return draw.Resources.back().CopyReferences;
        };
    Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue provenanceQueue(
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView(
            memory, {{0x20000000U, 0x14000000U, 0x2000U}}),
        true);
    bool observationAvailable = true;
    provenanceQueue.BindGuestWriteObservation(
        [&](uint32_t, size_t) {
            return observationAvailable;
        });

    Require(provenanceQueue.SubmitDrawPacket(packet, &error), error);
    Require(textureReferences(provenanceQueue.PendingDraws().front()).empty(),
            "a draw before the raw copy claimed GPU copy provenance");
    provenanceQueue.TakePendingDraws();

    deferredToGpu = false;
    Require(provenanceQueue.SubmitDisplayTransfer(
                {0x14000200U, 0x14000A00U, 0U, 0x00010002U, 12U, 64U},
                &deferredToGpu, &error) &&
                deferredToGpu,
            error);

    Require(provenanceQueue.SubmitDrawPacket(packet, &error), error);
    {
        const auto references =
            textureReferences(provenanceQueue.PendingDraws().front());
        Require(references.size() == 2U && references[0].CompletionId == 1U &&
                    references[0].AfterDrawSubmissionId == 1U &&
                    references[0].PhysicalAddress == 0x20000A00U &&
                    references[0].ByteCount == 32U &&
                    references[1].CompletionId == 1U &&
                    references[1].PhysicalAddress == 0x20000A30U &&
                    references[1].ByteCount == 32U,
                "a draw after the raw copy did not reference its exact "
                "destination subranges");
    }
    provenanceQueue.TakePendingDraws();

    // A byte-identical CPU write still owns its bytes: ownership is a write
    // signal, never a byte comparison.
    std::array<uint8_t, 16> sameValue{};
    Require(memory.ReadBytes(0x14000A00U, sameValue),
            "cannot read the raw copy destination");
    Require(memory.WriteBytes(0x14000A00U, sameValue),
            "cannot rewrite the raw copy destination");
    provenanceQueue.NotifyGuestWrite(0x14000A00U, sameValue.size());
    Require(provenanceQueue.SubmitDrawPacket(packet, &error), error);
    {
        const auto references =
            textureReferences(provenanceQueue.PendingDraws().front());
        Require(references.size() == 2U &&
                    references[0].PhysicalAddress == 0x20000A10U &&
                    references[0].ByteCount == 16U &&
                    references[1].PhysicalAddress == 0x20000A30U &&
                    references[1].ByteCount == 32U,
                "a same-value CPU write did not invalidate exactly its own bytes");
    }
    provenanceQueue.TakePendingDraws();

    deferredToGpu = false;
    Require(provenanceQueue.SubmitDisplayTransfer(
                {0x14000200U, 0x14000A00U, 0U, 0x00000002U, 12U, 32U},
                &deferredToGpu, &error) &&
                deferredToGpu,
            error);
    Require(provenanceQueue.SubmitDrawPacket(packet, &error), error);
    {
        const auto references =
            textureReferences(provenanceQueue.PendingDraws().front());
        Require(references.size() == 2U && references[0].CompletionId == 2U &&
                    references[0].PhysicalAddress == 0x20000A00U &&
                    references[0].ByteCount == 32U &&
                    references[1].CompletionId == 1U &&
                    references[1].PhysicalAddress == 0x20000A30U &&
                    references[1].ByteCount == 32U,
                "a newer raw copy did not take only its own bytes from the "
                "older producer");
    }
    provenanceQueue.TakePendingDraws();

    std::vector<Fast::Renderer3ds::PicaTextureCopyReference> liveReferences;
    provenanceQueue.CollectLiveCopyReferences(liveReferences);
    Require(liveReferences.size() == 2U &&
                liveReferences[0].CompletionId == 2U &&
                liveReferences[1].CompletionId == 1U,
            "live copy ownership did not follow the newest producers");
    const auto provenanceState = provenanceQueue.CaptureState();
    Require(provenanceState.at("format") ==
                    "sm3dl_native_pica_submission_state_v4" &&
                provenanceState.at("raw_copy_producers").size() == 2U,
            "raw copy ownership was not persisted with the submission state");

    Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue unobservedProvenanceQueue(
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView(
            memory, {{0x20000000U, 0x14000000U, 0x2000U}}),
        true);
    Require(!unobservedProvenanceQueue.RestoreState(provenanceState, &error) &&
                !error.empty(),
            "restore accepted copy ownership without write observation");
    unobservedProvenanceQueue.BindGuestWriteObservation(
        [](uint32_t, size_t) { return true; });
    Require(unobservedProvenanceQueue.RestoreState(provenanceState, &error),
            error);
    Require(unobservedProvenanceQueue.SubmitDrawPacket(packet, &error), error);
    {
        const auto references = textureReferences(
            unobservedProvenanceQueue.PendingDraws().front());
        Require(references.size() == 2U && references[0].CompletionId == 2U &&
                    references[1].CompletionId == 1U,
                "restore lost the copy provenance of the sampled texture");
    }
    unobservedProvenanceQueue.TakePendingDraws();

    observationAvailable = false;
    deferredToGpu = false;
    Require(!provenanceQueue.SubmitDisplayTransfer(
                {0x14000200U, 0x14000A00U, 0U, 0x00000002U, 12U, 32U},
                &deferredToGpu, &error) &&
                !error.empty(),
            "a raw copy destination that cannot be observed was accepted");
    observationAvailable = true;

    Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue unbindableQueue(
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView(
            memory, {{0x20000000U, 0x14000000U, 0x2000U}}),
        true);
    Require(unbindableQueue.SubmitDrawPacket(packet, &error), error);
    deferredToGpu = false;
    Require(!unbindableQueue.SubmitDisplayTransfer(
                {0x14000200U, 0x14000A00U, 0U, 0x00000002U, 12U, 32U},
                &deferredToGpu, &error) &&
                !error.empty(),
            "a GPU-backed raw copy was accepted without write observation");


    // Cache identity follows observed physical bytes, not unrelated guest
    // writes. Escaped pointers and device materialization must never go stale.
    {
        using namespace Sm3dlNativeGame;
        NativeA32Memory observed(memory);
        Require(observed.MapRegion({"alias", 0x15000000U, 0x2000U, true, false, {}}, &error), error);
        Sm3dlPicaPhysicalMemoryView view(observed, {
            {0x20000000U, 0x14000000U, 0x2000U},
            {0x20000000U, 0x15000000U, 0x2000U}});
        Sm3dlNativePicaSubmissionQueue cached(view, true);
        const auto observer = [&](uint32_t address, size_t size) {
            Require(view.SynchronizeGuestWrite(observed, address, size), "snapshot alias visibility");
            cached.NotifyGuestWrite(address, size);
        };
        const auto registrar = [&](uint32_t address, size_t size) {
            return observed.ObserveWrites(address, size);
        };
        observed.SetWriteObserver(observer);
        cached.BindGuestWriteObservation(registrar);
        Require(cached.SubmitDrawPacket(packet, &error), error);
        const auto original = cached.TakePendingDraws().front();
        cached.SetRuntimeProfilingEnabled(true);
        Require(observed.WriteFast<uint32_t>(0x14001100U, 0x11223344U), "unrelated page write");
        Require(cached.SubmitDrawPacket(packet, &error), error);
        const auto unchanged = cached.TakePendingDraws().front();
        Require(unchanged.Resources[1].SharedBytes == original.Resources[1].SharedBytes &&
                    unchanged.Resources.back().SharedBytes == original.Resources.back().SharedBytes &&
                    cached.RuntimeProfile().GeometrySnapshotComparedBytes == 0U &&
                    cached.RuntimeProfile().TextureSnapshotComparedBytes == 0U,
                "unrelated writes must not rescan immutable resource bytes");

        observed.SetWriteObserver({});
        Require(observed.WriteFast<uint8_t>(0x14000A06U, 0x28U), "write while observation is absent");
        observed.SetWriteObserver(observer);
        cached.BindGuestWriteObservation(registrar);
        Require(cached.SubmitDrawPacket(packet, &error), error);
        const auto rebound = cached.TakePendingDraws().front();
        Require(rebound.Resources.back().ResolvedBytes()[6] == 0x28U &&
                    original.Resources.back().ResolvedBytes()[6] != 0x28U,
                "rebinding observation must not reuse stale source tokens");

        Require(observed.WriteFast<uint8_t>(0x15000109U, 0x4DU), "alias vertex write");
        Require(cached.SubmitDrawPacket(packet, &error), error);
        const auto aliased = cached.TakePendingDraws().front();
        Require(aliased.Resources[1].ResolvedBytes()[1] == 0x4DU &&
                    aliased.Resources[1].ContentVersion != original.Resources[1].ContentVersion &&
                    original.Resources[1].ResolvedBytes()[1] == 0x6DU,
                "alias writes must update the next draw without mutating retained snapshots");
        {
            NativeA32Memory::RangeWatchSuppression materialization(observed);
            Require(observed.WriteFast<uint8_t>(0x14000A05U, 0x3FU), "device texture writeback");
        }
        Require(cached.SubmitDrawPacket(packet, &error), error);
        Require(cached.TakePendingDraws().front().Resources.back().ResolvedBytes()[5] == 0x3FU,
                "device writeback must invalidate CPU snapshot content");

        auto* escaped = observed.GetWritePointer(0x14000109U, 1U);
        Require(escaped != nullptr, "writable resource pointer");
        *escaped = 0x52U;
        Require(cached.SubmitDrawPacket(packet, &error), error);
        Require(cached.TakePendingDraws().front().Resources[1].ResolvedBytes()[1] == 0x52U,
                "first escaped-pointer edit was lost");
        *escaped = 0x61U;
        Require(cached.SubmitDrawPacket(packet, &error), error);
        Require(cached.TakePendingDraws().front().Resources[1].ResolvedBytes()[1] == 0x61U,
                "repeated pointer writes require content comparison, not an observed token");
        const auto saved = cached.CaptureState();
        *escaped = 0x72U;
        Require(cached.RestoreState(saved, &error), error);
        Require(cached.SubmitDrawPacket(packet, &error), error);
        Require(cached.TakePendingDraws().front().Resources[1].ResolvedBytes()[1] == 0x72U,
                "portable metadata must not certify current guest bytes after restore");
        observed.SetWriteObserver({});
    }
    // Real guarded memory, two virtual aliases, and an actual consumer
    // snapshot: submission must not force CPU visibility for GPU sampling.
    {
        using namespace Sm3dlNativeGame;
        NativeA32Memory guarded(memory);
        Require(guarded.MapRegion({"alias", 0x15000000U, 0x2000U, true, false, {}}, &error), error);
        Sm3dlPicaPhysicalMemoryView view(guarded, {
            {0x20000000U, 0x14000000U, 0x2000U},
            {0x20000000U, 0x15000000U, 0x2000U}});
        Sm3dlNativePicaSubmissionQueue deviceQueue(view, true);
        guarded.SetWriteObserver([&](uint32_t address, size_t size) {
            Require(view.SynchronizeGuestWrite(guarded, address, size), "alias write visibility");
            deviceQueue.NotifyGuestWrite(address, size);
        });
        deviceQueue.BindGuestWriteObservation([&](uint32_t address, size_t size) {
            return guarded.ObserveWrites(address, size);
        });
        Require(deviceQueue.SubmitDrawPacket(packet, &error), error);
        deviceQueue.TakePendingDraws();
        Require(deviceQueue.SubmitDisplayTransfer(
                    {0x14000200U, 0x14000A00U, 0U, 0U, 12U, 64U},
                    &deferredToGpu, &error) && deferredToGpu, error);
        const std::array ranges{
            std::pair<uint32_t, size_t>{0x14000A00U, 64U},
            std::pair<uint32_t, size_t>{0x15000A00U, 64U}};
        size_t fetched = 0;
        Require(guarded.DeferWrites(ranges, [&](uint32_t, std::span<uint8_t> bytes) {
            fetched += bytes.size();
            std::fill(bytes.begin(), bytes.end(), 0x6DU);
            return true;
        }), "defer producer through both aliases");
        Require(deviceQueue.SubmitDrawPacket(packet, &error) && fetched == 0, error);
        const auto& resource = deviceQueue.PendingDraws().front().Resources.back();
        Require(!resource.ContentHashAvailable && resource.CopyReferences.size() == 1U &&
                    resource.CopyReferences.front().ByteCount == 64U,
                "GPU sampler must not identify an incomplete CPU payload as native content");
        Require(guarded.WriteFast<uint32_t>(0x15000A04U, 0U) && fetched == 0,
                "same-value alias overwrite must discard only its own device bytes");
        std::array<uint8_t, 64> primary{}, alias{};
        Require(guarded.ReadBytes(0x14000A00U, primary) &&
                    guarded.ReadBytes(0x15000A00U, alias) && primary == alias,
                "both aliases must observe the same partial CPU overwrite");
        std::array<uint8_t, 64> expected;
        expected.fill(0x6D);
        std::fill(expected.begin() + 4, expected.begin() + 8, 0U);
        Require(primary == expected && fetched == 120U,
                "alias materialization must retain untouched producer bytes only");
        // A CPU/device-copy consumer really needs bytes and must serialize the
        // producer before forwarding them; no stale-RAM shortcut for chains.
        Require(guarded.WriteBytes(0x14000B00U, primary), "dependent copy");
        std::array<uint8_t, 64> chained{};
        Require(view.Read(0x20000B00U, chained) && chained == expected,
                "a dependent byte copy must observe the same coherent result");
        guarded.SetWriteObserver({});
    }

    {
        // CMDBUF_JUMP reads by physical address: FCRAM 0x2000xxxx becomes the
        // guest 0x1400xxxx; outside the regions or a misaligned size = failure.
        Sm3dlNativeGame::NativeA32Memory jumpMemory;
        Require(jumpMemory.MapRegion(
                    {"linear", 0x14000000U, 0x2000U, true, false, {}}, &error) &&
                    jumpMemory.Write32(0x14000800U, 0xAABBCCDDU) &&
                    jumpMemory.Write32(0x14000804U, 0x000F0041U),
                "cannot map the command buffer jump memory");
        const Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView jumpView(
            jumpMemory, {{0x20000000U, 0x14000000U, 0x2000U}});
        const auto reader =
            Sm3dlNativeGame::MakeSm3dlPicaCommandBufferReader(jumpView);
        std::vector<uint32_t> words;
        uint32_t guest = 0;
        Require(reader(0x20000800U, 8U, words, guest) && guest == 0x14000800U &&
                    words == std::vector<uint32_t>{0xAABBCCDDU, 0x000F0041U},
                "the command buffer reader did not read the physical buffer");
        Require(!reader(0x30000000U, 8U, words, guest) &&
                    !reader(0x20000800U, 6U, words, guest),
                "the command buffer reader accepted an unmapped or odd buffer");
    }

    {
        // SM3DL, 2026-11-06: a savestate wrote every known render target back
        // over guest memory, also a 64x64 target the game had abandoned and
        // reused as heap, and the restored game called a "vtable" made of
        // pixels. A target the CPU wrote after its last draw is not the GPU's.
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue targetQueue(
            Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView(
                memory, {{0x20000000U, 0x14000000U, 0x2000U}}),
            true);
        auto targetPacket = packet;
        targetPacket.Registers[0x11E] = (7U << 12U) | 8U;  // 8x8
        targetPacket.Registers[0x11C] = 0x04000300U;       // depth 0x20001800
        Require(targetQueue.SubmitDrawPacket(targetPacket, &error), error);
        Require(!targetQueue.RenderTargetWrittenSinceDraw(0x20000200U) &&
                    !targetQueue.RenderTargetWrittenSinceDraw(0x20001800U),
                "a target the CPU never wrote counted as written");
        Require(!targetQueue.RenderTargetWrittenSinceDraw(0x20000000U),
                "an address no draw targeted counted as a written target");
        const std::array<uint8_t, 4> heapObject{0x04U, 0x21U, 0x04U, 0x29U};
        Require(memory.WriteBytes(0x140002FCU, heapObject), "cannot reuse the target");
        Require(targetQueue.RenderTargetWrittenSinceDraw(0x20000200U) &&
                    !targetQueue.RenderTargetWrittenSinceDraw(0x20001800U),
                "a CPU write inside the color target was not noticed");
        Require(targetQueue.SubmitDrawPacket(targetPacket, &error), error);
        Require(!targetQueue.RenderTargetWrittenSinceDraw(0x20000200U),
                "a new draw did not make the target the GPU's again");
    }

    {
        // Stamps of draws inside command-list batches reuse the last range
        // generation while the global write certificate is unchanged
        // (RenderTargetGenerationLocked). A CPU write between batches must
        // reach the next stamp, and a reused stamp must not hide a later write.
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue batchQueue(
            Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView(
                memory, {{0x20000000U, 0x14000000U, 0x2000U}}),
            true);
        auto targetPacket = packet;
        targetPacket.Registers[0x11E] = (7U << 12U) | 8U;  // 8x8
        targetPacket.Registers[0x11C] = 0x04000300U;       // depth 0x20001800
        const auto batchedDraws = [&](size_t count) {
            batchQueue.BeginCommandListBatch();
            for (size_t draw = 0; draw < count; ++draw) {
                Require(batchQueue.SubmitDrawPacket(targetPacket, &error), error);
            }
            batchQueue.EndCommandListBatch();
        };
        const std::array<uint8_t, 4> pixels{0x11U, 0x22U, 0x33U, 0x44U};
        batchedDraws(2U);
        batchedDraws(1U);
        Require(!batchQueue.RenderTargetWrittenSinceDraw(0x20000200U) &&
                    !batchQueue.RenderTargetWrittenSinceDraw(0x20001800U),
                "batched draws with no CPU write counted as written");
        Require(memory.WriteBytes(0x14000200U, pixels), "cannot write the color target");
        Require(batchQueue.RenderTargetWrittenSinceDraw(0x20000200U),
                "a CPU write after batched draws was not noticed");
        batchedDraws(1U);
        Require(!batchQueue.RenderTargetWrittenSinceDraw(0x20000200U),
                "a batch after a CPU write kept the stamp from before the write");
        batchedDraws(3U);
        Require(memory.WriteBytes(0x14001804U, pixels), "cannot write the depth target");
        Require(batchQueue.RenderTargetWrittenSinceDraw(0x20001800U) &&
                    !batchQueue.RenderTargetWrittenSinceDraw(0x20000200U),
                "a reused depth stamp hid a later CPU write");
        Require(batchQueue.SubmitDrawPacket(targetPacket, &error), error);
        Require(!batchQueue.RenderTargetWrittenSinceDraw(0x20001800U),
                "a draw outside a batch after a CPU write kept the old depth stamp");
        Require(memory.WriteBytes(0x140002F0U, pixels), "cannot write the color target");
        batchedDraws(1U);
        Require(!batchQueue.RenderTargetWrittenSinceDraw(0x20000200U),
                "a batch after an unbatched draw and a CPU write kept the old stamp");
    }

    {
        // SM3DL, 2026-11-06: the bottom screen is drawn into the lower lines
        // of the top render target and transferred from 80 lines in. A source
        // inside a known target is that target's sub-rectangle (Citra's
        // surface cache does the same); without the profile option it stays
        // on the CPU path, as before (SM3DL).
        auto subRectPacket = packet;
        subRectPacket.Registers[0x11E] = (15U << 12U) | 8U;  // 8x16 RGBA8
        subRectPacket.Registers[0x11C] = 0x04000300U;        // depth 0x20001800
        const Sm3dlNativeGame::Sm3dlPicaDisplayTransfer lowerLines{
            0x14000300U, 0x14000600U, 0x00100008U, 0x00080008U, 4U};
        for (const bool subRect : {false, true}) {
            Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue subRectQueue(
                Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView(
                    memory, {{0x20000000U, 0x14000000U, 0x2000U}}),
                true);
            subRectQueue.SetSubRectDisplayTransfers(subRect);
            Require(subRectQueue.SubmitDrawPacket(subRectPacket, &error), error);
            bool deferred = !subRect;
            Require(subRectQueue.SubmitDisplayTransfer(lowerLines, &deferred, &error), error);
            if (!subRect) {
                Require(!deferred && subRectQueue.PendingDisplayTransfers().empty(),
                        "a sub-rectangle transfer left the CPU path without the option");
                continue;
            }
            Require(deferred && subRectQueue.PendingDisplayTransfers().size() == 1U &&
                        subRectQueue.PendingDisplayTransfers()[0].InputPhysicalAddress ==
                            0x20000200U &&
                        subRectQueue.PendingDisplayTransfers()[0].InputLineOffset == 8U,
                    "a transfer 8 lines into a known target was not its sub-rectangle");
            subRectQueue.TakePendingDisplayTransfers();
            // Inside a tile row, past the target, or another width: no line
            // of the target starts there, so the CPU path keeps it.
            for (const auto& odd : {
                     Sm3dlNativeGame::Sm3dlPicaDisplayTransfer{
                         0x14000220U, 0x14000600U, 0x00100008U, 0x00080008U, 4U},
                     Sm3dlNativeGame::Sm3dlPicaDisplayTransfer{
                         0x14000400U, 0x14000600U, 0x00100008U, 0x00080008U, 4U},
                     Sm3dlNativeGame::Sm3dlPicaDisplayTransfer{
                         0x14000300U, 0x14000600U, 0x00100010U, 0x00080010U, 4U}}) {
                deferred = true;
                Require(subRectQueue.SubmitDisplayTransfer(odd, &deferred, &error) &&
                            !deferred && subRectQueue.PendingDisplayTransfers().empty(),
                        "a source that is no line of a known target left the CPU path");
            }
        }
    }

    {
        // ViewWithGuest, 16-bit index min/max scan, and L1 snapshot cache
        // invalidation across memory writes, payload transform resets, and
        // savestate restore.
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView view(
            memory, {{0x20000000U, 0x14000000U, 0x2000U},
                     {0xFFFFF000U, 0x14000000U, 0x2000U}}); // overflowing region filtered out
        const auto resolved = view.ViewWithGuest(0x20000080U, 3U);
        Require(resolved.has_value() && resolved->second == 0x14000080U &&
                    resolved->first.size() == 3U && resolved->first[0] == 2U,
                "ViewWithGuest did not return matching span and guest address");
        Require(!view.ViewWithGuest(0x20000080U, 0U).has_value() &&
                    !view.ViewWithGuest(0x20002000U, 4U).has_value(),
                "ViewWithGuest accepted empty or out-of-range request");

        // Write a 16-bit index buffer with indices > 255 and a vertex buffer
        // covering vertices [300..302].
        const std::array<uint16_t, 4> idx16{301U, 300U, 302U, 300U};
        Require(memory.WriteBytes(
                    0x14000090U,
                    {reinterpret_cast<const uint8_t*>(idx16.data()), sizeof(idx16)}),
                "cannot write 16-bit index buffer");
        const std::array<uint8_t, 12> verts16{10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33};
        Require(memory.WriteBytes(0x14000100U + 300U * 4U, verts16),
                "cannot write 16-bit indexed vertices");

        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue l1Queue(std::move(view), true);
        l1Queue.SetLeanCapture(true);
        auto p16 = packet;
        p16.Registers[0x227] = 0x80000090U; // 16-bit indices at +0x90
        p16.Registers[0x228] = 4U;
        Require(l1Queue.SubmitDrawPacket(p16, &error), error);
        const auto d1 = l1Queue.TakePendingDraws();
        Require(d1.size() == 1U && d1[0].MinimumVertexIndex == 300U &&
                    d1[0].MaximumVertexIndex == 302U &&
                    d1[0].Resources[1].ResolvedBytes().size() == 12U &&
                    d1[0].Resources[1].ResolvedBytes().front() == 10U &&
                    d1[0].Resources[1].ResolvedBytes().back() == 33U,
                "16-bit index range scan or vertex capture failed");

        // Repeat draw hits both geometry & texture L1 caches with identical SharedBytes.
        Require(l1Queue.SubmitDrawPacket(p16, &error), error);
        const auto d2 = l1Queue.TakePendingDraws();
        Require(d2[0].Resources[0].SharedBytes == d1[0].Resources[0].SharedBytes &&
                    d2[0].Resources[1].SharedBytes == d1[0].Resources[1].SharedBytes &&
                    d2[0].Resources[2].SharedBytes == d1[0].Resources[2].SharedBytes,
                "L1 snapshot cache did not reuse identical SharedBytes");

        // Changing sampler-only fields (wrap, filter, LOD bias) without a
        // payload transform still hits the same cached texture snapshot with
        // zero extra copy or hash while preserving each draw's sampler state.
        {
            const auto beforeCounters = l1Queue.Counters();
            auto p16Sampler = p16;
            // Toggle Tex0 WrapS/WrapT/MinLinear/MagLinear bits in PICA reg 0x083
            // and LOD bias in reg 0x084 while keeping address/dims/format/mips.
            p16Sampler.Registers[0x083] ^= 0x00003303U;
            p16Sampler.Registers[0x084] ^= 0x00000100U;
            Require(l1Queue.SubmitDrawPacket(p16Sampler, &error), error);
            const auto dSampler = l1Queue.TakePendingDraws();
            const auto afterCounters = l1Queue.Counters();
            Require(dSampler.size() == 1U &&
                        dSampler[0].Resources[2].SharedBytes == d1[0].Resources[2].SharedBytes &&
                        afterCounters.CopiedBytes == beforeCounters.CopiedBytes &&
                        afterCounters.HashedBytes == beforeCounters.HashedBytes &&
                        (dSampler[0].State.Textures[0].WrapS != d1[0].State.Textures[0].WrapS ||
                         dSampler[0].State.Textures[0].MinLinear != d1[0].State.Textures[0].MinLinear),
                    "sampler-only texture state change missed snapshot cache or lost sampler state");
        }

        // Mutate vertex bytes in place -> write generation changes -> L1 updates in place!
        const std::array<uint8_t, 1> patched{99U};
        Require(memory.WriteBytes(0x14000100U + 300U * 4U, patched), "patch vertex byte");
        Require(l1Queue.SubmitDrawPacket(p16, &error), error);
        const auto d3 = l1Queue.TakePendingDraws();
        Require(d3[0].Resources[1].ResolvedBytes().front() == 99U &&
                    d3[0].Resources[1].ContentVersion != d1[0].Resources[1].ContentVersion,
                "in-place vertex write did not refresh L1 cached entry");

        // Replacing texture payload transform clears texture L1 without dangling pointers.
        l1Queue.SetTexturePayloadTransform(
            [](const Sm3dlNativeGame::Sm3dlPicaTextureState&, std::span<std::uint8_t> bytes) {
                bytes.front() = 0x5AU;
            });
        Require(l1Queue.SubmitDrawPacket(p16, &error), error);
        const auto d4 = l1Queue.TakePendingDraws();
        Require(d4[0].Resources[2].ResolvedBytes().front() == 0x5AU,
                "SetTexturePayloadTransform did not invalidate texture L1 cache");

        // CaptureState + RestoreState clears both L1 caches safely.
        const auto saved = l1Queue.CaptureState();
        Require(l1Queue.RestoreState(saved, &error), error);
        Require(l1Queue.SubmitDrawPacket(p16, &error), error);
        const auto d5 = l1Queue.TakePendingDraws();
        Require(d5.size() == 1U && d5[0].Resources[1].ResolvedBytes().front() == 99U &&
                    d5[0].Resources[2].ResolvedBytes().front() == 0x5AU,
                "draw after RestoreState failed L1 cache reload");
    }

    // SIMD 16-bit and 8-bit index range scan: unsigned boundary values
    // (0x7FFF / 0x8000 / 0xFFFF and 0x7F / 0x80 / 0xFF) across SIMD + tail counts.
    {
        Sm3dlNativeGame::NativeA32Memory mem;
        Require(mem.MapRegion({"fcram", 0x14000000U, 0x100000U, true, false}, &error), error);
        std::vector<uint8_t> vb(0x10000U * 4U, 0x3CU);
        // Map enough guest memory for indices up to 0xFFFF (stride 2 = 128 KiB).
        Require(mem.WriteBytes(0x14040000U, std::span<const uint8_t>(vb.data(), 0x20000U)),
                "write vertex region");
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView view(
            mem, {Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryRegion{0x20000000U, 0x14000000U, 0x100000U}});
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue q(std::move(view), true);
        q.SetLeanCapture(false);

        Sm3dlNativeGame::Sm3dlPicaDrawPacket base;
        base.Indexed = true;
        base.Registers[0x11D] = 0x20080000U >> 3U;
        base.Registers[0x11C] = 0x20090000U >> 3U;
        base.Registers[0x11E] = 16U | (15U << 12U);
        base.Registers[0x116] = 0U;
        base.Registers[0x117] = 0U;
        base.Registers[0x200] = 0x20000000U >> 3U;
        base.Registers[0x201] = 0x0000000BU;
        base.Registers[0x202] = 0U;
        base.Registers[0x203] = 0x40000U;
        base.Registers[0x204] = 0U;
        base.Registers[0x205] = (2U << 16U) | (1U << 28U); // stride 2

        const std::array<size_t, 9> counts{1U, 7U, 8U, 9U, 15U, 16U, 17U, 24U, 33U};
        for (const size_t n : counts) {
            std::vector<uint16_t> idx16(n, 0x8000U);
            idx16[0] = 0x7FFFU;
            if (n > 1U) idx16[n - 1U] = 0xFFFFU;
            if (n > 4U) idx16[3] = 0x8001U;
            if (n > 9U) idx16[8] = 0x0005U;
            uint16_t expMin16 = 0xFFFFU, expMax16 = 0U;
            for (uint16_t v : idx16) {
                expMin16 = std::min(expMin16, v);
                expMax16 = std::max(expMax16, v);
            }
            Require(mem.WriteBytes(0x14001000U,
                                   {reinterpret_cast<const uint8_t*>(idx16.data()),
                                    idx16.size() * sizeof(uint16_t)}),
                    "write idx16");
            auto p = base;
            p.Registers[0x227] = 0x80001000U;
            p.Registers[0x228] = static_cast<uint32_t>(n);
            Require(q.SubmitDrawPacket(p, &error), error);
            const auto draws = q.TakePendingDraws();
            Require(draws.size() == 1U &&
                        draws[0].MinimumVertexIndex == expMin16 &&
                        draws[0].MaximumVertexIndex == expMax16,
                    "16-bit SIMD index min/max mismatch");

            std::vector<uint8_t> idx8(n, 0x80U);
            idx8[0] = 0x7FU;
            if (n > 1U) idx8[n - 1U] = 0xFFU;
            if (n > 16U) idx8[16] = 0x03U;
            uint8_t expMin8 = 0xFFU, expMax8 = 0U;
            for (uint8_t v : idx8) {
                expMin8 = std::min(expMin8, v);
                expMax8 = std::max(expMax8, v);
            }
            Require(mem.WriteBytes(0x14002000U, idx8), "write idx8");
            auto p8 = base;
            p8.Registers[0x227] = 0x00002000U;
            p8.Registers[0x228] = static_cast<uint32_t>(n);
            Require(q.SubmitDrawPacket(p8, &error), error);
            const auto draws8 = q.TakePendingDraws();
            Require(draws8.size() == 1U &&
                        draws8[0].MinimumVertexIndex == expMin8 &&
                        draws8[0].MaximumVertexIndex == expMax8,
                    "8-bit SIMD index min/max mismatch");
        }
    }

    // 2-way LazySnapshotL1 set-collision preservation (both ways in the same
    // 64-set default cache and 256-set kCaches cache), in-place write refresh,
    // and Sm3dlPicaPhysicalMemoryView::RangeWriteGeneration fast vs aliased slow path.
    {
        Sm3dlNativeGame::NativeA32Memory mem;
        Require(mem.MapRegion({"fcram", 0x14000000U, 0x20000U, true, false}, &error), error);
        Require(mem.MapRegion({"alias", 0x15000000U, 0x20000U, true, false}, &error), error);
        std::vector<uint8_t> buf(0x10000U, 0U);
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(i & 0xFFU);
        Require(mem.WriteBytes(0x14000000U, buf), "write 2-way L1 geometry/texture region");
        Require(mem.WriteBytes(0x15000000U, buf), "write aliased region");

        // Fast direct view vs slow aliased/callback RangeWriteGeneration contract.
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView directView(
            mem, {{0x20000000U, 0x14000000U, 0x20000U}});
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView aliasedView(
            mem, {{0x20000000U, 0x14000000U, 0x20000U},
                  {0x20000000U, 0x15000000U, 0x20000U}});
        uint64_t callbackToken = 42U;
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView callbackView(
            {{0x20000000U, 0x14000000U, 0x20000U},
             {0x20000000U, 0x15000000U, 0x20000U}},
            [&mem](uint32_t addr, size_t sz) { return mem.SynchronousReadView(addr, sz); },
            [&callbackToken](uint32_t, size_t) -> std::optional<uint64_t> { return callbackToken; },
            [&mem](uint32_t addr, size_t sz) { return mem.IsMapped(addr, sz); });
        const auto directGen1 = directView.RangeWriteGeneration(0x20000100U, 64U);
        const auto cbGen1 = callbackView.RangeWriteGeneration(0x20000100U, 64U);
        const uint64_t cert1 = directView.GlobalWriteCertificate();
        Require(cert1 != 0U && aliasedView.GlobalWriteCertificate() == 0U &&
                    callbackView.GlobalWriteCertificate() == 0U,
                "GlobalWriteCertificate fast/aliased/callback check failed");
        // Unequal generations across the two aliases must return nullopt.
        Require(directGen1.has_value() &&
                    cbGen1.has_value() && *cbGen1 == 42U &&
                    !aliasedView.RangeWriteGeneration(0x20000100U, 64U).has_value() &&
                    !directView.RangeWriteGeneration(0x20000100U, 0U).has_value() &&
                    !directView.RangeWriteGeneration(0x20030000U, 64U).has_value(),
                "RangeWriteGeneration fast/slow boundary check failed");
        const std::array<uint8_t, 4> touch{0xAAU, 0xBBU, 0xCCU, 0xDDU};
        Require(mem.WriteBytes(0x14000100U, touch), "write direct page");
        const auto directGen2 = directView.RangeWriteGeneration(0x20000100U, 64U);
        const uint64_t cert2 = directView.GlobalWriteCertificate();
        Require(directGen2.has_value() && *directGen2 != *directGen1 &&
                    cert2 != 0U && cert2 != cert1,
                "RangeWriteGeneration / GlobalWriteCertificate missed guest write");
        callbackToken = 0U;
        Require(!callbackView.RangeWriteGeneration(0x20000100U, 64U).has_value(),
                "RangeWriteGeneration slow path accepted zero token");

        // Submit 140 distinct vertex buffers + 140 distinct textures so pigeonhole
        // guarantees many 2-way set collisions in the 64-set default L1 cache.
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue q(directView, true);
        q.SetLeanCapture(true);
        auto makeDrawAt = [&](uint32_t idx) {
            Sm3dlNativeGame::Sm3dlPicaDrawPacket p;
            p.Indexed = false;
            p.Registers[0x11DU] = 0x20018000U >> 3U;
            p.Registers[0x11CU] = 0x2001C000U >> 3U;
            p.Registers[0x11EU] = 16U | (15U << 12U);
            p.Registers[0x200U] = 0x20000000U >> 3U;
            p.Registers[0x201U] = 0x0000000BU;
            p.Registers[0x202U] = 0U;
            p.Registers[0x203U] = 0x0100U + idx * 32U;
            p.Registers[0x204U] = 0U;
            p.Registers[0x205U] = (4U << 16U) | (1U << 28U);
            p.Registers[0x228U] = 4U;
            p.Registers[0x080U] = 1U;
            p.Registers[0x082U] = (8U << 16U) | 8U;
            p.Registers[0x085U] = (0x20004000U + idx * 256U) >> 3U;
            p.Registers[0x08EU] = 0U; // RGBA8 (256 B for 8x8)
            return p;
        };

        std::vector<std::shared_ptr<const std::vector<uint8_t>>> firstVtx(140U);
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> firstTex(140U);
        for (uint32_t i = 0U; i < 140U; ++i) {
            Require(q.SubmitDrawPacket(makeDrawAt(i), &error), error);
            const auto d = q.TakePendingDraws();
            Require(d.size() == 1U && d[0].Resources.size() == 2U, "expected 2 resources");
            firstVtx[i] = d[0].Resources[0].SharedBytes;
            firstTex[i] = d[0].Resources[1].SharedBytes;
        }
        // Re-submit in both default (64-set 2-way) and kCaches (256-set 2-way) modes.
        for (const uint32_t cacheBits :
             {uint32_t{0U}, static_cast<uint32_t>(Fast::PicaAbCycle::kCaches)}) {
            Fast::PicaAbCycle::gState.Bits.store(cacheBits, std::memory_order_relaxed);
            for (uint32_t i = 0U; i < 140U; ++i) {
                Require(q.SubmitDrawPacket(makeDrawAt(i), &error), error);
                const auto d = q.TakePendingDraws();
                Require(d.size() == 1U &&
                            d[0].Resources[0].SharedBytes == firstVtx[i] &&
                            d[0].Resources[1].SharedBytes == firstTex[i],
                        "2-way L1 cache did not reuse identical SharedBytes");
            }
        }
        Fast::PicaAbCycle::gState.Bits.store(0U, std::memory_order_relaxed);

        // Mutate one colliding vertex & texture buffer in place and verify refresh.
        const std::array<uint8_t, 4> mutated{0x55U, 0x66U, 0x77U, 0x88U};
        Require(mem.WriteBytes(0x14000100U + 73U * 32U, mutated), "mutate vtx 73");
        Require(mem.WriteBytes(0x14004000U + 73U * 256U, mutated), "mutate tex 73");
        Require(q.SubmitDrawPacket(makeDrawAt(73U), &error), error);
        const auto dRefreshed = q.TakePendingDraws();
        Require(dRefreshed.size() == 1U &&
                    dRefreshed[0].Resources[0].SharedBytes != firstVtx[73U] &&
                    dRefreshed[0].Resources[0].ResolvedBytes()[0] == 0x55U &&
                    dRefreshed[0].Resources[1].SharedBytes != firstTex[73U] &&
                    dRefreshed[0].Resources[1].ResolvedBytes()[0] == 0x55U,
                "2-way L1 cache missed in-place mutation");

        // Adaptive global write certificate cooldown: simulated concurrent guest
        // writes on an unrelated page mid-batch must keep cached resources valid
        // AND still observe real in-place mutations during cooldown.
        q.BeginCommandListBatch();
        for (uint32_t step = 0U; step < 80U; ++step) {
            const std::array<uint8_t, 4> noise{
                static_cast<uint8_t>(step), 0x11U, 0x22U, 0x33U};
            // Unrelated page near the top of the 128 KiB mapping.
            Require(mem.WriteBytes(0x1401F000U, noise), "write unrelated noise page");
            if (step == 20U) {
                const std::array<uint8_t, 4> mutMid{0x99U, 0xAAU, 0xBBU, 0xCCU};
                Require(mem.WriteBytes(0x14000100U + 5U * 32U, mutMid),
                        "mutate vtx 5 during cooldown");
                Require(mem.WriteBytes(0x14004000U + 5U * 256U, mutMid),
                        "mutate tex 5 during cooldown");
            }
            const uint32_t drawIdx = (step == 20U) ? 5U : (step % 4U);
            Require(q.SubmitDrawPacket(makeDrawAt(drawIdx), &error), error);
        }
        q.EndCommandListBatch();
        const auto batchDraws = q.TakePendingDraws();
        Require(batchDraws.size() == 80U, "batched cooldown draw count mismatch");
        for (uint32_t step = 0U; step < 80U; ++step) {
            if (step == 20U) {
                Require(batchDraws[step].Resources[0].SharedBytes != firstVtx[5U] &&
                            batchDraws[step].Resources[0].ResolvedBytes()[0] == 0x99U &&
                            batchDraws[step].Resources[1].SharedBytes != firstTex[5U] &&
                            batchDraws[step].Resources[1].ResolvedBytes()[0] == 0x99U,
                        "cooldown path missed in-place mutation");
            } else {
                const uint32_t idx = step % 4U;
                Require(batchDraws[step].Resources[0].SharedBytes == firstVtx[idx] &&
                            batchDraws[step].Resources[1].SharedBytes == firstTex[idx],
                        "cooldown path failed to reuse unchanged resource");
            }
        }

        // Batched framebuffer stamp fast-path: repeated draws to the same color/depth
        // target, mid-batch target switch, and CPU write detection after EndCommandListBatch.
        q.BeginCommandListBatch();
        auto pTargetA = makeDrawAt(0U);
        auto pTargetB = makeDrawAt(1U);
        pTargetB.Registers[0x11DU] = 0x2001A000U >> 3U;
        for (uint32_t i = 0U; i < 4U; ++i) {
            Require(q.SubmitDrawPacket(pTargetA, &error), error);
        }
        Require(q.SubmitDrawPacket(pTargetB, &error), error);
        Require(q.SubmitDrawPacket(pTargetB, &error), error);
        q.EndCommandListBatch();
        const auto targetDraws = q.TakePendingDraws();
        Require(targetDraws.size() == 6U, "batched target-switch draw count mismatch");
        Require(!q.RenderTargetWrittenSinceDraw(0x20018000U),
                "target A must not appear written before guest write");
        Require(!q.RenderTargetWrittenSinceDraw(0x2001A000U),
                "target B must not appear written before guest write");
        const std::array<uint8_t, 4> fbTouch{0x12U, 0x34U, 0x56U, 0x78U};
        Require(mem.WriteBytes(0x14018000U, fbTouch), "write target A");
        Require(q.RenderTargetWrittenSinceDraw(0x20018000U),
                "target A write not detected after mid-batch switch");
        Require(!q.RenderTargetWrittenSinceDraw(0x2001A000U),
                "target B falsely marked written after target A write");
        Require(mem.WriteBytes(0x1401A000U, fbTouch), "write target B");
        Require(q.RenderTargetWrittenSinceDraw(0x2001A000U),
                "target B write not detected after EndCommandListBatch");

        // Re-entrant queue queries and nested batches must stay deadlock-free
        // under the batch-scoped mQueueMutex lock.
        q.BeginCommandListBatch();
        q.BeginCommandListBatch();
        Require(q.SubmitDrawPacket(pTargetA, &error), error);
        (void)q.Counters();
        (void)q.HasHeldColorFill();
        Require(q.RenderTargetWrittenSinceDraw(0x2001A000U),
                "re-entrant RenderTargetWrittenSinceDraw inside batch");
        q.EndCommandListBatch();
        q.EndCommandListBatch();
        Require(q.TakePendingDraws().size() == 1U,
                "nested batch flush count mismatch");

        // AdaptiveGlobalCertProbe: exponential backoff (64 -> 128 -> ... -> 1024),
        // zero memory reads while in cooldown, and immediate reset on confirm.
        struct FakeCertMemory {
            uint64_t Cert = 10U;
            mutable uint32_t RelaxedReads = 0U;
            mutable uint32_t AcquireReads = 0U;
            uint64_t GlobalWriteCertificate() const noexcept {
                ++RelaxedReads;
                return Cert;
            }
            uint64_t GlobalWriteCertificateAcquire() const noexcept {
                ++AcquireReads;
                return Cert;
            }
        } fakeMem;
        Sm3dlNativeGame::AdaptiveGlobalCertProbe probe;
        probe.BeginBatch();
        Require(probe.TryAcquire(fakeMem) == 10U, "first acquire returns cert");
        fakeMem.Cert = 11U;
        Require(probe.TryAcquire(fakeMem) == 0U, "mid-batch change triggers backoff");
        Require(probe.CooldownRemaining() == 64U && probe.CurrentCooldownStep() == 128U,
                "first backoff must be 64 with next step 128");
        const uint32_t readsBefore = fakeMem.RelaxedReads + fakeMem.AcquireReads;
        for (uint32_t i = 0U; i < 64U; ++i) {
            Require(probe.TryPeekRelaxed(fakeMem) == 0U, "peek returns 0 in cooldown");
            Require(probe.TryAcquire(fakeMem) == 0U, "acquire returns 0 in cooldown");
        }
        Require(fakeMem.RelaxedReads + fakeMem.AcquireReads == readsBefore,
                "cooldown must perform zero reads on GlobalWriteCertificate");
        fakeMem.Cert = 12U;
        Require(probe.TryAcquire(fakeMem) == 0U, "second mid-batch change doubles backoff");
        Require(probe.CooldownRemaining() == 128U && probe.CurrentCooldownStep() == 256U,
                "second backoff must be 128 with next step 256");
        for (uint32_t i = 0U; i < 128U; ++i) {
            (void)probe.TryAcquire(fakeMem);
        }
        probe.BeginBatch();
        uint64_t stableCert = probe.TryAcquire(fakeMem);
        Require(stableCert == 12U && probe.Confirm(fakeMem, stableCert),
                "stable probe confirms");
        Require(probe.CurrentCooldownStep() == 64U && !probe.InCooldown(),
                "confirmed probe resets backoff step to 64");
    }
    {
        // Hardware/table dual-CRC64 snapshot hash must match bit-by-bit reflected
        // IEEE CRC32 + Castagnoli CRC32C across zero runs, unaligned slices, and
        // arbitrary split boundaries.
        const auto refDualCrc64 = [](std::span<const uint8_t> data) {
            uint32_t c1 = static_cast<uint32_t>(Sm3dlNativeGame::kSm3dlPicaSnapshotHashSeed);
            uint32_t c2 = static_cast<uint32_t>(Sm3dlNativeGame::kSm3dlPicaSnapshotHashSeed >> 32U);
            for (const uint8_t b : data) {
                c1 ^= b;
                c2 ^= b;
                for (int bit = 0; bit < 8; ++bit) {
                    c1 = (c1 >> 1U) ^ (0xEDB88320U & (0U - (c1 & 1U)));
                    c2 = (c2 >> 1U) ^ (0x82F63B78U & (0U - (c2 & 1U)));
                }
            }
            return (static_cast<uint64_t>(c2) << 32U) | static_cast<uint64_t>(c1);
        };
        for (size_t len = 0U; len <= 65U; ++len) {
            std::vector<uint8_t> zeros(len, 0U);
            Require(Sm3dlNativeGame::HashSm3dlPicaSnapshot(zeros) == refDualCrc64(zeros),
                    "zero buffer dual-CRC64 mismatch");
            std::vector<uint8_t> mixed(len, 0U);
            for (size_t i = 0U; i < len; ++i) {
                mixed[i] = (i % 11U < 4U) ? 0U : static_cast<uint8_t>((i * 73U + 19U) & 0xFFU);
            }
            const uint64_t full = Sm3dlNativeGame::HashSm3dlPicaSnapshot(mixed);
            Require(full == refDualCrc64(mixed), "mixed buffer dual-CRC64 mismatch");
            const size_t split = len / 3U;
            const uint64_t continued = Sm3dlNativeGame::ContinueSm3dlPicaSnapshotHash(
                Sm3dlNativeGame::HashSm3dlPicaSnapshot(std::span<const uint8_t>(mixed).first(split)),
                std::span<const uint8_t>(mixed).subspan(split));
            Require(continued == full, "continued dual-CRC64 mismatch");
            if (len > 3U) {
                const auto unaligned = std::span<const uint8_t>(mixed).subspan(3U);
                Require(Sm3dlNativeGame::HashSm3dlPicaSnapshot(unaligned) == refDualCrc64(unaligned),
                        "unaligned slice dual-CRC64 mismatch");
            }
        }
    }
    {
        // Batch-coalesced shared vertex buffer capture (NW4C/BCH sub-meshes sharing
        // one base vertex buffer): overlapping & within-4KiB slices merge into ONE
        // shared buffer copy with ONE SharedBackingVersion, >4KiB gaps stay split,
        // newly-visible slices inside the cached span hit with 0 copied bytes, and
        // dynamic mutations invalidate and auto-demote cleanly.
        Sm3dlNativeGame::NativeA32Memory coalMem;
        Require(coalMem.MapRegion({"fcram", 0x14000000U, 0x20000U, true, false}, &error), error);
        std::vector<uint8_t> initBytes(0x20000U);
        for (size_t i = 0U; i < initBytes.size(); ++i) {
            initBytes[i] = static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
        }
        Require(coalMem.WriteBytes(0x14000000U, initBytes), "fill coalescing buffer");
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView coalView(
            coalMem, {{0x20000000U, 0x14000000U, 0x20000U}});
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue cq(coalView, true);
        cq.SetLeanCapture(true);

        // Loader 0 base = 0x20001000, stride = 16 bytes (4 floats).
        auto makeSliceDraw = [&](uint32_t firstVertex, uint32_t vertexCount) {
            Sm3dlNativeGame::Sm3dlPicaDrawPacket p;
            p.Indexed = false;
            p.Registers[0x11DU] = 0x2001C000U >> 3U;
            p.Registers[0x11CU] = 0x2001E000U >> 3U;
            p.Registers[0x11EU] = 16U | (15U << 12U);
            p.Registers[0x200U] = 0x20000000U >> 3U;
            p.Registers[0x201U] = 0x00000003U; // attr 0 = float4 (16 B)
            p.Registers[0x202U] = 0U;
            p.Registers[0x203U] = 0x1000U; // loader 0 base = 0x20001000
            p.Registers[0x204U] = 0U;
            p.Registers[0x205U] = (16U << 16U) | (1U << 28U);
            p.Registers[0x228U] = vertexCount;
            p.Registers[0x22AU] = firstVertex;
            return p;
        };

        // Batch 1: 4 overlapping/adjacent slices in cluster A ([0..400), [100..600),
        // [550..900), [1000..1200) -> 100-vertex = 1600B <= 4KiB gap) + 1 far slice
        // in cluster B ([2000..2200) -> 800-vertex = 12800B > 4KiB gap, stays split!).
        cq.BeginCommandListBatch();
        Require(cq.SubmitDrawPacket(makeSliceDraw(0U, 400U), &error), error);
        Require(cq.SubmitDrawPacket(makeSliceDraw(100U, 500U), &error), error);
        Require(cq.SubmitDrawPacket(makeSliceDraw(550U, 350U), &error), error);
        Require(cq.SubmitDrawPacket(makeSliceDraw(1000U, 200U), &error), error);
        Require(cq.SubmitDrawPacket(makeSliceDraw(2000U, 200U), &error), error);
        cq.EndCommandListBatch();
        const auto d1 = cq.TakePendingDraws();
        Require(d1.size() == 5U, "coalesced batch draw count mismatch");

        // All 4 cluster-A draws share ONE backing vector (1200 * 16 = 19200 B) and ONE
        // non-zero SharedBackingVersion; far slice B (200 * 16 = 3200 B) stayed split.
        const auto &r0 = d1[0].Resources[0];
        const auto &r1 = d1[1].Resources[0];
        const auto &r2 = d1[2].Resources[0];
        const auto &r3 = d1[3].Resources[0];
        const auto &r4 = d1[4].Resources[0];
        Require(r0.SharedBytes != nullptr && r0.SharedBytes == r1.SharedBytes &&
                    r0.SharedBytes == r2.SharedBytes && r0.SharedBytes == r3.SharedBytes,
                "overlapping/adjacent slices did not share one coalesced backing buffer");
        Require(r0.SharedBackingVersion != 0U &&
                    r0.SharedBackingVersion == r1.SharedBackingVersion &&
                    r0.SharedBackingVersion == r2.SharedBackingVersion &&
                    r0.SharedBackingVersion == r3.SharedBackingVersion,
                "coalesced cluster slices did not share one backing version");
        Require(r0.SharedBytes->size() == 1200U * 16U,
                "coalesced cluster backing size mismatch");
        Require(r4.SharedBytes != r0.SharedBytes && r4.SharedBackingVersion == 0U &&
                    r4.ResolvedBytes().size() == 200U * 16U,
                "far slice past 4KiB gap must stay split");
        // CopiedBytes must equal cluster A (19200 B) + isolated slice B (3200 B) = 22400 B,
        // NOT the uncoalesced sum (400+500+350+200+200)*16 = 26400 B.
        Require(cq.Counters().CopiedBytes == (1200U + 200U) * 16U,
                "coalesced batch copied more bytes than merged span");

        // Exact byte-for-byte check for every slice!
        const std::array<std::pair<uint32_t, uint32_t>, 5> expectedSlices{{
            {0U, 400U}, {100U, 500U}, {550U, 350U}, {1000U, 200U}, {2000U, 200U},
        }};
        for (size_t i = 0U; i < expectedSlices.size(); ++i) {
            const auto [firstV, countV] = expectedSlices[i];
            const auto got = d1[i].Resources[0].ResolvedBytes();
            const size_t off = 0x1000U + static_cast<size_t>(firstV) * 16U;
            const size_t len = static_cast<size_t>(countV) * 16U;
            Require(got.size() == len &&
                        std::memcmp(got.data(), initBytes.data() + off, len) == 0,
                    "coalesced slice byte content mismatch");
        }

        // Batch 2: brand-new sub-mesh [250..450) strictly inside already-cached cluster A
        // must hit the vertex span cache with ZERO bytes copied and the SAME backing version!
        const uint64_t copiedBeforeNewSlice = cq.Counters().CopiedBytes;
        Require(cq.SubmitDrawPacket(makeSliceDraw(250U, 200U), &error), error);
        const auto d2 = cq.TakePendingDraws();
        Require(d2.size() == 1U &&
                    d2[0].Resources[0].SharedBytes == r0.SharedBytes &&
                    d2[0].Resources[0].SharedBackingVersion == r0.SharedBackingVersion &&
                    d2[0].Resources[0].SharedByteOffset == 250U * 16U &&
                    d2[0].Resources[0].SharedByteSize == 200U * 16U &&
                    cq.Counters().CopiedBytes == copiedBeforeNewSlice,
                "newly-visible sub-mesh inside cached span did not zero-copy hit");

        // Savestate CaptureState / RestoreState must work cleanly with coalesced spans.
        const auto savedCoalesced = cq.CaptureState();
        Require(cq.RestoreState(savedCoalesced, &error), error);

        // Dynamic vertex buffer mutation: writing into slice [100..600) must return
        // exact updated bytes and invalidate the coalesced span.
        const std::array<uint8_t, 4> mutVtx{0xFEU, 0xEDU, 0xFAU, 0xCEU};
        Require(coalMem.WriteBytes(0x14001000U + 100U * 16U, mutVtx), "mutate coalesced vertex");
        cq.BeginCommandListBatch();
        Require(cq.SubmitDrawPacket(makeSliceDraw(100U, 500U), &error), error);
        cq.EndCommandListBatch();
        const auto dMut = cq.TakePendingDraws();
        Require(dMut.size() == 1U &&
                    dMut[0].Resources[0].ResolvedBytes().size() == 500U * 16U &&
                    dMut[0].Resources[0].ResolvedBytes()[0] == 0xFEU &&
                    dMut[0].Resources[0].ResolvedBytes()[3] == 0xCEU,
                "mutated coalesced vertex slice did not refresh bytes");

        // Sliding-window dynamic vertex base demotion & recovery:
        // 1. Area-swap heap reuse: mutating the base once every 20 frames (across
        //    5 swaps > old eternal threshold of 2) must keep re-coalescing with
        //    SharedBackingVersion != 0 on every swap.
        {
            Sm3dlNativeGame::NativeA32Memory winMem;
            Require(winMem.MapRegion({"fcram", 0x14000000U, 0x20000U, true, false}, &error), error);
            std::vector<uint8_t> buf(0x20000U, 0x11U);
            Require(winMem.WriteBytes(0x14000000U, buf), "fill sliding window test buffer");
            Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView winView(
                winMem, {{0x20000000U, 0x14000000U, 0x20000U}});
            Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue wq(winView, true);
            wq.SetLeanCapture(true);

            auto submitPair = [&](uint32_t firstA, uint32_t countA, uint32_t firstB, uint32_t countB) {
                wq.BeginCommandListBatch();
                Require(wq.SubmitDrawPacket(makeSliceDraw(firstA, countA), &error), error);
                Require(wq.SubmitDrawPacket(makeSliceDraw(firstB, countB), &error), error);
                wq.EndCommandListBatch();
                return wq.TakePendingDraws();
            };

            // Initial coalesced area.
            const auto initial = submitPair(0U, 300U, 200U, 300U);
            uint64_t prevBacking = initial[0].Resources[0].SharedBackingVersion;
            Require(prevBacking != 0U && prevBacking == initial[1].Resources[0].SharedBackingVersion,
                    "sliding window initial pair did not coalesce");

            // 4 area swaps spaced 20 frames apart: each must re-coalesce cleanly.
            for (uint32_t swap = 1U; swap <= 4U; ++swap) {
                for (uint32_t quiet = 0U; quiet < 20U; ++quiet) {
                    (void)submitPair(0U, 300U, 200U, 300U);
                }
                const std::array<uint8_t, 4> tag{
                    static_cast<uint8_t>(0xA0U + swap), 0x55U, 0xAAU, static_cast<uint8_t>(swap)};
                Require(winMem.WriteBytes(0x14001000U, tag), "write area swap tag A");
                Require(winMem.WriteBytes(0x14001000U + 200U * 16U, tag), "write area swap tag B");
                const auto swapped = submitPair(0U, 300U, 200U, 300U);
                const uint64_t nextBacking = swapped[0].Resources[0].SharedBackingVersion;
                Require(nextBacking != 0U && nextBacking != prevBacking &&
                            nextBacking == swapped[1].Resources[0].SharedBackingVersion &&
                            swapped[0].Resources[0].SharedBytes == swapped[1].Resources[0].SharedBytes,
                        "area-swap mutation every 20 frames permanently disabled coalescing");
                prevBacking = nextBacking;
            }

            // 2. Streaming dynamic vertex buffer: mutating on 4 consecutive frames
            //    must demote the base to dynamic (SharedBackingVersion == 0).
            std::vector<Sm3dlNativeGame::Sm3dlPicaDrawSubmission> lastDyn;
            for (uint32_t f = 1U; f <= 4U; ++f) {
                const std::array<uint8_t, 4> dynTag{
                    static_cast<uint8_t>(0xC0U + f), 0x12U, 0x34U, static_cast<uint8_t>(f)};
                Require(winMem.WriteBytes(0x14001000U, dynTag), "write consecutive dynamic tag A");
                Require(winMem.WriteBytes(0x14001000U + 200U * 16U, dynTag), "write consecutive dynamic tag B");
                lastDyn = submitPair(0U, 300U, 200U, 300U);
            }
            Require(lastDyn.size() == 2U &&
                        lastDyn[0].Resources[0].SharedBackingVersion == 0U &&
                        lastDyn[1].Resources[0].SharedBackingVersion == 0U,
                    "4 consecutive frame mutations did not demote vertex base to dynamic");

            // 3. Recovery after 20 quiet frames: a formerly dynamic base expires back
            //    to static and coalesces fresh slices with SharedBackingVersion != 0.
            for (uint32_t quiet = 0U; quiet < 20U; ++quiet) {
                (void)submitPair(0U, 300U, 200U, 300U);
            }
            const auto recovered = submitPair(600U, 300U, 800U, 300U);
            Require(recovered.size() == 2U &&
                        recovered[0].Resources[0].SharedBackingVersion != 0U &&
                        recovered[0].Resources[0].SharedBackingVersion ==
                            recovered[1].Resources[0].SharedBackingVersion &&
                        recovered[0].Resources[0].SharedBytes ==
                            recovered[1].Resources[0].SharedBytes,
                    "demoted vertex base did not recover coalescing after 20 quiet frames");

            // 4. Cross-frame panning single-draw frustum-culled mesh: frame 1
            //    draws one isolated slice (stays exact, SharedBackingVersion == 0);
            //    frame 2 pans to a second sub-range on the same static base and
            //    coalesces into one shared backing instead of creating endless
            //    per-slice GPU buffers across overworld region transitions.
            {
                Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue panQ(winView, true);
                panQ.SetLeanCapture(true);
                auto submitSingle = [&](uint32_t first, uint32_t count) {
                    panQ.BeginCommandListBatch();
                    Require(panQ.SubmitDrawPacket(makeSliceDraw(first, count), &error), error);
                    panQ.EndCommandListBatch();
                    return panQ.TakePendingDraws();
                };
                const auto f1 = submitSingle(100U, 200U);
                Require(f1.size() == 1U && f1[0].Resources[0].SharedBackingVersion == 0U,
                        "first isolated slice should not speculate a coalesced backing");
                const auto f2 = submitSingle(350U, 200U);
                Require(f2.size() == 1U && f2[0].Resources[0].SharedBackingVersion != 0U,
                        "second panning slice on same static base did not coalesce");
                const auto f3 = submitSingle(150U, 200U);
                Require(f3.size() == 1U &&
                            f3[0].Resources[0].SharedBackingVersion ==
                                f2[0].Resources[0].SharedBackingVersion &&
                            f3[0].Resources[0].SharedBytes == f2[0].Resources[0].SharedBytes,
                        "subsequent panning slice within coalesced span did not reuse backing");
            }

            // 5. SetNextDrawVertexSlice: non-indexed multi-quad vertex subrange
            //    slicing (e.g. stripping opaque backdrop quads from a HUD batch),
            //    out-of-range drop, and single-draw override consumption.
            {
                Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue sliceQ(winView, true);
                sliceQ.SetNextDrawVertexSlice(18U, 48U);
                Require(sliceQ.SubmitDrawPacket(makeSliceDraw(10U, 66U), &error), error);
                const auto sliced = sliceQ.TakePendingDraws();
                Require(sliced.size() == 1U &&
                            sliced[0].State.VertexInput.VertexOffset == 28U &&
                            sliced[0].State.VertexInput.VertexCount == 48U &&
                            sliced[0].MinimumVertexIndex == 28U &&
                            sliced[0].MaximumVertexIndex == 75U &&
                            sliced[0].Resources.size() == 1U &&
                            sliced[0].Resources[0].ResolvedBytes().size() == 48U * 16U,
                        "SetNextDrawVertexSlice did not slice non-indexed vertex range cleanly");

                // Next draw must not inherit the consumed slice override.
                Require(sliceQ.SubmitDrawPacket(makeSliceDraw(10U, 66U), &error), error);
                const auto full = sliceQ.TakePendingDraws();
                Require(full.size() == 1U &&
                            full[0].State.VertexInput.VertexOffset == 10U &&
                            full[0].State.VertexInput.VertexCount == 66U,
                        "SetNextDrawVertexSlice override leaked into subsequent draw");

                // Out-of-range or empty slice drops the draw cleanly.
                sliceQ.SetNextDrawVertexSlice(66U, 6U);
                Require(sliceQ.SubmitDrawPacket(makeSliceDraw(10U, 66U), &error), error);
                Require(sliceQ.TakePendingDraws().empty(),
                        "out-of-range SetNextDrawVertexSlice should drop empty draw");

                // Combined 32-bit override mask check: FramebufferHeight (bit 15),
                // ViewportSubpixelShift (bit 16), and VertexSlice (bit 14) must not
                // collide and must clear cleanly after a single draw.
                sliceQ.SetNextDrawVertexSlice(6U, 12U);
                sliceQ.SetNextDrawFramebufferHeight(400U);
                sliceQ.SetNextDrawViewportSubpixelShift(-0.25F, 0.125F);
                Require(sliceQ.SubmitDrawPacket(makeSliceDraw(10U, 66U), &error), error);
                const auto combined = sliceQ.TakePendingDraws();
                Require(combined.size() == 1U &&
                            combined[0].State.VertexInput.VertexOffset == 16U &&
                            combined[0].State.VertexInput.VertexCount == 12U &&
                            combined[0].State.Framebuffer.Height == 400U &&
                            combined[0].State.Viewport.SubpixelShiftX == -0.25F &&
                            combined[0].State.Viewport.SubpixelShiftY == 0.125F,
                        "32-bit override bits (VertexSlice + FramebufferHeight + SubpixelShift) must compose without collision");
                Require(sliceQ.SubmitDrawPacket(makeSliceDraw(10U, 66U), &error), error);
                const auto afterCombined = sliceQ.TakePendingDraws();
                Require(afterCombined.size() == 1U &&
                            afterCombined[0].State.Framebuffer.Height == 16U &&
                            afterCombined[0].State.Viewport.SubpixelShiftX == 0.0F &&
                            afterCombined[0].State.Viewport.SubpixelShiftY == 0.0F,
                        "FramebufferHeight and ViewportSubpixelShift overrides leaked into subsequent draw");
            }
        }
    }

    // Cross-region PICA command buffer jump reader fallback: when a guest linear
    // buffer spans two adjacent NativeA32Memory regions, ViewWithGuest cannot
    // return a single contiguous span, so MakeSm3dlPicaCommandBufferReader must
    // fall back to ReadWithGuest / NativeA32Memory::ReadBytes cleanly.
    {
        Sm3dlNativeGame::NativeA32Memory splitMem;
        std::string mapError;
        Require(splitMem.MapRegion({"split_lo", 0x14000000U, 0x1000U, true, false, {}}, &mapError),
                "map split_lo");
        Require(splitMem.MapRegion({"split_hi", 0x14001000U, 0x1000U, true, false, {}}, &mapError),
                "map split_hi");
        const std::array<uint32_t, 4> expectedWords{
            0x11223344U, 0x55667788U, 0x99AABBCCU, 0xDDEEFF00U};
        const auto* expectedBytes = reinterpret_cast<const uint8_t*>(expectedWords.data());
        Require(splitMem.WriteBytes(0x14000FF8U, std::span<const uint8_t>(expectedBytes, 8U)) &&
                    splitMem.WriteBytes(0x14001000U, std::span<const uint8_t>(expectedBytes + 8U, 8U)),
                "write cross-region command list words");
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView splitView(
            splitMem, {{0x20000000U, 0x14000000U, 0x2000U}});
        const auto viewReader = Sm3dlNativeGame::MakeSm3dlPicaCommandBufferViewReader(splitView);
        const auto copyReader = Sm3dlNativeGame::MakeSm3dlPicaCommandBufferReader(splitView);
        std::span<const uint32_t> viewSpan;
        uint32_t guestOut = 0U;
        Require(!viewReader(0x20000FF8U, 16U, viewSpan, guestOut),
                "contiguous view reader should decline cross-region range");
        std::vector<uint32_t> copiedWords;
        Require(copyReader(0x20000FF8U, 16U, copiedWords, guestOut),
                "copy reader should read across adjacent linear regions");
        Require(guestOut == 0x14000FF8U && copiedWords.size() == 4U &&
                    std::equal(copiedWords.begin(), copiedWords.end(), expectedWords.begin()),
                "cross-region command buffer words must match exactly");
    }

    // Multi-span (50-span strided tiled) raw copy producer, copy-base cache
    // reuse + gap mutation detection, InvalidateRawCopyRange, and
    // SetNextRawCopyPreObserved.
    {
        Sm3dlNativeGame::NativeA32Memory copyMem;
        std::string mapError;
        constexpr uint32_t kRtGuest = 0x1F000000U;
        constexpr uint32_t kDstGuest = 0x1F100000U;
        constexpr uint32_t kRtPhys = 0x18000000U;
        constexpr uint32_t kDstPhys = 0x18100000U;
        constexpr uint32_t kVtxGuest = 0x14000000U;
        constexpr uint32_t kVtxPhys = 0x20000000U;
        Require(copyMem.MapRegion({"vram", kRtGuest, 0x00300000U, true, false, {}}, &mapError) &&
                    copyMem.MapRegion({"vtx", kVtxGuest, 0x10000U, true, false, {}}, &mapError),
                "map multi-span copy test regions");
        const std::array<uint8_t, 48> triVerts{};
        Require(copyMem.WriteBytes(kVtxGuest, triVerts), "seed triangle vertices");

        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView copyView(
            copyMem, {{kRtPhys, kRtGuest, 0x00300000U}, {kVtxPhys, kVtxGuest, 0x10000U}});
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue copyQ(copyView, true);
        copyQ.SetGpuRawTextureCopies(true);
        uint32_t observeCalls = 0U;
        copyMem.SetWriteObserver([&](uint32_t addr, size_t sz) { copyQ.NotifyGuestWrite(addr, sz); });
        copyQ.BindGuestWriteObservation([&](uint32_t addr, size_t sz) {
            ++observeCalls;
            return copyMem.ObserveWrites(addr, sz);
        });

        auto makeCopyDraw = [&](uint32_t colorPhys, bool sampleDst) {
            Sm3dlNativeGame::Sm3dlPicaDrawPacket p{};
            p.Registers[0x11DU] = colorPhys >> 3U;
            p.Registers[0x11CU] = (colorPhys + 0x80000U) >> 3U;
            p.Registers[0x11EU] = (399U << 12U) | 240U;
            p.Registers[0x117U] = 0U; // RGBA8
            p.Registers[0x200U] = kVtxPhys >> 3U;
            p.Registers[0x201U] = 0x00000003U;
            p.Registers[0x202U] = 0x00000000U;
            p.Registers[0x203U] = 0x0U;
            p.Registers[0x204U] = 0x0U;
            p.Registers[0x205U] = (16U << 16U) | (1U << 28U);
            p.Registers[0x228U] = 3U;
            if (sampleDst) {
                p.Registers[0x080U] = 1U;
                p.Registers[0x082U] = (256U << 16U) | 512U;
                p.Registers[0x085U] = kDstPhys >> 3U;
                p.Registers[0x08EU] = 0U; // RGBA8 (256x512x4 = 524288 bytes)
            }
            return p;
        };

        std::string err;
        // 1. Seed render target ownership at kRtPhys.
        Require(copyQ.SubmitDrawPacket(makeCopyDraw(kRtPhys, false), &err), err);
        (void)copyQ.TakePendingDraws();

        // 2. Submit 50-span strided raw TextureCopy (240x400 RGBA8 -> 256x512 with 512B gap per tile-row).
        Sm3dlNativeGame::Sm3dlPicaDisplayTransfer rawCopy{};
        rawCopy.InputAddress = kRtGuest;
        rawCopy.OutputAddress = kDstGuest;
        rawCopy.InputSize = 0U;
        rawCopy.OutputSize = (32U << 16U) | 480U; // gap=32*16=512B, width=480*16=7680B
        rawCopy.Flags = 8U;
        rawCopy.TextureCopyBytes = 240U * 400U * 4U;
        bool deferred = false;
        Require(copyQ.SubmitDisplayTransfer(rawCopy, &deferred, &err) && deferred,
                "50-span raw TextureCopy must defer to GPU");
        Require(observeCalls == 50U, "un-preobserved 50-span copy should observe all 50 spans");

        // 3. Two draws sampling kDstPhys should reuse the exact cached SharedBytes base buffer.
        Require(copyQ.SubmitDrawPacket(makeCopyDraw(kRtPhys, true), &err), err);
        Require(copyQ.SubmitDrawPacket(makeCopyDraw(kRtPhys, true), &err), err);
        const auto sampledDraws = copyQ.TakePendingDraws();
        Require(sampledDraws.size() == 2U, "two sampling draws queued");
        const auto findTex = [](const Sm3dlNativeGame::Sm3dlPicaDrawSubmission& s)
            -> const Sm3dlNativeGame::Sm3dlPicaResourceSnapshot* {
            for (const auto& r : s.Resources) {
                if (r.Kind == Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture) return &r;
            }
            return nullptr;
        };
        const auto* t0 = findTex(sampledDraws[0]);
        const auto* t1 = findTex(sampledDraws[1]);
        Require(t0 != nullptr && t1 != nullptr &&
                    t0->CopyReferences.size() == 50U && t1->CopyReferences.size() == 50U,
                "both sampling draws should carry all 50 sorted copy references");
        Require(t0->SharedBytes != nullptr && t0->SharedBytes == t1->SharedBytes,
                "second draw sampling unchanged 50-span copy must reuse cached SharedBytes base");

        // 4. Mutate a byte inside the first 512-byte gap (offset 7680) and verify cache rebuilds.
        Require(copyMem.Write8(kDstGuest + 7680U, 0x5AU), "write gap byte");
        Require(copyQ.SubmitDrawPacket(makeCopyDraw(kRtPhys, true), &err), err);
        const auto afterGapEdit = copyQ.TakePendingDraws();
        const auto* t2 = afterGapEdit.size() == 1U ? findTex(afterGapEdit[0]) : nullptr;
        Require(t2 != nullptr && t2->SharedBytes != nullptr &&
                    t2->SharedBytes != t0->SharedBytes &&
                    (*t2->SharedBytes)[7680U] == 0x5AU,
                "mutating a CPU-owned gap byte must invalidate and rebuild cached copy base");

        // 5. SetNextRawCopyPreObserved(true) skips redundant ObserveWrites calls.
        const uint32_t observeBefore = observeCalls;
        copyQ.SetNextRawCopyPreObserved(true);
        Require(copyQ.SubmitDisplayTransfer(rawCopy, &deferred, &err) && deferred,
                "pre-observed 50-span raw TextureCopy must defer");
        Require(observeCalls == observeBefore,
                "SetNextRawCopyPreObserved(true) must skip ObserveWrites during SubmitDisplayTransfer");

        // 6. InvalidateRawCopyRange removes producer references for the invalidated destination.
        copyQ.InvalidateRawCopyRange(kDstPhys, 512U * 1024U);
        std::vector<Fast::Renderer3ds::PicaTextureCopyReference> liveRefs;
        copyQ.CollectLiveCopyReferences(liveRefs);
        Require(liveRefs.empty(), "InvalidateRawCopyRange must drop invalidated raw copy producer");
        copyMem.SetWriteObserver({});
    }

    // 7. Strict monotonic FIFO ordering across P3D, DisplayTransfer, MemoryFill,
    //    0-draw right-eye P3D, and suppressed PPF sharing the same draw boundary.
    {
        Require(queue.QueuesInterruptsAfterGpuWork(),
                "submission queue must advertise QueuesInterruptsAfterGpuWork");
        (void)queue.TakePendingBatch();
        Require(queue.SubmitDrawPacket(packet, &error), error);
        Require(queue.SubmitInterruptAfterGpuWork(
                    Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d, &error),
                error);
        deferredToGpu = false;
        Require(queue.SubmitDisplayTransfer(
                    {0x14000200U, 0x14000300U, 0x00100010U, 0x00100010U, 0U},
                    &deferredToGpu, &error) && deferredToGpu,
                error);
        Require(queue.SubmitMemoryFill(fillCommand, &deferredToGpu, &error) &&
                    deferredToGpu,
                error);
        // Simulate right-eye 0-draw P3D and suppressed PPF arriving after the fill.
        Require(queue.SubmitInterruptAfterGpuWork(
                    Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d, &error),
                error);
        Require(queue.SubmitInterruptAfterGpuWork(
                    Sm3dlNativeGame::Sm3dlPicaInterruptId::Ppf, &error),
                error);
        const auto fifoBatch = queue.TakePendingBatch();
        Require(fifoBatch.Draws.size() == 1U &&
                    fifoBatch.Completions.size() == 3U &&
                    fifoBatch.DisplayTransfers.size() == 1U &&
                    fifoBatch.MemoryFills.size() == 2U,
                "FIFO ordering batch counts mismatch");
        const uint64_t drawId = fifoBatch.Draws[0].Id;
        const uint64_t p3dLeftId = fifoBatch.Completions[0].Id;
        const uint64_t dtLeftId = fifoBatch.DisplayTransfers[0].CompletionId;
        const uint64_t fillOrderId = fifoBatch.MemoryFills[0].OrderCompletionId;
        const uint64_t p3dRightId = fifoBatch.Completions[1].Id;
        const uint64_t ppfRightId = fifoBatch.Completions[2].Id;
        Require(fifoBatch.Completions[0].AfterDrawSubmissionId == drawId &&
                    fifoBatch.DisplayTransfers[0].AfterDrawSubmissionId == drawId &&
                    fifoBatch.MemoryFills[0].BeforeDrawSubmissionId == drawId + 1U &&
                    fifoBatch.Completions[1].AfterDrawSubmissionId == drawId &&
                    fifoBatch.Completions[2].AfterDrawSubmissionId == drawId &&
                    p3dLeftId < dtLeftId && dtLeftId < fillOrderId &&
                    fillOrderId <= p3dRightId && p3dRightId < ppfRightId,
                "FIFO CompletionId/OrderCompletionId order must be P3D_L < DT_L < Fill <= P3D_R < PPF_R");
    }

    // 8. Pre-e3fa3b25 / legacy savestate restore guard: restoring a queue whose
    //    mNextSubmissionId > lastSubmittedDrawId + 1 followed by a 0-draw P3D
    //    completion must synchronize lastSubmittedDrawId and drain cleanly
    //    without aborting, while still rejecting out-of-range draw IDs.
    {
        const uint64_t expectedRestoredDrawId = queue.LastSubmittedDrawId();
        Require(expectedRestoredDrawId >= 4U,
                "queue must have advanced past multiple submitted draws");
        const auto legacySnapshot = queue.CaptureState();
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView legacyMem(
            memory, {{0x20000000U, 0x14000000U, 0x2000U}});
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue legacyQueue(
            std::move(legacyMem), true);
        Require(legacyQueue.LastSubmittedDrawId() == 0U,
                "fresh queue LastSubmittedDrawId must start at 0");
        Require(legacyQueue.RestoreState(legacySnapshot, &error), error);
        Require(legacyQueue.LastSubmittedDrawId() == expectedRestoredDrawId,
                "restored queue LastSubmittedDrawId must match mNextSubmissionId - 1");

        // 0-draw P3D completion immediately after restore (e.g. skipped eye / state-only list).
        Require(legacyQueue.SubmitInterruptAfterGpuWork(
                    Sm3dlNativeGame::Sm3dlPicaInterruptId::P3d, &error),
                error);
        const auto zeroDrawBatch = legacyQueue.TakePendingBatch();
        Require(zeroDrawBatch.Draws.empty() &&
                    zeroDrawBatch.Completions.size() == 1U &&
                    zeroDrawBatch.Completions[0].AfterDrawSubmissionId ==
                        expectedRestoredDrawId,
                "0-draw P3D completion after restore must target mNextSubmissionId - 1");

        // Synchronize helper restores watermark even when visual replay had 0 or stale id.
        Require(Sm3dlNativeGame::SynchronizeRestoredPicaLastSubmittedDrawId(
                    0U, legacyQueue.LastSubmittedDrawId()) == expectedRestoredDrawId &&
                    Sm3dlNativeGame::SynchronizeRestoredPicaLastSubmittedDrawId(
                        1U, legacyQueue.LastSubmittedDrawId()) == expectedRestoredDrawId &&
                    Sm3dlNativeGame::SynchronizeRestoredPicaLastSubmittedDrawId(
                        7U, 0U) == 7U,
                "SynchronizeRestoredPicaLastSubmittedDrawId mismatch");

        // Drain boundary guard handles stale lastSubmittedDrawId < mNextSubmissionId - 1
        // on both 0-draw batches and pre-batch + new-draw batches.
        const auto zeroDrawPlan = Sm3dlNativeGame::PlanSm3dlPicaInitialDrainBoundary(
            /*lastSubmittedDrawId=*/0U, /*firstBatchDrawId=*/0U,
            legacyQueue.LastSubmittedDrawId(),
            zeroDrawBatch.Completions[0].AfterDrawSubmissionId);
        Require(zeroDrawPlan.InitialBoundaryDrawId == expectedRestoredDrawId &&
                    zeroDrawPlan.AdvancedLastSubmittedDrawId == expectedRestoredDrawId,
                "0-draw drain boundary must advance to restored completion draw id");

        const auto mixedBatchPlan = Sm3dlNativeGame::PlanSm3dlPicaInitialDrainBoundary(
            /*lastSubmittedDrawId=*/0U,
            /*firstBatchDrawId=*/expectedRestoredDrawId + 1U,
            /*queueLastSubmittedDrawId=*/0U,
            /*maxQueuedAfterDrawId=*/expectedRestoredDrawId + 1U);
        Require(mixedBatchPlan.InitialBoundaryDrawId == expectedRestoredDrawId &&
                    mixedBatchPlan.AdvancedLastSubmittedDrawId == expectedRestoredDrawId,
                "mixed-batch drain boundary must stop strictly before firstBatchDrawId");

        // Out-of-range completion past queue watermark must NOT be silently clamped.
        const auto bogusPlan = Sm3dlNativeGame::PlanSm3dlPicaInitialDrainBoundary(
            /*lastSubmittedDrawId=*/0U, /*firstBatchDrawId=*/0U,
            legacyQueue.LastSubmittedDrawId(),
            expectedRestoredDrawId + 5U);
        Require(bogusPlan.InitialBoundaryDrawId == 0U &&
                    bogusPlan.AdvancedLastSubmittedDrawId == 0U,
                "out-of-range completion past queue watermark must remain rejected");
    }

    // 9. RunUntilGuestWait spin-yield policy regression:
    //    - waitStart must be captured whenever foregroundSpinSlices != 0 even
    //      when SM3DL_DIAGNOSE_GUEST_WAIT is unset (leaving waitStart at epoch
    //      0 tripped the 14 ms cap on the very first Yielded slice).
    //    - GX worker wakeups (HostAttentionPending) and explicit deadlines
    //      (PauseDeadlineReached) must precede foreground spin caps so
    //      mid-frame upper/lower splits never mark gForegroundSpinYielded=true
    //      and cause superseded=1 + thin_frame drops.
    //    - Mid-frame withheld upper transfers suppress the 14 ms wall cap
    //      while preserving the ForegroundSpinSlices upper bound.
    {
        using Sm3dlNativeGame::EvaluateGuestWaitYieldAction;
        using Sm3dlNativeGame::GuestWaitYieldAction;
        using Sm3dlNativeGame::GuestWaitYieldInput;
        using Sm3dlNativeGame::ShouldCaptureGuestWaitStart;

        Require(!ShouldCaptureGuestWaitStart(false, 0U),
                "waitStart not needed when both diagnostics and spin slices are off");
        Require(ShouldCaptureGuestWaitStart(true, 0U),
                "waitStart required when diagnostic timeout is enabled");
        Require(ShouldCaptureGuestWaitStart(false, 64U),
                "waitStart required whenever foregroundSpinSlices is active");

        // Normal first slice under 14 ms must continue (never falsely yield).
        {
            GuestWaitYieldInput in{};
            in.ForegroundSpinSlicesLimit = 64U;
            in.CompletedForegroundSlices = 1U;
            in.ElapsedSinceWaitStart = std::chrono::milliseconds(1);
            Require(EvaluateGuestWaitYieldAction(in) == GuestWaitYieldAction::Continue,
                    "first fast foreground slice must continue");
        }

        // GX worker wakeup takes priority even if spin count or wall cap were hit.
        {
            GuestWaitYieldInput in{};
            in.HostAttentionPending = true;
            in.ForegroundSpinSlicesLimit = 64U;
            in.CompletedForegroundSlices = 64U;
            in.ElapsedSinceWaitStart = std::chrono::milliseconds(25);
            Require(EvaluateGuestWaitYieldAction(in) == GuestWaitYieldAction::HostAttention,
                    "GX worker attention must not be misclassified as foreground spin yield");
        }

        // Explicit half-step/boost deadline takes priority over foreground spin cap.
        {
            GuestWaitYieldInput in{};
            in.PauseDeadlineReached = true;
            in.ForegroundSpinSlicesLimit = 64U;
            in.CompletedForegroundSlices = 64U;
            in.ElapsedSinceWaitStart = std::chrono::milliseconds(25);
            Require(EvaluateGuestWaitYieldAction(in) == GuestWaitYieldAction::PauseDeadline,
                    "pause deadline must precede foreground spin yield");
        }

        // Background-only and secondary deadline keep highest priority.
        {
            GuestWaitYieldInput in{};
            in.OnlyBackgroundThreadsReady = true;
            in.HostAttentionPending = true;
            in.ForegroundSpinSlicesLimit = 64U;
            in.CompletedForegroundSlices = 64U;
            Require(EvaluateGuestWaitYieldAction(in) == GuestWaitYieldAction::BackgroundOnlyReady,
                    "OnlyBackgroundThreadsReady must take highest priority");
        }
        {
            GuestWaitYieldInput in{};
            in.SecondaryDeadlineYielded = true;
            in.HostAttentionPending = true;
            in.ForegroundSpinSlicesLimit = 64U;
            in.CompletedForegroundSlices = 64U;
            Require(EvaluateGuestWaitYieldAction(in) == GuestWaitYieldAction::SecondaryDeadlineYield,
                    "SecondaryDeadlineYielded must precede attention and spin yield");
        }

        // Genuine foreground spin triggers on either 14 ms wall cap or slice cap.
        {
            GuestWaitYieldInput in{};
            in.ForegroundSpinSlicesLimit = 64U;
            in.CompletedForegroundSlices = 3U;
            in.ElapsedSinceWaitStart = std::chrono::milliseconds(14);
            Require(EvaluateGuestWaitYieldAction(in) == GuestWaitYieldAction::ForegroundSpinYield,
                    "14 ms wall cap must yield a genuine foreground spin");
        }
        {
            GuestWaitYieldInput in{};
            in.ForegroundSpinSlicesLimit = 64U;
            in.CompletedForegroundSlices = 64U;
            in.ElapsedSinceWaitStart = std::chrono::milliseconds(2);
            Require(EvaluateGuestWaitYieldAction(in) == GuestWaitYieldAction::ForegroundSpinYield,
                    "slice cap must yield a genuine foreground spin");
        }

        // With a withheld upper transfer (mid-frame waiting for lower HUD pass),
        // the 14 ms wall cap is suppressed up to the 28 ms hard safety ceiling
        // on active frames, while blackout loading enforces the tight wall cap.
        {
            GuestWaitYieldInput in{};
            in.ForegroundSpinSlicesLimit = 64U;
            in.CompletedForegroundSlices = 5U;
            in.AllowForegroundSpinWallCap = false;
            in.ElapsedSinceWaitStart = std::chrono::milliseconds(20);
            Require(EvaluateGuestWaitYieldAction(in) == GuestWaitYieldAction::Continue,
                    "withheld upper transfer must suppress mid-frame 14 ms wall-cap split");
            in.ElapsedSinceWaitStart = Sm3dlNativeGame::kWithheldTransferHardWallCap;
            Require(EvaluateGuestWaitYieldAction(in) == GuestWaitYieldAction::ForegroundSpinYield,
                    "withheld upper transfer must still enforce 28 ms hard safety wall cap");
            in.ElapsedSinceWaitStart = std::chrono::milliseconds(20);
            in.CompletedForegroundSlices = 64U;
            Require(EvaluateGuestWaitYieldAction(in) == GuestWaitYieldAction::ForegroundSpinYield,
                    "slice cap must still bound infinite spin even with withheld upper transfer");

            // During blackout loading, withheld upper transfer MUST NOT bypass
            // the tight 9.5 ms blackout wall budget.
            GuestWaitYieldInput blackoutIn{};
            blackoutIn.ForegroundSpinSlicesLimit = 64U;
            blackoutIn.CompletedForegroundSlices = 2U;
            blackoutIn.AllowForegroundSpinWallCap = false;
            blackoutIn.BlackoutLoadingActive = true;
            blackoutIn.ForegroundSpinWallCapOverride =
                Sm3dlNativeGame::ComputeHostFrameGuestWallBudget(/*blackoutLoading=*/true);
            blackoutIn.ElapsedSinceWaitStart = std::chrono::microseconds(9400);
            Require(EvaluateGuestWaitYieldAction(blackoutIn) == GuestWaitYieldAction::Continue,
                    "blackout frame below 9.5 ms budget must continue");
            blackoutIn.ElapsedSinceWaitStart = std::chrono::microseconds(9500);
            Require(EvaluateGuestWaitYieldAction(blackoutIn) == GuestWaitYieldAction::ForegroundSpinYield,
                    "blackout loading must enforce 9.5 ms wall cap even with withheld upper transfer");
        }

        // Shared host-frame guest wall budget & guestRefreshesDue catch-up break.
        {
            Require(Sm3dlNativeGame::ComputeHostFrameGuestWallBudget(true) ==
                        std::chrono::microseconds(9500),
                    "blackout host-frame guest budget must be 9.5 ms");
            Require(Sm3dlNativeGame::ComputeHostFrameGuestWallBudget(false) ==
                        std::chrono::microseconds(13000),
                    "active host-frame guest budget must be 13.0 ms");
            Require(Sm3dlNativeGame::ComputeHostFrameGuestWallBudget(false, false) ==
                        std::chrono::microseconds(13000),
                    "active single-refresh host-frame guest budget must be 13.0 ms");
            Require(Sm3dlNativeGame::ComputeHostFrameGuestWallBudget(false, true) ==
                        Sm3dlNativeGame::kActivePairHostFrameGuestWallBudget &&
                        Sm3dlNativeGame::kActivePairHostFrameGuestWallBudget ==
                            std::chrono::microseconds(28000),
                    "active 2-refresh pair host-frame guest budget must be 28.0 ms");
            Require(Sm3dlNativeGame::ComputeHostFrameGuestWallBudget(true, true) ==
                        std::chrono::microseconds(9500),
                    "blackout loading must override pair budget and keep 9.5 ms cap");

            // Pair-mode wall override lets a heavy 2-refresh step finish past
            // 13 ms without spurious ForegroundSpinYield, while still capping
            // runaway hangs at 28 ms.
            GuestWaitYieldInput pairIn{};
            pairIn.ForegroundSpinSlicesLimit = 64U;
            pairIn.CompletedForegroundSlices = 4U;
            pairIn.AllowForegroundSpinWallCap = true;
            pairIn.ForegroundSpinWallCapOverride =
                Sm3dlNativeGame::ComputeHostFrameGuestWallBudget(false, true);
            pairIn.ElapsedSinceWaitStart = std::chrono::milliseconds(20);
            Require(EvaluateGuestWaitYieldAction(pairIn) == GuestWaitYieldAction::Continue,
                    "2-refresh pair wall budget must allow 20 ms step without yielding");
            pairIn.ElapsedSinceWaitStart = Sm3dlNativeGame::kActivePairHostFrameGuestWallBudget;
            Require(EvaluateGuestWaitYieldAction(pairIn) == GuestWaitYieldAction::ForegroundSpinYield,
                    "2-refresh pair wall budget must still yield at 28 ms safety cap");

            Require(Sm3dlNativeGame::ShouldBreakGuestRefreshCatchupLoop(
                        /*guestRefreshIndex=*/0U, /*guestRefreshIterations=*/2U,
                        /*wallDeadlineActive=*/true, /*wallDeadlineReached=*/true),
                    "expired shared host-frame deadline must break guestRefreshesDue==2 catch-up");
            Require(!Sm3dlNativeGame::ShouldBreakGuestRefreshCatchupLoop(
                        /*guestRefreshIndex=*/1U, /*guestRefreshIterations=*/2U,
                        /*wallDeadlineActive=*/true, /*wallDeadlineReached=*/true),
                    "last refresh iteration does not break catch-up");
            Require(!Sm3dlNativeGame::ShouldBreakGuestRefreshCatchupLoop(
                        /*guestRefreshIndex=*/0U, /*guestRefreshIterations=*/2U,
                        /*wallDeadlineActive=*/true, /*wallDeadlineReached=*/false),
                    "non-expired deadline must allow second catch-up refresh");
            Require(!Sm3dlNativeGame::ShouldBreakGuestRefreshCatchupLoop(
                        /*guestRefreshIndex=*/0U, /*guestRefreshIterations=*/2U,
                        /*wallDeadlineActive=*/false, /*wallDeadlineReached=*/true),
                    "inactive wall deadline must not break catch-up");
        }

        // ForegroundSpinSlicesLimit == 0 (SM3DL) never spin-yields.
        {
            GuestWaitYieldInput in{};
            in.ForegroundSpinSlicesLimit = 0U;
            in.CompletedForegroundSlices = 1000U;
            in.ElapsedSinceWaitStart = std::chrono::milliseconds(500);
            Require(EvaluateGuestWaitYieldAction(in) == GuestWaitYieldAction::Continue,
                    "ForegroundSpinSlicesLimit=0 must never foreground-spin-yield");
        }
    }

    // Wave 13B-1: GpuRegisteredPagesWriteGen O(1) cert fast path & per-frame
    // dynamic geometry bump arena (vertex + indexed slices across queued frames).
    {
        using namespace Sm3dlNativeGame;
        NativeA32Memory mem;
        std::string err;
        Require(mem.MapRegion({"wave13b1_gpu_cert_arena", 0x14000000U, 0x20000U, true, false}, &err),
                err);
        Sm3dlPicaPhysicalMemoryView view(mem, {{0x20000000U, 0x14000000U, 0x20000U}});
        Sm3dlNativePicaSubmissionQueue q(view, true);
        q.SetLeanCapture(true);

        constexpr uint32_t kVtxOff = 0x1000U;      // tracked vertex page
        constexpr uint32_t kIdxOff = 0x2000U;      // tracked index page
        constexpr uint32_t kTexOff = 0x4000U;      // tracked texture page
        constexpr uint32_t kUntrackedOff = 0x1E000U; // unrelated CPU stack/heap page
        constexpr uint32_t kVtxGuest = 0x14000000U + kVtxOff;
        constexpr uint32_t kIdxGuest = 0x14000000U + kIdxOff;
        constexpr uint32_t kTexGuest = 0x14000000U + kTexOff;
        constexpr uint32_t kUntrackedGuest = 0x14000000U + kUntrackedOff;

        std::array<uint8_t, 64> vtxBytes{};
        std::array<uint8_t, 12> idxBytes{};
        std::array<uint8_t, 256> texBytes{};
        vtxBytes.fill(0x11U);
        for (uint16_t i = 0U; i < 6U; ++i) {
            idxBytes[i * 2U] = static_cast<uint8_t>(i & 3U);
            idxBytes[i * 2U + 1U] = 0U;
        }
        texBytes.fill(0x22U);
        Require(mem.WriteBytes(kVtxGuest, vtxBytes) &&
                    mem.WriteBytes(kIdxGuest, idxBytes) &&
                    mem.WriteBytes(kTexGuest, texBytes),
                "seed wave13b1 buffers");

        auto makeIndexedDraw = [&]() {
            Sm3dlPicaDrawPacket p{};
            p.Indexed = true;
            p.Registers[0x11CU] = 0x2001C000U >> 3U;
            p.Registers[0x11DU] = 0x20018000U >> 3U;
            p.Registers[0x11EU] = 16U | (15U << 12U);
            p.Registers[0x200U] = 0x20000000U >> 3U;
            p.Registers[0x201U] = 0x0000000BU; // attr0: 3x float
            p.Registers[0x202U] = 0U;
            p.Registers[0x203U] = kVtxOff;
            p.Registers[0x204U] = 0U;
            p.Registers[0x205U] = (12U << 16U) | (1U << 28U);
            p.Registers[0x227U] = 0x80000000U | kIdxOff; // 16-bit index
            p.Registers[0x228U] = 6U;
            p.Registers[0x080U] = 1U;
            p.Registers[0x082U] = (8U << 16U) | 8U;
            p.Registers[0x085U] = (0x20000000U + kTexOff) >> 3U;
            p.Registers[0x08EU] = 0U; // RGBA8
            return p;
        };

        // 1. First capture registers GPU pages for vertex, index, and texture buffers.
        Require(q.SubmitDrawPacket(makeIndexedDraw(), &err), err);
        auto warmDraws = q.TakePendingDraws();
        Require(warmDraws.size() == 1U && warmDraws[0].Resources.size() >= 3U,
                "wave13b1 warm draw captured vtx + idx + tex");

        const uint64_t gpuGenAfterWarm = mem.GpuRegisteredPagesWriteGen();
        const uint64_t globalCertBeforeNoise = mem.GlobalWriteCertificate();

        const auto findRes = [](const Sm3dlPicaDrawSubmission& s, Sm3dlPicaResourceKind k) {
            for (const auto& r : s.Resources) {
                if (r.Kind == k) return &r;
            }
            return static_cast<const Sm3dlPicaResourceSnapshot*>(nullptr);
        };
        const auto* warmVtx = findRes(warmDraws[0], Sm3dlPicaResourceKind::VertexLoader);
        const auto* warmIdx = findRes(warmDraws[0], Sm3dlPicaResourceKind::IndexBuffer);
        const auto* warmTex = findRes(warmDraws[0], Sm3dlPicaResourceKind::Texture);
        Require(warmVtx != nullptr && warmIdx != nullptr && warmTex != nullptr,
                "wave13b1 warm draw missing vtx/idx/tex resource");

        // 2. Heavy writes to an UNTRACKED CPU page must bump GlobalWriteCertificate
        //    without bumping GpuRegisteredPagesWriteGen, keeping O(1) cert hits active.
        q.BeginCommandListBatch();
        for (uint32_t step = 0U; step < 32U; ++step) {
            const std::array<uint8_t, 4> cpuNoise{
                static_cast<uint8_t>(step), 0xA5U, 0x5AU, 0xFFU};
            Require(mem.WriteBytes(kUntrackedGuest + (step & 7U) * 4U, cpuNoise),
                    "write untracked cpu page");
            Require(q.SubmitDrawPacket(makeIndexedDraw(), &err), err);
        }
        q.EndCommandListBatch();
        const auto quietBatch = q.TakePendingDraws();
        Require(quietBatch.size() == 32U, "wave13b1 quiet batch size");
        Require(mem.GlobalWriteCertificate() >= globalCertBeforeNoise + 32U,
                "untracked CPU writes must still advance GlobalWriteCertificate");
        Require(mem.GpuRegisteredPagesWriteGen() == gpuGenAfterWarm,
                "untracked CPU writes must NOT bump GpuRegisteredPagesWriteGen");
        for (const auto& d : quietBatch) {
            const auto* dv = findRes(d, Sm3dlPicaResourceKind::VertexLoader);
            const auto* di = findRes(d, Sm3dlPicaResourceKind::IndexBuffer);
            const auto* dt = findRes(d, Sm3dlPicaResourceKind::Texture);
            Require(dv != nullptr && di != nullptr && dt != nullptr &&
                        dv->ContentVersion == warmVtx->ContentVersion &&
                        di->ContentVersion == warmIdx->ContentVersion &&
                        dt->ContentVersion == warmTex->ContentVersion,
                    "untracked CPU writes must preserve O(1) cached resource versions");
        }

        // 3. A single write to a TRACKED vertex or texture page bumps GpuRegisteredPagesWriteGen
        //    and invalidates the cached snapshot immediately.
        const std::array<uint8_t, 4> mutVtx{0x77U, 0x88U, 0x99U, 0xAAU};
        Require(mem.WriteBytes(kVtxGuest, mutVtx), "mutate tracked vertex page");
        const uint64_t gpuGenAfterVtxWrite = mem.GpuRegisteredPagesWriteGen();
        Require(gpuGenAfterVtxWrite > gpuGenAfterWarm,
                "write to tracked vertex page must bump GpuRegisteredPagesWriteGen");
        Require(q.SubmitDrawPacket(makeIndexedDraw(), &err), err);
        const auto afterVtxMut = q.TakePendingDraws();
        const auto* mutVtxRes = afterVtxMut.size() == 1U
                                    ? findRes(afterVtxMut[0], Sm3dlPicaResourceKind::VertexLoader)
                                    : nullptr;
        Require(mutVtxRes != nullptr &&
                    mutVtxRes->ResolvedBytes()[0] == 0x77U &&
                    mutVtxRes->ContentVersion != warmVtx->ContentVersion,
                "tracked vertex mutation invalidated cache and captured updated bytes");

        // 4. ClearGpuRegisteredPages also bumps GpuRegisteredPagesWriteGen monotonically.
        const uint64_t gpuGenBeforeClear = mem.GpuRegisteredPagesWriteGen();
        mem.ClearGpuRegisteredPages();
        Require(mem.GpuRegisteredPagesWriteGen() > gpuGenBeforeClear,
                "ClearGpuRegisteredPages must bump GpuRegisteredPagesWriteGen");

        // 5. Dynamic geometry bump arena: retain in-flight snapshots across multiple chunks
        //    while mutating both vertex and index buffers every draw; verify every in-flight
        //    snapshot keeps its exact original bytes and index slices propagate cleanly.
        std::vector<Sm3dlPicaDrawSubmission> inFlight;
        std::vector<uint8_t> expectedVtxByte;
        std::vector<uint16_t> expectedIdx0;
        for (uint32_t frame = 0U; frame < 16U; ++frame) {
            for (uint32_t draw = 0U; draw < 4U; ++draw) {
                const uint8_t tag = static_cast<uint8_t>(0x30U + frame * 4U + draw);
                const uint16_t idx0 = static_cast<uint16_t>((frame + draw) & 3U);
                vtxBytes[0] = tag;
                vtxBytes[11] = static_cast<uint8_t>(tag ^ 0x5AU);
                idxBytes[0] = static_cast<uint8_t>(idx0);
                idxBytes[1] = 0U;
                Require(mem.WriteBytes(kVtxGuest, vtxBytes) &&
                            mem.WriteBytes(kIdxGuest, idxBytes),
                        "write dynamic frame vertex+index bytes");
                Require(q.SubmitDrawPacket(makeIndexedDraw(), &err), err);
                auto taken = q.TakePendingDraws();
                Require(taken.size() == 1U, "dynamic frame draw count");
                inFlight.push_back(std::move(taken[0]));
                expectedVtxByte.push_back(tag);
                expectedIdx0.push_back(idx0);
            }
        }
        for (size_t i = 0U; i < inFlight.size(); ++i) {
            const Sm3dlPicaResourceSnapshot* vtxSnap = nullptr;
            const Sm3dlPicaResourceSnapshot* idxSnap = nullptr;
            for (const auto& r : inFlight[i].Resources) {
                if (r.Kind == Sm3dlPicaResourceKind::VertexLoader) vtxSnap = &r;
                if (r.Kind == Sm3dlPicaResourceKind::IndexBuffer) idxSnap = &r;
            }
            Require(vtxSnap != nullptr && idxSnap != nullptr, "in-flight draw has vtx + idx snapshots");
            const auto vSpan = vtxSnap->ResolvedBytes();
            const auto iSpan = idxSnap->ResolvedBytes();
            Require(vSpan.size() >= 12U &&
                        vSpan[0] == expectedVtxByte[i] &&
                        vSpan[11] == static_cast<uint8_t>(expectedVtxByte[i] ^ 0x5AU) &&
                        iSpan.size() >= 2U &&
                        iSpan[0] == static_cast<uint8_t>(expectedIdx0[i]),
                    "in-flight dynamic geometry arena snapshot bytes corrupted across frames");
        }
        // Verify two dynamic draws from the same frame share arena chunk backing with distinct offsets.
        const auto* vA = findRes(inFlight[4U], Sm3dlPicaResourceKind::VertexLoader);
        const auto* vB = findRes(inFlight[5U], Sm3dlPicaResourceKind::VertexLoader);
        const auto* iA = findRes(inFlight[4U], Sm3dlPicaResourceKind::IndexBuffer);
        const auto* iB = findRes(inFlight[5U], Sm3dlPicaResourceKind::IndexBuffer);
        Require(vA != nullptr && vB != nullptr && iA != nullptr && iB != nullptr &&
                    vA->SharedBytes == vB->SharedBytes &&
                    vA->SharedByteOffset != vB->SharedByteOffset &&
                    iA->SharedBytes == iB->SharedBytes &&
                    iA->SharedByteOffset != iB->SharedByteOffset,
                "same-frame dynamic vertex and index misses must bump-allocate from shared arena chunks");
    }

    // Wave 19: GetSynchronousWritePointer preserves O(1) GlobalWriteCertificate +
    // GpuRegisteredPagesWriteGen, and page-incremental large dynamic texture capture
    // recycles buffers with bit-exact GF(2) CRC32/CRC32C 4 KiB page combine.
    {
        using namespace Sm3dlNativeGame;
        NativeA32Memory mem;
        constexpr uint32_t kGuestBase = 0x14000000U;
        constexpr uint32_t kPhysBase = 0x20000000U;
        constexpr size_t kRegionBytes = 0x00400000U;
        std::string err;
        Require(mem.MapRegion({"wave19_atlas", kGuestBase, kRegionBytes, true, false}, &err),
                err);

        // 1. GetSynchronousWritePointer must NOT poison GlobalWriteCertificate or GpuRegisteredPagesWriteGen.
        const uint64_t cert0 = mem.GlobalWriteCertificateAcquire();
        Require(cert0 != 0U, "initial GlobalWriteCertificateAcquire active");
        uint8_t* syncPtr = mem.GetSynchronousWritePointer(kGuestBase + 0x1000U, 256U);
        Require(syncPtr != nullptr, "GetSynchronousWritePointer returns valid writable pointer");
        syncPtr[0] = 0x5AU;
        syncPtr[255] = 0xA5U;
        Require(mem.GlobalWriteCertificateAcquire() > cert0 &&
                    mem.GpuRegisteredPagesWriteGenAcquire() != 0U,
                "GetSynchronousWritePointer preserves O(1) certificates without escaping");

        // 2. Bit-exact GF(2) 4 KiB CRC32/CRC32C page combine matches HashSm3dlPicaSnapshot
        //    on both exact 4 KiB multiples (1 MiB) and non-4 KiB tails.
        std::vector<uint8_t> bigBuf((1U << 20) + 333U);
        for (size_t i = 0U; i < bigBuf.size(); ++i) {
            bigBuf[i] = static_cast<uint8_t>((i * 131U + 17U) ^ (i >> 7U));
        }
        const size_t fullPages = bigBuf.size() >> 12U;
        std::vector<uint64_t> pageHashes(fullPages);
        for (size_t p = 0U; p < fullPages; ++p) {
            pageHashes[p] = HashSm3dlPicaSnapshotZeroSeed(
                std::span<const uint8_t>(bigBuf).subspan(p << 12U, kSm3dlPicaSnapshotHashPageBytes));
        }
        const uint64_t combinedFull = CombineSm3dlPicaSnapshot4KPages(
            pageHashes, std::span<const uint8_t>(bigBuf).subspan(fullPages << 12U));
        const uint64_t directFull = HashSm3dlPicaSnapshot(bigBuf);
        Require(combinedFull == directFull,
                "CombineSm3dlPicaSnapshot4KPages must be bit-identical to HashSm3dlPicaSnapshot (1 MiB + tail)");
        // Mutate a single page and update ONLY that page's hash.
        bigBuf[(73U << 12U) + 19U] ^= 0xFFU;
        pageHashes[73U] = HashSm3dlPicaSnapshotZeroSeed(
            std::span<const uint8_t>(bigBuf).subspan(73U << 12U, kSm3dlPicaSnapshotHashPageBytes));
        Require(CombineSm3dlPicaSnapshot4KPages(
                    pageHashes, std::span<const uint8_t>(bigBuf).subspan(fullPages << 12U)) ==
                    HashSm3dlPicaSnapshot(bigBuf),
                "single-page CRC32/CRC32C update remains bit-identical after mutation");

        // 3. Page-incremental large dynamic texture capture (1024x1024 ETC1A4 = 1 MiB):
        //    verifies identical ContentHash / BaseLevelContentHash, populated SharedPageHashes,
        //    buffer recycling after in-flight frames drop, and O(dirty pages) CopiedBytes.
        constexpr uint32_t kAtlasOff = 0x00100000U;
        constexpr size_t kAtlasBytes = 1024U * 1024U; // 1024x1024 ETC1A4 (format 13) = 1 MiB
        constexpr uint32_t kVtxOff = 0x00020000U;
        std::vector<uint8_t> atlas(kAtlasBytes, 0x22U);
        for (size_t i = 0U; i < kAtlasBytes; i += 64U) {
            atlas[i] = static_cast<uint8_t>((i >> 6U) & 0xFFU);
        }
        Require(mem.WriteBytes(kGuestBase + kAtlasOff, atlas), "seed 1 MiB atlas");
        std::array<uint8_t, 36> triVerts{};
        Require(mem.WriteBytes(kGuestBase + kVtxOff, triVerts), "seed tri verts");

        Sm3dlPicaPhysicalMemoryView memView(
            mem, {{kPhysBase, kGuestBase, kRegionBytes}});
        Sm3dlNativePicaSubmissionQueue q(memView);
        q.SetLeanCapture(true);

        auto makeAtlasDraw = [&]() {
            Sm3dlPicaDrawPacket p{};
            p.CommandListAddress = kGuestBase + 0x1000U;
            p.Indexed = false;
            p.Registers[0x11CU] = (kPhysBase + 0x00030000U) >> 3U;
            p.Registers[0x11DU] = (kPhysBase + 0x00040000U) >> 3U;
            p.Registers[0x11EU] = 16U | (15U << 12U);
            p.Registers[0x080U] = 1U; // enable TEX0
            p.Registers[0x082U] = (1024U << 16U) | 1024U;
            p.Registers[0x085U] = (kPhysBase + kAtlasOff) >> 3U;
            p.Registers[0x08EU] = 13U; // ETC1A4
            p.Registers[0x200U] = kPhysBase >> 3U;
            p.Registers[0x201U] = 0x0000000BU;
            p.Registers[0x202U] = 0U;
            p.Registers[0x203U] = kVtxOff;
            p.Registers[0x204U] = 0U;
            p.Registers[0x205U] = (12U << 16U) | (1U << 28U);
            p.Registers[0x228U] = 3U;
            p.Registers[0x22AU] = 0U;
            return p;
        };
        Require(q.SubmitDrawPacket(makeAtlasDraw(), &err), err);
        auto draw0 = q.TakePendingDraws();
        Require(draw0.size() == 1U, "atlas draw0 count");
        const Sm3dlPicaResourceSnapshot* tex0 = nullptr;
        for (const auto& r : draw0[0].Resources) {
            if (r.Kind == Sm3dlPicaResourceKind::Texture) tex0 = &r;
        }
        Require(tex0 != nullptr && tex0->SharedPageHashes != nullptr &&
                    tex0->SharedPageHashes->size() == 256U &&
                    tex0->ContentHash == HashSm3dlPicaSnapshot(atlas) &&
                    tex0->BaseLevelContentHash == HashSm3dlPicaSnapshot(atlas),
                "initial 1 MiB atlas capture produces bit-exact hash and 256 4 KiB page hashes");

        // Mutate 1 single page (page 5) -> verify bit-exact hash & page hash delta.
        const uint8_t oldByte5 = atlas[(5U << 12U) + 128U];
        atlas[(5U << 12U) + 128U] = 0xEEU;
        Require(mem.WriteBytes(kGuestBase + kAtlasOff + (5U << 12U) + 128U,
                               std::span<const uint8_t>(atlas).subspan((5U << 12U) + 128U, 1U)),
                "mutate 1 byte in atlas page 5");
        Require(q.SubmitDrawPacket(makeAtlasDraw(), &err), err);
        auto draw1 = q.TakePendingDraws();
        const Sm3dlPicaResourceSnapshot* tex1 = nullptr;
        for (const auto& r : draw1[0].Resources) {
            if (r.Kind == Sm3dlPicaResourceKind::Texture) tex1 = &r;
        }
        Require(tex1 != nullptr && tex1->SharedBytes != tex0->SharedBytes &&
                    tex1->ContentHash == HashSm3dlPicaSnapshot(atlas) &&
                    tex1->SharedPageHashes != nullptr &&
                    (*tex1->SharedPageHashes)[5U] != (*tex0->SharedPageHashes)[5U] &&
                    (*tex1->SharedPageHashes)[6U] == (*tex0->SharedPageHashes)[6U],
                "1-page atlas mutation updates exact page hash and keeps previous snapshot intact");
        // Verify draw0 snapshot still has its exact original byte!
        Require(tex0->ResolvedBytes()[(5U << 12U) + 128U] == oldByte5 &&
                    tex1->ResolvedBytes()[(5U << 12U) + 128U] == 0xEEU,
                "in-flight atlas snapshot bytes remain immutable while new snapshot sees mutation");

        // Drop draw0 so RecycledPool[0] reaches use_count() == 1, mutate page 9, and verify
        // recycled slot copies ONLY the dirty pages (<= 8 KiB instead of 1024 KiB)!
        const uint8_t* recycledPtr = tex0->SharedBytes->data();
        draw0.clear();
        const uint64_t copiedBefore = q.Counters().CopiedBytes;
        const uint64_t hashedBefore = q.Counters().HashedBytes;
        atlas[(9U << 12U) + 64U] = 0x99U;
        Require(mem.WriteBytes(kGuestBase + kAtlasOff + (9U << 12U) + 64U,
                               std::span<const uint8_t>(atlas).subspan((9U << 12U) + 64U, 1U)),
                "mutate 1 byte in atlas page 9");
        Require(q.SubmitDrawPacket(makeAtlasDraw(), &err), err);
        auto draw2 = q.TakePendingDraws();
        const Sm3dlPicaResourceSnapshot* tex2 = nullptr;
        for (const auto& r : draw2[0].Resources) {
            if (r.Kind == Sm3dlPicaResourceKind::Texture) tex2 = &r;
        }
        const uint64_t copiedDelta = q.Counters().CopiedBytes - copiedBefore;
        const uint64_t hashedDelta = q.Counters().HashedBytes - hashedBefore;
        Require(tex2 != nullptr && tex2->SharedBytes->data() == recycledPtr &&
                    tex2->ContentHash == HashSm3dlPicaSnapshot(atlas) &&
                    tex2->ResolvedBytes()[(5U << 12U) + 128U] == 0xEEU &&
                    tex2->ResolvedBytes()[(9U << 12U) + 64U] == 0x99U &&
                    copiedDelta <= 16384U && hashedDelta <= 8192U,
                "recycled 1 MiB atlas slot reuses backing buffer with O(dirty pages) copy & hash");
    }

    // 4. Inline Resources capacity >= 8, single-pass 4 KiB mipmapped texture hash,
    //    and certificate-page false-sharing suppression guard.
    {
        using namespace Sm3dlNativeGame;
        Sm3dlPicaDrawSubmission emptySub{};
        Require(emptySub.Resources.capacity() >= 8U,
                "Sm3dlPicaDrawSubmission::Resources inline capacity raised to >= 8");

        NativeA32Memory mem;
        constexpr uint32_t kGuestBase = 0x14000000U;
        constexpr uint32_t kPhysBase = 0x20000000U;
        constexpr uint32_t kRegionBytes = 0x00100000U;
        std::string err;
        Require(mem.MapRegion({"fcram_fs", kGuestBase, kRegionBytes, true, true, {}}, &err), err);

        // Place a small 16x16 RGBA8 texture (1024 B) at page offset 0 and a noisy
        // unrelated byte at offset +2048 inside the SAME 4 KiB page (false sharing),
        // plus a separate clean 16x16 RGBA8 texture on another page.
        constexpr uint32_t kSharedPageOff = 0x00010000U;
        constexpr uint32_t kCleanPageOff = 0x00020000U;
        constexpr uint32_t kVtxOff = 0x00030000U;
        std::vector<uint8_t> texShared(16U * 16U * 4U, 0x3AU);
        std::vector<uint8_t> texClean(16U * 16U * 4U, 0x7CU);
        for (size_t i = 0U; i < texShared.size(); ++i) {
            texShared[i] = static_cast<uint8_t>((i * 5U + 11U) & 0xFFU);
            texClean[i] = static_cast<uint8_t>((i * 9U + 3U) & 0xFFU);
        }
        Require(mem.WriteBytes(kGuestBase + kSharedPageOff, texShared), "seed shared-page tex");
        Require(mem.WriteBytes(kGuestBase + kCleanPageOff, texClean), "seed clean-page tex");
        std::array<uint8_t, 36> triVerts{};
        Require(mem.WriteBytes(kGuestBase + kVtxOff, triVerts), "seed verts");

        Sm3dlPicaPhysicalMemoryView memView(mem, {{kPhysBase, kGuestBase, kRegionBytes}});
        Sm3dlNativePicaSubmissionQueue q(memView);
        q.SetLeanCapture(true);

        auto makeDualTexDraw = [&]() {
            Sm3dlPicaDrawPacket p{};
            p.CommandListAddress = kGuestBase + 0x1000U;
            p.Indexed = false;
            p.Registers[0x11CU] = (kPhysBase + 0x00040000U) >> 3U;
            p.Registers[0x11DU] = (kPhysBase + 0x00050000U) >> 3U;
            p.Registers[0x11EU] = 16U | (15U << 12U);
            p.Registers[0x080U] = 3U; // enable TEX0 + TEX1
            p.Registers[0x082U] = (16U << 16U) | 16U;
            p.Registers[0x085U] = (kPhysBase + kSharedPageOff) >> 3U;
            p.Registers[0x08EU] = 0U; // RGBA8
            p.Registers[0x092U] = (16U << 16U) | 16U;
            p.Registers[0x095U] = (kPhysBase + kCleanPageOff) >> 3U;
            p.Registers[0x096U] = 0U; // RGBA8
            p.Registers[0x200U] = kPhysBase >> 3U;
            p.Registers[0x201U] = 0x0000000BU;
            p.Registers[0x202U] = 0U;
            p.Registers[0x203U] = kVtxOff;
            p.Registers[0x204U] = 0U;
            p.Registers[0x205U] = (12U << 16U) | (1U << 28U);
            p.Registers[0x228U] = 3U;
            p.Registers[0x22AU] = 0U;
            return p;
        };

        // Initial capture registers both pages.
        Require(q.SubmitDrawPacket(makeDualTexDraw(), &err), err);
        auto firstDraws = q.TakePendingDraws();
        Require(firstDraws.size() == 1U, "dual-tex first draw");
        uint64_t hash0 = 0U, hash1 = 0U;
        for (const auto& r : firstDraws[0].Resources) {
            if (r.Kind == Sm3dlPicaResourceKind::Texture && r.Slot == 0U) hash0 = r.ContentHash;
            if (r.Kind == Sm3dlPicaResourceKind::Texture && r.Slot == 1U) hash1 = r.ContentHash;
        }
        Require(hash0 == HashSm3dlPicaSnapshot(texShared) && hash1 == HashSm3dlPicaSnapshot(texClean),
                "single-pass 4 KiB first-seen texture hash matches HashSm3dlPicaSnapshot");

        // Trigger false-sharing writes to the unrelated tail of kSharedPageOff's 4 KiB page.
        // The first write fires the armed one-shot GPU cert bit (bumping GpuRegisteredPagesWriteGen);
        // after kCertFalseShareThreshold (3) consecutive epochs of equal bytes after page bumps,
        // texShared stops re-arming its GPU cert page so subsequent noisy writes stop invalidating
        // GpuRegisteredPagesWriteGen!
        const uint64_t gpuGenInitial = mem.GpuRegisteredPagesWriteGen();
        for (uint8_t iter = 0U; iter < 4U; ++iter) {
            const uint8_t noise = static_cast<uint8_t>(0x10U + iter);
            Require(mem.WriteBytes(kGuestBase + kSharedPageOff + 2048U,
                                   std::span<const uint8_t>(&noise, 1U)),
                    "false-share write");
            Require(q.SubmitDrawPacket(makeDualTexDraw(), &err), err);
            (void)q.TakePendingDraws();
        }
        Require(mem.GpuRegisteredPagesWriteGen() > gpuGenInitial,
                "initial false-share writes bumped GpuRegisteredPagesWriteGen before suppression");
        const uint64_t gpuGenAfterSuppression = mem.GpuRegisteredPagesWriteGen();
        const uint8_t noiseAfter = 0xAAU;
        Require(mem.WriteBytes(kGuestBase + kSharedPageOff + 2048U,
                               std::span<const uint8_t>(&noiseAfter, 1U)),
                "post-suppression false-share write");
        Require(mem.GpuRegisteredPagesWriteGen() == gpuGenAfterSuppression,
                "false-sharing guard stops re-arming noisy page so GpuRegisteredPagesWriteGen stays unbroken");
    }

    // Wave 31B: (1) Geometry LRU touches at most once per submit epoch (command-list batch);
    //           (2) Raw-copy producer registration invalidates fast-cert texture skip soundly
    //               without breaking unrelated textures.
    {
        constexpr uint32_t kPhysBase = 0x22000000U;
        constexpr uint32_t kGuestBase = 0x16000000U;
        constexpr uint32_t kMemSize = 0x00100000U;
        constexpr uint32_t kRtOff = 0x00000000U;
        constexpr uint32_t kTexAOff = 0x00040000U; // 16x16 RGBA8 = 1024 B (becomes raw-copy target)
        constexpr uint32_t kTexBOff = 0x00050000U; // 16x16 RGBA8 = 1024 B (stays CPU-owned)
        constexpr uint32_t kVtxOff = 0x00060000U;

        Sm3dlNativeGame::NativeA32Memory mem;
        std::string err;
        Require(mem.MapRegion({"wave31b_ram", kGuestBase, kMemSize, true, true, {}}, &err), err);
        std::vector<uint8_t> vtx(36U, 0x3CU);
        std::vector<uint8_t> texA(1024U, 0x5AU);
        std::vector<uint8_t> texB(1024U, 0xA5U);
        Require(mem.WriteBytes(kGuestBase + kVtxOff, vtx) &&
                    mem.WriteBytes(kGuestBase + kTexAOff, texA) &&
                    mem.WriteBytes(kGuestBase + kTexBOff, texB),
                "seed Wave 31B RAM");
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView view(
            mem, {{kPhysBase, kGuestBase, kMemSize}});
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue q(view, true);
        q.SetGpuRawTextureCopies(true);
        mem.SetWriteObserver([&](uint32_t addr, size_t sz) { q.NotifyGuestWrite(addr, sz); });
        q.BindGuestWriteObservation([&](uint32_t addr, size_t sz) { return mem.ObserveWrites(addr, sz); });

        const auto makeDraw = [&](bool sampleTextures) {
            Sm3dlNativeGame::Sm3dlPicaDrawPacket p{};
            p.Registers[0x11DU] = (kPhysBase + kRtOff) >> 3U;
            p.Registers[0x11CU] = (kPhysBase + 0x00020000U) >> 3U;
            p.Registers[0x11EU] = (15U << 12U) | 16U;
            p.Registers[0x117U] = 0U; // RGBA8
            p.Registers[0x200U] = kPhysBase >> 3U;
            p.Registers[0x201U] = 0x0000000BU;
            p.Registers[0x202U] = 0U;
            p.Registers[0x203U] = kVtxOff;
            p.Registers[0x204U] = 0U;
            p.Registers[0x205U] = (12U << 16U) | (1U << 28U);
            p.Registers[0x228U] = 3U;
            p.Registers[0x22AU] = 0U;
            if (sampleTextures) {
                p.Registers[0x080U] = 3U; // enable TEX0 (A) + TEX1 (B)
                p.Registers[0x082U] = (16U << 16U) | 16U;
                p.Registers[0x085U] = (kPhysBase + kTexAOff) >> 3U;
                p.Registers[0x08EU] = 0U;
                p.Registers[0x092U] = (16U << 16U) | 16U;
                p.Registers[0x095U] = (kPhysBase + kTexBOff) >> 3U;
                p.Registers[0x096U] = 0U;
            }
            return p;
        };

        // 1. Seed geometry + both textures and verify touch-once-per-epoch inside a batch.
        q.BeginCommandListBatch();
        Require(q.SubmitDrawPacket(makeDraw(true), &err), err);
        q.EndCommandListBatch();
        (void)q.TakePendingDraws();
        const uint64_t seqAfterSeed = q.CaptureState(true).at("geometry_snapshot_sequence").get<uint64_t>();

        // Submit 5 draws in ONE batch (same mSubmitEpoch) reusing the exact same vertex buffer:
        // geometry_snapshot_sequence must advance by exactly 1 (not 5).
        q.BeginCommandListBatch();
        for (int i = 0; i < 5; ++i) {
            Require(q.SubmitDrawPacket(makeDraw(true), &err), err);
        }
        q.EndCommandListBatch();
        (void)q.TakePendingDraws();
        const uint64_t seqAfterBatch1 = q.CaptureState(true).at("geometry_snapshot_sequence").get<uint64_t>();
        Require(seqAfterBatch1 == seqAfterSeed + 1U,
                "Wave 31B: geometry LRU must touch at most once per submit epoch");

        // Next batch (new mSubmitEpoch) touches once more.
        q.BeginCommandListBatch();
        Require(q.SubmitDrawPacket(makeDraw(true), &err), err);
        Require(q.SubmitDrawPacket(makeDraw(true), &err), err);
        q.EndCommandListBatch();
        (void)q.TakePendingDraws();
        const uint64_t seqAfterBatch2 = q.CaptureState(true).at("geometry_snapshot_sequence").get<uint64_t>();
        Require(seqAfterBatch2 == seqAfterBatch1 + 1U,
                "Wave 31B: geometry LRU must touch once again on the next submit epoch");

        // 2. Now both texA and texB have LastVerifiedGlobalCert == drawGlobalCert.
        //    Register a GPU raw TextureCopy covering texA WITHOUT any guest CPU write
        //    (so global CPU cert stays unchanged!). Next draw MUST attach CopyReferences
        //    to texA (not serve stale CPU snapshot) while keeping texB cached.
        Sm3dlNativeGame::Sm3dlPicaDisplayTransfer rawCopy{};
        rawCopy.InputAddress = kGuestBase + kRtOff;
        rawCopy.OutputAddress = kGuestBase + kTexAOff;
        rawCopy.InputSize = 0U;
        rawCopy.OutputSize = 0U;
        rawCopy.Flags = 8U;
        rawCopy.TextureCopyBytes = 1024U;
        bool deferred = false;
        const bool copy1Ok = q.SubmitDisplayTransfer(rawCopy, &deferred, &err);
        Require(copy1Ok && deferred,
                "Wave 31B: raw copy onto texA must defer to GPU (ok=" + std::to_string(copy1Ok ? 1 : 0) +
                    " deferred=" + std::to_string(deferred ? 1 : 0) + " err=" + err + ")");
        (void)q.TakePendingDisplayTransfers();

        q.BeginCommandListBatch();
        Require(q.SubmitDrawPacket(makeDraw(true), &err), err);
        q.EndCommandListBatch();
        auto drawsAfterCopy1 = q.TakePendingDraws();
        Require(drawsAfterCopy1.size() == 1U, "expected 1 draw after first raw copy");
        bool sawTexACopy1 = false;
        bool sawTexBCached1 = false;
        uint64_t copy1Completion = 0U;
        for (const auto& r : drawsAfterCopy1[0].Resources) {
            if (r.Kind == Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture && r.Slot == 0U) {
                sawTexACopy1 = !r.CopyReferences.empty();
                if (sawTexACopy1) copy1Completion = r.CopyReferences[0].CompletionId;
            }
            if (r.Kind == Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture && r.Slot == 1U) {
                sawTexBCached1 = r.CopyReferences.empty() && r.ContentHash == Sm3dlNativeGame::HashSm3dlPicaSnapshot(texB);
            }
        }
        Require(sawTexACopy1 && sawTexBCached1,
                "Wave 31B: new raw-copy producer must bypass fast cert hit for texA while keeping texB cached");

        // 3. Re-register a newer raw copy to the EXACT SAME texA range (steady-state RTT copy):
        //    texA must observe the newer CompletionId and texB stays on the fast cert hit path.
        Require(q.SubmitDisplayTransfer(rawCopy, &deferred, &err) && deferred,
                "Wave 31B: second raw copy onto same texA range must defer to GPU");
        (void)q.TakePendingDisplayTransfers();
        q.BeginCommandListBatch();
        Require(q.SubmitDrawPacket(makeDraw(true), &err), err);
        q.EndCommandListBatch();
        auto drawsAfterCopy2 = q.TakePendingDraws();
        Require(drawsAfterCopy2.size() == 1U, "expected 1 draw after second raw copy");
        bool sawTexACopy2Newer = false;
        bool sawTexBCached2 = false;
        for (const auto& r : drawsAfterCopy2[0].Resources) {
            if (r.Kind == Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture && r.Slot == 0U) {
                sawTexACopy2Newer = !r.CopyReferences.empty() &&
                                    r.CopyReferences[0].CompletionId > copy1Completion;
            }
            if (r.Kind == Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture && r.Slot == 1U) {
                sawTexBCached2 = r.CopyReferences.empty() && r.ContentHash == Sm3dlNativeGame::HashSm3dlPicaSnapshot(texB);
            }
        }
        Require(sawTexACopy2Newer && sawTexBCached2,
                "Wave 31B: steady-state raw copy must bind newer producer for texA and keep texB fast-cached");
    }

    // Direct-RT tiled-to-tiled DisplayTransfer (dontSwizzle=1, non-LCD):
    // 512x400 RGBA8 known color RT -> 256x200 tiled VRAM buffer (flags=0x02000020)
    // must register as a GPU copy producer so 256x256 texture samplers attach
    // CopyReferences, while CPU writes and MemoryFill invalidate ownership cleanly.
    {
        constexpr uint32_t kPhysBase = 0x24000000U;
        constexpr uint32_t kGuestBase = 0x17000000U;
        constexpr uint32_t kMemSize = 0x00400000U;
        constexpr uint32_t kRtOff = 0x00000000U;       // 512x400 RGBA8 = 0xC8000 B
        constexpr uint32_t kDepthOff = 0x00100000U;
        constexpr uint32_t kOutOff = 0x00200000U;      // 256x200 output (sampled as 256x256 = 0x40000 B)
        constexpr uint32_t kLcdOff = 0x00280000U;      // LCD destination
        constexpr uint32_t kVtxOff = 0x00380000U;

        Sm3dlNativeGame::NativeA32Memory mem;
        std::string err;
        Require(mem.MapRegion({"direct_rt_copy_ram", kGuestBase, kMemSize, true, true, {}}, &err), err);
        std::vector<uint8_t> vtx(36U, 0x22U);
        Require(mem.WriteBytes(kGuestBase + kVtxOff, vtx), "seed vertex buffer");

        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView view(
            mem, {{kPhysBase, kGuestBase, kMemSize}});
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue q(view, true);
        q.SetGpuRawTextureCopies(true);
        q.SetGpuRawCopyDisplayTransfers(true);
        mem.SetWriteObserver([&](uint32_t addr, size_t sz) { q.NotifyGuestWrite(addr, sz); });
        q.BindGuestWriteObservation([&](uint32_t addr, size_t sz) { return mem.ObserveWrites(addr, sz); });

        const auto makeDraw = [&](bool sampleOutput256) {
            Sm3dlNativeGame::Sm3dlPicaDrawPacket p{};
            p.Registers[0x11DU] = (kPhysBase + kRtOff) >> 3U;
            p.Registers[0x11CU] = (kPhysBase + kDepthOff) >> 3U;
            p.Registers[0x11EU] = (399U << 12U) | 512U;
            p.Registers[0x117U] = 0U; // RGBA8
            p.Registers[0x200U] = kPhysBase >> 3U;
            p.Registers[0x201U] = 0x0000000BU;
            p.Registers[0x202U] = 0U;
            p.Registers[0x203U] = kVtxOff;
            p.Registers[0x204U] = 0U;
            p.Registers[0x205U] = (12U << 16U) | (1U << 28U);
            p.Registers[0x228U] = 3U;
            p.Registers[0x22AU] = 0U;
            if (sampleOutput256) {
                p.Registers[0x080U] = 1U; // TEX0
                p.Registers[0x082U] = (256U << 16U) | 256U;
                p.Registers[0x085U] = (kPhysBase + kOutOff) >> 3U;
                p.Registers[0x08EU] = 0U; // RGBA8
            }
            return p;
        };

        // 1. Draw into 512x400 RT so kPhysBase + kRtOff is a known color RT.
        Require(q.SubmitDrawPacket(makeDraw(false), &err), err);
        (void)q.TakePendingDraws();

        // 2. Submit tiled-to-tiled 512x400 -> 256x200 DisplayTransfer (flags=0x02000020).
        Sm3dlNativeGame::Sm3dlPicaDisplayTransfer directXfer{};
        directXfer.InputAddress = kGuestBase + kRtOff;
        directXfer.OutputAddress = kGuestBase + kOutOff;
        directXfer.InputSize = (400U << 16U) | 512U;
        directXfer.OutputSize = (400U << 16U) | 512U; // pre-shift; scaling=2 shifts to 256x200
        directXfer.Flags = 0x02000020U;
        bool deferred = false;
        Require(q.SubmitDisplayTransfer(directXfer, &deferred, &err) && deferred,
                "direct-RT tiled-to-tiled DisplayTransfer must defer to GPU: " + err);
        const auto xfers = q.TakePendingDisplayTransfers();
        Require(xfers.size() == 1U && xfers[0].DirectTargetCopy &&
                    xfers[0].IsCopyProducerTransfer() && xfers[0].SignalInterrupt &&
                    xfers[0].Transfer.TextureCopyBytes == 0U && xfers[0].InputCopyReferences.empty() &&
                    xfers[0].InputPhysicalAddress == kPhysBase + kRtOff &&
                    xfers[0].OutputPhysicalAddress == kPhysBase + kOutOff,
                "direct-RT tiled-to-tiled transfer must set DirectTargetCopy=true and SignalInterrupt=true");
        const uint64_t producerId = xfers[0].CompletionId;

        // 3. Draw sampling 256x256 RGBA8 at kOutOff attaches CopyReferences covering 256*200*4 bytes.
        Require(q.SubmitDrawPacket(makeDraw(true), &err), err);
        auto draws = q.TakePendingDraws();
        Require(draws.size() == 1U, "expected 1 consumer draw after direct target copy");
        bool sawCopyRef = false;
        for (const auto& r : draws[0].Resources) {
            if (r.Kind == Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture && r.Slot == 0U) {
                sawCopyRef = r.CopyReferences.size() == 1U &&
                             r.CopyReferences[0].CompletionId == producerId &&
                             r.CopyReferences[0].PhysicalAddress == kPhysBase + kOutOff &&
                             r.CopyReferences[0].ByteCount == 256U * 200U * 4U;
            }
        }
        Require(sawCopyRef,
                "256x256 texture sampler over 256x200 direct target copy must attach exact CopyReferences");

        // 4. Partial guest CPU write punches out only the overwritten bytes;
        //    full guest CPU overwrite clears CopyReferences completely.
        const std::array<uint8_t, 16> cpuPatch{1U, 2U, 3U, 4U};
        Require(mem.WriteBytes(kGuestBase + kOutOff + 64U, cpuPatch), "partial guest CPU overwrite of output");
        Require(q.SubmitDrawPacket(makeDraw(true), &err), err);
        draws = q.TakePendingDraws();
        bool punchedOutAfterPartialWrite = false;
        for (const auto& r : draws[0].Resources) {
            if (r.Kind == Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture && r.Slot == 0U) {
                punchedOutAfterPartialWrite =
                    r.CopyReferences.size() == 2U &&
                    r.CopyReferences[0].PhysicalAddress == kPhysBase + kOutOff &&
                    r.CopyReferences[0].ByteCount == 64U &&
                    r.CopyReferences[1].PhysicalAddress == kPhysBase + kOutOff + 80U &&
                    r.CopyReferences[1].ByteCount == 256U * 200U * 4U - 80U;
            }
        }
        Require(punchedOutAfterPartialWrite,
                "partial guest CPU write must punch out overwritten byte range from DirectTargetCopy ownership");

        std::vector<uint8_t> fullCpuPatch(256U * 200U * 4U, 0x55U);
        Require(mem.WriteBytes(kGuestBase + kOutOff, fullCpuPatch), "full guest CPU overwrite of output");
        Require(q.SubmitDrawPacket(makeDraw(true), &err), err);
        draws = q.TakePendingDraws();
        bool clearedAfterCpuWrite = false;
        for (const auto& r : draws[0].Resources) {
            if (r.Kind == Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture && r.Slot == 0U) {
                clearedAfterCpuWrite = r.CopyReferences.empty();
            }
        }
        Require(clearedAfterCpuWrite,
                "full guest CPU write must invalidate DirectTargetCopy ownership so sampler reads CPU bytes");

        // 5. Re-submit DirectTargetCopy, arm lazy deferred writes, then overwrite
        //    with MemoryFill -> must drop live producer, record invalidated range,
        //    and let DiscardDeferredWrites clear the deferred entry without invoking
        //    a stale GPU readback callback so fingerprinting succeeds cleanly.
        Require(q.SubmitDisplayTransfer(directXfer, &deferred, &err) && deferred,
                "second direct-RT DisplayTransfer must re-register producer");
        const auto secondSubs = q.TakePendingDisplayTransfers();
        Require(secondSubs.size() == 1U && secondSubs[0].DirectTargetCopy,
                "second direct-RT DisplayTransfer must produce a DirectTargetCopy submission");
        const uint64_t secondCompId = secondSubs[0].CompletionId;
        Require(q.HasLiveRawCopyProducer(secondCompId),
                "fresh DirectTargetCopy must be live before overwrite");
        bool staleFillCallbackCalled = false;
        const std::array<std::pair<uint32_t, size_t>, 1> fillDeferredRanges{{
            {kGuestBase + kOutOff, 256U * 200U * 4U},
        }};
        Require(mem.DeferWritesBatch(
                    fillDeferredRanges,
                    [&](std::span<const std::pair<uint32_t, std::span<uint8_t>>>) -> bool {
                        staleFillCallbackCalled = true;
                        return false;
                    }),
                "arming deferred write for second DirectTargetCopy must succeed");
        Require(mem.HasDeferredWrites(), "deferred write must be armed");
        Sm3dlNativeGame::Sm3dlPicaMemoryFillCommand fillCmd{};
        fillCmd.Fills[0].StartAddress = kGuestBase + kOutOff;
        fillCmd.Fills[0].EndAddress = kGuestBase + kOutOff + 256U * 200U * 4U;
        fillCmd.Fills[0].Value = 0U;
        fillCmd.Fills[0].Control = 0x00000201U;
        bool fillDeferred = false;
        Require(q.SubmitMemoryFill(fillCmd, &fillDeferred, &err), err);
        (void)q.TakePendingMemoryFills();
        Require(!q.HasLiveRawCopyProducer(secondCompId),
                "MemoryFill over DirectTargetCopy output must drop live producer");
        std::vector<std::pair<uint32_t, size_t>> invalidatedRanges;
        q.TakeInvalidatedRawCopyRanges(invalidatedRanges);
        Require(invalidatedRanges.size() == 1U &&
                    invalidatedRanges[0].first == kPhysBase + kOutOff &&
                    invalidatedRanges[0].second == 256U * 200U * 4U,
                "MemoryFill over DirectTargetCopy must record invalidated physical range");
        for (const auto& [physAddr, byteCount] : invalidatedRanges) {
            (void)view.ForEachGuestAlias(
                physAddr, byteCount, [&](uint32_t guestAddr, size_t sz) {
                    mem.DiscardDeferredWrites(guestAddr, sz);
                    return true;
                });
        }
        Require(!mem.HasDeferredWrites() && !staleFillCallbackCalled,
                "discarding GPU-invalidated range must clear deferred writes without reading GPU");
        (void)mem.StateFingerprint();
        (void)mem.ContentFingerprint();
        q.TakeInvalidatedRawCopyRanges(invalidatedRanges);
        Require(invalidatedRanges.empty(),
                "TakeInvalidatedRawCopyRanges must drain pending ranges");
        Require(q.SubmitDrawPacket(makeDraw(true), &err), err);
        draws = q.TakePendingDraws();
        bool clearedAfterFill = false;
        for (const auto& r : draws[0].Resources) {
            if (r.Kind == Sm3dlNativeGame::Sm3dlPicaResourceKind::Texture && r.Slot == 0U) {
                clearedAfterFill = r.CopyReferences.empty();
            }
        }
        Require(clearedAfterFill, "MemoryFill over DirectTargetCopy output must invalidate ownership");

        // 5b. DirectTargetCopy followed by a GPU color-target draw to the same VRAM
        //     address must also drop live producer + record invalidated range so
        //     deferred writes are discarded (never orphaned past copy retirement).
        constexpr uint32_t kSubOutOff = 0x2C0000U;
        Sm3dlNativeGame::Sm3dlPicaDisplayTransfer subXfer{};
        subXfer.InputAddress = kGuestBase + kRtOff;
        subXfer.OutputAddress = kGuestBase + kSubOutOff;
        subXfer.InputSize = (400U << 16U) | 512U;
        subXfer.OutputSize = (400U << 16U) | 512U;
        subXfer.Flags = 0x02000020U;
        Require(q.SubmitDisplayTransfer(subXfer, &deferred, &err) && deferred,
                "sub-target DirectTargetCopy must register producer");
        const auto subSubs = q.TakePendingDisplayTransfers();
        Require(subSubs.size() == 1U && subSubs[0].DirectTargetCopy,
                "sub-target transfer must be DirectTargetCopy");
        const uint64_t subCompId = subSubs[0].CompletionId;
        Require(q.HasLiveRawCopyProducer(subCompId),
                "sub-target DirectTargetCopy must be live before draw overwrite");
        bool staleDrawCallbackCalled = false;
        const std::array<std::pair<uint32_t, size_t>, 1> drawDeferredRanges{{
            {kGuestBase + kSubOutOff, 256U * 200U * 4U},
        }};
        Require(mem.DeferWritesBatch(
                    drawDeferredRanges,
                    [&](std::span<const std::pair<uint32_t, std::span<uint8_t>>>) -> bool {
                        staleDrawCallbackCalled = true;
                        return false;
                    }),
                "arming deferred write for sub-target DirectTargetCopy must succeed");
        auto overwriteDraw = makeDraw(false);
        overwriteDraw.Registers[0x107U] = 0x0F00U; // RGBA color write mask
        overwriteDraw.Registers[0x113U] = 0x000FU; // color buffer write enable
        overwriteDraw.Registers[0x11DU] = (kPhysBase + kSubOutOff) >> 3U;
        overwriteDraw.Registers[0x11EU] = (199U << 12U) | 256U;
        Require(q.SubmitDrawPacket(overwriteDraw, &err), err);
        (void)q.TakePendingDraws();
        Require(!q.HasLiveRawCopyProducer(subCompId),
                "GPU draw targeting DirectTargetCopy VRAM must drop live producer");
        q.TakeInvalidatedRawCopyRanges(invalidatedRanges);
        Require(invalidatedRanges.size() == 1U &&
                    invalidatedRanges[0].first == kPhysBase + kSubOutOff &&
                    invalidatedRanges[0].second == 256U * 200U * 4U,
                "GPU draw targeting DirectTargetCopy VRAM must record invalidated range");
        for (const auto& [physAddr, byteCount] : invalidatedRanges) {
            (void)view.ForEachGuestAlias(
                physAddr, byteCount, [&](uint32_t guestAddr, size_t sz) {
                    mem.DiscardDeferredWrites(guestAddr, sz);
                    return true;
                });
        }
        Require(!mem.HasDeferredWrites() && !staleDrawCallbackCalled,
                "discarding draw-invalidated range must clear deferred writes cleanly");

        // 5c. Live DirectTargetCopy materialized BEFORE render shutdown succeeds
        //     and lets post-shutdown StateFingerprint()/ContentFingerprint() run
        //     without invoking the shutdown-gated GPU callback.
        Require(q.SubmitDisplayTransfer(directXfer, &deferred, &err) && deferred,
                "live DirectTargetCopy before shutdown must register producer");
        const auto liveSubs = q.TakePendingDisplayTransfers();
        Require(liveSubs.size() == 1U && liveSubs[0].DirectTargetCopy &&
                    q.HasLiveRawCopyProducer(liveSubs[0].CompletionId),
                "live DirectTargetCopy producer must remain live");
        bool renderShutdown = false;
        int liveReadbackCalls = 0;
        Require(mem.DeferWritesBatch(
                    fillDeferredRanges,
                    [&](std::span<const std::pair<uint32_t, std::span<uint8_t>>> spans) -> bool {
                        if (renderShutdown) return false;
                        ++liveReadbackCalls;
                        for (const auto& [addr, bytes] : spans) {
                            (void)addr;
                            std::fill(bytes.begin(), bytes.end(), uint8_t{0x3CU});
                        }
                        return true;
                    }),
                "arming live deferred write must succeed");
        Require(mem.MaterializeDeferredWrites() && !mem.HasDeferredWrites() &&
                    liveReadbackCalls == 1,
                "pre-shutdown MaterializeDeferredWrites must materialize live DirectTargetCopy once");
        renderShutdown = true;
        const uint64_t stateFp = mem.StateFingerprint();
        const uint64_t contentFp = mem.ContentFingerprint();
        Require(stateFp != 0U && contentFp != 0U && liveReadbackCalls == 1,
                "post-shutdown StateFingerprint()/ContentFingerprint() must succeed without re-reading GPU");

        // 6. Standard LCD scanout (dontSwizzle=0) must NOT set DirectTargetCopy.
        Sm3dlNativeGame::Sm3dlPicaDisplayTransfer lcdXfer{};
        lcdXfer.InputAddress = kGuestBase + kRtOff;
        lcdXfer.OutputAddress = kGuestBase + kLcdOff;
        lcdXfer.InputSize = (400U << 16U) | 512U;
        lcdXfer.OutputSize = (400U << 16U) | 240U;
        lcdXfer.Flags = 0x00000000U;
        Require(q.SubmitDisplayTransfer(lcdXfer, &deferred, &err) && deferred, err);
        const auto lcdSubs = q.TakePendingDisplayTransfers();
        Require(lcdSubs.size() == 1U && !lcdSubs[0].DirectTargetCopy,
                "standard LCD DisplayTransfer (dontSwizzle=0) must not be marked DirectTargetCopy");

        // 7. When SetGpuRawCopyDisplayTransfers(false), tiled-to-tiled transfer is NOT marked DirectTargetCopy.
        q.SetGpuRawCopyDisplayTransfers(false);
        Require(q.SubmitDisplayTransfer(directXfer, &deferred, &err), err);
        const auto offSubs = q.TakePendingDisplayTransfers();
        Require(offSubs.empty() || !offSubs[0].DirectTargetCopy,
                "DirectTargetCopy must stay disabled when SetGpuRawCopyDisplayTransfers(false)");
    }

    // ---- Wave D: Capture Relocation Alias & False-Mutation Prevention ----
    {
        Sm3dlNativeGame::NativeA32Memory relMem;
        // 4 MiB mapped region covering ping-pong stage slots and textures.
        constexpr uint32_t kGuestBase = 0x14000000U;
        constexpr uint32_t kPhysBase = 0x20000000U;
        constexpr size_t kRegionSize = 0x00400000U;
        Require(relMem.MapRegion({"fcram", kGuestBase, kRegionSize, true, false}, &error), error);
        Sm3dlNativeGame::Sm3dlPicaPhysicalMemoryView relView(
            relMem, {{kPhysBase, kGuestBase, kRegionSize}});
        Sm3dlNativeGame::Sm3dlNativePicaSubmissionQueue rq(relView, true);
        rq.SetLeanCapture(true);
        rq.SetRuntimeProfilingEnabled(true);

        const auto makeIndexedDraw = [&](uint32_t idxOff, uint32_t vtxBaseOff,
                                         uint32_t indexCount) {
            Sm3dlNativeGame::Sm3dlPicaDrawPacket p;
            p.Indexed = true;
            p.Registers[0x11DU] = (kPhysBase + 0x3C0000U) >> 3U;
            p.Registers[0x11CU] = (kPhysBase + 0x3E0000U) >> 3U;
            p.Registers[0x11EU] = 16U | (15U << 12U);
            p.Registers[0x200U] = kPhysBase >> 3U;
            p.Registers[0x201U] = 0x00000003U; // attr 0 = float4 (16 B)
            p.Registers[0x202U] = 0U;
            p.Registers[0x203U] = vtxBaseOff;
            p.Registers[0x204U] = 0U;
            p.Registers[0x205U] = (16U << 16U) | (1U << 28U);
            p.Registers[0x227U] = 0x80000000U | idxOff; // 16-bit indices
            p.Registers[0x228U] = indexCount;
            return p;
        };

        const auto makeNonIndexedDraw = [&](uint32_t vtxBaseOff, uint32_t firstV,
                                            uint32_t countV) {
            Sm3dlNativeGame::Sm3dlPicaDrawPacket p;
            p.Indexed = false;
            p.Registers[0x11DU] = (kPhysBase + 0x3C0000U) >> 3U;
            p.Registers[0x11CU] = (kPhysBase + 0x3E0000U) >> 3U;
            p.Registers[0x11EU] = 16U | (15U << 12U);
            p.Registers[0x200U] = kPhysBase >> 3U;
            p.Registers[0x201U] = 0x00000003U;
            p.Registers[0x202U] = 0U;
            p.Registers[0x203U] = vtxBaseOff;
            p.Registers[0x204U] = 0U;
            p.Registers[0x205U] = (16U << 16U) | (1U << 28U);
            p.Registers[0x228U] = countV;
            p.Registers[0x22AU] = firstV;
            return p;
        };

        const auto makeTexDraw = [&](uint32_t texOff, uint16_t width,
                                     uint16_t height, uint8_t fmt,
                                     uint8_t maxMip = 0U) {
            Sm3dlNativeGame::Sm3dlPicaDrawPacket p =
                makeNonIndexedDraw(0x00001000U, 0U, 4U);
            p.Registers[0x080U] = 0x00000001U; // enable tex0
            p.Registers[0x082U] = (static_cast<uint32_t>(width) << 16U) | height;
            p.Registers[0x083U] = 0U;
            p.Registers[0x084U] = (static_cast<uint32_t>(maxMip) << 16U);
            p.Registers[0x085U] = (kPhysBase + texOff) >> 3U;
            p.Registers[0x08EU] = fmt;
            return p;
        };

        // Prepare deterministic geometry payloads (4096 B vertex buffer, 512 B 16-bit index buffer).
        std::vector<uint8_t> vtxA(4096U);
        for (size_t i = 0U; i < vtxA.size(); ++i) {
            vtxA[i] = static_cast<uint8_t>((i * 53U + 7U) & 0xFFU);
        }
        std::vector<uint8_t> idxA(512U);
        for (uint16_t i = 0U; i < 256U; ++i) {
            idxA[i * 2U] = static_cast<uint8_t>(i & 0xFFU);
            idxA[i * 2U + 1U] = static_cast<uint8_t>((i >> 8U) & 0xFFU);
        }

        // Write identical payloads to stage slot 0 (0x010000 / 0x020000) and slot 1 (0x030000 / 0x040000).
        constexpr uint32_t kIdx0 = 0x010000U;
        constexpr uint32_t kVtx0 = 0x020000U;
        constexpr uint32_t kIdx1 = 0x030000U;
        constexpr uint32_t kVtx1 = 0x040000U;
        Require(relMem.WriteBytes(kGuestBase + kIdx0, idxA), "write idx0");
        Require(relMem.WriteBytes(kGuestBase + kVtx0, vtxA), "write vtx0");
        Require(relMem.WriteBytes(kGuestBase + kIdx1, idxA), "write idx1");
        Require(relMem.WriteBytes(kGuestBase + kVtx1, vtxA), "write vtx1");

        // Test 1: Same geometry bytes at a second address -> 0 copied bytes,
        // same ContentVersion, same shared Bytes pointer (both index + vertex!).
        Require(rq.SubmitDrawPacket(makeIndexedDraw(kIdx0, kVtx0, 256U), &error), error);
        const auto dOrig = rq.TakePendingDraws();
        Require(dOrig.size() == 1U && dOrig[0].Resources.size() == 2U, "orig draw resources");
        const auto origIdxPtr = dOrig[0].Resources[0].SharedBytes;
        const uint64_t origIdxVer = dOrig[0].Resources[0].ContentVersion;
        const auto origVtxPtr = dOrig[0].Resources[1].SharedBytes;
        const uint64_t origVtxVer = dOrig[0].Resources[1].ContentVersion;
        const uint64_t copiedAfterOrig = rq.Counters().CopiedBytes;
        Require(copiedAfterOrig == idxA.size() + vtxA.size(), "initial geometry copy count");

        Require(rq.SubmitDrawPacket(makeIndexedDraw(kIdx1, kVtx1, 256U), &error), error);
        const auto dAlias = rq.TakePendingDraws();
        Require(dAlias.size() == 1U && dAlias[0].Resources.size() == 2U, "alias draw resources");
        Require(rq.Counters().CopiedBytes == copiedAfterOrig,
                "relocated identical geometry must copy 0 bytes");
        Require(dAlias[0].Resources[0].SharedBytes == origIdxPtr &&
                    dAlias[0].Resources[0].ContentVersion == origIdxVer &&
                    dAlias[0].Resources[0].PhysicalAddress == kPhysBase + kIdx1,
                "relocated index buffer must share Bytes and ContentVersion");
        Require(dAlias[0].Resources[1].SharedBytes == origVtxPtr &&
                    dAlias[0].Resources[1].ContentVersion == origVtxVer &&
                    dAlias[0].Resources[1].PhysicalAddress == kPhysBase + kVtx1,
                "relocated vertex buffer must share Bytes and ContentVersion");

        // Coalesced vertex span relocation (both exact span and sub-range with BackingOffset):
        std::vector<uint8_t> bigSpan(32768U);
        for (size_t i = 0U; i < bigSpan.size(); ++i) {
            bigSpan[i] = static_cast<uint8_t>((i * 29U + (i >> 8U) * 17U + (i >> 12U) * 5U + 19U) & 0xFFU);
        }
        constexpr uint32_t kSpan0 = 0x060000U;
        constexpr uint32_t kSpan1 = 0x080000U;
        constexpr uint32_t kSpan2 = 0x0A0000U;
        Require(relMem.WriteBytes(kGuestBase + kSpan0, bigSpan), "write span0");
        Require(relMem.WriteBytes(kGuestBase + kSpan1, bigSpan), "write span1");
        Require(relMem.WriteBytes(kGuestBase + kSpan2, bigSpan), "write span2");

        rq.BeginCommandListBatch();
        Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kSpan0, 0U, 512U), &error), error);
        Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kSpan0, 512U, 512U), &error), error);
        Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kSpan0, 1024U, 1024U), &error), error);
        rq.EndCommandListBatch();
        const auto dSpan0 = rq.TakePendingDraws();
        Require(dSpan0.size() == 3U && dSpan0[0].Resources[0].SharedBackingVersion != 0U &&
                    dSpan0[0].Resources[0].SharedBytes == dSpan0[2].Resources[0].SharedBytes,
                "initial coalesced span must share one backing");
        const auto span0Ptr = dSpan0[0].Resources[0].SharedBytes;
        const uint64_t span0BackingVer = dSpan0[0].Resources[0].SharedBackingVersion;
        const uint64_t span0Slice1Ver = dSpan0[1].Resources[0].ContentVersion;
        const uint64_t copiedAfterSpan0 = rq.Counters().CopiedBytes;

        // Exact-size relocated coalesced span at kSpan1 -> 0 bytes copied, same backing + slice ContentVersion.
        rq.BeginCommandListBatch();
        Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kSpan1, 0U, 512U), &error), error);
        Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kSpan1, 512U, 512U), &error), error);
        Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kSpan1, 1024U, 1024U), &error), error);
        rq.EndCommandListBatch();
        const auto dSpan1 = rq.TakePendingDraws();
        Require(rq.Counters().CopiedBytes == copiedAfterSpan0,
                "relocated coalesced span must copy 0 bytes");
        Require(dSpan1[1].Resources[0].SharedBytes == span0Ptr &&
                    dSpan1[1].Resources[0].SharedBackingVersion == span0BackingVer &&
                    dSpan1[1].Resources[0].ContentVersion == span0Slice1Ver &&
                    dSpan1[1].Resources[0].SharedByteOffset == 512U * 16U,
                "relocated coalesced span must share Bytes, SharedBackingVersion, and slice ContentVersion");

        // Partial sub-range relocated coalesced span at kSpan2 ([512..1536) inside [0..2048)) ->
        // must match via BackingOffset = 512*16 with 0 bytes copied and same SharedBackingVersion!
        rq.BeginCommandListBatch();
        Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kSpan2, 512U, 512U), &error), error);
        Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kSpan2, 1024U, 512U), &error), error);
        rq.EndCommandListBatch();
        const auto dSpan2 = rq.TakePendingDraws();
        Require(rq.Counters().CopiedBytes == copiedAfterSpan0,
                "sub-range relocated coalesced span must copy 0 bytes via BackingOffset");
        Require(dSpan2[0].Resources[0].SharedBytes == span0Ptr &&
                    dSpan2[0].Resources[0].SharedBackingVersion == span0BackingVer &&
                    dSpan2[0].Resources[0].SharedByteOffset == 512U * 16U &&
                    dSpan2[1].Resources[0].SharedByteOffset == 1024U * 16U &&
                    dSpan2[0].Resources[0].ContentVersion == span0Slice1Ver,
                "sub-range relocated span must reuse backing with exact BackingOffset");

        // Test 2: One-byte difference INCLUDING forced fingerprint collision with
        // differing interior byte -> fresh copy and fresh ContentVersion.
        std::vector<uint8_t> vtxForcedCollision = vtxA;
        // Byte 500 is strictly between sampled fingerprint words (0, ~1360, ~2728, 4088).
        vtxForcedCollision[500U] ^= 0x01U;
        Require(Sm3dlNativeGame::ComputeSm3dlPicaContentFingerprint(vtxA) ==
                    Sm3dlNativeGame::ComputeSm3dlPicaContentFingerprint(vtxForcedCollision),
                "test setup must produce an exact sampled fingerprint collision");
        constexpr uint32_t kVtxCollide = 0x050000U;
        Require(relMem.WriteBytes(kGuestBase + kVtxCollide, vtxForcedCollision), "write collision vtx");
        const uint64_t copiedBeforeCollide = rq.Counters().CopiedBytes;
        Require(rq.SubmitDrawPacket(makeIndexedDraw(kIdx1, kVtxCollide, 256U), &error), error);
        const auto dCollide = rq.TakePendingDraws();
        Require(rq.Counters().CopiedBytes == copiedBeforeCollide + vtxForcedCollision.size(),
                "forced fingerprint collision with 1-byte interior diff must make a fresh copy");
        Require(dCollide[0].Resources[1].ContentVersion != origVtxVer &&
                    dCollide[0].Resources[1].ResolvedBytes()[500U] == vtxForcedCollision[500U],
                "1-byte interior diff must get a fresh ContentVersion and exact bytes");
        // Verify a 1-byte diff at byte 0 also gets a fresh copy and fresh ContentVersion.
        std::vector<uint8_t> vtxHeadDiff = vtxA;
        vtxHeadDiff[0U] ^= 0x80U;
        constexpr uint32_t kVtxHeadDiff = 0x054000U;
        Require(relMem.WriteBytes(kGuestBase + kVtxHeadDiff, vtxHeadDiff), "write head diff vtx");
        const uint64_t copiedBeforeHeadDiff = rq.Counters().CopiedBytes;
        Require(rq.SubmitDrawPacket(makeIndexedDraw(kIdx1, kVtxHeadDiff, 256U), &error), error);
        const auto dHeadDiff = rq.TakePendingDraws();
        Require(rq.Counters().CopiedBytes == copiedBeforeHeadDiff + vtxHeadDiff.size() &&
                    dHeadDiff[0].Resources[1].ContentVersion != origVtxVer &&
                    dHeadDiff[0].Resources[1].ContentVersion != dCollide[0].Resources[1].ContentVersion,
                "1-byte head diff must get a fresh copy and fresh ContentVersion");

        // Test 3: Mutating the alias address (kVtx1) invalidates ONLY the alias,
        // leaving the original address entry (kVtx0) completely intact!
        const std::array<uint8_t, 1> mutByte{static_cast<uint8_t>(vtxA[777U] ^ 0xFFU)};
        Require(relMem.WriteBytes(kGuestBase + kVtx1 + 777U, mutByte), "mutate alias vtx1");
        const uint64_t copiedBeforeMutAlias = rq.Counters().CopiedBytes;
        Require(rq.SubmitDrawPacket(makeIndexedDraw(kIdx1, kVtx1, 256U), &error), error);
        const auto dMutAlias = rq.TakePendingDraws();
        Require(rq.Counters().CopiedBytes == copiedBeforeMutAlias + vtxA.size() &&
                    dMutAlias[0].Resources[1].ContentVersion != origVtxVer &&
                    dMutAlias[0].Resources[1].ResolvedBytes()[777U] == mutByte[0],
                "mutating alias address must invalidate alias and copy updated bytes");
        const uint64_t copiedBeforeCheckOrig = rq.Counters().CopiedBytes;
        Require(rq.SubmitDrawPacket(makeIndexedDraw(kIdx0, kVtx0, 256U), &error), error);
        const auto dOrigStillValid = rq.TakePendingDraws();
        Require(rq.Counters().CopiedBytes == copiedBeforeCheckOrig &&
                    dOrigStillValid[0].Resources[1].SharedBytes == origVtxPtr &&
                    dOrigStillValid[0].Resources[1].ContentVersion == origVtxVer &&
                    dOrigStillValid[0].Resources[1].ResolvedBytes()[777U] == vtxA[777U],
                "mutating alias address must leave original address entry intact");

        // Test 4: Three address swaps of known static content on the same vertex
        // base leave IsDynamicVertexBase(base) == false!
        std::vector<uint8_t> staticB(4096U);
        for (size_t i = 0U; i < staticB.size(); ++i) {
            staticB[i] = static_cast<uint8_t>((i * 71U + 3U) & 0xFFU);
        }
        constexpr uint32_t kPingBase = 0x0C0000U;
        constexpr uint32_t kStaticBSeed = 0x0D0000U;
        Require(relMem.WriteBytes(kGuestBase + kStaticBSeed, staticB), "seed staticB");
        Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kStaticBSeed, 0U, 256U), &error), error);
        (void)rq.TakePendingDraws();
        // Seed ping base with vtxA (already known static content).
        Require(relMem.WriteBytes(kGuestBase + kPingBase, vtxA), "ping <- vtxA initial");
        Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kPingBase, 0U, 256U), &error), error);
        (void)rq.TakePendingDraws();
        // Perform 4 consecutive ping-pong swaps of known static content at kPingBase!
        const uint64_t copiedBeforeSwaps = rq.Counters().CopiedBytes;
        for (int swap = 0; swap < 4; ++swap) {
            const auto& payload = (swap % 2 == 0) ? staticB : vtxA;
            Require(relMem.WriteBytes(kGuestBase + kPingBase, payload), "swap known static content");
            Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kPingBase, 0U, 256U), &error), error);
            const auto dSwap = rq.TakePendingDraws();
            Require(dSwap.size() == 1U &&
                        dSwap[0].Resources[0].ResolvedBytes().size() == payload.size() &&
                        std::memcmp(dSwap[0].Resources[0].ResolvedBytes().data(),
                                    payload.data(), payload.size()) == 0,
                    "swapped known static content must return exact bytes");
        }
        Require(rq.Counters().CopiedBytes == copiedBeforeSwaps,
                "swapping known static content at ping-pong base must copy 0 bytes");
        Require(!rq.IsDynamicVertexBase(kPhysBase + kPingBase),
                "3+ address swaps of known static content must leave IsDynamicVertexBase false");

        // Negative check for Test 4: 3 mutations with genuinely NEW unknown bytes
        // MUST still mark the base as dynamic.
        constexpr uint32_t kDynBase = 0x0E0000U;
        std::vector<uint8_t> dynBuf(4096U, 0x11U);
        Require(relMem.WriteBytes(kGuestBase + kDynBase, dynBuf), "seed dyn");
        Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kDynBase, 0U, 256U), &error), error);
        (void)rq.TakePendingDraws();
        for (uint8_t step = 1U; step <= 3U; ++step) {
            std::fill(dynBuf.begin(), dynBuf.end(), static_cast<uint8_t>(0x20U + step));
            Require(relMem.WriteBytes(kGuestBase + kDynBase, dynBuf), "mutate dyn");
            Require(rq.SubmitDrawPacket(makeNonIndexedDraw(kDynBase, 0U, 256U), &error), error);
            (void)rq.TakePendingDraws();
        }
        Require(rq.IsDynamicVertexBase(kPhysBase + kDynBase),
                "3 genuine unknown mutations must still trip IsDynamicVertexBase");

        // Test 5: Texture capture relocation alias (both small multi-mip texture
        // and >=128 KiB paged texture with SharedPageHashes) produces hashes
        // bit-identical to fresh computation with 0 duplicate copy/hash, AND
        // forced fingerprint collision + alias-only mutation behave soundly.
        // 5a: Small 64x64 RGBA8 (16 KiB base + 4 KiB mip1 = 20 KiB).
        std::vector<uint8_t> smallTex(64U * 64U * 4U + 32U * 32U * 4U);
        for (size_t i = 0U; i < smallTex.size(); ++i) {
            smallTex[i] = static_cast<uint8_t>((i * 41U + 13U) & 0xFFU);
        }
        constexpr uint32_t kTex0 = 0x100000U;
        constexpr uint32_t kTex1 = 0x110000U;
        constexpr uint32_t kTexCollide = 0x120000U;
        Require(relMem.WriteBytes(kGuestBase + kTex0, smallTex), "write smallTex0");
        Require(relMem.WriteBytes(kGuestBase + kTex1, smallTex), "write smallTex1");

        Require(rq.SubmitDrawPacket(makeTexDraw(kTex0, 64U, 64U, 0U, 1U), &error), error);
        const auto dTex0 = rq.TakePendingDraws();
        const auto& t0 = dTex0[0].Resources.back();
        const uint64_t expectedSmallBaseHash = Sm3dlNativeGame::HashSm3dlPicaSnapshot(
            std::span<const uint8_t>(smallTex).first(64U * 64U * 4U));
        const uint64_t expectedSmallFullHash =
            Sm3dlNativeGame::HashSm3dlPicaSnapshot(smallTex);
        Require(t0.ContentHash == expectedSmallFullHash &&
                    t0.BaseLevelContentHash == expectedSmallBaseHash,
                "initial small texture hashes must match reference");
        const auto t0BytesPtr = t0.SharedBytes;
        const uint64_t copiedBeforeTexAlias = rq.Counters().CopiedBytes;
        const uint64_t hashedBeforeTexAlias = rq.Counters().HashedBytes;

        Require(rq.SubmitDrawPacket(makeTexDraw(kTex1, 64U, 64U, 0U, 1U), &error), error);
        const auto dTex1 = rq.TakePendingDraws();
        const auto& t1 = dTex1[0].Resources.back();
        Require(rq.Counters().CopiedBytes == copiedBeforeTexAlias &&
                    rq.Counters().HashedBytes == hashedBeforeTexAlias,
                "relocated small texture must incur 0 duplicate copied or hashed bytes");
        Require(t1.SharedBytes == t0BytesPtr &&
                    t1.ContentHash == expectedSmallFullHash &&
                    t1.BaseLevelContentHash == expectedSmallBaseHash,
                "relocated small texture must share bytes and produce bit-identical hashes");

        // Forced fingerprint collision on texture with 1-byte interior diff:
        std::vector<uint8_t> texCollision = smallTex;
        texCollision[777U] ^= 0x04U;
        Require(Sm3dlNativeGame::ComputeSm3dlPicaContentFingerprint(smallTex) ==
                    Sm3dlNativeGame::ComputeSm3dlPicaContentFingerprint(texCollision),
                "texture collision setup must match sampled fingerprint");
        Require(relMem.WriteBytes(kGuestBase + kTexCollide, texCollision), "write texCollision");
        const uint64_t copiedBeforeTexCol = rq.Counters().CopiedBytes;
        const uint64_t hashedBeforeTexCol = rq.Counters().HashedBytes;
        Require(rq.SubmitDrawPacket(makeTexDraw(kTexCollide, 64U, 64U, 0U, 1U), &error), error);
        const auto dTexCol = rq.TakePendingDraws();
        const auto& tCol = dTexCol[0].Resources.back();
        Require(rq.Counters().CopiedBytes == copiedBeforeTexCol + texCollision.size() &&
                    rq.Counters().HashedBytes == hashedBeforeTexCol + texCollision.size() &&
                    tCol.SharedBytes != t0BytesPtr &&
                    tCol.ContentHash == Sm3dlNativeGame::HashSm3dlPicaSnapshot(texCollision),
                "texture forced fingerprint collision must copy & compute fresh hash");

        // Mutating texture alias kTex1 invalidates ONLY kTex1, leaving kTex0 intact.
        const std::array<uint8_t, 1> texMutByte{static_cast<uint8_t>(smallTex[42U] ^ 0xFFU)};
        Require(relMem.WriteBytes(kGuestBase + kTex1 + 42U, texMutByte), "mutate tex1 alias");
        Require(rq.SubmitDrawPacket(makeTexDraw(kTex1, 64U, 64U, 0U, 1U), &error), error);
        const auto dTex1Mut = rq.TakePendingDraws();
        Require(dTex1Mut[0].Resources.back().ContentHash != expectedSmallFullHash &&
                    dTex1Mut[0].Resources.back().ResolvedBytes()[42U] == texMutByte[0],
                "mutating texture alias must update alias hash and bytes");
        const uint64_t copiedBeforeTex0Recheck = rq.Counters().CopiedBytes;
        const uint64_t hashedBeforeTex0Recheck = rq.Counters().HashedBytes;
        Require(rq.SubmitDrawPacket(makeTexDraw(kTex0, 64U, 64U, 0U, 1U), &error), error);
        const auto dTex0Intact = rq.TakePendingDraws();
        Require(rq.Counters().CopiedBytes == copiedBeforeTex0Recheck &&
                    rq.Counters().HashedBytes == hashedBeforeTex0Recheck &&
                    dTex0Intact[0].Resources.back().SharedBytes == t0BytesPtr &&
                    dTex0Intact[0].Resources.back().ContentHash == expectedSmallFullHash,
                "mutating texture alias must leave original texture address intact");

        // 5b: Large >=128 KiB texture (256x256 RGBA8 = 256 KiB) with SharedPageHashes.
        std::vector<uint8_t> largeTex(256U * 256U * 4U);
        for (size_t i = 0U; i < largeTex.size(); ++i) {
            largeTex[i] = static_cast<uint8_t>((i * 17U + 91U) & 0xFFU);
        }
        constexpr uint32_t kLargeTex0 = 0x180000U;
        constexpr uint32_t kLargeTex1 = 0x200000U;
        Require(relMem.WriteBytes(kGuestBase + kLargeTex0, largeTex), "write largeTex0");
        Require(relMem.WriteBytes(kGuestBase + kLargeTex1, largeTex), "write largeTex1");
        Require(rq.SubmitDrawPacket(makeTexDraw(kLargeTex0, 256U, 256U, 0U, 0U), &error), error);
        const auto dLarge0 = rq.TakePendingDraws();
        const auto& lt0 = dLarge0[0].Resources.back();
        const uint64_t expectedLargeHash = Sm3dlNativeGame::HashSm3dlPicaSnapshot(largeTex);
        Require(lt0.ContentHash == expectedLargeHash &&
                    lt0.BaseLevelContentHash == expectedLargeHash &&
                    lt0.SharedPageHashes != nullptr &&
                    lt0.SharedPageHashes->size() == (largeTex.size() >> 12U),
                "initial >=128 KiB texture must populate hashes and 4K SharedPageHashes");
        const uint64_t copiedBeforeLargeAlias = rq.Counters().CopiedBytes;
        const uint64_t hashedBeforeLargeAlias = rq.Counters().HashedBytes;
        Require(rq.SubmitDrawPacket(makeTexDraw(kLargeTex1, 256U, 256U, 0U, 0U), &error), error);
        const auto dLarge1 = rq.TakePendingDraws();
        const auto& lt1 = dLarge1[0].Resources.back();
        Require(rq.Counters().CopiedBytes == copiedBeforeLargeAlias &&
                    rq.Counters().HashedBytes == hashedBeforeLargeAlias &&
                    lt1.SharedBytes == lt0.SharedBytes &&
                    lt1.SharedPageHashes == lt0.SharedPageHashes &&
                    lt1.ContentHash == expectedLargeHash &&
                    lt1.BaseLevelContentHash == expectedLargeHash,
                "relocated >=128 KiB texture must share Bytes + SharedPageHashes with 0 copy/hash");

        // 5c: SetNextDrawTemporalIdentity stamps exactly one submitted draw and clears automatically.
        const Fast::Renderer3ds::PicaTemporalIdentity expectedId{
            0x4D41504641444550ULL, 1ULL, 2ULL, 3ULL, 7ULL};
        rq.SetNextDrawTemporalIdentity(expectedId);
        Require(rq.SubmitDrawPacket(makeTexDraw(kTex0, 64U, 64U, 0U, 0U), &error), error);
        Require(rq.SubmitDrawPacket(makeTexDraw(kTex0, 64U, 64U, 0U, 0U), &error), error);
        const auto idDraws = rq.TakePendingDraws();
        Require(idDraws.size() == 2U &&
                    idDraws[0].Packet.Composition.TemporalIdentity == expectedId &&
                    !idDraws[1].Packet.Composition.TemporalIdentity.Available(),
                "SetNextDrawTemporalIdentity must apply to next draw only");
    }

    std::cout << "sm3dl_native_pica_submission_tests: ok\n";
    return 0;
}
