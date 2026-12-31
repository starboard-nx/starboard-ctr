#include "sm3dl_native_pica_vulkan_bridge.h"
#include "sm3dl_native_pica_framebuffer_transfer.h"
#include "sm3dl_native_pica_presentation_scheduler.h"
#include "starboard_title_hooks.h"
#include "starboard_title_identity.h"

#include "fast/backends/gfx_deko3d_pica_plan.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"
#include "fast/sm3dl/pica_uniform_layout.h"
#include "fast/renderer3ds/pica_texture_copy_pins.h"
#include "fast/renderer3ds/pica_vulkan_device_profile.h"
#include "fast/sm3dl/pica_display_transfer.h"
#include "sm3dl/renderer/ui_presentation_layout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string_view>
#include <thread>
#include <vector>

namespace {

[[noreturn]] void Fail(std::string_view message) {
    std::cerr << "sm3dl_native_pica_vulkan_bridge_tests: " << message << '\n';
    std::exit(1);
}

void Require(bool condition, std::string_view message) {
    if (!condition) {
        Fail(message);
    }
}

class RecordingBackend final : public Sm3dl::Renderer::PicaRenderBackend {
  public:
    bool PublishPicaCompositionSequence(
        const Sm3dl::Renderer::PicaCompositionSequenceView& sequence,
        std::string*) override {
        Operations.push_back(
            "composition:" + std::to_string(sequence.SequenceId) + ":" +
            std::to_string(sequence.Draws.size()));
        CompositionSequenceId = sequence.SequenceId;
        CompositionDraws.assign(sequence.Draws.begin(),
                                sequence.Draws.end());
        return true;
    }

    bool SubmitPicaDraw(
        const Sm3dl::Renderer::PicaDrawView& draw,
        std::string*) override {
        Operations.push_back("draw:" + std::to_string(draw.SubmissionId));
        DrawCalled = true;
        DrawSubmissionId = draw.SubmissionId;
        DrawCommandListAddress = draw.CommandListAddress;
        DrawCompositionDomain = draw.CompositionDomain;
        DrawComposition = draw.Composition;
        DrawRoomShadows = draw.LightBinding.RoomShadows;
        DrawTopology = draw.Topology;
        DrawVertexCount = draw.VertexCount;
        DrawWBuffering = draw.WBuffering;
        DrawFragmentFeatures = draw.FragmentFeatures;
        DrawFragmentUniformBytes.assign(draw.FragmentUniformBytes.begin(),
                                        draw.FragmentUniformBytes.end());
        DrawVertexBytes.assign(draw.VertexBindings[0].Bytes.begin(),
                               draw.VertexBindings[0].Bytes.end());
        DrawTextureBytes.assign(draw.Textures[0].NativeBytes.begin(),
                                draw.Textures[0].NativeBytes.end());
        DrawTextureMipLinear = draw.Textures[0].MipLinear;
        DrawTextureLodBiasRaw = draw.Textures[0].LodBiasRaw;
        DrawTextureMinMip = draw.Textures[0].MinMipLevel;
        DrawTextureMaxMip = draw.Textures[0].MaxMipLevel;
        DrawTextureContentHash = draw.Textures[0].NativeContentHash;
        DrawTextureBaseLevelContentHash =
            draw.Textures[0].NativeBaseLevelContentHash;
        DrawTextureBaseLevelContentHashAvailable =
            draw.Textures[0].NativeBaseLevelContentHashAvailable;
        DrawTextureCopyReferences.assign(
            draw.Textures[0].CopyReferences.begin(),
            draw.Textures[0].CopyReferences.end());
        DrawAlphaTestEnabled = draw.AlphaTestEnabled;
        DrawAlphaCompare = draw.AlphaCompare;
        DrawAlphaReference = draw.AlphaReference;
        return true;
    }

    bool WantsPicaSequenceDrawPreparation(
        const Sm3dl::Renderer::PicaCompositionDrawReference& draw) const override {
        return PreparedLayer.has_value() && draw.Composition.Layer == *PreparedLayer;
    }

    bool PicaSequenceDrawPreparationNeedsFragmentState() const override {
        return PreparationNeedsFragmentState;
    }

    bool PreparePicaSequenceDraw(
        const Sm3dl::Renderer::PicaDrawView& draw, std::string*) override {
        Operations.push_back("prepare:" + std::to_string(draw.SubmissionId));
        PreparedVertexUniformBytes = draw.VertexUniformBytes.size();
        PreparedFragmentUniformBytes = draw.FragmentUniformBytes.size();
        PreparedTextureCount = draw.Textures.size();
        PreparedAlphaTestEnabled = draw.AlphaTestEnabled;
        PreparedRoomShadows = draw.LightBinding.RoomShadows;
        return true;
    }

    bool SubmitPicaDisplayTransfer(
        const Sm3dl::Renderer::PicaDisplayTransferView& transfer,
        std::string*) override {
        Operations.push_back(
            std::string(transfer.Present ? "present:" : "transfer:") +
            std::to_string(transfer.CompletionId));
        TransferCalled = true;
        Transfer = transfer;
        if (!transfer.Present) {
            SnapshotSharedColorByCompletion.push_back(
                {transfer.CompletionId, transfer.SharedColorTarget});
        }
        if (transfer.TextureCopyBytes != 0U && transfer.MaterializeGuest)
            ++GuestCopyCompletions;
        return true;
    }

    bool ClearPicaRenderTarget(
        uint64_t renderTargetNamespace, uint32_t colorPhysicalAddress,
        std::string*) override {
        ClearCalled = true;
        ClearNamespace = renderTargetNamespace;
        ClearAddress = colorPhysicalAddress;
        return true;
    }

    void DiscardSupersededPrimarySnapshot(
        uint64_t renderTargetNamespace,
        uint32_t colorPhysicalAddress) noexcept override {
        ++DiscardSupersededCalls;
        LastDiscardNamespace = renderTargetNamespace;
        LastDiscardAddress = colorPhysicalAddress;
    }

    void InvalidateNonPrimaryPicaDisplaySnapshots(
        uint64_t renderTargetNamespace,
        uint32_t primaryOutputAddress) noexcept override {
        ++InvalidateNonPrimaryCalls;
        LastInvalidateNamespace = renderTargetNamespace;
        LastInvalidatePrimaryOutput = primaryOutputAddress;
    }

    bool SubmitPicaMemoryFill(
        const Sm3dl::Renderer::PicaMemoryFillView& fill,
        std::string*) override {
        Operations.push_back("fill:" +
                             std::to_string(fill.StartPhysicalAddress));
        FillCalled = true;
        Fill = fill;
        return true;
    }

    bool DrawCalled = false;
    uint64_t DrawSubmissionId = 0;
    uint32_t DrawCommandListAddress = 0;
    Sm3dl::Renderer::PicaCompositionDomain DrawCompositionDomain =
        Sm3dl::Renderer::PicaCompositionDomain::Unknown;
    Sm3dl::Renderer::PicaCompositionAttribution DrawComposition;
    Sm3dl::Renderer::PicaTopology DrawTopology =
        Sm3dl::Renderer::PicaTopology::TriangleList;
    uint32_t DrawVertexCount = 0;
    bool DrawWBuffering = false;
    Sm3dl::Renderer::PicaFragmentFeatureView DrawFragmentFeatures;
    std::vector<uint8_t> DrawFragmentUniformBytes;
    std::vector<uint8_t> DrawVertexBytes;
    std::vector<uint8_t> DrawTextureBytes;
    bool DrawTextureMipLinear = false;
    int16_t DrawTextureLodBiasRaw = 0;
    uint8_t DrawTextureMinMip = 0;
    uint8_t DrawTextureMaxMip = 0;
    uint64_t DrawTextureContentHash = 0;
    uint64_t DrawTextureBaseLevelContentHash = 0;
    bool DrawTextureBaseLevelContentHashAvailable = false;
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference>
        DrawTextureCopyReferences;
    bool DrawAlphaTestEnabled = false;
    std::shared_ptr<const Fast::Renderer3ds::RoomShadowShellScene> DrawRoomShadows;
    std::shared_ptr<const Fast::Renderer3ds::RoomShadowShellScene> PreparedRoomShadows;
    Sm3dl::Renderer::PicaCompareFunction DrawAlphaCompare =
        Sm3dl::Renderer::PicaCompareFunction::Always;
    uint8_t DrawAlphaReference = 0U;
    std::optional<Sm3dl::Renderer::PicaCompositionLayer> PreparedLayer;
    bool PreparationNeedsFragmentState = false;
    size_t PreparedVertexUniformBytes = 0U;
    size_t PreparedFragmentUniformBytes = 0U;
    size_t PreparedTextureCount = 0U;
    bool PreparedAlphaTestEnabled = false;
    bool TransferCalled = false;
    Sm3dl::Renderer::PicaDisplayTransferView Transfer;
    std::vector<std::pair<uint64_t, bool>> SnapshotSharedColorByCompletion;
    uint64_t GuestCopyCompletions = 0U;
    bool ClearCalled = false;
    uint64_t ClearNamespace = 0;
    uint32_t ClearAddress = 0;
    uint64_t DiscardSupersededCalls = 0;
    uint64_t LastDiscardNamespace = 0;
    uint32_t LastDiscardAddress = 0;
    uint64_t InvalidateNonPrimaryCalls = 0;
    uint64_t LastInvalidateNamespace = 0;
    uint32_t LastInvalidatePrimaryOutput = 0;
    bool FillCalled = false;
    Sm3dl::Renderer::PicaMemoryFillView Fill;
    std::vector<std::string> Operations;
    uint64_t CompositionSequenceId = 0U;
    std::vector<Sm3dl::Renderer::PicaCompositionDrawReference>
        CompositionDraws;
};

} // namespace

// The PICA depth (format 3) is D24S8. SM3DL does shadows with stencil volumes
// and ends with a full-screen quad tested against the stencil; on a D32
// without stencil the test always passes and the quad paints the ground and
// the sky gray.
void TestPicaDepthFormatKeepsStencil() {
    using Fast::Renderer3ds::ChoosePicaDepthFormat;
    const auto all = [](VkFormat) { return true; };
    const VkFormat preferred = ChoosePicaDepthFormat(all);
    Require(preferred == VK_FORMAT_D32_SFLOAT_S8_UINT,
            "the PICA depth attachment must keep a stencil aspect (D32 depth precision)");
    const auto noD32S8 = [](VkFormat format) { return format != VK_FORMAT_D32_SFLOAT_S8_UINT; };
    Require(ChoosePicaDepthFormat(noD32S8) == VK_FORMAT_D24_UNORM_S8_UINT,
            "without D32S8 the PICA depth attachment must fall back to D24S8");
    const auto depthOnly = [](VkFormat format) { return format == VK_FORMAT_D32_SFLOAT; };
    Require(ChoosePicaDepthFormat(depthOnly) == VK_FORMAT_D32_SFLOAT,
            "a device without stencil formats still gets a depth attachment");
    Require(ChoosePicaDepthFormat([](VkFormat) { return false; }) == VK_FORMAT_UNDEFINED,
            "no usable format must be reported");
}

// SM3DL in parallel presentation: the presentation namespace captured its
// version of copy 2040 after the frame's pins were declared, the next frame's
// sweep retired it, and the following frame failed with "the producer version
// is not registered in this namespace".
void TestPicaTextureCopyPinCoversLaterVersions() {
    using Fast::Renderer3ds::PicaTextureCopyPins;
    std::vector<Fast::Renderer3ds::PicaTextureCopyReference> retained(2);
    retained[0].CompletionId = 2036U;
    retained[1].CompletionId = 2040U;
    PicaTextureCopyPins pins;
    Require(!pins.Declared(), "no pins are declared before the first declaration");
    pins.Declare(retained);
    Require(pins.Declared(), "a declaration must be recorded");
    // No version of 2040 existed at the declaration; the presentation version
    // captured afterwards carries the same completion id.
    Require(pins.Retains(2040U),
            "a pinned copy must keep every version, also one captured after the pin");
    Require(!pins.Retains(2044U), "an unreferenced copy must stay retirable");
    pins.Clear();
    Require(!pins.Declared() && !pins.Retains(2040U), "clearing must drop the pins");
}

// The 3DS lower screen of a non-SM3DL title (SM3DL, 2026-11-06) is shown as
// picture-in-picture over the top screen: a third of the window height at
// native proportions, bottom-right, with a margin of 2% of the height.
void TestDisplayTransferSourceRows() {
    // SM3DL, 2026-11-06: the bottom screen sits 80 lines into the 240x400 top
    // target and the transfer crops 320 of them. Memory line y is attachment
    // row height - 1 - y (pica_framebuffer_encode.h), so those are attachment
    // rows [0, 320).
    const auto bottom = Fast::Sm3dl::PicaDisplayTransferSourceRowsFor(400U, 400U, 80U);
    Require(bottom.has_value() && bottom->First == 0U && bottom->Count == 320U,
            "the bottom screen's lines are not attachment rows [0, 320)");
    const auto middle = Fast::Sm3dl::PicaDisplayTransferSourceRowsFor(400U, 160U, 80U);
    Require(middle.has_value() && middle->First == 160U && middle->Count == 160U,
            "160 lines from line 80 are not attachment rows [160, 320)");
    // No offset keeps the whole target, as before (SM3DL).
    const auto whole = Fast::Sm3dl::PicaDisplayTransferSourceRowsFor(400U, 240U, 0U);
    Require(whole.has_value() && whole->First == 0U && whole->Count == 400U,
            "a transfer from the target's start no longer reads the whole target");
    Require(!Fast::Sm3dl::PicaDisplayTransferSourceRowsFor(400U, 400U, 400U).has_value(),
            "a source past the target's last line was accepted");
}

void TestBottomScreenPictureInPictureLayout() {
    using Sm3dl::Renderer::PlaceUiPictureInPicture;
    const auto wide = PlaceUiPictureInPicture(1280U, 720U, 320.0F, 240.0F);
    const auto near = [](float a, float b) { return std::abs(a - b) < 0.01F; };
    Require(near(wide.Width, 320.0F) && near(wide.Height, 240.0F),
            "the picture-in-picture must be a third of the window height at 4:3");
    Require(near(wide.X, 1280.0F - 320.0F - 14.4F) && near(wide.Y, 720.0F - 240.0F - 14.4F),
            "the picture-in-picture must sit bottom-right with a 2% margin");
    const auto topRight = PlaceUiPictureInPicture(1280U, 720U, 320.0F, 240.0F, true);
    Require(near(topRight.Width, 320.0F) && near(topRight.Height, 240.0F) &&
                near(topRight.X, 1280.0F - 320.0F - 14.4F) && near(topRight.Y, 14.4F),
            "top-right picture-in-picture must keep size and sit top-right with a 2% margin");
    const auto topRightHit =
        Sm3dl::Renderer::MapUiPictureInPicturePoint(1280U, 720U, 320.0F, 240.0F, 1106.0F, 134.4F, true);
    Require(topRightHit.Inside && near(topRightHit.X, 160.4F) && near(topRightHit.Y, 120.0F),
            "top-right picture-in-picture point mapping must match placed rect");
    const auto bottomRightMiss =
        Sm3dl::Renderer::MapUiPictureInPicturePoint(1280U, 720U, 320.0F, 240.0F, 1106.0F, 586.0F, true);
    Require(!bottomRightMiss.Inside,
            "bottom-right point must not hit top-right picture-in-picture");
    const auto narrow = PlaceUiPictureInPicture(300U, 900U, 320.0F, 240.0F);
    Require(narrow.Valid() && narrow.X >= 0.0F && narrow.X + narrow.Width <= 300.0F &&
                near(narrow.Width / narrow.Height, 320.0F / 240.0F),
            "a narrow window must keep the whole picture inside at its proportions");
    Require(!PlaceUiPictureInPicture(0U, 720U, 320.0F, 240.0F).Valid(),
            "an empty target has no picture-in-picture");
    using Sm3dl::Renderer::MapUiCenteredOverlayPoint;
    using Sm3dl::Renderer::PlaceUiCenteredOverlay;
    const auto ov1080 = PlaceUiCenteredOverlay(1920U, 1080U, 320.0F, 240.0F);
    Require(ov1080.Valid() && near(ov1080.Height, 1080.0F * 0.76F) &&
                near(ov1080.Width / ov1080.Height, 320.0F / 240.0F) &&
                near(ov1080.X + ov1080.Width * 0.5F, 960.0F) &&
                near(ov1080.Y + ov1080.Height * 0.5F, 540.0F),
            "centered overlay must be 76% height at 4:3 centered on 1080p");
    const auto centerTap = MapUiCenteredOverlayPoint(1920U, 1080U, 320.0F, 240.0F, 960.0F, 540.0F);
    Require(centerTap.Inside && near(centerTap.X, 160.0F) && near(centerTap.Y, 120.0F),
            "center of centered overlay must map to (160, 120)");
    const auto missTap = MapUiCenteredOverlayPoint(1920U, 1080U, 320.0F, 240.0F, 10.0F, 10.0F);
    Require(!missTap.Inside, "corner outside centered overlay must not map inside");

    // Compact corner minimap heightFraction + cropped touch/scanout mapping:
    const auto compact = PlaceUiPictureInPicture(1280U, 720U, 100.0F, 80.0F, false, 0.25F);
    Require(compact.Valid() && near(compact.Height, 180.0F) && near(compact.Width, 225.0F) &&
                near(compact.X, 1280.0F - 225.0F - 14.4F) &&
                near(compact.Y, 720.0F - 180.0F - 14.4F),
            "custom heightFraction must size cropped corner minimap proportionally at bottom-right");
    const auto croppedCenter = Sm3dl::Renderer::MapUiPictureInPicturePoint(
        1280U, 720U, 320.0F, 240.0F,
        compact.X + compact.Width * 0.5F, compact.Y + compact.Height * 0.5F,
        false, 0.25F, 100.0F, 60.0F, 200.0F, 140.0F);
    Require(croppedCenter.Inside && near(croppedCenter.X, 150.0F) && near(croppedCenter.Y, 100.0F),
            "cropped corner minimap centre must map into [CropLeft..CropRight, CropTop..CropBottom]");
    const auto croppedOrigin = Sm3dl::Renderer::MapUiPictureInPicturePoint(
        1280U, 720U, 320.0F, 240.0F,
        compact.X, compact.Y,
        false, 0.25F, 100.0F, 60.0F, 200.0F, 140.0F);
    Require(croppedOrigin.Inside && near(croppedOrigin.X, 100.0F) && near(croppedOrigin.Y, 60.0F),
            "cropped corner minimap top-left corner must map to (CropLeft, CropTop)");
    const auto croppedMiss = Sm3dl::Renderer::MapUiPictureInPicturePoint(
        1280U, 720U, 320.0F, 240.0F, 10.0F, 10.0F,
        false, 0.25F, 100.0F, 60.0F, 200.0F, 140.0F);
    Require(!croppedMiss.Inside, "point outside cropped corner minimap must not map inside");

    // Portrait ScanoutCrop mapping for standalone and padded lower transfers:
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission sub{};
    sub.Transfer.OutputSize = 240U | (320U << 16U);
    Sm3dlNativeGame::ApplyCornerMinimapScanoutCrop(sub, 100U, 60U, 200U, 140U);
    Require(sub.ScanoutCropX == 100U && sub.ScanoutCropY == 100U &&
                sub.ScanoutCropWidth == 80U && sub.ScanoutCropHeight == 100U,
            "ApplyCornerMinimapScanoutCrop must convert landscape rect into portrait transfer crop");

    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission paddedSub{};
    paddedSub.Transfer.OutputSize = 256U | (416U << 16U);
    paddedSub.ScanoutCropX = 0U;
    paddedSub.ScanoutCropY = 16U;
    paddedSub.ScanoutCropWidth = 240U;
    paddedSub.ScanoutCropHeight = 320U;
    Sm3dlNativeGame::ApplyCornerMinimapScanoutCrop(paddedSub, 100U, 60U, 200U, 140U);
    Require(paddedSub.ScanoutCropX == 100U && paddedSub.ScanoutCropY == 116U &&
                paddedSub.ScanoutCropWidth == 80U && paddedSub.ScanoutCropHeight == 100U,
            "ApplyCornerMinimapScanoutCrop must compose onto an existing padded framebuffer crop");

    // PlaceUiOverlayLayout and MapUiOverlayLayoutPoint across all 5 anchors:
    using Sm3dl::Renderer::MapUiOverlayLayoutPoint;
    using Sm3dl::Renderer::PlaceUiOverlayLayout;
    using Sm3dl::Renderer::UiOverlayAnchor;
    using Sm3dl::Renderer::UiOverlayLayoutSpec;

    // 1. Center anchor matches PlaceUiCenteredOverlay at default 0.76H.
    {
        UiOverlayLayoutSpec spec{};
        spec.Anchor = UiOverlayAnchor::Center;
        const auto placed = PlaceUiOverlayLayout(1920U, 1080U, 320.0F, 240.0F, 16.0F, 9.0F, spec);
        Require(!placed.SplitsUpper && !placed.UpperRect.Valid() && placed.LowerRect.Valid() &&
                    near(placed.LowerRect.X, ov1080.X) && near(placed.LowerRect.Y, ov1080.Y) &&
                    near(placed.LowerRect.Width, ov1080.Width) &&
                    near(placed.LowerRect.Height, ov1080.Height),
                "Center overlay layout must match PlaceUiCenteredOverlay");
        const auto hit = MapUiOverlayLayoutPoint(1920U, 1080U, 320.0F, 240.0F, 16.0F, 9.0F,
                                                 960.0F, 540.0F, spec);
        Require(hit.Inside && near(hit.X, 160.0F) && near(hit.Y, 120.0F),
                "Center overlay layout point mapping must hit logical centre");
    }

    // 2. DockLeft & DockRight preserve 4:3 aspect, keep upper unsplit, and respect margins.
    for (const auto anchor : {UiOverlayAnchor::DockLeft, UiOverlayAnchor::DockRight}) {
        UiOverlayLayoutSpec spec{};
        spec.Anchor = anchor;
        spec.HeightFraction = 0.64F;
        spec.EdgeMarginFraction = 0.025F;
        const auto placed = PlaceUiOverlayLayout(1920U, 1080U, 320.0F, 240.0F, 16.0F, 9.0F, spec);
        Require(!placed.SplitsUpper && !placed.UpperRect.Valid() && placed.LowerRect.Valid() &&
                    near(placed.LowerRect.Height, 1080.0F * 0.64F) &&
                    near(placed.LowerRect.Width / placed.LowerRect.Height, 4.0F / 3.0F) &&
                    near(placed.LowerRect.Y + placed.LowerRect.Height * 0.5F, 540.0F),
                "DockLeft/DockRight must keep 4:3 proportions and center vertically");
        if (anchor == UiOverlayAnchor::DockLeft) {
            Require(near(placed.LowerRect.X, 1920.0F * 0.025F),
                    "DockLeft must sit at the left edge margin");
        } else {
            Require(near(placed.LowerRect.X + placed.LowerRect.Width, 1920.0F * (1.0F - 0.025F)),
                    "DockRight must sit at the right edge margin");
        }
        const auto hit = MapUiOverlayLayoutPoint(
            1920U, 1080U, 320.0F, 240.0F, 16.0F, 9.0F,
            placed.LowerRect.X + placed.LowerRect.Width * 0.5F,
            placed.LowerRect.Y + placed.LowerRect.Height * 0.5F, spec);
        Require(hit.Inside && near(hit.X, 160.0F) && near(hit.Y, 120.0F),
                "Dock drawer centre must map to (160, 120)");
        const float outsideX = (anchor == UiOverlayAnchor::DockLeft) ? 1900.0F : 20.0F;
        const auto miss = MapUiOverlayLayoutPoint(
            1920U, 1080U, 320.0F, 240.0F, 16.0F, 9.0F, outsideX, 540.0F, spec);
        Require(!miss.Inside, "point on opposite edge must not hit docked drawer");
    }

    // 3. SplitLeft & SplitRight: equal height, exact aspect ratios, zero overlap across 1080p, 720p, and 21:9.
    const std::array<std::pair<uint32_t, uint32_t>, 3> splitTargets{
        std::pair<uint32_t, uint32_t>{1920U, 1080U},
        std::pair<uint32_t, uint32_t>{1280U, 720U},
        std::pair<uint32_t, uint32_t>{2560U, 1080U},
    };
    for (const auto& [tw, th] : splitTargets) {
        for (const auto anchor : {UiOverlayAnchor::SplitLeft, UiOverlayAnchor::SplitRight}) {
            UiOverlayLayoutSpec spec{};
            spec.Anchor = anchor;
            spec.HeightFraction = 0.0F;
            spec.EdgeMarginFraction = 0.025F;
            spec.SplitGapFraction = 0.020F;
            const auto placed = PlaceUiOverlayLayout(
                tw, th, 320.0F, 240.0F, 400.0F * (16.0F / 15.0F), 240.0F, spec);
            const float fw = static_cast<float>(tw);
            const float fh = static_cast<float>(th);
            const float expectedGap = fw * 0.020F;
            Require(placed.SplitsUpper && placed.LowerRect.Valid() && placed.UpperRect.Valid(),
                    "SplitLeft/SplitRight must produce valid LowerRect and UpperRect");
            Require(near(placed.LowerRect.Height, placed.UpperRect.Height) &&
                        near(placed.LowerRect.Y, placed.UpperRect.Y) &&
                        near(placed.LowerRect.Width / placed.LowerRect.Height, 4.0F / 3.0F) &&
                        near(placed.UpperRect.Width / placed.UpperRect.Height, 16.0F / 9.0F),
                    "SplitLeft/SplitRight must keep equal card height and exact 4:3 + 16:9 aspects");
            Require(placed.LowerRect.X >= 0.0F && placed.LowerRect.Y >= 0.0F &&
                        placed.LowerRect.X + placed.LowerRect.Width <= fw + 0.01F &&
                        placed.LowerRect.Y + placed.LowerRect.Height <= fh + 0.01F &&
                        placed.UpperRect.X >= 0.0F && placed.UpperRect.Y >= 0.0F &&
                        placed.UpperRect.X + placed.UpperRect.Width <= fw + 0.01F &&
                        placed.UpperRect.Y + placed.UpperRect.Height <= fh + 0.01F,
                    "SplitLeft/SplitRight cards must stay within window bounds");
            if (anchor == UiOverlayAnchor::SplitLeft) {
                Require(placed.LowerRect.X + placed.LowerRect.Width < placed.UpperRect.X &&
                            near(placed.UpperRect.X - (placed.LowerRect.X + placed.LowerRect.Width),
                                 expectedGap),
                        "SplitLeft must place LowerRect left of UpperRect with zero overlap");
            } else {
                Require(placed.UpperRect.X + placed.UpperRect.Width < placed.LowerRect.X &&
                            near(placed.LowerRect.X - (placed.UpperRect.X + placed.UpperRect.Width),
                                 expectedGap),
                        "SplitRight must place UpperRect left of LowerRect with zero overlap");
            }
            const auto lowerCenter = MapUiOverlayLayoutPoint(
                tw, th, 320.0F, 240.0F, 400.0F * (16.0F / 15.0F), 240.0F,
                placed.LowerRect.X + placed.LowerRect.Width * 0.5F,
                placed.LowerRect.Y + placed.LowerRect.Height * 0.5F, spec);
            Require(lowerCenter.Inside && near(lowerCenter.X, 160.0F) && near(lowerCenter.Y, 120.0F),
                    "Split drawer centre must map to (160, 120)");
            const auto upperMiss = MapUiOverlayLayoutPoint(
                tw, th, 320.0F, 240.0F, 400.0F * (16.0F / 15.0F), 240.0F,
                placed.UpperRect.X + placed.UpperRect.Width * 0.5F,
                placed.UpperRect.Y + placed.UpperRect.Height * 0.5F, spec);
            Require(!upperMiss.Inside, "point inside split upper card must not hit lower drawer");
        }
    }

    // 4. Bridge copies normalized PresentRect* fields cleanly into PicaDisplayTransferView.
    {
        struct PresentRectCaptureBackend final : public Sm3dl::Renderer::PicaRenderBackend {
            Sm3dl::Renderer::PicaDisplayTransferView LastTransfer{};
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView&, std::string*) override { return true; }
            bool ClearPicaRenderTarget(uint64_t, uint32_t, std::string*) override { return true; }
            bool SubmitPicaMemoryFill(const Sm3dl::Renderer::PicaMemoryFillView&, std::string*) override { return true; }
            bool SubmitPicaDisplayTransfer(const Sm3dl::Renderer::PicaDisplayTransferView& view, std::string*) override {
                LastTransfer = view;
                return true;
            }
        } capture;
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission rectSub{};
        rectSub.Transfer.InputSize = 240U | (320U << 16U);
        rectSub.Transfer.OutputSize = 240U | (320U << 16U);
        rectSub.PresentRectX = 0.025F;
        rectSub.PresentRectY = 0.234F;
        rectSub.PresentRectWidth = 0.398F;
        rectSub.PresentRectHeight = 0.531F;
        std::string err;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDisplayTransfer(
                    capture, rectSub, true, &err, 1U, false,
                    Sm3dl::Renderer::PicaPresentationMode::CenteredOverlay),
                err);
        Require(near(capture.LastTransfer.PresentRectX, 0.025F) &&
                    near(capture.LastTransfer.PresentRectY, 0.234F) &&
                    near(capture.LastTransfer.PresentRectWidth, 0.398F) &&
                    near(capture.LastTransfer.PresentRectHeight, 0.531F),
                "SubmitSm3dlPicaVulkanDisplayTransfer must forward PresentRectX/Y/Width/Height");
    }
}

int main() {
    TestPicaDepthFormatKeepsStencil();
    TestPicaTextureCopyPinCoversLaterVersions();
    TestDisplayTransferSourceRows();
    TestBottomScreenPictureInPictureLayout();
    RecordingBackend backend;
    Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan plan;
    plan.SubmissionId = 17;
    auto roomShadows = std::make_shared<Fast::Renderer3ds::RoomShadowShellScene>();
    roomShadows->ScopeIdentity = 123;
    plan.LightBinding.RoomShadows = roomShadows;
    plan.CommandListAddress = 0x14003000U;
    plan.CompositionDomain =
        Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene;
    plan.Composition = {
        Sm3dlNativeGame::Sm3dlPicaCompositionLayer::TransparentWorld,
        Sm3dlNativeGame::Sm3dlPicaCompositionProvenance::NativeCmbDrawPass,
        0x0030F4D0U,
        1U,
    };
    plan.Composition.TemporalIdentity = {9, 10, 11, 12, 13};
    plan.VertexCount = 3;
    plan.FragmentFeatures.FogEnabled = true;
    plan.FragmentFeatures.FogFlip = true;
    plan.FragmentFeatures.FogMode = 5U;
    plan.FragmentFeatures.FragmentLightingEnabled = true;
    plan.FragmentFeatures.FragmentLighting.SchemaVersion =
        Sm3dl::Renderer::kPicaFragmentLightingLayoutSchemaVersion;
    plan.FragmentFeatures.FragmentLighting.ActiveLightCount = 2U;
    plan.FragmentFeatures.FragmentLighting.LightPermutation[0] = 3U;
    plan.FragmentFeatures.FragmentLighting.LightPermutation[1] = 5U;
    plan.FragmentFeatures.FragmentLighting.Lights[3].Directional = true;
    plan.FragmentFeatures.FragmentLighting.Lights[5]
        .DistanceAttenuationEnabled = true;
    plan.FragmentShader.Uniforms.Lighting.Diffuse[3][2] = 0.75F;
    plan.FragmentShader.Uniforms.Lighting.GlobalAmbient[1] = 0.25F;
    plan.FragmentShader.Uniforms.ShadowTextureBias = 0x123456;
    plan.FragmentShader.Uniforms.ShadowOrthographic = 1;
    plan.FragmentShader.Uniforms.ShadowBiasConstant = 0.75F;
    plan.FragmentShader.Uniforms.ShadowBiasLinear = 0.125F;
    // Register 0x104: alpha test enabled, Greater (6), reference 0x7F.
    plan.FragmentShader.Uniforms.FragmentControl[1] = 0x7F61U;
    plan.State.Topology =
        Sm3dlNativeGame::Sm3dlPicaPrimitiveTopology::TriangleStrip;
    plan.State.Framebuffer.ColorPhysicalAddress = 0x18000000U;
    plan.State.Framebuffer.DepthPhysicalAddress = 0x18080000U;
    plan.State.Framebuffer.Width = 400U;
    plan.State.Framebuffer.Height = 240U;
    plan.State.Framebuffer.ColorFormat = 0U;
    plan.State.Framebuffer.DepthFormat = 2U;
    plan.VertexBindings.push_back(
        {2, 12, Sm3dlNativeGame::Sm3dlPicaVertexInputRate::PerVertex,
         {1, 2, 3, 4}});
    plan.VertexAttributes.push_back(
        {0, 2, Sm3dlNativeGame::Sm3dlPicaVertexFormat::Float, 3, 0});
    Sm3dlNativeGame::Sm3dlPicaVulkanTextureBinding texture;
    texture.Slot = 1;
    texture.State.Width = 2;
    texture.State.Height = 2;
    texture.State.MipLinear = true;
    texture.State.LodBiasRaw = -384;
    texture.State.MinMipLevel = 1U;
    texture.State.MaxMipLevel = 3U;
    texture.NativeBytes = {5, 6, 7, 8};
    texture.NativeContentHash = 101U;
    texture.NativeContentHashAvailable = true;
    texture.NativeBaseLevelContentHash = 103U;
    texture.NativeBaseLevelContentHashAvailable = true;
    texture.CopyReferences = {
        {31U, 29U, 0x18000000U, 64U},
        {31U, 29U, 0x18000080U, 16U},
    };
    plan.Textures.push_back(std::move(texture));

    const auto alphaTest = Sm3dlNativeGame::DecodeSm3dlPicaAlphaTest(0x7F61U);
    const auto alphaTestDisabled = Sm3dlNativeGame::DecodeSm3dlPicaAlphaTest(0xFF10U);
    Require(alphaTest.Enabled && alphaTest.Compare == 6U && alphaTest.Reference == 0x7FU &&
                !alphaTestDisabled.Enabled && alphaTestDisabled.Compare == 1U &&
                alphaTestDisabled.Reference == 0xFFU,
            "PICA alpha-test register was decoded incorrectly");

    std::string error;
    Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(
                backend, plan, &error, 9),
            error);
    Require(backend.DrawRoomShadows == roomShadows, "draw bridge lost room shell publication");
    Require(backend.DrawComposition.TemporalIdentity == plan.Composition.TemporalIdentity,
            "draw bridge lost native temporal identity");
    float packedDiffuse = 0.0F;
    float packedGlobalAmbient = 0.0F;
    int32_t packedShadowTextureBias = 0;
    int32_t packedShadowOrthographic = 0;
    float packedShadowBiasConstant = 0.0F;
    float packedShadowBiasLinear = 0.0F;
    Require(backend.DrawFragmentUniformBytes.size() ==
                Fast::Sm3dl::kPicaPackedFragmentUniformSize,
            "native fragment uniform block size is incorrect");
    std::memcpy(&packedDiffuse,
                backend.DrawFragmentUniformBytes.data() +
                    Fast::Sm3dl::kPicaPackedFragmentLightingDiffuseOffset +
                    (3U * 4U + 2U) * sizeof(float),
                sizeof(packedDiffuse));
    std::memcpy(&packedGlobalAmbient,
                backend.DrawFragmentUniformBytes.data() +
                    Fast::Sm3dl::
                        kPicaPackedFragmentLightingGlobalAmbientOffset +
                    sizeof(float),
                sizeof(packedGlobalAmbient));
    std::memcpy(&packedShadowTextureBias,
                backend.DrawFragmentUniformBytes.data() +
                    Fast::Sm3dl::kPicaPackedFragmentShadowTextureBiasOffset,
                sizeof(packedShadowTextureBias));
    std::memcpy(&packedShadowOrthographic,
                backend.DrawFragmentUniformBytes.data() +
                    Fast::Sm3dl::kPicaPackedFragmentShadowOrthographicOffset,
                sizeof(packedShadowOrthographic));
    std::memcpy(&packedShadowBiasConstant,
                backend.DrawFragmentUniformBytes.data() +
                    Fast::Sm3dl::kPicaPackedFragmentShadowBiasConstantOffset,
                sizeof(packedShadowBiasConstant));
    std::memcpy(&packedShadowBiasLinear,
                backend.DrawFragmentUniformBytes.data() +
                    Fast::Sm3dl::kPicaPackedFragmentShadowBiasLinearOffset,
                sizeof(packedShadowBiasLinear));
    Require(backend.DrawCalled && backend.DrawSubmissionId == 17 &&
                backend.DrawCommandListAddress == 0x14003000U &&
                backend.DrawCompositionDomain ==
                    Sm3dl::Renderer::PicaCompositionDomain::Scene &&
                backend.DrawComposition.Layer ==
                    Sm3dl::Renderer::PicaCompositionLayer::TransparentWorld &&
                backend.DrawComposition.Provenance ==
                    Sm3dl::Renderer::PicaCompositionProvenance::
                        NativeCmbDrawPass &&
                backend.DrawComposition.SourcePc == 0x0030F4D0U &&
                backend.DrawComposition.NativeValue == 1U &&
                backend.DrawTopology ==
                    Sm3dl::Renderer::PicaTopology::TriangleStrip &&
                backend.DrawVertexCount == 3 &&
                backend.DrawWBuffering &&
                backend.DrawVertexBytes == std::vector<uint8_t>({1, 2, 3, 4}) &&
                backend.DrawTextureBytes ==
                    std::vector<uint8_t>({5, 6, 7, 8}) &&
                backend.DrawTextureMipLinear &&
                backend.DrawTextureLodBiasRaw == -384 &&
                backend.DrawTextureMinMip == 1U &&
                backend.DrawTextureMaxMip == 3U &&
                backend.DrawTextureContentHash == 101U &&
                backend.DrawTextureBaseLevelContentHash == 103U &&
                backend.DrawTextureBaseLevelContentHashAvailable &&
                backend.DrawTextureCopyReferences.size() == 2U &&
                backend.DrawTextureCopyReferences[0].CompletionId == 31U &&
                backend.DrawTextureCopyReferences[0].AfterDrawSubmissionId ==
                    29U &&
                backend.DrawTextureCopyReferences[0].PhysicalAddress ==
                    0x18000000U &&
                backend.DrawTextureCopyReferences[0].ByteCount == 64U &&
                backend.DrawTextureCopyReferences[1].PhysicalAddress ==
                    0x18000080U &&
                backend.DrawTextureCopyReferences[1].ByteCount == 16U &&
                backend.DrawFragmentFeatures.Valid() &&
                backend.DrawFragmentFeatures.SchemaVersion ==
                    Sm3dl::Renderer::kPicaFragmentFeatureSchemaVersion &&
                backend.DrawFragmentFeatures.FragmentLightingEnabled &&
                backend.DrawFragmentFeatures.FragmentLighting.Valid() &&
                backend.DrawFragmentFeatures.FragmentLighting
                        .ActiveLightCount == 2U &&
                backend.DrawFragmentFeatures.FragmentLighting
                        .LightPermutation[1] == 5U &&
                backend.DrawFragmentFeatures.FragmentLighting.Lights[3]
                    .Directional &&
                backend.DrawFragmentFeatures.FogEnabled &&
                backend.DrawFragmentFeatures.FogFlip &&
                packedDiffuse == 0.75F &&
                packedGlobalAmbient == 0.25F &&
                packedShadowTextureBias == 0x123456 &&
                packedShadowOrthographic == 1 &&
                packedShadowBiasConstant == 0.75F &&
                packedShadowBiasLinear == 0.125F &&
                backend.DrawAlphaTestEnabled &&
                backend.DrawAlphaCompare ==
                    Sm3dl::Renderer::PicaCompareFunction::Greater &&
                backend.DrawAlphaReference == 0x7FU,
            "native draw plan was not translated through the neutral backend");

    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission transfer;
    transfer.CompletionId = 23;
    transfer.InputPhysicalAddress = 0x18000000;
    transfer.OutputPhysicalAddress = 0x18100000;
    transfer.Transfer.InputSize = 240U | (400U << 16U);
    transfer.Transfer.OutputSize = 400U | (240U << 16U);
    transfer.Transfer.Flags = 1U << 24U;
    transfer.InputLineOffset = 80U;
    Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDisplayTransfer(
                backend, transfer, true, &error, 11, false,
                Sm3dl::Renderer::PicaPresentationMode::AlphaOverlay, true),
            error);
    Require(backend.TransferCalled && backend.Transfer.CompletionId == 23 &&
                backend.Transfer.RenderTargetNamespace == 11 &&
                backend.Transfer.OutputWidth == 200 &&
                backend.Transfer.OutputHeight == 240 &&
                backend.Transfer.InputLineOffset == 80U &&
                !backend.Transfer.MaterializeGuest &&
                backend.Transfer.SharedColorTarget &&
                backend.Transfer.PresentationMode ==
                    Sm3dl::Renderer::PicaPresentationMode::AlphaOverlay,
            "native display transfer lost its source contract");

    // Only the real ordered execution of a raw copy materializes guest memory;
    // an interpolated or repeated replay recreates the GPU version only.
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission rawTransfer;
    rawTransfer.CompletionId = 24;
    rawTransfer.SignalInterrupt = true;
    rawTransfer.InputPhysicalAddress = 0x18000000;
    rawTransfer.OutputPhysicalAddress = 0x18100000;
    rawTransfer.Transfer.OutputSize = 0x00000002U;
    rawTransfer.Transfer.TextureCopyBytes = 32U;
    Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDisplayTransfer(
                backend, rawTransfer, false, &error, 11, true),
            error);
    Require(backend.TransferCalled && backend.Transfer.MaterializeGuest &&
                backend.Transfer.TextureCopyBytes == 32U &&
                backend.Transfer.AfterDrawSubmissionId == 0U &&
                backend.Transfer.OutputWidth == 2U &&
                backend.Transfer.OutputHeight == 0U,
            "real raw copy execution did not request guest materialization");
    Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDisplayTransfer(
                backend, rawTransfer, false, &error, 11, false),
            error);
    Require(!backend.Transfer.MaterializeGuest,
            "a replayed raw copy asked to materialize guest memory again");

    Sm3dlNativeGame::Sm3dlPicaMemoryFillSubmission fill;
    fill.StartPhysicalAddress = 0x18200000;
    fill.EndPhysicalAddress = 0x18201000;
    fill.Value = 0x44332211;
    fill.Control = 0x101;
    Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanMemoryFill(
                backend, fill, &error, 13),
            error);
    Require(backend.FillCalled &&
                backend.Fill.RenderTargetNamespace == 13 &&
                backend.Fill.StartPhysicalAddress == 0x18200000 &&
                backend.Fill.EndPhysicalAddress == 0x18201000 &&
                backend.Fill.Value == 0x44332211 &&
                backend.Fill.Control == 0x101,
            "native memory fill lost its source contract");

    Require(Sm3dlNativeGame::ClearSm3dlPicaVulkanRenderTarget(
                backend, 15, 0x18300000, &error),
            error);
    Require(backend.ClearCalled && backend.ClearNamespace == 15 &&
                backend.ClearAddress == 0x18300000,
            "native render-target clear lost its source contract");

    backend.Operations.clear();
    Sm3dlNativeGame::Sm3dlPicaPresentationScheduler scheduler;
    auto firstPlan = plan;
    firstPlan.SubmissionId = 31U;
    auto secondPlan = plan;
    secondPlan.SubmissionId = 32U;
    Sm3dlNativeGame::Sm3dlPicaMemoryFillSubmission scheduledFill;
    scheduledFill.BeforeDrawSubmissionId = firstPlan.SubmissionId;
    scheduledFill.StartPhysicalAddress = 0x18400000U;
    scheduledFill.EndPhysicalAddress = 0x18401000U;
    scheduledFill.Control = 1U;
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission intermediateTransfer;
    intermediateTransfer.CompletionId = 40U;
    intermediateTransfer.AfterDrawSubmissionId = firstPlan.SubmissionId;
    intermediateTransfer.InputPhysicalAddress = 0x18000000U;
    intermediateTransfer.OutputPhysicalAddress = 0x18500000U;
    intermediateTransfer.Transfer.InputSize = 240U | (400U << 16U);
    intermediateTransfer.Transfer.OutputSize = 400U | (240U << 16U);
    Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission topTransfer =
        intermediateTransfer;
    topTransfer.CompletionId = 41U;
    topTransfer.AfterDrawSubmissionId = secondPlan.SubmissionId;
    topTransfer.OutputPhysicalAddress = 0x18600000U;

    scheduler.Capture(scheduledFill);
    scheduler.Capture(firstPlan);
    scheduler.Capture(intermediateTransfer);
    scheduler.Capture(secondPlan);
    scheduler.Capture(topTransfer);
    auto scheduledFrame = scheduler.FinishFrame(topTransfer);
    Require(scheduledFrame.has_value(),
            "presentation scheduler did not close a captured visual frame");
    Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample scheduledSample;
    scheduledSample.TopTransfer = scheduledFrame->TopTransfer;
    scheduledSample.MemoryFills = scheduledFrame->MemoryFills;
    scheduledSample.DisplayTransfers = scheduledFrame->DisplayTransfers;
    for (const auto& draw : scheduledFrame->Draws) {
        scheduledSample.Draws.push_back({.BasePlan = &draw});
    }
    scheduler.BeginPresentation(100U);
    Require(scheduler.Execute(
                backend, scheduledSample, 7U,
                Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                    CurrentFrame,
                true, &error),
            error);
    const std::vector<std::string> expectedOperations{
        "composition:1:2", "fill:406847488", "draw:31", "transfer:40",
        "draw:32", "transfer:41", "present:41"};
    Require(backend.Operations == expectedOperations,
            "presentation scheduler changed PICA operation order or copied "
            "the top transfer twice");
    Require(backend.CompositionSequenceId == 1U &&
                backend.CompositionDraws.size() == 2U &&
                backend.CompositionDraws[0].SubmissionId == 31U &&
                backend.CompositionDraws[1].SubmissionId == 32U &&
                backend.CompositionDraws[0].Target.RenderTargetNamespace ==
                    7U &&
                backend.CompositionDraws[0].Target.ColorPhysicalAddress ==
                    0x18000000U &&
                backend.CompositionDraws[0].Target.DepthPhysicalAddress ==
                    0x18080000U &&
                backend.CompositionDraws[0].Target.FramebufferWidth == 400U &&
                backend.CompositionDraws[0].Target.FramebufferHeight == 240U &&
                backend.CompositionDraws[0].Domain ==
                    Sm3dl::Renderer::PicaCompositionDomain::Scene &&
                backend.CompositionDraws[0].Composition ==
                    backend.DrawComposition,
            "presentation scheduler lost the exact composition sequence");
    const size_t operationCount = backend.Operations.size();
    Require(!scheduler.Execute(
                backend, scheduledSample, 7U,
                Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                    RepeatedFrame,
                true, &error) &&
                backend.Operations.size() == operationCount,
            "presentation scheduler allowed duplicate draw execution");
    scheduler.BeginPresentation(101U);
    Require(scheduler.PresentExisting(backend, topTransfer, 7U, &error) &&
                backend.Operations.back() == "present:41",
            "presentation scheduler did not reuse an executed snapshot");
    Require(backend.Transfer.PresentationMode ==
                Sm3dl::Renderer::PicaPresentationMode::Replace,
            "the top screen must replace the window");

    auto replacementTransfer = topTransfer;
    replacementTransfer.CompletionId = 42U;
    auto replacementFrame = *scheduledFrame;
    replacementFrame.TopTransfer = replacementTransfer;
    replacementFrame.DisplayTransfers = {replacementTransfer};
    replacementFrame.Draws[0].SubmissionId = 33U;
    replacementFrame.Draws.resize(1U);
    Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample replacementSample;
    replacementSample.TopTransfer = replacementFrame.TopTransfer;
    replacementSample.MemoryFills = replacementFrame.MemoryFills;
    replacementSample.DisplayTransfers = replacementFrame.DisplayTransfers;
    replacementSample.Draws.push_back(
        {.BasePlan = &replacementFrame.Draws[0]});
    scheduler.BeginPresentation(102U);
    Require(scheduler.Execute(
                backend, replacementSample, 7U,
                Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::
                    CurrentFrame,
                false, &error),
            error);
    Require(!scheduler.HasSnapshot(topTransfer, 7U) &&
                scheduler.HasSnapshot(replacementTransfer, 7U),
            "presentation scheduler retained an obsolete completion for a "
            "reused display target");

    const auto& schedulerStats = scheduler.Stats();
    Require(schedulerStats.ProducedGuestDraws == 2U &&
                schedulerStats.ExecutedDraws == 3U &&
                schedulerStats.DuplicateDrawAttempts == 1U &&
                schedulerStats.RedundantTopSnapshotCopiesAvoided == 2U &&
                schedulerStats.ReusedSnapshots == 1U &&
                schedulerStats.CompositionSequencesPublished == 2U &&
                schedulerStats.CompositionDrawReferencesPublished == 3U &&
                schedulerStats.CompositionPublicationFailures == 0U &&
                schedulerStats.PreparedDraws == 0U,
            "presentation scheduler exactly-once counters are incorrect");
    // A generic title's lower screen goes over the frame as picture-in-picture.
    Require(scheduler.PresentExisting(
                backend, replacementTransfer, 7U, &error,
                Sm3dl::Renderer::PicaPresentationMode::PictureInPicture) &&
                backend.Operations.back() == "present:42" &&
                backend.Transfer.PresentationMode ==
                    Sm3dl::Renderer::PicaPresentationMode::PictureInPicture,
            "the picture-in-picture presentation lost its mode");
    // SM3DL, 2026-11-06: with visual interpolation the executed sample is a
    // guest frame behind the latest captured transfer, so its completion id
    // never matched and the lower screen was never shown (1564 misses in
    // 1565 frames). The picture-in-picture shows the last executed one.
    auto newerTransfer = replacementTransfer;
    newerTransfer.CompletionId = replacementTransfer.CompletionId + 1U;
    Require(!scheduler.HasSnapshot(newerTransfer, 7U) &&
                scheduler.LatestSnapshotCompletion(newerTransfer, 7U) ==
                    std::optional<uint64_t>{replacementTransfer.CompletionId} &&
                !scheduler.LatestSnapshotCompletion(newerTransfer, 8U).has_value(),
            "the last executed snapshot of an output was not found");

    // A backend that prepares receives the draws it selects after the sequence
    // is published and before it executes; each draw is still submitted once,
    // in native order. Native-memory execution never prepares.
    auto opaquePlan = plan;
    opaquePlan.SubmissionId = 61U;
    opaquePlan.Composition.Layer =
        Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld;
    auto transparentPlan = plan;
    transparentPlan.SubmissionId = 62U;
    auto preparedTop = topTransfer;
    preparedTop.CompletionId = 63U;
    preparedTop.AfterDrawSubmissionId = transparentPlan.SubmissionId;
    const auto executePrepared =
        [&](RecordingBackend& target,
            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind kind,
            bool present, uint64_t& preparedDraws) {
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler preparing;
            preparing.Capture(opaquePlan);
            preparing.Capture(transparentPlan);
            preparing.Capture(preparedTop);
            const auto frame = preparing.FinishFrame(preparedTop);
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sample;
            Require(frame.has_value() &&
                        Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*frame, sample),
                    "preparation fixture has no visual sample");
            preparing.BeginPresentation(300U);
            Require(preparing.Execute(target, sample, 7U, kind, present, &error),
                    error);
            preparedDraws = preparing.Stats().PreparedDraws;
        };
    RecordingBackend preparingBackend;
    preparingBackend.PreparedLayer =
        Sm3dl::Renderer::PicaCompositionLayer::OpaqueWorld;
    uint64_t preparedDraws = 0U;
    executePrepared(preparingBackend,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, preparedDraws);
    Require(preparingBackend.Operations ==
                    std::vector<std::string>{"composition:1:2", "prepare:61",
                                             "draw:61", "draw:62", "transfer:63",
                                             "present:63"} &&
                preparedDraws == 1U,
            "presentation preparation was not selected, ordered or counted");
    // The alpha-tested caster runs its native alpha test in the map, so its
    // preparation carries the fragment uniforms and textures.
    Require(preparingBackend.PreparedVertexUniformBytes != 0U &&
                preparingBackend.PreparedFragmentUniformBytes ==
                    Fast::Sm3dl::kPicaPackedFragmentUniformSize &&
                preparingBackend.PreparedTextureCount == plan.Textures.size() &&
                preparingBackend.PreparedAlphaTestEnabled,
            "an alpha-tested prepared draw lost its fragment state or alpha test");
    opaquePlan.FragmentShader.Uniforms.FragmentControl[1] = 0x7F60U;
    RecordingBackend opaqueBackend;
    opaqueBackend.PreparedLayer =
        Sm3dl::Renderer::PicaCompositionLayer::OpaqueWorld;
    executePrepared(opaqueBackend,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, preparedDraws);
    Require(preparedDraws == 1U &&
                opaqueBackend.PreparedVertexUniformBytes != 0U &&
                opaqueBackend.PreparedFragmentUniformBytes == Fast::Sm3dl::kPicaPackedFragmentUniformSize &&
                opaqueBackend.PreparedTextureCount == plan.Textures.size() &&
                !opaqueBackend.PreparedAlphaTestEnabled,
            "an opaque prepared draw lost source-classification fragment state");
    // A backend reading native overlay alpha during preparation receives the
    // fragment state of draws without an alpha test too.
    RecordingBackend overlayBackend;
    overlayBackend.PreparedLayer =
        Sm3dl::Renderer::PicaCompositionLayer::OpaqueWorld;
    overlayBackend.PreparationNeedsFragmentState = true;
    executePrepared(overlayBackend,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, preparedDraws);
    Require(preparedDraws == 1U &&
                overlayBackend.PreparedFragmentUniformBytes ==
                    Fast::Sm3dl::kPicaPackedFragmentUniformSize &&
                overlayBackend.PreparedTextureCount == plan.Textures.size() &&
                !overlayBackend.PreparedAlphaTestEnabled,
            "a prepared draw lost the fragment state its backend asked for");
    Require(opaqueBackend.PreparedRoomShadows == roomShadows && opaqueBackend.DrawRoomShadows == roomShadows,
            "presentation preparation or submission lost room shell publication");
    RecordingBackend nativeMemoryBackend;
    nativeMemoryBackend.PreparedLayer =
        Sm3dl::Renderer::PicaCompositionLayer::OpaqueWorld;
    executePrepared(nativeMemoryBackend,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::NativeFrame,
                    false, preparedDraws);
    Require(preparedDraws == 0U &&
                std::none_of(nativeMemoryBackend.Operations.begin(),
                             nativeMemoryBackend.Operations.end(),
                             [](const std::string& operation) {
                                 return operation.starts_with("prepare:");
                             }),
            "native-memory execution prepared a draw");

    Sm3dlNativeGame::Sm3dlPicaPresentationScheduler dependencyScheduler;
    auto copy = topTransfer;
    copy.CompletionId = 51U;
    copy.Transfer = {0x1F2447C0U, 0x1F3E3300U, 0x3C0U, 0x4003C0U, 12U, 768000U};
    dependencyScheduler.Capture(copy);
    Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample dependencySample;
    Require(dependencyScheduler.ViewDependencyWork(dependencySample) &&
                dependencySample.Draws.empty() &&
                dependencySample.DisplayTransfers.size() == 1,
            "transfer-only GPU dependency was lost while awaiting scanout");
    dependencyScheduler.BeginPresentation(1U);
    backend.Operations.clear();
    Require(dependencyScheduler.Execute(backend, dependencySample, 7U,
                Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush, false, &error), error);
    Require(backend.Operations == std::vector<std::string>{"composition:1:0", "transfer:51"} &&
                backend.Transfer.TextureCopyBytes == 768000U && backend.Transfer.InputWidth == 960U &&
                backend.Transfer.InputHeight == 0U && backend.Transfer.OutputWidth == 960U &&
                backend.Transfer.OutputHeight == 64U && !backend.Transfer.Present,
            "dependency flush invented a scanout or changed raw width/gap fields");
    Require(!dependencyScheduler.ViewDependencyWork(dependencySample),
            "dependency executed twice");
    // A native copy may unblock the guest in the middle of a frame. Its source
    // must still participate in interpolation, without another guest write.
    Sm3dlNativeGame::Sm3dlPicaPresentationScheduler splitScheduler;
    RecordingBackend splitBackend;
    splitScheduler.BeginPresentation(200U);
    splitScheduler.Capture(firstPlan);
    copy.AfterDrawSubmissionId = firstPlan.SubmissionId;
    splitScheduler.Capture(copy);
    Require(splitScheduler.ViewDependencyWork(dependencySample), "missing native prefix");
    Require(splitScheduler.Execute(splitBackend, dependencySample, 1U,
                Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush,
                false, &error), error);
    Require(splitBackend.GuestCopyCompletions == 1U &&
                !splitScheduler.HasPendingRawCopyCompletion(),
            "native dependency did not discharge its single guest completion");
    auto resumedSchedulerState = splitScheduler.CaptureState();
    Require(splitScheduler.RestoreState(std::move(resumedSchedulerState)) &&
                !splitScheduler.HasPendingRawCopyCompletion(),
            "restoring a completed prefix manufactured another guest write");
    splitScheduler.BeginPresentation(200U);
    splitScheduler.Capture(secondPlan);
    auto completedTransfer = topTransfer;
    completedTransfer.CompletionId = 52U;
    splitScheduler.Capture(completedTransfer);
    auto completeFrame = splitScheduler.FinishFrame(completedTransfer);
    Require(completeFrame && completeFrame->Draws.size() == 2U &&
                completeFrame->Draws.front().SubmissionId == firstPlan.SubmissionId &&
                completeFrame->Draws.back().SubmissionId == secondPlan.SubmissionId,
            "dependency execution consumed the interpolation source");
    Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample nativeRemainder;
    Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                *completeFrame, nativeRemainder, true) &&
                nativeRemainder.Draws.size() == 1U &&
                nativeRemainder.Draws.front().BasePlan->SubmissionId == secondPlan.SubmissionId,
            "native continuation would redraw an already executed prefix");
    Require(splitScheduler.Execute(splitBackend, nativeRemainder, 1U,
                Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::NativeFrame,
                false, &error), error);
    Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample fullSample;
    Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*completeFrame, fullSample),
            "complete visual sample missing");
    Require(splitScheduler.Execute(splitBackend, fullSample, 2U,
                Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::InterpolatedFrame,
                true, &error), error);
    Require(splitBackend.GuestCopyCompletions == 1U &&
                splitScheduler.Stats().DuplicateDrawAttempts == 0U,
            "visual replay duplicated native execution side effects");

    // Deferred GPU-resident raw copy completion (skipNativeReplay / deko3d):
    // discharging PPF without a synchronous DependencyFlush must clear
    // HasPendingRawCopyCompletion() while leaving DependencyExecutedThroughDraw
    // unset so the complete frame (draws before copy + copy + draws after copy)
    // executes once in the presentation namespace.
    Sm3dlNativeGame::Sm3dlPicaPresentationScheduler deferredScheduler;
    RecordingBackend deferredBackend;
    deferredScheduler.BeginPresentation(201U);
    deferredScheduler.Capture(firstPlan);
    auto deferredCopy = copy;
    deferredCopy.CompletionId = 61U;
    deferredCopy.OutputPhysicalAddress = 0x1F3E3300U;
    deferredCopy.AfterDrawSubmissionId = firstPlan.SubmissionId;
    deferredCopy.SignalInterrupt = true;
    deferredScheduler.Capture(deferredCopy);
    Require(deferredScheduler.HasPendingRawCopyCompletion() &&
                deferredScheduler.ViewDependencyWork(dependencySample) &&
                dependencySample.DisplayTransfers.size() == 1U,
            "deferred raw copy should surface pending dependency work");
    deferredScheduler.CompleteDeferredDependencyWork();
    Require(!deferredScheduler.HasPendingRawCopyCompletion() &&
                !deferredScheduler.ViewDependencyWork(dependencySample),
            "CompleteDeferredDependencyWork must discharge PPF obligation");
    deferredScheduler.Capture(secondPlan);
    auto deferredTop = topTransfer;
    deferredTop.CompletionId = 62U;
    deferredScheduler.Capture(deferredTop);
    auto deferredFrame = deferredScheduler.FinishFrame(deferredTop);
    Require(deferredFrame &&
                !deferredFrame->DependencyExecutedThroughDraw.has_value() &&
                deferredFrame->DependencyExecutedTransfers == 0U &&
                deferredFrame->Draws.size() == 2U,
            "CompleteDeferredDependencyWork must not mark prefix executed on GPU");
    Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample deferredPresentation;
    Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                *deferredFrame, deferredPresentation, true) &&
                deferredPresentation.Draws.size() == 2U &&
                deferredPresentation.DisplayTransfers.size() == 2U,
            "presentation view with skipCompletedDependencies must keep full frame");
    Require(deferredScheduler.Execute(deferredBackend, deferredPresentation, 2U,
                Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                true, &error), error);
    Require(deferredBackend.GuestCopyCompletions == 0U &&
                deferredScheduler.HasSnapshot(deferredCopy, 2U) &&
                deferredScheduler.Stats().DuplicateDrawAttempts == 0U,
            "single-pass presentation must capture raw copy in ns 2 without duplicate PPF");

    // Lazy CPU readback after CompleteDeferredDependencyWork:
    // ViewUnexecutedRawCopyWork executes only the unexecuted prefix through the
    // requested raw copy (with no duplicate PPF), and Present skips that prefix
    // without executing any draw twice.
    {
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler lazyScheduler;
        RecordingBackend lazyBackend;
        lazyScheduler.BeginPresentation(202U);
        lazyScheduler.Capture(firstPlan);
        auto lazyCopy = copy;
        lazyCopy.CompletionId = 63U;
        lazyCopy.AfterDrawSubmissionId = firstPlan.SubmissionId;
        lazyCopy.SignalInterrupt = true;
        lazyScheduler.Capture(lazyCopy);
        lazyScheduler.CompleteDeferredDependencyWork();
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample lazyDep;
        Require(lazyScheduler.ViewUnexecutedRawCopyWork(63U, lazyDep) &&
                    lazyDep.Draws.size() == 1U &&
                    lazyDep.DisplayTransfers.size() == 1U &&
                    !lazyDep.DisplayTransfers[0].SignalInterrupt,
                "ViewUnexecutedRawCopyWork exposes deferred raw copy prefix for lazy readback");
        Require(lazyScheduler.Execute(lazyBackend, lazyDep, 2U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush,
                    false, &error), error);
        Require(!lazyScheduler.ViewUnexecutedRawCopyWork(63U, lazyDep) &&
                    lazyBackend.GuestCopyCompletions == 0U &&
                    lazyScheduler.HasSnapshot(lazyCopy, 2U),
                "lazy dependency flush captures raw copy once without duplicate PPF");
        lazyScheduler.Capture(secondPlan);
        auto lazyTop = topTransfer;
        lazyTop.CompletionId = 64U;
        lazyScheduler.Capture(lazyTop);
        auto lazyFrame = lazyScheduler.FinishFrame(lazyTop);
        Require(lazyFrame &&
                    lazyFrame->DependencyExecutedThroughDraw == firstPlan.SubmissionId &&
                    lazyFrame->DependencyExecutedTransfers == 1U &&
                    lazyFrame->DependencyExecutedNamespace == 2U &&
                    lazyFrame->HasDependencyPrefixInNamespace(2U) &&
                    !lazyFrame->HasDependencyPrefixInNamespace(1U),
                "FinishFrame records lazy dependency flush boundary and namespace");
        // Reproducing the exact Deko3D House-of-Gales crash guard: without
        // skipping the lazily flushed ns 2 prefix, Execute rejects the duplicate.
        {
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample unskippedPresent;
            std::string dupErr;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*lazyFrame, unskippedPresent, false) &&
                        !lazyScheduler.Execute(lazyBackend, unskippedPresent, 2U,
                            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                            true, &dupErr) &&
                        dupErr.find("more than once in one presentation") != std::string::npos,
                    "unskipped replay after lazy ns 2 flush must be caught by duplicate guard");
        }
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample lazyPresent;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                    *lazyFrame, lazyPresent, lazyFrame->HasDependencyPrefixInNamespace(2U)) &&
                    lazyPresent.Draws.size() == 1U &&
                    lazyPresent.Draws[0].BasePlan->SubmissionId == secondPlan.SubmissionId &&
                    lazyPresent.DisplayTransfers.size() == 1U,
                "Present after lazy readback executes only the suffix draws");
        Require(lazyScheduler.Execute(lazyBackend, lazyPresent, 2U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, &error), error);
        Require(lazyScheduler.Stats().DuplicateDrawAttempts == 1U,
                "Present after lazy readback with HasDependencyPrefixInNamespace executes cleanly");
    }
    {
        // Superseded frame in the same presentation: superseded frame has raw
        // copy #1 lazily flushed into ns 2 plus an uncaptured raw copy #2,
        // followed by a newer completed frame. Both superseded raw-copy catch-up
        // and completed frame presentation must skip already-flushed prefixes.
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler supScheduler;
        RecordingBackend supBackend;
        supScheduler.BeginPresentation(203U);
        auto d1 = firstPlan;
        d1.SubmissionId = 21U;
        d1.State.Framebuffer.ColorPhysicalAddress = 0x18000000U;
        auto d2 = d1;
        d2.SubmissionId = 22U;
        auto d3 = d1;
        d3.SubmissionId = 23U;
        auto c1 = copy;
        c1.CompletionId = 65U;
        c1.InputPhysicalAddress = 0x18000000U;
        c1.OutputPhysicalAddress = 0x1F3E3300U;
        c1.AfterDrawSubmissionId = d1.SubmissionId;
        c1.SignalInterrupt = true;
        auto c2 = c1;
        c2.CompletionId = 66U;
        c2.OutputPhysicalAddress = 0x1F3E4300U;
        c2.AfterDrawSubmissionId = d2.SubmissionId;
        auto supTop = topTransfer;
        supTop.CompletionId = 67U;
        supTop.InputPhysicalAddress = 0x18000000U;
        supTop.AfterDrawSubmissionId = d2.SubmissionId;
        auto curTop = topTransfer;
        curTop.CompletionId = 68U;
        curTop.InputPhysicalAddress = 0x18000000U;
        curTop.AfterDrawSubmissionId = d3.SubmissionId;

        supScheduler.Capture(d1);
        supScheduler.Capture(c1);
        supScheduler.CompleteDeferredDependencyWork();
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample lazyDep;
        Require(supScheduler.ViewUnexecutedRawCopyWork(c1.CompletionId, lazyDep) &&
                    supScheduler.Execute(supBackend, lazyDep, 2U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush,
                        false, &error),
                "superseded lazy copy #1 flush into ns 2 failed");
        supScheduler.Capture(d2);
        supScheduler.Capture(c2);
        supScheduler.CompleteDeferredDependencyWork();
        supScheduler.Capture(supTop);
        supScheduler.Capture(d3);
        supScheduler.Capture(curTop);

        const std::array<uint32_t, 1> outputs{topTransfer.OutputPhysicalAddress};
        auto frames = supScheduler.FinishFrames(curTop, outputs);
        Require(frames.size() == 2U &&
                    frames[0].HasDependencyPrefixInNamespace(2U) &&
                    !supScheduler.HasSnapshot(c2, 2U),
                "FinishFrames must preserve ns 2 dependency prefix on superseded frame");
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample supSample;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                    frames[0], supSample, frames[0].HasDependencyPrefixInNamespace(2U)) &&
                    supSample.Draws.size() == 1U &&
                    supSample.Draws[0].BasePlan->SubmissionId == d2.SubmissionId,
                "superseded frame view must skip lazily flushed prefix in ns 2");
        Require(supScheduler.Execute(supBackend, supSample, 2U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    false, &error) &&
                    supScheduler.HasSnapshot(c2, 2U),
                "superseded frame suffix must execute cleanly and capture raw copy #2");
        supScheduler.ClearExecutedDraws(2U);
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample curSample;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                    frames[1], curSample, frames[1].HasDependencyPrefixInNamespace(2U)) &&
                    curSample.Draws.size() == 1U &&
                    curSample.Draws[0].BasePlan->SubmissionId == d3.SubmissionId,
                "completed frame after superseded catch-up must keep its own draws");
        Require(supScheduler.Execute(supBackend, curSample, 2U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, &error) &&
                    supScheduler.Stats().DuplicateDrawAttempts == 0U,
                "completed frame presentation after superseded lazy flush must not duplicate draws");
    }
    {
        // Multiple lazy raw-copy readbacks in one frame during one presentation,
        // plus cross-presentation verification that subsequent frames clear the
        // dependency flush namespace cleanly.
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler multiScheduler;
        RecordingBackend multiBackend;
        multiScheduler.BeginPresentation(204U);
        auto d1 = firstPlan;
        d1.SubmissionId = 31U;
        auto d2 = secondPlan;
        d2.SubmissionId = 32U;
        auto d3 = secondPlan;
        d3.SubmissionId = 33U;
        auto c1 = copy;
        c1.CompletionId = 69U;
        c1.AfterDrawSubmissionId = d1.SubmissionId;
        c1.SignalInterrupt = true;
        auto c2 = copy;
        c2.CompletionId = 70U;
        c2.OutputPhysicalAddress = 0x1F3E5300U;
        c2.AfterDrawSubmissionId = d2.SubmissionId;
        c2.SignalInterrupt = true;
        multiScheduler.Capture(d1);
        multiScheduler.Capture(c1);
        multiScheduler.CompleteDeferredDependencyWork();
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample dep1;
        Require(multiScheduler.ViewUnexecutedRawCopyWork(c1.CompletionId, dep1) &&
                    dep1.Draws.size() == 1U &&
                    multiScheduler.Execute(multiBackend, dep1, 2U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush,
                        false, &error),
                "first lazy raw copy in multi-copy frame failed");
        multiScheduler.Capture(d2);
        multiScheduler.Capture(c2);
        multiScheduler.CompleteDeferredDependencyWork();
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample dep2;
        Require(multiScheduler.ViewUnexecutedRawCopyWork(c2.CompletionId, dep2) &&
                    dep2.Draws.size() == 1U &&
                    dep2.Draws[0].BasePlan->SubmissionId == d2.SubmissionId &&
                    multiScheduler.Execute(multiBackend, dep2, 2U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush,
                        false, &error),
                "second lazy raw copy in multi-copy frame must execute only intermediate draws");
        multiScheduler.Capture(d3);
        auto top1 = topTransfer;
        top1.CompletionId = 71U;
        top1.AfterDrawSubmissionId = d3.SubmissionId;
        multiScheduler.Capture(top1);
        auto frame1 = multiScheduler.FinishFrame(top1);
        Require(frame1 &&
                    frame1->DependencyExecutedThroughDraw == d2.SubmissionId &&
                    frame1->DependencyExecutedTransfers == 2U &&
                    frame1->HasDependencyPrefixInNamespace(2U),
                "multi-copy frame records final lazy boundary and namespace");
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sample1;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(
                    *frame1, sample1, frame1->HasDependencyPrefixInNamespace(2U)) &&
                    sample1.Draws.size() == 1U &&
                    sample1.Draws[0].BasePlan->SubmissionId == d3.SubmissionId &&
                    multiScheduler.Execute(multiBackend, sample1, 2U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                "multi-copy frame suffix must present cleanly with zero duplicate draws");

        // Later presentation: a fresh frame without a raw-copy flush must have
        // no dependency prefix in ns 2, and a deferred write firing in this
        // later presentation must track ns 2 cleanly for its own frame only.
        // Also verify ViewUnexecutedDisplayTransferWork exposes plain LCD
        // transfers for on-demand CPU readback without discharging later raw
        // copy producers or corrupting presentation replay.
        {
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler plainScheduler;
            RecordingBackend plainBackend;
            plainScheduler.BeginPresentation(204U);
            auto pd1 = firstPlan;
            pd1.SubmissionId = 41U;
            auto pd2 = firstPlan;
            pd2.SubmissionId = 42U;
            auto plainLcd = topTransfer;
            plainLcd.CompletionId = 80U;
            plainLcd.AfterDrawSubmissionId = pd1.SubmissionId;
            plainLcd.SignalInterrupt = false;
            auto laterRaw = copy;
            laterRaw.CompletionId = 81U;
            laterRaw.AfterDrawSubmissionId = pd2.SubmissionId;
            laterRaw.SignalInterrupt = true;
            plainScheduler.Capture(pd1);
            plainScheduler.Capture(plainLcd);
            plainScheduler.Capture(pd2);
            plainScheduler.Capture(laterRaw);
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample plainSample;
            Require(!plainScheduler.ViewUnexecutedRawCopyWork(plainLcd.CompletionId, plainSample),
                    "ViewUnexecutedRawCopyWork must not match plain LCD transfers");
            Require(plainScheduler.ViewUnexecutedDisplayTransferWork(plainLcd.CompletionId, plainSample) &&
                        plainSample.Draws.size() == 1U &&
                        plainSample.Draws[0].BasePlan->SubmissionId == pd1.SubmissionId &&
                        plainSample.DisplayTransfers.size() == 1U &&
                        plainSample.DisplayTransfers[0].CompletionId == plainLcd.CompletionId,
                    "ViewUnexecutedDisplayTransferWork must expose plain LCD transfer prefix");
            Require(plainScheduler.Execute(plainBackend, plainSample, 1U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush,
                        false, &error),
                    "plain LCD lazy DependencyFlush execution failed");
            Require(plainScheduler.ViewUnexecutedRawCopyWork(laterRaw.CompletionId, plainSample) &&
                        plainSample.Draws.size() == 2U,
                    "plain LCD DependencyFlush with zero raw copies must not discharge later raw copy producers");
        }
        multiScheduler.BeginPresentation(205U);
        auto d4 = firstPlan;
        d4.SubmissionId = 34U;
        auto top2 = topTransfer;
        top2.CompletionId = 72U;
        top2.AfterDrawSubmissionId = d4.SubmissionId;
        multiScheduler.Capture(d4);
        multiScheduler.Capture(top2);
        auto frame2 = multiScheduler.FinishFrame(top2);
        Require(frame2 &&
                    !frame2->DependencyExecutedThroughDraw.has_value() &&
                    frame2->DependencyExecutedNamespace == 0U &&
                    !frame2->HasDependencyPrefixInNamespace(2U),
                "subsequent presentation frame without raw copy must clear dependency namespace");
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sample2;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*frame2, sample2, false) &&
                    sample2.Draws.size() == 1U &&
                    multiScheduler.Execute(multiBackend, sample2, 2U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error) &&
                    multiScheduler.Stats().DuplicateDrawAttempts == 0U,
                "later presentation clean frame must execute normally with zero duplicates");
    }
    {
        // The guest ran one frame ahead and issued a raw copy in that next
        // frame: its dependency flush executed both frames' work up to the
        // copy before the host closed the selected frame. Closing it splits the
        // next frame off together with the copy, and neither part may execute
        // the flushed prefix again (mid-frame copy split under Original30).
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler aheadScheduler;
        RecordingBackend aheadBackend;
        aheadScheduler.BeginPresentation(300U);
        auto selectedWorld = firstPlan;
        selectedWorld.SubmissionId = 61U;
        selectedWorld.State.Framebuffer.ColorPhysicalAddress = 0x18000000U;
        auto nextWorld = selectedWorld;
        nextWorld.SubmissionId = 62U;
        auto nextEffect = selectedWorld;
        nextEffect.SubmissionId = 63U;
        auto selectedTop = topTransfer;
        selectedTop.CompletionId = 71U;
        selectedTop.AfterDrawSubmissionId = selectedWorld.SubmissionId;
        auto nextCopy = copy;
        nextCopy.CompletionId = 72U;
        nextCopy.InputPhysicalAddress = 0x18000000U;
        nextCopy.AfterDrawSubmissionId = nextWorld.SubmissionId;
        auto nextTop = topTransfer;
        nextTop.CompletionId = 73U;
        nextTop.AfterDrawSubmissionId = nextEffect.SubmissionId;
        aheadScheduler.Capture(selectedWorld);
        aheadScheduler.Capture(selectedTop);
        aheadScheduler.Capture(nextWorld);
        aheadScheduler.Capture(nextCopy);
        Require(aheadScheduler.ViewDependencyWork(dependencySample) &&
                    dependencySample.Draws.size() == 2U,
                "the copy's dependency did not cover both frames' draws");
        Require(aheadScheduler.Execute(aheadBackend, dependencySample, 1U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush,
                    false, &error), error);
        aheadScheduler.Capture(nextEffect);
        aheadScheduler.Capture(nextTop);
        const std::array<uint32_t, 1> outputs{topTransfer.OutputPhysicalAddress};
        auto frames = aheadScheduler.FinishFrames(selectedTop, outputs);
        Require(frames.size() == 1U && frames[0].Draws.size() == 1U &&
                    frames[0].Draws[0].SubmissionId == selectedWorld.SubmissionId,
                "the selected frame did not keep only its own draw");
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample remainder;
        (void)Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(frames[0], remainder, true);
        Require(remainder.Draws.empty() && remainder.DisplayTransfers.empty(),
                "the selected frame would redraw work its next frame's copy flushed");
        Require(aheadScheduler.Execute(aheadBackend, remainder, 1U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::NativeFrame,
                    false, &error), error);
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample whole;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(frames[0], whole) &&
                    whole.Draws.size() == 1U && whole.DisplayTransfers.size() == 1U,
                "the presented frame lost its flushed work");
        frames = aheadScheduler.FinishFrames(nextTop, outputs);
        Require(frames.size() == 1U && frames[0].Draws.size() == 2U,
                "the next frame did not keep the work split off with its copy");
        (void)Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(frames[0], remainder, true);
        Require(remainder.Draws.size() == 1U &&
                    remainder.Draws[0].BasePlan->SubmissionId == nextEffect.SubmissionId &&
                    remainder.DisplayTransfers.size() == 1U &&
                    remainder.DisplayTransfers[0].CompletionId == nextTop.CompletionId,
                "the next frame would redraw its flushed prefix or lose its suffix");
        Require(aheadScheduler.Execute(aheadBackend, remainder, 1U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::NativeFrame,
                    false, &error), error);
        Require(aheadScheduler.Stats().DuplicateDrawAttempts == 0U &&
                    aheadBackend.GuestCopyCompletions == 1U,
                "split frames executed native work twice");
    }
    {
        // Out-of-order draws, non-adjacent duplicates, cross-Execute duplicates,
        // and clean rollback when a duplicate sample is rejected.
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler dupScheduler;
        RecordingBackend dupBackend;
        dupScheduler.BeginPresentation(400U);
        auto p10 = firstPlan; p10.SubmissionId = 10U;
        auto p20 = firstPlan; p20.SubmissionId = 20U;
        auto p30 = firstPlan; p30.SubmissionId = 30U;
        auto p15 = firstPlan; p15.SubmissionId = 15U;
        auto p25 = firstPlan; p25.SubmissionId = 25U;

        auto makeSample = [](std::initializer_list<const Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan*> plans) {
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s;
            for (const auto* p : plans) {
                Sm3dlNativeGame::Sm3dlPicaVisualDrawView dv;
                dv.BasePlan = p;
                s.Draws.push_back(dv);
            }
            return s;
        };

        // Non-adjacent duplicate within one sample must fail without polluting state.
        const auto badWithin = makeSample({&p30, &p10, &p20, &p30});
        Require(!dupScheduler.Execute(
                    dupBackend, badWithin, 1U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    false, &error) &&
                    dupScheduler.Stats().DuplicateDrawAttempts == 1U,
                "non-adjacent duplicate draw inside one sample was not rejected");

        // Valid out-of-order sample {30, 10} succeeds because badWithin rolled back.
        const auto validOutOrder = makeSample({&p30, &p10});
        Require(dupScheduler.Execute(
                    dupBackend, validOutOrder, 1U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    false, &error),
                error);

        // Interleaved valid sample {15, 25} merges cleanly into {10, 15, 25, 30}.
        const auto validInterleaved = makeSample({&p15, &p25});
        Require(dupScheduler.Execute(
                    dupBackend, validInterleaved, 1U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    false, &error),
                error);

        // Cross-Execute duplicate {20, 15} rejects and leaves 20 unrecorded.
        const auto badCross = makeSample({&p20, &p15});
        Require(!dupScheduler.Execute(
                    dupBackend, badCross, 1U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    false, &error) &&
                    dupScheduler.Stats().DuplicateDrawAttempts == 2U,
                "cross-Execute duplicate draw was not rejected");

        // Because badCross rolled back 20, {20} now succeeds in namespace 1 and
        // {10, 15, 20, 25, 30} also succeeds in distinct namespace 2.
        const auto just20 = makeSample({&p20});
        Require(dupScheduler.Execute(
                    dupBackend, just20, 1U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    false, &error),
                error);
        const auto allFive = makeSample({&p10, &p15, &p20, &p25, &p30});
        Require(dupScheduler.Execute(
                    dupBackend, allFive, 2U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    false, &error),
                error);
        dupScheduler.BeginPresentation(401U);
        Require(dupScheduler.Execute(
                    dupBackend, allFive, 1U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    false, &error),
                error);
    }
    // Zero-copy packed vertex uniforms (FlipViewport match vs fallback) and
    // LightingRevision-cached fragment packing must emit identical bytes.
    {
        struct CaptureBytesBackend final : Sm3dl::Renderer::PicaRenderBackend {
            std::vector<uint8_t> Vertex;
            std::vector<uint8_t> Fragment;
            const uint8_t* VertexPtr = nullptr;
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView& draw,
                                std::string*) override {
                VertexPtr = draw.VertexUniformBytes.data();
                Vertex.assign(draw.VertexUniformBytes.begin(),
                              draw.VertexUniformBytes.end());
                Fragment.assign(draw.FragmentUniformBytes.begin(),
                                draw.FragmentUniformBytes.end());
                return true;
            }
            bool ClearPicaRenderTarget(uint64_t, uint32_t,
                                       std::string*) override { return true; }
            bool SubmitPicaMemoryFill(
                const Sm3dl::Renderer::PicaMemoryFillView&,
                std::string*) override { return true; }
            bool SubmitPicaDisplayTransfer(
                const Sm3dl::Renderer::PicaDisplayTransferView&,
                std::string*) override { return true; }
        } cap;

        auto planA = firstPlan;
        planA.State.Framebuffer.Flipped = true;
        planA.VertexShader.Uniforms.BooleanMask = 0xA55AU;
        planA.VertexShader.Uniforms.Integers[2] = {7U, 8U, 9U, 10U};
        planA.VertexShader.Uniforms.Floats[37] = {1.25F, -2.5F, 3.75F, 4.0F};
        planA.VertexShader.Uniforms.FlipViewport = -1; // force PackVertexUniformsInto
        planA.FragmentShader.Uniforms.Lighting.Diffuse[1] = {0.2F, 0.4F, 0.6F, 0.8F};
        planA.FragmentShader.Uniforms.Lighting.GlobalAmbient = {0.1F, 0.2F, 0.3F, 1.0F};
        planA.FragmentShader.Uniforms.LightingRevision = 0U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, planA, &error), error);
        const auto refVertex = cap.Vertex;
        const auto refFragA = cap.Fragment;
        Require(cap.VertexPtr != reinterpret_cast<const uint8_t*>(&planA.VertexShader.Uniforms),
                "FlipViewport=-1 unexpectedly used zero-copy vertex span");

        // Matching FlipViewport + CanonicalizeNormquat + PaddingZero=0 uses zero-copy pointer and identical bytes.
        planA.VertexShader.Uniforms.FlipViewport = 1;
        planA.VertexShader.Uniforms.CanonicalizeNormquat = 1;
        planA.VertexShader.Uniforms.PaddingZero = 0U;
        planA.FragmentShader.Uniforms.LightingRevision = 9001U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, planA, &error), error);
        Require(cap.VertexPtr == reinterpret_cast<const uint8_t*>(&planA.VertexShader.Uniforms),
                "matching FlipViewport did not use zero-copy vertex span");
        Require(cap.Vertex == refVertex && cap.Fragment == refFragA,
                "zero-copy vertex or cached lighting fragment bytes differed from reference");

        // Mismatched Flipped falls back cleanly to scratch and updates FlipViewport word.
        planA.State.Framebuffer.Flipped = false;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, planA, &error), error);
        Require(cap.VertexPtr != reinterpret_cast<const uint8_t*>(&planA.VertexShader.Uniforms),
                "mismatched Flipped unexpectedly used zero-copy vertex span");
        int32_t packedFlip = -1;
        std::memcpy(&packedFlip,
                    cap.Vertex.data() + Fast::Sm3dl::kPicaPackedVertexFlipViewportOffset,
                    sizeof(packedFlip));
        Require(packedFlip == 0, "fallback packed vertex flip word was not updated to 0");

        // Second lighting revision replaces cached lighting bytes; uncached (0) also replaces.
        auto planB = planA;
        planB.FragmentShader.Uniforms.Lighting.Diffuse[1] = {0.9F, 0.8F, 0.7F, 0.6F};
        planB.FragmentShader.Uniforms.LightingRevision = 9002U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, planB, &error), error);
        const auto fragB = cap.Fragment;
        Require(fragB != refFragA, "distinct LightingRevision failed to update fragment lighting bytes");
        auto planC = planB;
        planC.FragmentShader.Uniforms.Lighting.GlobalAmbient = {0.5F, 0.5F, 0.5F, 1.0F};
        planC.FragmentShader.Uniforms.LightingRevision = 0U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, planC, &error), error);
        Require(cap.Fragment != fragB, "LightingRevision=0 failed to overwrite cached lighting bytes");
        // Returning to rev 9002 after rev 0 must reload planB's lighting bytes!
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, planB, &error), error);
        Require(cap.Fragment == fragB, "returning to rev 9002 after rev 0 produced stale lighting bytes");

        // ProgramRevision-cached fragment packing: hit, FragmentControl update on hit,
        // distinct revision, rev 0 fallback, and reload after rev 0.
        auto progA = planA;
        progA.FragmentShader.Uniforms.TevProgram.Stages[0] = {0x11111111U, 0x22222222U, 0x33333333U, 0x44444444U};
        progA.FragmentShader.Uniforms.LightingProgram.Control = {1U, 2U, 3U, 4U};
        progA.FragmentShader.Uniforms.FragmentControl = {0x10U, 0x20U, 0x30U, 0x40U};
        progA.FragmentShader.Uniforms.ProgramRevision = 0U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progA, &error), error);
        const auto refProgA = cap.Fragment;

        progA.FragmentShader.Uniforms.ProgramRevision = 7001U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progA, &error), error);
        Require(cap.Fragment == refProgA, "ProgramRevision initial load differed from reference");
        // Hit with same ProgramRevision and changed FragmentControl must update FragmentControl bytes.
        auto progACtrl = progA;
        progACtrl.FragmentShader.Uniforms.FragmentControl = {0xAAU, 0xBBU, 0xCCU, 0xDDU};
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progACtrl, &error), error);
        const auto hitProgACtrl = cap.Fragment;
        progACtrl.FragmentShader.Uniforms.ProgramRevision = 0U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progACtrl, &error), error);
        Require(hitProgACtrl == cap.Fragment,
                "ProgramRevision hit failed to update FragmentControl bytes");

        auto progB = progA;
        progB.FragmentShader.Uniforms.TevProgram.Stages[0] = {0x55555555U, 0x66666666U, 0x77777777U, 0x88888888U};
        progB.FragmentShader.Uniforms.LightingProgram.Control = {5U, 6U, 7U, 8U};
        progB.FragmentShader.Uniforms.ProgramRevision = 7002U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progB, &error), error);
        const auto fragProgB = cap.Fragment;
        Require(fragProgB != refProgA, "distinct ProgramRevision failed to update program bytes");
        auto progC = progB;
        progC.FragmentShader.Uniforms.TevProgram.Stages[1] = {0x99999999U, 0U, 0U, 0U};
        progC.FragmentShader.Uniforms.ProgramRevision = 0U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progC, &error), error);
        Require(cap.Fragment != fragProgB, "ProgramRevision=0 failed to overwrite cached program bytes");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progB, &error), error);
        Require(cap.Fragment == fragProgB, "returning to rev 7002 after rev 0 produced stale program bytes");

        // Same-slot eviction (slot 8 mod 16: 7000 -> 0 -> 7000 -> 7016 -> 7000)
        // and interleaved reuse across all 16 slots (7000..7015).
        auto progSlot0A = progA;
        progSlot0A.FragmentShader.Uniforms.ProgramRevision = 7000U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progSlot0A, &error), error);
        Require(cap.Fragment == refProgA, "slot rev 7000 differed from reference");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progC, &error), error);
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progSlot0A, &error), error);
        Require(cap.Fragment == refProgA, "returning to rev 7000 after rev 0 was stale");
        auto progSlot0B = progB;
        progSlot0B.FragmentShader.Uniforms.ProgramRevision = 7016U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progSlot0B, &error), error);
        Require(cap.Fragment == fragProgB, "same-slot eviction rev 7016 differed from reference");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, progSlot0A, &error), error);
        Require(cap.Fragment == refProgA, "reloading rev 7000 after rev 7016 eviction was stale");
        std::vector<Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan> sixteenPlans;
        std::vector<std::vector<uint8_t>> sixteenRefs;
        sixteenPlans.reserve(16U);
        sixteenRefs.reserve(16U);
        for (uint32_t s = 0U; s < 16U; ++s) {
            auto p = progA;
            p.FragmentShader.Uniforms.TevProgram.Stages[0] = {
                0x10000000U + s, 0x20000000U + s, 0x30000000U + s, 0x40000000U + s};
            p.FragmentShader.Uniforms.Lighting.Diffuse[0][0] =
                static_cast<float>(s + 1U) / 16.0F;
            p.FragmentShader.Uniforms.ProgramRevision = 0U;
            p.FragmentShader.Uniforms.LightingRevision = 0U;
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, p, &error), error);
            sixteenRefs.push_back(cap.Fragment);
            p.FragmentShader.Uniforms.ProgramRevision = 8000U + s;
            p.FragmentShader.Uniforms.LightingRevision = 9100U + s;
            sixteenPlans.push_back(std::move(p));
        }
        for (int round = 0; round < 3; ++round) {
            for (uint32_t s = 0U; s < 16U; ++s) {
                Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(
                            cap, sixteenPlans[s], &error),
                        error);
                Require(cap.Fragment == sixteenRefs[s],
                        "16-slot interleaved fragment packing differed from reference");
            }
        }
    }
    // TemporalVertexProgram caching by (ptr, InstanceId) and LightBinding
    // fast-path vs copy-invalidation must forward exact backend views.
    {
        struct CaptureMetaBackend final : Sm3dl::Renderer::PicaRenderBackend {
            std::string TemporalReg;
            std::string TemporalBody;
            uint64_t LightSource0Id = 0U;
            bool LightDefault = true;
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView& draw,
                                std::string*) override {
                TemporalReg = std::string(draw.TemporalVertexProgram.PreviousRegisterState);
                TemporalBody = std::string(draw.TemporalVertexProgram.PreviousMainBody);
                LightSource0Id = draw.LightBinding.Sources[0].SourceIdentity;
                LightDefault = draw.LightBinding.IsDefault();
                return true;
            }
            bool ClearPicaRenderTarget(uint64_t, uint32_t,
                                       std::string*) override { return true; }
            bool SubmitPicaMemoryFill(
                const Sm3dl::Renderer::PicaMemoryFillView&,
                std::string*) override { return true; }
            bool SubmitPicaDisplayTransfer(
                const Sm3dl::Renderer::PicaDisplayTransferView&,
                std::string*) override { return true; }
        } meta;

        auto tpA = std::make_shared<Sm3dlNativeGame::Sm3dlPicaTemporalVertexProgram>();
        tpA->PreviousRegisterState = "reg_A";
        tpA->PreviousMainBody = "body_A";
        auto tpB = std::make_shared<Sm3dlNativeGame::Sm3dlPicaTemporalVertexProgram>();
        tpB->PreviousRegisterState = "reg_B";
        tpB->PreviousMainBody = "body_B";
        Require(tpA->InstanceId != tpB->InstanceId && tpA->InstanceId != 0U,
                "distinct temporal programs must have distinct InstanceId");

        auto pA = firstPlan;
        pA.LightBinding = {};
        pA.VertexShader.TemporalProgram = tpA;
        pA.DeferredMetaValid.Value = true;
        pA.LightBindingFlags =
            Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan::kLightBindingDefaultFlag;
        const bool ok1 = Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(meta, pA, &error);
        Require(ok1, error);
        Require(meta.TemporalReg == "reg_A" && meta.TemporalBody == "body_A" &&
                    meta.LightDefault,
                "first TemporalProgram/default-light view mismatch");

        // Second submission with the same TemporalProgram hits the cache.
        const bool ok2 = Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(meta, pA, &error);
        Require(ok2, error);
        Require(meta.TemporalReg == "reg_A" && meta.TemporalBody == "body_A" &&
                    meta.LightDefault,
                "cached TemporalProgram view mismatch");

        // Copy + mutate LightBinding must clear HasKnownDefaultLightBinding and
        // forward the mutated custom light binding to the backend.
        auto pB = pA;
        Require(!pB.HasKnownDefaultLightBinding(),
                "plan copy should clear HasKnownDefaultLightBinding");
        pB.VertexShader.TemporalProgram = tpB;
        pB.LightBinding.Sources[0].Kind =
            Fast::Renderer3ds::PicaNativeLightSource::Type::Directional;
        pB.LightBinding.Sources[0].SourceIdentity = 777U;
        const bool ok3 = Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(meta, pB, &error);
        Require(ok3, error);
        Require(meta.TemporalReg == "reg_B" && meta.TemporalBody == "body_B" &&
                    !meta.LightDefault && meta.LightSource0Id == 777U,
                "updated TemporalProgram/custom-light view mismatch");

        // Clearing TemporalProgram resets draw.TemporalVertexProgram and returns
        // to default light binding.
        auto pNull = pA;
        pNull.VertexShader.TemporalProgram.reset();
        const bool ok4 = Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(meta, pNull, &error);
        Require(ok4, error);
        Require(meta.TemporalReg.empty() && meta.TemporalBody.empty() &&
                    meta.LightDefault,
                "null TemporalProgram/default-light reset mismatch");
    }
    // Depth-only prepass copies omit fragment uniforms, textures and lighting LUTs.
    {
        struct CaptureDepthOnlyBackend final : Sm3dl::Renderer::PicaRenderBackend {
            size_t FragmentUniformBytes = 999U;
            size_t TextureCount = 999U;
            size_t LutEntries = 999U;
            bool DepthOnly = false;
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView& draw,
                                std::string*) override {
                FragmentUniformBytes = draw.FragmentUniformBytes.size();
                TextureCount = draw.Textures.size();
                LutEntries = draw.LightingLut.PackedEntries.size();
                DepthOnly = draw.DepthOnly;
                return true;
            }
            bool ClearPicaRenderTarget(uint64_t, uint32_t,
                                       std::string*) override { return true; }
            bool SubmitPicaMemoryFill(
                const Sm3dl::Renderer::PicaMemoryFillView&,
                std::string*) override { return true; }
            bool SubmitPicaDisplayTransfer(
                const Sm3dl::Renderer::PicaDisplayTransferView&,
                std::string*) override { return true; }
        } depthOnlyCap;
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawOverrides depthOv;
        depthOv.DepthOnly = true;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(
                    depthOnlyCap, firstPlan, &error, 0U, &depthOv),
                error);
        Require(depthOnlyCap.DepthOnly && depthOnlyCap.FragmentUniformBytes == 0U &&
                    depthOnlyCap.TextureCount == 0U && depthOnlyCap.LutEntries == 0U,
                "plain depth-only prepass draw should omit fragment uniforms, textures and LUTs");
    }
    // Minimal draw-view backends (e.g. deko3d) skip Vulkan/GL-only metadata
    // while preserving shader sources/identities, uniforms, geometry, textures,
    // composition domain/layer, and clearing stale full-view fields on switch.
    {
        struct CaptureMinimalBackend final : Sm3dl::Renderer::PicaRenderBackend {
            bool Minimal = true;
            bool UsesMinimalPicaDrawView() const noexcept override { return Minimal; }
            std::string_view VsSource;
            std::string_view FsSource;
            uint64_t VsId = 0U;
            uint64_t FsId = 0U;
            size_t VsUboBytes = 0U;
            size_t FsUboBytes = 0U;
            uint64_t CanonicalPipelineId = 999U;
            size_t VertexArtifactsSize = 999U;
            bool FragmentLightingEnabled = true;
            bool DrawFragmentLightingEnabled = false;
            Sm3dl::Renderer::PicaCompositionDomain Domain =
                Sm3dl::Renderer::PicaCompositionDomain::Unknown;
            Sm3dl::Renderer::PicaCompositionLayer Layer =
                Sm3dl::Renderer::PicaCompositionLayer::Unknown;
            std::string TemporalReg;
            std::vector<uint8_t> FsUbo;
            uint64_t FsUboGeneration = 0U;
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView& draw,
                                std::string*) override {
                VsSource = draw.VertexShaderSource;
                FsSource = draw.FragmentShaderSource;
                VsId = draw.VertexShaderSourceIdentity.Id;
                FsId = draw.FragmentShaderSourceIdentity.Id;
                VsUboBytes = draw.VertexUniformBytes.size();
                FsUboBytes = draw.FragmentUniformBytes.size();
                FsUbo.assign(draw.FragmentUniformBytes.begin(),
                             draw.FragmentUniformBytes.end());
                FsUboGeneration = draw.FragmentUniformGeneration;
                CanonicalPipelineId = draw.CanonicalPipelineId;
                VertexArtifactsSize = draw.VertexArtifacts.size();
                FragmentLightingEnabled = draw.FragmentFeatures.FragmentLightingEnabled;
                DrawFragmentLightingEnabled = draw.FragmentLightingEnabled;
                Domain = draw.CompositionDomain;
                Layer = draw.Composition.Layer;
                TemporalReg = std::string(draw.TemporalVertexProgram.PreviousRegisterState);
                return true;
            }
            bool ClearPicaRenderTarget(uint64_t, uint32_t,
                                       std::string*) override { return true; }
            bool SubmitPicaMemoryFill(
                const Sm3dl::Renderer::PicaMemoryFillView&,
                std::string*) override { return true; }
            bool SubmitPicaDisplayTransfer(
                const Sm3dl::Renderer::PicaDisplayTransferView&,
                std::string*) override { return true; }
        } minCap;
        auto minPlan = firstPlan;
        minPlan.VertexShader.Source = "void main() {}";
        minPlan.FragmentShader.Source = "void main() {}";
        auto tpMin = std::make_shared<Sm3dlNativeGame::Sm3dlPicaTemporalVertexProgram>();
        tpMin->PreviousRegisterState = "min_tp_reg";
        minPlan.VertexShader.TemporalProgram = tpMin;
        minPlan.CanonicalIdentity.PipelineId = 0x12345678ULL;
        minPlan.FragmentFeatures.FragmentLightingEnabled = true;
        minCap.Minimal = false;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, minPlan, &error), error);
        Require(minCap.CanonicalPipelineId == 0x12345678ULL && minCap.FragmentLightingEnabled &&
                    minCap.TemporalReg == "min_tp_reg",
                "full draw view should populate canonical, fragment-feature and temporal metadata");
        minCap.Minimal = true;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, minPlan, &error), error);
        Require(!minCap.VsSource.empty() && !minCap.FsSource.empty() &&
                    minCap.VsUboBytes == Fast::Sm3dl::kPicaPackedVertexUniformSize &&
                    minCap.FsUboBytes == Fast::Sm3dl::kPicaPackedFragmentUniformSize &&
                    minCap.CanonicalPipelineId == 0U && minCap.VertexArtifactsSize == 0U &&
                    !minCap.FragmentLightingEnabled &&
                    minCap.DrawFragmentLightingEnabled &&
                    minCap.TemporalReg == "min_tp_reg" &&
                    minCap.Domain == Sm3dl::Renderer::PicaCompositionDomain::Scene &&
                    minCap.Layer == Sm3dl::Renderer::PicaCompositionLayer::TransparentWorld,
                "minimal draw view should preserve native+temporal fields and clear full-view metadata");

        // Fragment uniform slots mix ProgramRevision and LightingRevision so
        // alternating light setups on the same shader never overwrite each other.
        auto lightPlanA = minPlan;
        lightPlanA.FragmentShader.Uniforms.ProgramRevision = 42U;
        lightPlanA.FragmentShader.Uniforms.LightingRevision = 1001U;
        lightPlanA.FragmentShader.Uniforms.Lighting.GlobalAmbient = {0.25F, 0.5F, 0.75F, 1.0F};
        auto lightPlanB = minPlan;
        lightPlanB.FragmentShader.Uniforms.ProgramRevision = 42U;
        lightPlanB.FragmentShader.Uniforms.LightingRevision = 1002U;
        lightPlanB.FragmentShader.Uniforms.Lighting.GlobalAmbient = {0.75F, 0.25F, 0.125F, 1.0F};
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lightPlanA, &error), error);
        const auto bytesA = minCap.FsUbo;
        const uint64_t genA1 = minCap.FsUboGeneration;
        Require(genA1 != 0U, "fragment uniform generation should be non-zero");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lightPlanA, &error), error);
        Require(minCap.FsUboGeneration == genA1,
                "identical fragment uniform resubmission must reuse exact generation");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lightPlanB, &error), error);
        const auto bytesB = minCap.FsUbo;
        const uint64_t genB1 = minCap.FsUboGeneration;
        Require(bytesA != bytesB && genB1 != 0U && genB1 != genA1,
                "distinct lighting revisions must pack distinct uniforms and generations");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lightPlanA, &error), error);
        Require(minCap.FsUbo == bytesA && minCap.FsUboGeneration == genA1,
                "re-submitting lighting revision A must match exact bytes and generation");
        auto lightPlanAMod = lightPlanA;
        lightPlanAMod.FragmentShader.Uniforms.TevConstants[0][0] += 0.125F;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lightPlanAMod, &error), error);
        Require(minCap.FsUbo != bytesA && minCap.FsUboGeneration != genA1,
                "mutating dynamic TEV constants must advance fragment uniform generation");
        const uint64_t genAMod = minCap.FsUboGeneration;
        auto lightPlanAFog = lightPlanAMod;
        lightPlanAFog.FragmentShader.Uniforms.FogColor[0] += 0.25F;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lightPlanAFog, &error), error);
        Require(minCap.FsUboGeneration != genAMod,
                "mutating viewport/fog uniform fields must advance fragment uniform generation");
        auto lightPlanAZeroRev = lightPlanAFog;
        lightPlanAZeroRev.FragmentShader.Uniforms.LightingRevision = 0U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lightPlanAZeroRev, &error), error);
        const uint64_t genZeroRev1 = minCap.FsUboGeneration;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lightPlanAZeroRev, &error), error);
        Require(minCap.FsUboGeneration != genZeroRev1,
                "untracked zero revision must conservatively advance generation");
        auto lutPlan = lightPlanA;
        lutPlan.FragmentShader.Uniforms.FogLut.Mutable()[0] = {1.0F, 0.5F};
        lutPlan.FragmentShader.Uniforms.ProcTexProgram.Lut.Mutable()[0] = {1U, 2U, 3U, 4U};
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lutPlan, &error), error);
        const uint64_t genLut1 = minCap.FsUboGeneration;
        Require(genLut1 != genA1, "non-zero Fog/ProcTex LUTs must advance generation");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lutPlan, &error), error);
        Require(minCap.FsUboGeneration == genLut1, "unchanged non-zero LUTs must reuse generation");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lightPlanA, &error), error);
        const uint64_t genZeroAgain = minCap.FsUboGeneration;
        Require(genZeroAgain != genLut1 && minCap.FsUbo == bytesA,
                "resetting LUTs back to zero must clear bytes and advance generation");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lightPlanA, &error), error);
        Require(minCap.FsUboGeneration == genZeroAgain,
                "repeated zero LUTs must reuse generation without clearing");

        // Distance fog strength slider (0%..100%): scales Fog LUT factor toward 1.0
        // (and slope toward 0.0) without changing shader keys or leaving stale UBO bytes.
        {
            auto fogPlan = lightPlanA;
            fogPlan.FragmentShader.Uniforms.FogLut.Mutable()[0] = {0.20F, -0.40F};
            fogPlan.FragmentShader.Uniforms.FogLut.Mutable()[1] = {0.60F, 0.20F};
            const auto readFogEntry = [&](size_t idx) {
                std::array<float, 2> out{};
                const size_t off = Fast::Sm3dl::kPicaPackedFragmentFogLutOffset + idx * 8U;
                std::memcpy(out.data(), minCap.FsUbo.data() + off, sizeof(out));
                return out;
            };
            Sm3dlNativeGame::SetPicaDistanceFogStrengthPercent(100U);
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, fogPlan, &error), error);
            const uint64_t genFog100 = minCap.FsUboGeneration;
            const auto e0_100 = readFogEntry(0U);
            const auto e1_100 = readFogEntry(1U);
            Require(std::fabs(e0_100[0] - 0.20F) < 1e-5F && std::fabs(e0_100[1] - (-0.40F)) < 1e-5F &&
                        std::fabs(e1_100[0] - 0.60F) < 1e-5F && std::fabs(e1_100[1] - 0.20F) < 1e-5F,
                    "100% distance fog must preserve original Fog LUT entries");

            Sm3dlNativeGame::SetPicaDistanceFogStrengthPercent(50U);
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, fogPlan, &error), error);
            const uint64_t genFog50 = minCap.FsUboGeneration;
            const auto e0_50 = readFogEntry(0U);
            const auto e1_50 = readFogEntry(1U);
            Require(genFog50 != genFog100 &&
                        std::fabs(e0_50[0] - 0.60F) < 1e-5F && std::fabs(e0_50[1] - (-0.20F)) < 1e-5F &&
                        std::fabs(e1_50[0] - 0.80F) < 1e-5F && std::fabs(e1_50[1] - 0.10F) < 1e-5F,
                    "50% distance fog must lerp LUT values halfway toward identity (1.0) and halve slopes");

            Sm3dlNativeGame::SetPicaDistanceFogStrengthPercent(0U);
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, fogPlan, &error), error);
            const uint64_t genFog0 = minCap.FsUboGeneration;
            const auto e0_0 = readFogEntry(0U);
            Require(genFog0 != genFog50 &&
                        std::fabs(e0_0[0] - 1.0F) < 1e-5F && std::fabs(e0_0[1]) < 1e-5F,
                    "0% distance fog must pack identity Fog LUT (1.0, 0.0)");

            Sm3dlNativeGame::SetPicaDistanceFogStrengthPercent(100U);
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, lightPlanA, &error), error);
        }

        // Dead fragment uniform sentinels (kSm3dlPicaProgramUnusedRevision and
        // kSm3dlPicaLightingDisabledRevision): specialized draws across distinct
        // shaders share a single FragmentUniformGeneration while preserving
        // exact bytes whenever parametric or lit draws follow.
        auto spec1 = lightPlanA;
        spec1.FragmentShader.Uniforms.ProgramRevision =
            Sm3dlNativeGame::kSm3dlPicaProgramUnusedRevision;
        spec1.FragmentShader.Uniforms.LightingRevision = 9101U;
        spec1.FragmentShader.Uniforms.Lighting.GlobalAmbient = {0.25F, 0.5F, 0.75F, 1.0F};
        spec1.FragmentShader.Uniforms.FragmentControl = {0x1111U, 0x2222U, 0x3333U, 0x4444U};
        spec1.FragmentShader.Uniforms.ProcTexProgram.Registers[0][0] = 0x3333U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, spec1, &error), error);
        const uint64_t genSpec1 = minCap.FsUboGeneration;
        const std::vector<uint8_t> spec1Prefix(
            minCap.FsUbo.begin(),
            minCap.FsUbo.begin() + Fast::Sm3dl::kPicaPackedFragmentLegacyUniformSize);

        auto spec2 = spec1;
        spec2.FragmentShader.Uniforms.FragmentControl = {0xAAAAU, 0xBBBBU, 0xCCCCU, 0xDDDDU};
        spec2.FragmentShader.Uniforms.TevProgram.Stages[0] = {9U, 8U, 7U, 6U};
        spec2.FragmentShader.Uniforms.ProcTexProgram.Registers[0][0] = 0xCCCCU;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, spec2, &error), error);
        Require(minCap.FsUboGeneration == genSpec1,
                "specialized draws with ProgramUnused must share FragmentUniformGeneration across shader changes");

        // Unlit specialized draw reuses preceding lit specialized draw's generation
        // without clobbering Lighting bytes, and a subsequent lit draw with the
        // same LightingRevision still sees exact lighting bytes.
        auto unlit = spec2;
        unlit.FragmentShader.Uniforms.LightingRevision =
            Sm3dlNativeGame::kSm3dlPicaLightingDisabledRevision;
        unlit.FragmentShader.Uniforms.Lighting.GlobalAmbient = {99.0F, 99.0F, 99.0F, 99.0F};
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, unlit, &error), error);
        Require(minCap.FsUboGeneration == genSpec1,
                "unlit draw with LightingDisabled must reuse preceding lit generation");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, spec1, &error), error);
        const std::vector<uint8_t> spec1AgainPrefix(
            minCap.FsUbo.begin(),
            minCap.FsUbo.begin() + Fast::Sm3dl::kPicaPackedFragmentLegacyUniformSize);
        Require(minCap.FsUboGeneration == genSpec1 && spec1AgainPrefix == spec1Prefix,
                "lit draw after unlit must retain exact lighting bytes and generation");

        // Transitioning from ProgramUnused to a real parametric ProgramRevision must
        // pack the full parametric tail and mint a new generation.
        auto paramDraw = spec1;
        paramDraw.FragmentShader.Uniforms.ProgramRevision = 7777U;
        paramDraw.FragmentShader.Uniforms.TevProgram.Stages[0] = {1U, 2U, 3U, 4U};
        paramDraw.FragmentShader.Uniforms.FragmentControl = {0x1234U, 0x5678U, 0x9ABCU, 0xDEF0U};
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, paramDraw, &error), error);
        const uint64_t genParam = minCap.FsUboGeneration;
        const std::vector<uint8_t> paramBytes = minCap.FsUbo;
        Require(genParam != genSpec1,
                "parametric draw after ProgramUnused must advance generation");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, spec2, &error), error);
        Require(minCap.FsUboGeneration == genParam,
                "specialized draw after parametric with matching prefix reuses parametric generation");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(minCap, paramDraw, &error), error);
        Require(minCap.FsUboGeneration == genParam && minCap.FsUbo == paramBytes,
                "parametric draw after specialized must keep exact tail bytes");
    }
    {
        // Unused secondary display transfers (e.g. off-screen lower display on
        // a single-screen frame with no modal or corner overlay active) are
        // skipped when BottomDisplayTransferNeeded is false, invalidating any
        // older snapshot; top transfers, read-back outputs, and DependencyFlush
        // transfers remain untouched, and present=true notifies the backend to
        // discard superseded post-present primary snapshots.
        RecordingBackend skipBackend;
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler skipScheduler;
        // Draw helper for the scheduler cases below: the base plan with its
        // own submission id and colour target.
        const auto MakeDrawPlan = [&plan](uint64_t submissionId, uint32_t colorAddress) {
            auto draw = plan;
            draw.SubmissionId = submissionId;
            draw.State.Framebuffer.ColorPhysicalAddress = colorAddress;
            return draw;
        };
        using FakePicaRenderBackend = RecordingBackend;
        auto drawBottom = plan;
        drawBottom.SubmissionId = 901U;
        auto drawTop = plan;
        drawTop.SubmissionId = 902U;
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission bottomTransfer;
        bottomTransfer.CompletionId = 940U;
        bottomTransfer.AfterDrawSubmissionId = drawBottom.SubmissionId;
        bottomTransfer.InputPhysicalAddress = 0x18000000U;
        bottomTransfer.OutputPhysicalAddress = 0x18550000U;
        bottomTransfer.Transfer.InputSize = 240U | (320U << 16U);
        bottomTransfer.Transfer.OutputSize = 240U | (320U << 16U);
        bottomTransfer.SignalInterrupt = true;
        auto topTr = bottomTransfer;
        topTr.CompletionId = 941U;
        topTr.AfterDrawSubmissionId = drawTop.SubmissionId;
        topTr.OutputPhysicalAddress = 0x18660000U;
        topTr.Transfer.InputSize = 240U | (400U << 16U);
        topTr.Transfer.OutputSize = 240U | (400U << 16U);
        skipScheduler.Capture(drawBottom);
        skipScheduler.Capture(bottomTransfer);
        skipScheduler.Capture(drawTop);
        skipScheduler.Capture(topTr);
        auto frame1 = skipScheduler.FinishFrame(topTr);
        Require(frame1.has_value(), "skip test frame1 missing");
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sample1;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*frame1, sample1),
                "skip test sample1 missing");

        // 1) Needed=true executes both transfers and discards superseded primary snapshot.
        skipScheduler.SetBottomDisplayTransferNeeded(true);
        skipScheduler.BeginPresentation(900U);
        Require(skipScheduler.Execute(
                    skipBackend, sample1, 11U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, &error),
                error);
        Require(skipScheduler.HasSnapshot(bottomTransfer, 11U) &&
                    skipScheduler.HasSnapshot(topTr, 11U),
                "when bottom display is needed, bottom snapshot must be captured");
        Require(skipBackend.DiscardSupersededCalls == 1U &&
                    skipBackend.LastDiscardNamespace == 11U &&
                    skipBackend.LastDiscardAddress == 0x18000000U,
                "present=true presentation must notify backend to discard superseded primary snapshot");

        // 2) Needed=false skips bottom display transfer and erases stale snapshot.
        skipBackend.Operations.clear();
        skipScheduler.SetBottomDisplayTransferNeeded(false);
        skipScheduler.BeginPresentation(901U);
        Require(skipScheduler.Execute(
                    skipBackend, sample1, 11U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, &error),
                error);
        const std::vector<std::string> expectedSkippedOps{
            "composition:2:2", "draw:901", "draw:902", "transfer:941", "present:941"};
        Require(skipBackend.Operations == expectedSkippedOps,
                "when bottom display is unneeded, secondary display transfer must be skipped");
        Require(!skipScheduler.HasSnapshot(bottomTransfer, 11U) &&
                    !skipScheduler.LatestSnapshotCompletion(bottomTransfer, 11U).has_value() &&
                    skipScheduler.HasSnapshot(topTr, 11U),
                "skipping secondary display transfer must clear stale snapshot entries");
        Require(skipBackend.DiscardSupersededCalls == 2U,
                "second present=true presentation must discard superseded primary snapshot");

        // 3) DependencyFlush / present=false must NOT discard superseded primary snapshot
        //    and MUST still execute secondary transfers.
        skipBackend.Operations.clear();
        skipScheduler.BeginPresentation(902U);
        Require(skipScheduler.Execute(
                    skipBackend, sample1, 11U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush,
                    false, &error),
                error);
        Require(skipBackend.DiscardSupersededCalls == 2U,
                "DependencyFlush must never discard a post-present primary snapshot");
        Require(skipScheduler.HasSnapshot(bottomTransfer, 11U),
                "DependencyFlush must still execute non-primary transfers");

        // 3b) Needed=false on a top-only sample (with zero lower display transfers)
        //     must still purge stale non-primary snapshots so a prior gameplay
        //     lower framebuffer can never flash after returning to Title.
        auto topOnlyDraw = MakeDrawPlan(903U, 0x18000000U);
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission topOnlyTr = topTr;
        topOnlyTr.CompletionId = 942U;
        topOnlyTr.AfterDrawSubmissionId = 903U;
        skipScheduler.Capture(topOnlyDraw);
        skipScheduler.Capture(topOnlyTr);
        auto topOnlyFrame = skipScheduler.FinishFrame(topOnlyTr);
        Require(topOnlyFrame.has_value(), "top-only frame missing");
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample topOnlySample;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*topOnlyFrame, topOnlySample),
                "top-only sample missing");
        skipScheduler.SetBottomDisplayTransferNeeded(false);
        skipScheduler.BeginPresentation(903U);
        Require(skipScheduler.Execute(
                    skipBackend, topOnlySample, 11U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, &error),
                error);
        Require(!skipScheduler.HasSnapshot(bottomTransfer, 11U) &&
                    !skipScheduler.LatestSnapshotCompletion(bottomTransfer, 11U).has_value() &&
                    !skipScheduler.HasFreshNonPrimaryOutput(bottomTransfer.OutputPhysicalAddress) &&
                    skipScheduler.FreshNonPrimaryTransferCount() == 0U &&
                    skipScheduler.HasSnapshot(topOnlyTr, 11U) &&
                    skipBackend.InvalidateNonPrimaryCalls >= 1U &&
                    skipBackend.LastInvalidateNamespace == 11U &&
                    skipBackend.LastInvalidatePrimaryOutput == topOnlyTr.OutputPhysicalAddress,
                "top-only frame with unneeded bottom display must still purge stale lower snapshots and invalidate backend non-primary displays");

        // 3c) Raw texture copies must not count as fresh non-primary display snapshots,
        //     whereas real non-primary display blits across triple-buffered physical
        //     outputs must populate HasFreshNonPrimaryOutput and FreshNonPrimaryTransferCount.
        skipScheduler.SetBottomDisplayTransferNeeded(true);
        const std::array<uint32_t, 3> tripleLowerOutputs{
            0x183A8C00U, 0x18383400U, 0x1835DC00U};
        for (size_t i = 0; i < tripleLowerOutputs.size(); ++i) {
            const uint64_t subId = 910U + i;
            auto drawI = MakeDrawPlan(subId, 0x18000000U);
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission rawTr{};
            rawTr.CompletionId = 950U + i * 3U;
            rawTr.AfterDrawSubmissionId = subId;
            rawTr.InputPhysicalAddress = 0x18000000U;
            rawTr.OutputPhysicalAddress = 0x23EB7000U;
            rawTr.Transfer.TextureCopyBytes = 4096U;
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission lowerTr = bottomTransfer;
            lowerTr.CompletionId = 951U + i * 3U;
            lowerTr.AfterDrawSubmissionId = subId;
            lowerTr.OutputPhysicalAddress = tripleLowerOutputs[i];
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission topI = topTr;
            topI.CompletionId = 952U + i * 3U;
            topI.AfterDrawSubmissionId = subId;
            skipScheduler.Capture(drawI);
            skipScheduler.Capture(rawTr);
            skipScheduler.Capture(lowerTr);
            skipScheduler.Capture(topI);
            auto frameI = skipScheduler.FinishFrame(topI);
            Require(frameI.has_value(), "triple-buffer frame missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sampleI;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*frameI, sampleI),
                    "triple-buffer sample missing");
            skipScheduler.BeginPresentation(910U + i);
            Require(skipScheduler.Execute(
                        skipBackend, sampleI, 11U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);
        }
        Require(!skipScheduler.HasFreshNonPrimaryOutput(0x23EB7000U) &&
                    skipScheduler.HasFreshNonPrimaryOutput(0x183A8C00U) &&
                    skipScheduler.HasFreshNonPrimaryOutput(0x18383400U) &&
                    skipScheduler.HasFreshNonPrimaryOutput(0x1835DC00U) &&
                    skipScheduler.FreshNonPrimaryTransferCount() == 3U,
                "fresh non-primary display tracking must ignore raw texture copies and record triple-buffered lower outputs");

        // 3d) Non-primary 240x400 linear upper LCD transfers (e.g. auxiliary/other-buffer
        //     upper transfers not read by any draw) must be skipped during presentation
        //     so they never allocate rogue DisplayImages that shadow 60 FPS direct scanout,
        //     whereas tiled dontSwizzle copies must still execute.
        {
            const uint64_t subId = 920U;
            auto drawAux = MakeDrawPlan(subId, 0x18000000U);
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission auxUpperTr = topTr;
            auxUpperTr.CompletionId = 980U;
            auxUpperTr.AfterDrawSubmissionId = subId;
            auxUpperTr.OutputPhysicalAddress = 0x20803D90U;
            auxUpperTr.Transfer.Flags = 0x00002000U;
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission tiledTr = topTr;
            tiledTr.CompletionId = 981U;
            tiledTr.AfterDrawSubmissionId = subId;
            tiledTr.OutputPhysicalAddress = 0x20904000U;
            tiledTr.Transfer.Flags = 0x00002020U; // dontSwizzle (tiled RTT blit)
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission mainUpperTr = topTr;
            mainUpperTr.CompletionId = 982U;
            mainUpperTr.AfterDrawSubmissionId = subId;
            mainUpperTr.OutputPhysicalAddress = 0x20832BA0U;
            mainUpperTr.Transfer.Flags = 0x00002000U;
            skipScheduler.Capture(drawAux);
            skipScheduler.Capture(auxUpperTr);
            skipScheduler.Capture(tiledTr);
            skipScheduler.Capture(mainUpperTr);
            auto frameAux = skipScheduler.FinishFrame(mainUpperTr);
            Require(frameAux.has_value(), "aux upper frame missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sampleAux;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*frameAux, sampleAux),
                    "aux upper sample missing");
            skipScheduler.SetBottomDisplayTransferNeeded(false);
            skipScheduler.BeginPresentation(920U);
            Require(skipScheduler.Execute(
                        skipBackend, sampleAux, 11U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);
            Require(!skipScheduler.HasSnapshot(auxUpperTr, 11U) &&
                        skipScheduler.HasSnapshot(tiledTr, 11U) &&
                        skipScheduler.HasSnapshot(mainUpperTr, 11U),
                    "non-primary linear upper LCD transfer must be skipped while tiled RTT copy and primary upper execute");
        }

        // 3e) Triple-buffered overworld map: the current upper LCD transfer targets a
        //     triple-buffered framebuffer that GSP presents one frame later (so
        //     it is not this sample's TopTransfer) and the lower screen is then
        //     drawn into the SAME VRAM colour buffer. That upper transfer is the
        //     only point its picture can be snapshotted: it must execute in order
        //     instead of being skipped as a non-primary upper LCD transfer.
        {
            const uint64_t upperSub = 930U;
            const uint64_t lowerSub = 931U;
            auto drawUpper = MakeDrawPlan(upperSub, 0x18000000U);
            auto drawLower = MakeDrawPlan(lowerSub, 0x18000000U);
            drawUpper.State.Framebuffer.ColorWriteEnabled = true;
            drawLower.State.Framebuffer.ColorWriteEnabled = true;
            // Output framebuffers sit clear of every draw's colour/depth/texture
            // range, so no draw reads them (TransferOutputRead stays false).
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission nextUpperTr = topTr;
            nextUpperTr.CompletionId = 990U;
            nextUpperTr.AfterDrawSubmissionId = upperSub;
            nextUpperTr.OutputPhysicalAddress = 0x18400000U;
            nextUpperTr.Transfer.Flags = 0x00002000U;
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission lowerTr = bottomTransfer;
            lowerTr.CompletionId = 991U;
            lowerTr.AfterDrawSubmissionId = lowerSub;
            lowerTr.OutputPhysicalAddress = 0x18500000U;
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission presentedTr = topTr;
            presentedTr.CompletionId = 992U;
            presentedTr.AfterDrawSubmissionId = lowerSub;
            presentedTr.OutputPhysicalAddress = 0x18300000U;
            presentedTr.Transfer.Flags = 0x00002000U;
            skipScheduler.Capture(drawUpper);
            skipScheduler.Capture(nextUpperTr);
            skipScheduler.Capture(drawLower);
            skipScheduler.Capture(lowerTr);
            skipScheduler.Capture(presentedTr);
            auto frameShared = skipScheduler.FinishFrame(presentedTr);
            Require(frameShared.has_value(), "shared triple-buffer frame missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sampleShared;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*frameShared, sampleShared),
                    "shared triple-buffer sample missing");
            skipScheduler.SetBottomDisplayTransferNeeded(true);
            skipScheduler.BeginPresentation(930U);
            Require(skipScheduler.Execute(
                        skipBackend, sampleShared, 11U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);
            Require(skipScheduler.HasSnapshot(nextUpperTr, 11U) &&
                        skipScheduler.HasSnapshot(lowerTr, 11U) &&
                        skipScheduler.HasSnapshot(presentedTr, 11U),
                    "non-primary upper LCD transfer whose shared colour target is overwritten later in the "
                    "sample must execute in order (triple-buffered overworld map)");
        }

        // 3f) Shared VRAM byte-range overlap without MemoryFill (sub-level transition
        //     transition with HUD composition disabled): an opaque lower draw
        //     at a sub-offset inside the upper transfer's VRAM range must mark
        //     the upper transfer SharedColorTarget=true so Deko3D arms CoW
        //     snapshot preservation before the lower draw runs.
        {
            RecordingBackend overlapBackend;
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler overlapScheduler;
            auto drawUpper = MakeDrawPlan(950U, 0x180b8000U);
            drawUpper.State.Framebuffer.Width = 240U;
            drawUpper.State.Framebuffer.Height = 400U;
            drawUpper.State.Framebuffer.ColorFormat = 0U;
            drawUpper.State.Framebuffer.ColorWriteEnabled = true;
            auto drawLower = MakeDrawPlan(951U, 0x180b8000U + 0x1000U);
            drawLower.State.Framebuffer.Width = 240U;
            drawLower.State.Framebuffer.Height = 320U;
            drawLower.State.Framebuffer.ColorFormat = 0U;
            drawLower.State.Framebuffer.ColorWriteEnabled = true;
            auto upperTr = topTr;
            upperTr.CompletionId = 995U;
            upperTr.AfterDrawSubmissionId = 950U;
            upperTr.InputPhysicalAddress = 0x180b8000U;
            upperTr.OutputPhysicalAddress = 0x18300000U;
            upperTr.Transfer.InputSize = 240U | (400U << 16U);
            upperTr.Transfer.OutputSize = 240U | (400U << 16U);
            upperTr.Transfer.Flags = 0U;
            auto lowerTr = bottomTransfer;
            lowerTr.CompletionId = 996U;
            lowerTr.AfterDrawSubmissionId = 951U;
            lowerTr.InputPhysicalAddress = 0x180b8000U + 0x1000U;
            lowerTr.OutputPhysicalAddress = 0x1835DC00U;
            overlapScheduler.Capture(drawUpper);
            overlapScheduler.Capture(upperTr);
            overlapScheduler.Capture(drawLower);
            overlapScheduler.Capture(lowerTr);
            auto overlapFrame = overlapScheduler.FinishFrame(upperTr);
            Require(overlapFrame.has_value(), "overlap frame missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample overlapSample;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*overlapFrame, overlapSample),
                    "overlap sample missing");
            overlapScheduler.SetBottomDisplayTransferNeeded(false);
            overlapScheduler.BeginPresentation(950U);
            Require(overlapScheduler.Execute(
                        overlapBackend, overlapSample, 13U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);
            bool foundUpperShared = false;
            for (const auto& [cid, shared] : overlapBackend.SnapshotSharedColorByCompletion) {
                if (cid == 995U) {
                    foundUpperShared = shared;
                }
            }
            Require(foundUpperShared,
                    "upper display transfer overlapped by a later lower draw (even at a sub-offset with no "
                    "MemoryFill and lower display transfer skipped) must set SharedColorTarget=true");
        }

        // 3g) Triple-buffered upper LCD snapshots across wantCompose true->false
        //     with BottomDisplayTransferNeeded == false:
        //     Frame 1 snapshots Upper A (primary) and Upper B (next upper LCD
        //     buffer, overwritten later by a lower pass), followed by a skipped
        //     lower LCD transfer. The skipped lower transfer must NOT purge Upper B's
        //     snapshot completion. On Frame 2, when TopTransfer selects Upper B while
        //     DisplayTransfers holds Upper C + a lower pass overwriting 0x180b8000,
        //     the scheduler must NOT discard Upper B's prior snapshot and must NOT
        //     re-snapshot 0x180b8000 into Upper B after the lower pass clobbered it.
        {
            RecordingBackend tbBackend;
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler tbScheduler;
            tbScheduler.SetBottomDisplayTransferNeeded(false);

            auto makeUpper = [&](uint64_t subId) {
                auto d = MakeDrawPlan(subId, 0x180b8000U);
                d.State.Framebuffer.Width = 240U;
                d.State.Framebuffer.Height = 400U;
                d.State.Framebuffer.ColorFormat = 0U;
                d.State.Framebuffer.ColorWriteEnabled = true;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = 200.0F;
                return d;
            };
            auto makeLower = [&](uint64_t subId) {
                auto d = MakeDrawPlan(subId, 0x180b8000U);
                d.State.Framebuffer.Width = 240U;
                d.State.Framebuffer.Height = 320U;
                d.State.Framebuffer.ColorFormat = 0U;
                d.State.Framebuffer.ColorWriteEnabled = true;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = 160.0F;
                return d;
            };
            auto makeUpperXfer = [&](uint64_t cid, uint64_t afterSub, uint32_t outAddr) {
                auto t = topTr;
                t.CompletionId = cid;
                t.AfterDrawSubmissionId = afterSub;
                t.InputPhysicalAddress = 0x180b8000U;
                t.OutputPhysicalAddress = outAddr;
                t.Transfer.InputSize = 240U | (400U << 16U);
                t.Transfer.OutputSize = 240U | (400U << 16U);
                t.Transfer.Flags = 0U;
                return t;
            };
            auto makeLowerXfer = [&](uint64_t cid, uint64_t afterSub) {
                auto t = bottomTransfer;
                t.CompletionId = cid;
                t.AfterDrawSubmissionId = afterSub;
                t.InputPhysicalAddress = 0x180b8000U;
                t.OutputPhysicalAddress = 0x18390000U;
                return t;
            };

            // Frame 1: Upper A (0x18300000, presented), Upper B (0x1835DC00, next buffer),
            // then lower pass overwriting 0x180b8000 + skipped lower transfer.
            const auto f1UpperA = makeUpperXfer(1010U, 1001U, 0x18300000U);
            const auto f1UpperB = makeUpperXfer(1011U, 1001U, 0x1835DC00U);
            const auto f1LowerTr = makeLowerXfer(1012U, 1002U);
            tbScheduler.Capture(makeUpper(1001U));
            tbScheduler.Capture(f1UpperA);
            tbScheduler.Capture(f1UpperB);
            tbScheduler.Capture(makeLower(1002U));
            tbScheduler.Capture(f1LowerTr);
            auto f1 = tbScheduler.FinishFrame(f1UpperA);
            Require(f1.has_value(), "triple-buffer frame 1 missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s1;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*f1, s1), "triple-buffer sample 1 missing");
            tbScheduler.BeginPresentation(1001U);
            Require(tbScheduler.Execute(
                        tbBackend, s1, 14U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);
            Require(tbScheduler.HasSnapshot(f1UpperA, 14U) && tbScheduler.HasSnapshot(f1UpperB, 14U),
                    "skipped lower LCD transfer must NOT purge a triple-buffered upper LCD snapshot");

            // Frame 2: TopTransfer is prior-frame f1UpperB (cid=1011, NOT in DisplayTransfers),
            // while DisplayTransfers has f2UpperC (0x18300000, cid=1021) + lower draw overwriting 0x180b8000.
            tbBackend.Operations.clear();
            tbBackend.DiscardSupersededCalls = 0U;
            const auto f2UpperC = makeUpperXfer(1021U, 1003U, 0x18300000U);
            const auto f2LowerTr = makeLowerXfer(1022U, 1004U);
            tbScheduler.Capture(makeUpper(1003U));
            tbScheduler.Capture(f2UpperC);
            tbScheduler.Capture(makeLower(1004U));
            tbScheduler.Capture(f2LowerTr);
            auto f2 = tbScheduler.FinishFrame(f1UpperB);
            Require(f2.has_value(), "triple-buffer frame 2 missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s2;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*f2, s2), "triple-buffer sample 2 missing");
            tbScheduler.BeginPresentation(1002U);
            Require(tbScheduler.Execute(
                        tbBackend, s2, 14U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);
            Require(tbBackend.DiscardSupersededCalls == 0U,
                    "must NOT discard primary CoW snapshot when TopTransfer is preserved from prior frame");
            const bool reSnapshottedPriorTop =
                std::find(tbBackend.Operations.begin(), tbBackend.Operations.end(), "transfer:1011") !=
                tbBackend.Operations.end();
            const bool presentedPriorTop =
                std::find(tbBackend.Operations.begin(), tbBackend.Operations.end(), "present:1011") !=
                tbBackend.Operations.end();
            Require(!reSnapshottedPriorTop && presentedPriorTop,
                    "already-snapshotted prior-frame TopTransfer must NEVER be overwritten after lower pass clobbers shared VRAM");
        }

        // 3h) Unlisted TopTransfer with no prior snapshot sharing VRAM with a
        //     later lower fill + draw: scheduler must snapshot TopTransfer IN ORDER
        //     BEFORE the lower fill/draw overwrites 0x180b8000, with SharedColorTarget=true.
        {
            RecordingBackend unlistedBackend;
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler unlistedScheduler;
            unlistedScheduler.SetBottomDisplayTransferNeeded(false);

            auto drawUpper = MakeDrawPlan(1050U, 0x180b8000U);
            drawUpper.State.Framebuffer.Width = 240U;
            drawUpper.State.Framebuffer.Height = 400U;
            drawUpper.State.Framebuffer.ColorFormat = 0U;
            drawUpper.State.Framebuffer.ColorWriteEnabled = true;
            drawUpper.State.Viewport.HalfWidth = 120.0F;
            drawUpper.State.Viewport.HalfHeight = 200.0F;

            Sm3dlNativeGame::Sm3dlPicaMemoryFillSubmission lowerFill{};
            lowerFill.CompletionId = 1055U;
            lowerFill.BeforeDrawSubmissionId = 1051U;
            lowerFill.StartPhysicalAddress = 0x180b8000U;
            lowerFill.EndPhysicalAddress = 0x180b8000U + 240U * 320U * 4U;
            lowerFill.Control = 1U;

            auto drawLower = MakeDrawPlan(1051U, 0x180b8000U);
            drawLower.State.Framebuffer.Width = 240U;
            drawLower.State.Framebuffer.Height = 320U;
            drawLower.State.Framebuffer.ColorFormat = 0U;
            drawLower.State.Framebuffer.ColorWriteEnabled = true;
            drawLower.State.Viewport.HalfWidth = 120.0F;
            drawLower.State.Viewport.HalfHeight = 160.0F;

            auto unlistedTop = topTr;
            unlistedTop.CompletionId = 1060U;
            unlistedTop.AfterDrawSubmissionId = 0U; // even with unset/stale submission ID!
            unlistedTop.InputPhysicalAddress = 0x180b8000U;
            unlistedTop.OutputPhysicalAddress = 0x18300000U;
            unlistedTop.Transfer.InputSize = 240U | (400U << 16U);
            unlistedTop.Transfer.OutputSize = 240U | (400U << 16U);
            unlistedTop.Transfer.Flags = 0U;

            unlistedScheduler.Capture(drawUpper);
            unlistedScheduler.Capture(lowerFill);
            unlistedScheduler.Capture(drawLower);
            auto unlistedFrame = unlistedScheduler.FinishFrame(unlistedTop);
            Require(unlistedFrame.has_value(), "unlisted top frame missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample unlistedSample;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*unlistedFrame, unlistedSample),
                    "unlisted top sample missing");
            unlistedScheduler.BeginPresentation(1050U);
            Require(unlistedScheduler.Execute(
                        unlistedBackend, unlistedSample, 15U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);

            const auto posUpper = std::find(unlistedBackend.Operations.begin(), unlistedBackend.Operations.end(), "draw:1050");
            const auto posTopSnap = std::find(unlistedBackend.Operations.begin(), unlistedBackend.Operations.end(), "transfer:1060");
            const auto posFill = std::find(unlistedBackend.Operations.begin(), unlistedBackend.Operations.end(),
                                           "fill:" + std::to_string(0x180b8000U));
            const auto posLower = std::find(unlistedBackend.Operations.begin(), unlistedBackend.Operations.end(), "draw:1051");
            Require(posUpper != unlistedBackend.Operations.end() &&
                        posTopSnap != unlistedBackend.Operations.end() &&
                        posFill != unlistedBackend.Operations.end() &&
                        posLower != unlistedBackend.Operations.end() &&
                        posUpper < posTopSnap && posTopSnap < posFill && posFill < posLower,
                    "unlisted TopTransfer must snapshot strictly AFTER upper draw and BEFORE lower fill/draw clobber shared VRAM");
            bool topSharedFlag = false;
            for (const auto& [cid, shared] : unlistedBackend.SnapshotSharedColorByCompletion) {
                if (cid == 1060U) {
                    topSharedFlag = shared;
                }
            }
            Require(topSharedFlag,
                    "unlisted TopTransfer snapshotted ahead of overwriting lower pass must set SharedColorTarget=true");
        }

        // 3i) Regression Test A: unlistedTopNeedsSnapshot on a 256x416 upper
        //     buffer with 3D draws followed by small relocated upper HUD draws
        //     (drawVpHeight = 22.0F, WidePlacement = 2, Domain = Ui) must NOT
        //     flush before the HUD draws; it must flush strictly AFTER all
        //     upper HUD draws and strictly BEFORE a raw 320-tall lower-screen
        //     draw (drawVpHeight = 320.0F, WidePlacement = 0) sharing 0x180b8000.
        {
            RecordingBackend hudOrderBackend;
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler hudOrderScheduler;
            hudOrderScheduler.SetBottomDisplayTransferNeeded(false);

            auto makeUpper256 = [&](uint64_t subId, float vpHalfH, uint8_t widePlacement,
                                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain domain,
                                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer layer) {
                auto d = MakeDrawPlan(subId, 0x180b8000U);
                d.State.Framebuffer.Width = 256U;
                d.State.Framebuffer.Height = 416U;
                d.State.Framebuffer.ColorFormat = 0U;
                d.State.Framebuffer.ColorWriteEnabled = true;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = vpHalfH;
                d.State.Viewport.WidePlacement = widePlacement;
                d.CompositionDomain = domain;
                d.Composition.Layer = layer;
                return d;
            };

            // Upper 3D world draw -> relocated 22px HUD draw (Coins/Timer) ->
            // untagged small 22px HUD icon -> larger 300px UI overlay ->
            // raw 320px lower-screen draw overwriting shared 256x416 VRAM.
            auto draw3d = makeUpper256(1100U, 200.0F, 1U,
                                       Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene,
                                       Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld);
            auto drawRelocHud = makeUpper256(1101U, 11.0F, 2U,
                                             Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui,
                                             Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Ui);
            auto drawSmallIcon = makeUpper256(1102U, 11.0F, 0U,
                                              Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Unknown,
                                              Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Unknown);
            auto drawUiPanel = makeUpper256(1103U, 150.0F, 2U,
                                            Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui,
                                            Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Ui);
            auto drawRawLower = makeUpper256(1104U, 160.0F, 0U,
                                             Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Unknown,
                                             Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Unknown);

            auto unlistedTop = topTr;
            unlistedTop.CompletionId = 1110U;
            unlistedTop.AfterDrawSubmissionId = 0U;
            unlistedTop.InputPhysicalAddress = 0x180b8000U;
            unlistedTop.OutputPhysicalAddress = 0x18300000U;
            unlistedTop.Transfer.InputSize = 256U | (416U << 16U);
            unlistedTop.Transfer.OutputSize = 240U | (400U << 16U);
            unlistedTop.Transfer.Flags = 0U;

            hudOrderScheduler.Capture(draw3d);
            hudOrderScheduler.Capture(drawRelocHud);
            hudOrderScheduler.Capture(drawSmallIcon);
            hudOrderScheduler.Capture(drawUiPanel);
            hudOrderScheduler.Capture(drawRawLower);
            auto hudFrame = hudOrderScheduler.FinishFrame(unlistedTop);
            Require(hudFrame.has_value(), "upper HUD order frame missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample hudSample;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*hudFrame, hudSample),
                    "upper HUD order sample missing");
            hudOrderScheduler.BeginPresentation(1100U);
            Require(hudOrderScheduler.Execute(
                        hudOrderBackend, hudSample, 16U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);

            const auto pos3d = std::find(hudOrderBackend.Operations.begin(),
                                         hudOrderBackend.Operations.end(), "draw:1100");
            const auto posRelocHud = std::find(hudOrderBackend.Operations.begin(),
                                               hudOrderBackend.Operations.end(), "draw:1101");
            const auto posSmallIcon = std::find(hudOrderBackend.Operations.begin(),
                                                hudOrderBackend.Operations.end(), "draw:1102");
            const auto posUiPanel = std::find(hudOrderBackend.Operations.begin(),
                                              hudOrderBackend.Operations.end(), "draw:1103");
            const auto posTopSnap = std::find(hudOrderBackend.Operations.begin(),
                                              hudOrderBackend.Operations.end(), "transfer:1110");
            const auto posRawLower = std::find(hudOrderBackend.Operations.begin(),
                                               hudOrderBackend.Operations.end(), "draw:1104");
            Require(pos3d != hudOrderBackend.Operations.end() &&
                        posRelocHud != hudOrderBackend.Operations.end() &&
                        posSmallIcon != hudOrderBackend.Operations.end() &&
                        posUiPanel != hudOrderBackend.Operations.end() &&
                        posTopSnap != hudOrderBackend.Operations.end() &&
                        posRawLower != hudOrderBackend.Operations.end() &&
                        pos3d < posRelocHud && posRelocHud < posSmallIcon &&
                        posSmallIcon < posUiPanel && posUiPanel < posTopSnap &&
                        posTopSnap < posRawLower,
                    "unlisted TopTransfer must NOT flush before relocated/small upper HUD draws, "
                    "and MUST flush after HUD draws and before a raw 320px lower draw");

            // Without any raw lower draw (wantCompose=true case where lower draws
            // redirect to scratch), unlisted TopTransfer must wait until after all
            // upper HUD draws at the end of the sample.
            RecordingBackend hudNoLowerBackend;
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler hudNoLowerScheduler;
            hudNoLowerScheduler.SetBottomDisplayTransferNeeded(false);
            auto draw3dB = makeUpper256(1120U, 200.0F, 1U,
                                        Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene,
                                        Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld);
            auto drawHudB = makeUpper256(1121U, 11.0F, 2U,
                                         Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui,
                                         Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Ui);
            auto drawScratchLower = MakeDrawPlan(1122U, 0x18600000U);
            drawScratchLower.State.Framebuffer.Width = 256U;
            drawScratchLower.State.Framebuffer.Height = 320U;
            drawScratchLower.State.Framebuffer.ColorWriteEnabled = true;
            drawScratchLower.State.Viewport.HalfWidth = 120.0F;
            drawScratchLower.State.Viewport.HalfHeight = 160.0F;
            auto unlistedTopB = unlistedTop;
            unlistedTopB.CompletionId = 1130U;
            hudNoLowerScheduler.Capture(draw3dB);
            hudNoLowerScheduler.Capture(drawHudB);
            hudNoLowerScheduler.Capture(drawScratchLower);
            auto hudFrameB = hudNoLowerScheduler.FinishFrame(unlistedTopB);
            Require(hudFrameB.has_value(), "compose HUD order frame missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample hudSampleB;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*hudFrameB, hudSampleB),
                    "compose HUD order sample missing");
            hudNoLowerScheduler.BeginPresentation(1120U);
            Require(hudNoLowerScheduler.Execute(
                        hudNoLowerBackend, hudSampleB, 17U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);
            const auto posHudB = std::find(hudNoLowerBackend.Operations.begin(),
                                           hudNoLowerBackend.Operations.end(), "draw:1121");
            const auto posSnapB = std::find(hudNoLowerBackend.Operations.begin(),
                                            hudNoLowerBackend.Operations.end(), "transfer:1130");
            Require(posHudB != hudNoLowerBackend.Operations.end() &&
                        posSnapB != hudNoLowerBackend.Operations.end() &&
                        posHudB < posSnapB,
                    "unlisted TopTransfer with scratch-redirected lower draws must snapshot AFTER all upper HUD draws");
        }

        // 3j) Regression Test B: Triple-buffered top LCD ring
        //     (0x18034000, 0x18300000, 0x18000000) with GSP presenting 1 frame
        //     behind PICA across wantCompose=false -> wantCompose=true ->
        //     wantCompose=false. All 3 ring buffers must be snapshotted and
        //     presented with HUD intact (zero skipped ring transfers, zero
        //     unlistedTopNeedsSnapshot fallback while composed, and safe
        //     pre-lower snapshot when returning to shared-VRAM lower draws).
        {
            RecordingBackend ringBackend;
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler ringScheduler;
            ringScheduler.SetBottomDisplayTransferNeeded(false);

            constexpr uint32_t kUpperColor = 0x180b8000U;
            constexpr uint32_t kScratchLowerColor = 0x18600000U;
            constexpr uint32_t kRingA = 0x18034000U;
            constexpr uint32_t kRingB = 0x18300000U;
            constexpr uint32_t kRingC = 0x18000000U;

            auto makeUpperDraw = [&](uint64_t subId, float vpHalfH, uint8_t widePlacement,
                                     Sm3dlNativeGame::Sm3dlPicaCompositionDomain domain,
                                     Sm3dlNativeGame::Sm3dlPicaCompositionLayer layer) {
                auto d = MakeDrawPlan(subId, kUpperColor);
                d.State.Framebuffer.Width = 256U;
                d.State.Framebuffer.Height = 416U;
                d.State.Framebuffer.ColorFormat = 0U;
                d.State.Framebuffer.ColorWriteEnabled = true;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = vpHalfH;
                d.State.Viewport.WidePlacement = widePlacement;
                d.CompositionDomain = domain;
                d.Composition.Layer = layer;
                return d;
            };
            auto makeSharedLowerDraw = [&](uint64_t subId) {
                auto d = MakeDrawPlan(subId, kUpperColor);
                d.State.Framebuffer.Width = 256U;
                d.State.Framebuffer.Height = 416U;
                d.State.Framebuffer.ColorFormat = 0U;
                d.State.Framebuffer.ColorWriteEnabled = true;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = 160.0F;
                d.State.Viewport.WidePlacement = 0U;
                return d;
            };
            auto makeScratchLowerDraw = [&](uint64_t subId) {
                auto d = MakeDrawPlan(subId, kScratchLowerColor);
                d.State.Framebuffer.Width = 256U;
                d.State.Framebuffer.Height = 320U;
                d.State.Framebuffer.ColorFormat = 0U;
                d.State.Framebuffer.ColorWriteEnabled = true;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = 160.0F;
                d.State.Viewport.WidePlacement = 0U;
                return d;
            };
            auto makeUpperXfer = [&](uint64_t cid, uint64_t afterSub, uint32_t outAddr,
                                     uint32_t inAddr = 0U) {
                auto t = topTr;
                t.CompletionId = cid;
                t.AfterDrawSubmissionId = afterSub;
                t.InputPhysicalAddress = inAddr != 0U ? inAddr : kUpperColor;
                t.OutputPhysicalAddress = outAddr;
                t.Transfer.InputSize = 256U | (416U << 16U);
                t.Transfer.OutputSize = 240U | (400U << 16U);
                t.Transfer.Flags = 0U;
                return t;
            };

            // Seed Frame 0 (wantCompose=false): presents Ring A (cid=1200) and
            // captures Ring B (cid=1201) before shared-VRAM lower pass clobbers 0x180b8000.
            const auto xferA0 = makeUpperXfer(1200U, 1199U, kRingA);
            const auto xferB1 = makeUpperXfer(1201U, 1199U, kRingB);
            ringScheduler.Capture(makeUpperDraw(1199U, 200.0F, 0U,
                                                Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene,
                                                Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld));
            ringScheduler.Capture(xferA0);
            ringScheduler.Capture(xferB1);
            ringScheduler.Capture(makeSharedLowerDraw(1200U));
            auto f0 = ringScheduler.FinishFrame(xferA0);
            Require(f0.has_value(), "ring frame 0 missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s0;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*f0, s0), "ring sample 0 missing");
            ringScheduler.BeginPresentation(1200U);
            Require(ringScheduler.Execute(
                        ringBackend, s0, 18U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);
            Require(ringScheduler.HasSnapshot(xferA0, 18U) && ringScheduler.HasSnapshot(xferB1, 18U),
                    "ring frame 0 must snapshot Ring A and Ring B");

            // Frames 1..4 (wantCompose=true): lower draws redirect to scratch
            // (transferColorOverwrittenLater == false) and withheld upper ring
            // transfers release at sample end across C -> A -> B -> C while
            // GSP presents 1 frame behind (B -> C -> A -> B). Also include a
            // separate-buffer stereo right-eye transfer on Frame 1 to verify it
            // stays skipped.
            const std::array<uint32_t, 4> nextRingAddrs{kRingC, kRingA, kRingB, kRingC};
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission prevPresented = xferB1;
            for (size_t step = 0U; step < nextRingAddrs.size(); ++step) {
                ringBackend.Operations.clear();
                const uint64_t baseSub = 1210U + step * 10U;
                const uint64_t nextCid = 1210U + step;
                const auto nextXfer = makeUpperXfer(nextCid, baseSub + 2U, nextRingAddrs[step]);
                ringScheduler.Capture(makeUpperDraw(
                    baseSub, 200.0F, 1U,
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene,
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld));
                ringScheduler.Capture(makeUpperDraw(
                    baseSub + 1U, 11.0F, 2U,
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui,
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Ui));
                ringScheduler.Capture(makeScratchLowerDraw(baseSub + 2U));
                ringScheduler.Capture(nextXfer);
                Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission rightEyeXfer{};
                if (step == 0U) {
                    rightEyeXfer = makeUpperXfer(1299U, baseSub + 2U, 0x18440000U, 0x18150000U);
                    ringScheduler.Capture(rightEyeXfer);
                }
                auto frameStep = ringScheduler.FinishFrame(prevPresented);
                Require(frameStep.has_value(), "ring compose frame missing");
                Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sampleStep;
                Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*frameStep, sampleStep),
                        "ring compose sample missing");
                ringScheduler.BeginPresentation(1210U + step);
                Require(ringScheduler.Execute(
                            ringBackend, sampleStep, 18U,
                            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                            true, &error),
                        error);

                // Every ring buffer transfer must execute AFTER all upper 3D + HUD draws,
                // and prior TopTransfer must NOT be re-snapshotted via unlisted fallback.
                Require(ringScheduler.HasSnapshot(nextXfer, 18U),
                        "deferred triple-buffered upper ring transfer must NOT be skipped when wantCompose=true");
                if (step == 0U) {
                    Require(!ringScheduler.HasSnapshot(rightEyeXfer, 18U),
                            "separate-buffer stereo right-eye upper transfer must remain skipped");
                }
                const auto posHud = std::find(ringBackend.Operations.begin(),
                                              ringBackend.Operations.end(),
                                              "draw:" + std::to_string(baseSub + 1U));
                const auto posNextSnap = std::find(ringBackend.Operations.begin(),
                                                   ringBackend.Operations.end(),
                                                   "transfer:" + std::to_string(nextCid));
                const auto posPrevResnap = std::find(ringBackend.Operations.begin(),
                                                     ringBackend.Operations.end(),
                                                     "transfer:" + std::to_string(prevPresented.CompletionId));
                const auto posPrevPresent = std::find(ringBackend.Operations.begin(),
                                                      ringBackend.Operations.end(),
                                                      "present:" + std::to_string(prevPresented.CompletionId));
                Require(posHud != ringBackend.Operations.end() &&
                            posNextSnap != ringBackend.Operations.end() &&
                            posHud < posNextSnap &&
                            posPrevResnap == ringBackend.Operations.end() &&
                            posPrevPresent != ringBackend.Operations.end(),
                        "composed triple-buffered ring frame must snapshot next ring buffer after HUD and "
                        "present prior ring buffer without unlisted fallback");
                prevPresented = nextXfer;
            }

            // Frame 5 (transition back wantCompose=true -> wantCompose=false):
            // prevPresented (Ring C, cid=1213) was live-only on Frame 4, so
            // before Frame 5's shared-VRAM lower pass clobbers 0x180b8000, the
            // scheduler must snapshot prevPresented strictly AFTER Frame 5's
            // upper HUD draw and BEFORE the lower draw with SharedColorTarget=true.
            ringBackend.Operations.clear();
            ringBackend.SnapshotSharedColorByCompletion.clear();
            const auto xferA5 = makeUpperXfer(1250U, 1261U, kRingA);
            ringScheduler.Capture(makeUpperDraw(
                1260U, 200.0F, 1U,
                Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene,
                Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld));
            ringScheduler.Capture(makeUpperDraw(
                1261U, 11.0F, 2U,
                Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui,
                Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Ui));
            ringScheduler.Capture(xferA5);
            ringScheduler.Capture(makeSharedLowerDraw(1262U));
            auto f5 = ringScheduler.FinishFrame(prevPresented);
            Require(f5.has_value(), "ring compose->shared frame missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s5;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*f5, s5), "ring compose->shared sample missing");
            ringScheduler.BeginPresentation(1250U);
            Require(ringScheduler.Execute(
                        ringBackend, s5, 18U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);
            const auto posHud5 = std::find(ringBackend.Operations.begin(),
                                           ringBackend.Operations.end(), "draw:1261");
            const auto posPreLowerSnap5 = std::find(ringBackend.Operations.begin(),
                                                    ringBackend.Operations.end(),
                                                    "transfer:" + std::to_string(prevPresented.CompletionId));
            const auto posLower5 = std::find(ringBackend.Operations.begin(),
                                             ringBackend.Operations.end(), "draw:1262");
            bool preLowerShared5 = false;
            for (const auto& [cid, shared] : ringBackend.SnapshotSharedColorByCompletion) {
                if (cid == prevPresented.CompletionId) {
                    preLowerShared5 = shared;
                }
            }
            Require(posHud5 != ringBackend.Operations.end() &&
                        posPreLowerSnap5 != ringBackend.Operations.end() &&
                        posLower5 != ringBackend.Operations.end() &&
                        posHud5 < posPreLowerSnap5 && posPreLowerSnap5 < posLower5 &&
                        preLowerShared5,
                    "transitioning back from wantCompose=true to shared-VRAM lower pass must "
                    "CoW-snapshot live-only TopTransfer after HUD and before lower draw");

            // Frame 6 (shared-target lower draw with WidePlacement == 1U, matching
            // widescreen shared-target lower draws from CtrWidescreenFilter):
            // re-establish live-only Ring A via compose pass, then transition back
            // to shared-VRAM lower pass whose lower draw carries WidePlacement=1U.
            {
                ringBackend.Operations.clear();
                const auto xferB6 = makeUpperXfer(1260U, 1272U, kRingB);
                ringScheduler.Capture(makeUpperDraw(
                    1270U, 200.0F, 1U,
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene,
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld));
                ringScheduler.Capture(makeUpperDraw(
                    1271U, 11.0F, 2U,
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui,
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Ui));
                ringScheduler.Capture(makeScratchLowerDraw(1272U));
                ringScheduler.Capture(xferB6);
                auto f6a = ringScheduler.FinishFrame(xferA5);
                Require(f6a.has_value(), "ring compose seed for WidePlacement=1U frame missing");
                Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s6a;
                Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*f6a, s6a), "ring sample 6a missing");
                ringScheduler.BeginPresentation(1260U);
                Require(ringScheduler.Execute(
                            ringBackend, s6a, 18U,
                            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                            true, &error),
                        error);

                // Transition frame: WidePlacement == 1U shared-target lower draw clobbering 0x180b8000.
                ringBackend.Operations.clear();
                ringBackend.SnapshotSharedColorByCompletion.clear();
                const auto xferC6 = makeUpperXfer(1265U, 1281U, kRingC);
                ringScheduler.Capture(makeUpperDraw(
                    1280U, 200.0F, 1U,
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene,
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld));
                ringScheduler.Capture(makeUpperDraw(
                    1281U, 11.0F, 2U,
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Ui,
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::Ui));
                ringScheduler.Capture(xferC6);
                auto wideLowerDraw = makeSharedLowerDraw(1282U);
                wideLowerDraw.State.Viewport.WidePlacement = 1U;
                ringScheduler.Capture(wideLowerDraw);
                auto f6b = ringScheduler.FinishFrame(xferB6);
                Require(f6b.has_value(), "ring WidePlacement=1U transition frame missing");
                Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s6b;
                Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*f6b, s6b), "ring sample 6b missing");
                ringScheduler.BeginPresentation(1265U);
                Require(ringScheduler.Execute(
                            ringBackend, s6b, 18U,
                            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                            true, &error),
                        error);
                const auto posHud6 = std::find(ringBackend.Operations.begin(),
                                               ringBackend.Operations.end(), "draw:1281");
                const auto posPreLowerSnap6 = std::find(ringBackend.Operations.begin(),
                                                        ringBackend.Operations.end(),
                                                        "transfer:" + std::to_string(xferB6.CompletionId));
                const auto posLower6 = std::find(ringBackend.Operations.begin(),
                                                 ringBackend.Operations.end(), "draw:1282");
                Require(posHud6 != ringBackend.Operations.end() &&
                            posPreLowerSnap6 != ringBackend.Operations.end() &&
                            posLower6 != ringBackend.Operations.end() &&
                            posHud6 < posPreLowerSnap6 && posPreLowerSnap6 < posLower6,
                        "widescreen shared-target lower draw (WidePlacement=1U) must trigger pre-lower "
                        "TopTransfer snapshot before clobbering shared upper color target");
            }

            // Frame 7: lower memory fill on a live-only prior top snapshot
            // (topPriorSnapshotLiveOnly == true) must also CoW-snapshot TopTransfer
            // strictly before the fill clears the shared color target.
            {
                ringBackend.Operations.clear();
                const auto xferA7 = makeUpperXfer(1270U, 1291U, kRingA);
                ringScheduler.Capture(makeUpperDraw(
                    1290U, 200.0F, 1U,
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene,
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld));
                ringScheduler.Capture(makeScratchLowerDraw(1291U));
                ringScheduler.Capture(xferA7);
                auto f7a = ringScheduler.FinishFrame(xferA5);
                Require(f7a.has_value(), "ring live-only fill seed frame missing");
                Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s7a;
                Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*f7a, s7a), "ring sample 7a missing");
                ringScheduler.BeginPresentation(1270U);
                Require(ringScheduler.Execute(
                            ringBackend, s7a, 18U,
                            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                            true, &error),
                        error);

                ringBackend.Operations.clear();
                Sm3dlNativeGame::Sm3dlPicaMemoryFillSubmission lowerFill{};
                lowerFill.BeforeDrawSubmissionId = 1300U;
                lowerFill.OrderCompletionId = 1271U;
                lowerFill.StartPhysicalAddress = kUpperColor;
                lowerFill.EndPhysicalAddress = kUpperColor + (256U * 416U * 4U);
                lowerFill.Value = 0U;
                lowerFill.Control = 0x201U;
                ringScheduler.Capture(lowerFill);
                auto wideLowerDraw7 = makeSharedLowerDraw(1300U);
                wideLowerDraw7.State.Viewport.WidePlacement = 1U;
                ringScheduler.Capture(wideLowerDraw7);
                auto f7b = ringScheduler.FinishFrame(xferA7);
                Require(f7b.has_value(), "ring live-only fill frame missing");
                Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s7b;
                Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*f7b, s7b), "ring sample 7b missing");
                ringScheduler.BeginPresentation(1275U);
                Require(ringScheduler.Execute(
                            ringBackend, s7b, 18U,
                            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                            true, &error),
                        error);
                const auto posSnap7 = std::find(ringBackend.Operations.begin(),
                                                ringBackend.Operations.end(),
                                                "transfer:" + std::to_string(xferA7.CompletionId));
                const auto posFill7 = std::find(ringBackend.Operations.begin(),
                                                ringBackend.Operations.end(),
                                                "fill:" + std::to_string(kUpperColor));
                Require(posSnap7 != ringBackend.Operations.end() &&
                            posFill7 != ringBackend.Operations.end() &&
                            posSnap7 < posFill7,
                        "lower memory fill on live-only shared color target must snapshot TopTransfer before clearing");
            }

            // Frame 8: On InterpolatedFrame and RepeatedFrame with !topInTransfers
            // and a single matching deferred primary upper-LCD ring transfer,
            // Execute promotes the freshly rendered deferred transfer to
            // effectiveTop (inheriting crop/PresentRect and updating
            // LastPresentedTopTransfer), while CurrentFrame keeps TopTransfer.
            {
                ringBackend.Operations.clear();
                const auto xferA8 = makeUpperXfer(1279U, 1309U, kRingA);
                const auto xferB8 = makeUpperXfer(1280U, 1310U, kRingB);
                auto priorTop8 = xferA8;
                priorTop8.ScanoutCropX = 4U;
                priorTop8.ScanoutCropY = 8U;
                priorTop8.ScanoutCropWidth = 232U;
                priorTop8.ScanoutCropHeight = 384U;
                priorTop8.PresentRectX = 0.05F;
                priorTop8.PresentRectY = 0.10F;
                priorTop8.PresentRectWidth = 0.90F;
                priorTop8.PresentRectHeight = 0.80F;
                priorTop8.PresentRoundMask = 0.25F;
                ringScheduler.Capture(makeUpperDraw(
                    1310U, 200.0F, 1U,
                    Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene,
                    Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld));
                ringScheduler.Capture(xferB8);
                auto f8 = ringScheduler.FinishFrame(priorTop8);
                Require(f8.has_value(), "ring interpolated deferred frame missing");
                Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s8;
                Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*f8, s8), "ring sample 8 missing");

                // Step (InterpolatedFrame): must present fresh xferB8, not stale xferA8!
                ringScheduler.BeginPresentation(1280U);
                Require(ringScheduler.Execute(
                            ringBackend, s8, 18U,
                            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::InterpolatedFrame,
                            true, &error),
                        error);
                const std::string presentB8 = "present:" + std::to_string(xferB8.CompletionId);
                const std::string presentA8 = "present:" + std::to_string(xferA8.CompletionId);
                Require(std::find(ringBackend.Operations.begin(), ringBackend.Operations.end(),
                                  presentB8) != ringBackend.Operations.end() &&
                            std::find(ringBackend.Operations.begin(), ringBackend.Operations.end(),
                                      presentA8) == ringBackend.Operations.end(),
                        "InterpolatedFrame must present freshly rendered deferred ring transfer instead of stale TopTransfer");
                Require(ringScheduler.LastPresentedTopTransfer().has_value() &&
                            ringScheduler.LastPresentedTopTransfer()->CompletionId == xferB8.CompletionId &&
                            ringScheduler.LastPresentedTopTransfer()->ScanoutCropX == 4U &&
                            ringScheduler.LastPresentedTopTransfer()->ScanoutCropHeight == 384U &&
                            ringScheduler.LastPresentedTopTransfer()->PresentRectWidth == 0.90F &&
                            ringScheduler.LastPresentedTopTransfer()->PresentRoundMask == 0.25F &&
                            ringScheduler.HasSnapshot(*ringScheduler.LastPresentedTopTransfer(), 18U),
                        "LastPresentedTopTransfer must carry promoted transfer with inherited crop/PresentRect and valid snapshot");

                // In-Between (RepeatedFrame): must ALSO present fresh xferB8!
                ringBackend.Operations.clear();
                ringScheduler.BeginPresentation(1281U);
                Require(ringScheduler.Execute(
                            ringBackend, s8, 18U,
                            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::RepeatedFrame,
                            true, &error),
                        error);
                Require(std::find(ringBackend.Operations.begin(), ringBackend.Operations.end(),
                                  presentB8) != ringBackend.Operations.end() &&
                            std::find(ringBackend.Operations.begin(), ringBackend.Operations.end(),
                                      presentA8) == ringBackend.Operations.end(),
                        "RepeatedFrame must present freshly rendered deferred ring transfer instead of stale TopTransfer");

                // CurrentFrame (30 FPS): keeps presenting priorTop8 (unchanged behavior).
                ringBackend.Operations.clear();
                ringScheduler.BeginPresentation(1282U);
                Require(ringScheduler.Execute(
                            ringBackend, s8, 18U,
                            Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                            true, &error),
                        error);
                Require(std::find(ringBackend.Operations.begin(), ringBackend.Operations.end(),
                                  presentA8) != ringBackend.Operations.end() &&
                            std::find(ringBackend.Operations.begin(), ringBackend.Operations.end(),
                                      presentB8) == ringBackend.Operations.end() &&
                            ringScheduler.LastPresentedTopTransfer().has_value() &&
                            ringScheduler.LastPresentedTopTransfer()->CompletionId == xferA8.CompletionId,
                        "CurrentFrame must preserve priorTop8 presentation semantics");
            }
        }

        // 3k) Contiguous RGB8 240x400 LCD double-buffer ring packed directly
        //     before the 3D color target (0x18000000 + 0x46500 = 0x18046500,
        //     0x18046500 + 0x46500 = 0x1808CA00): exact 3 BPP output sizing
        //     must prevent false TransferOutputRead overlap with 0x1808CA00 so
        //     both InterpolatedFrame and RepeatedFrame promote 0x18046500 cleanly
        //     instead of freezing on the stale 0x18000000 snapshot.
        {
            RecordingBackend rgb8Backend;
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler rgb8Scheduler;
            rgb8Scheduler.SetBottomDisplayTransferNeeded(false);

            constexpr uint32_t kRgb8RingA = 0x18000000U;
            constexpr uint32_t kRgb8RingB = 0x18046500U; // 0x18000000 + 240 * 400 * 3
            constexpr uint32_t kRgb8Color = 0x1808CA00U; // 0x18046500 + 240 * 400 * 3
            constexpr uint32_t kRgb8Depth = 0x183FD200U;
            constexpr uint32_t kRgb8OutFlags = 0x00001000U; // output format 1 (RGB8 = 3 BPP)

            auto makeRgb8Draw = [&](uint64_t subId) {
                auto d = MakeDrawPlan(subId, kRgb8Color);
                d.State.Framebuffer.DepthPhysicalAddress = kRgb8Depth;
                d.State.Framebuffer.Width = 240U;
                d.State.Framebuffer.Height = 400U;
                d.State.Framebuffer.ColorFormat = 0U;
                d.State.Framebuffer.ColorWriteEnabled = true;
                d.State.Viewport.HalfWidth = 120.0F;
                d.State.Viewport.HalfHeight = 200.0F;
                d.State.Viewport.WidePlacement = 1U;
                d.CompositionDomain = Sm3dlNativeGame::Sm3dlPicaCompositionDomain::Scene;
                d.Composition.Layer = Sm3dlNativeGame::Sm3dlPicaCompositionLayer::OpaqueWorld;
                return d;
            };
            auto makeRgb8Xfer = [&](uint64_t cid, uint64_t afterSub, uint32_t outAddr) {
                auto t = topTr;
                t.CompletionId = cid;
                t.AfterDrawSubmissionId = afterSub;
                t.InputPhysicalAddress = kRgb8Color;
                t.OutputPhysicalAddress = outAddr;
                t.Transfer.InputSize = 240U | (400U << 16U);
                t.Transfer.OutputSize = 240U | (400U << 16U);
                t.Transfer.Flags = kRgb8OutFlags;
                return t;
            };

            // Seed Ring A (0x18000000) so HasSnapshot(xferA) is true.
            const auto xferA = makeRgb8Xfer(1400U, 1400U, kRgb8RingA);
            rgb8Scheduler.Capture(makeRgb8Draw(1400U));
            rgb8Scheduler.Capture(xferA);
            auto seedFrame = rgb8Scheduler.FinishFrame(xferA);
            Require(seedFrame.has_value(), "rgb8 adjacent ring seed frame missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample seedSample;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*seedFrame, seedSample),
                    "rgb8 adjacent ring seed sample missing");
            rgb8Scheduler.BeginPresentation(1400U);
            Require(rgb8Scheduler.Execute(
                        rgb8Backend, seedSample, 18U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        true, &error),
                    error);
            Require(rgb8Scheduler.HasSnapshot(xferA, 18U),
                    "rgb8 adjacent ring seed must snapshot 0x18000000");

            // Next guest frame draws to 0x1808CA00 and transfers RGB8 to 0x18046500
            // while GSP still presents prior 0x18000000.
            const auto xferB = makeRgb8Xfer(1401U, 1401U, kRgb8RingB);
            rgb8Scheduler.Capture(makeRgb8Draw(1401U));
            rgb8Scheduler.Capture(xferB);
            auto nextFrame = rgb8Scheduler.FinishFrame(xferA);
            Require(nextFrame.has_value(), "rgb8 adjacent ring next frame missing");
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample nextSample;
            Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*nextFrame, nextSample),
                    "rgb8 adjacent ring next sample missing");

            const std::string presentA = "present:" + std::to_string(xferA.CompletionId);
            const std::string presentB = "present:" + std::to_string(xferB.CompletionId);

            // InterpolatedFrame (Step) must promote and present xferB (0x18046500).
            rgb8Backend.Operations.clear();
            rgb8Scheduler.BeginPresentation(1401U);
            Require(rgb8Scheduler.Execute(
                        rgb8Backend, nextSample, 18U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::InterpolatedFrame,
                        true, &error),
                    error);
            Require(std::find(rgb8Backend.Operations.begin(), rgb8Backend.Operations.end(),
                              presentB) != rgb8Backend.Operations.end() &&
                        std::find(rgb8Backend.Operations.begin(), rgb8Backend.Operations.end(),
                                  presentA) == rgb8Backend.Operations.end(),
                    "contiguous RGB8 0x18046500 before 0x1808CA00 must promote on InterpolatedFrame");

            // RepeatedFrame (In-Between) must also promote and present xferB (0x18046500).
            rgb8Backend.Operations.clear();
            rgb8Scheduler.BeginPresentation(1402U);
            Require(rgb8Scheduler.Execute(
                        rgb8Backend, nextSample, 18U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::RepeatedFrame,
                        true, &error),
                    error);
            Require(std::find(rgb8Backend.Operations.begin(), rgb8Backend.Operations.end(),
                              presentB) != rgb8Backend.Operations.end() &&
                        std::find(rgb8Backend.Operations.begin(), rgb8Backend.Operations.end(),
                                  presentA) == rgb8Backend.Operations.end(),
                    "contiguous RGB8 0x18046500 before 0x1808CA00 must promote on RepeatedFrame");
        }

        // 4) A lower transfer reading a shared 240x400 color target that received only
        //    primary upper-screen draws (no lower draws or clears) must NOT overwrite
        //    the lower display snapshot with the upper screen.
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler guardScheduler;
        FakePicaRenderBackend guardBackend;
        auto upperOnlyDraw = MakeDrawPlan(1001U, 0x18600000U);
        upperOnlyDraw.State.Framebuffer.Width = 240U;
        upperOnlyDraw.State.Framebuffer.Height = 400U;
        upperOnlyDraw.State.Framebuffer.ColorWriteEnabled = true;
        upperOnlyDraw.State.Viewport.HalfWidth = 120.0F;
        upperOnlyDraw.State.Viewport.HalfHeight = 200.0F;
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission guardTop{};
        guardTop.CompletionId = 1041U;
        guardTop.AfterDrawSubmissionId = 1001U;
        guardTop.InputPhysicalAddress = 0x18600000U;
        guardTop.OutputPhysicalAddress = 0x18300000U;
        guardTop.Transfer.InputSize = (400U << 16U) | 240U;
        guardTop.Transfer.OutputSize = (400U << 16U) | 240U;
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission guardBottom{};
        guardBottom.CompletionId = 1042U;
        guardBottom.AfterDrawSubmissionId = 1001U;
        guardBottom.InputPhysicalAddress = 0x18600000U;
        guardBottom.OutputPhysicalAddress = 0x1835DC00U;
        guardBottom.Transfer.InputSize = (320U << 16U) | 240U;
        guardBottom.Transfer.OutputSize = (320U << 16U) | 240U;
        guardScheduler.Capture(upperOnlyDraw);
        guardScheduler.Capture(guardTop);
        guardScheduler.Capture(guardBottom);
        const auto guardFrame = guardScheduler.FinishFrame(guardTop);
        Require(guardFrame.has_value(), "guard frame finished");
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample guardSample;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*guardFrame, guardSample), "guard sample");
        guardScheduler.SetBottomDisplayTransferNeeded(true);
        guardScheduler.BeginPresentation(1000U);
        Require(guardScheduler.Execute(
                    guardBackend, guardSample, 12U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, &error),
                error);
        Require(guardScheduler.HasSnapshot(guardTop, 12U) &&
                    !guardScheduler.HasSnapshot(guardBottom, 12U),
                "lower transfer must not copy an un-cleared upper-only shared target into the lower display");
    }

    // Fix 6: HasUncapturedRawCopy deduplicates multiple raw TextureCopy transfers
    // writing to the same OutputPhysicalAddress within one frame (writing
    // 0x18148200 twice with C1 < C2), checking only the last copy per address so
    // level=dropped never double-renders the previous frame at 2x GPU cost.
    {
        RecordingBackend rawDedupBackend;
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler rawDedupScheduler;
        auto draw = plan;
        draw.SubmissionId = 1U;
        draw.State.Framebuffer.ColorPhysicalAddress = 0x1808CA00U;
        draw.State.Framebuffer.Width = 240U;
        draw.State.Framebuffer.Height = 400U;
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission copy1{};
        copy1.CompletionId = 11U;
        copy1.AfterDrawSubmissionId = 1U;
        copy1.InputPhysicalAddress = 0x180EA600U;
        copy1.OutputPhysicalAddress = 0x18148200U;
        copy1.Transfer.InputSize = (128U << 16U) | 128U;
        copy1.Transfer.OutputSize = (128U << 16U) | 128U;
        copy1.Transfer.TextureCopyBytes = 128U * 128U * 2U;

        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission copy2 = copy1;
        copy2.CompletionId = 12U;

        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission topXfer{};
        topXfer.CompletionId = 13U;
        topXfer.AfterDrawSubmissionId = 1U;
        topXfer.InputPhysicalAddress = 0x1808CA00U;
        topXfer.OutputPhysicalAddress = 0x18400000U;
        topXfer.Transfer.InputSize = (400U << 16U) | 240U;
        topXfer.Transfer.OutputSize = (400U << 16U) | 240U;
        topXfer.SignalInterrupt = true;

        rawDedupScheduler.Capture(draw);
        rawDedupScheduler.Capture(copy1);
        rawDedupScheduler.Capture(copy2);
        rawDedupScheduler.Capture(topXfer);
        const auto dedupFrame = rawDedupScheduler.FinishFrame(topXfer);
        Require(dedupFrame.has_value(), "raw copy dedup frame finished");
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample dedupSample;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*dedupFrame, dedupSample),
                "raw copy dedup sample");
        rawDedupScheduler.BeginPresentation(1000U);
        Require(rawDedupScheduler.Execute(
                    rawDedupBackend, dedupSample, 2U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, &error),
                error);
        Require(!rawDedupScheduler.HasSnapshot(copy1, 2U) &&
                    rawDedupScheduler.HasSnapshot(copy2, 2U),
                "mSnapshotCompletions stores final raw copy C2 overwriting C1 at 0x18148200");
        Require(!rawDedupScheduler.HasUncapturedRawCopy(dedupFrame->DisplayTransfers, 2U),
                "HasUncapturedRawCopy must treat frame with C1<C2 to same output address as captured");

        // Adding a distinct uncaptured output address must report uncaptured == true.
        auto withMissing = dedupFrame->DisplayTransfers;
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission copy3 = copy2;
        copy3.CompletionId = 14U;
        copy3.OutputPhysicalAddress = 0x18538A00U;
        withMissing.push_back(copy3);
        Require(rawDedupScheduler.HasUncapturedRawCopy(withMissing, 2U),
                "HasUncapturedRawCopy must return true when another output address is uncaptured");

        // Appending a newer uncaptured C4 overwriting 0x18148200 must also report true.
        auto withNewer = dedupFrame->DisplayTransfers;
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission copy4 = copy2;
        copy4.CompletionId = 15U;
        withNewer.push_back(copy4);
        Require(rawDedupScheduler.HasUncapturedRawCopy(withNewer, 2U),
                "HasUncapturedRawCopy must return true when a newer copy to the same address is uncaptured");
    }

    // Fix 8: On a triple-buffered shared-target scene (!topInTransfers), an
    // unpresented, unread right-eye upper LCD transfer overwritten later by a
    // lower-screen draw must be skipped while the primary left-eye ring slot
    // still executes in order.
    {
        RecordingBackend reSkipBackend;
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler reSkipScheduler;
        reSkipScheduler.SetBottomDisplayTransferNeeded(true);
        auto makeDraw = [&plan](uint64_t subId, uint32_t colorAddr) {
            auto d = plan;
            d.SubmissionId = subId;
            d.State.Framebuffer.ColorPhysicalAddress = colorAddr;
            d.State.Framebuffer.Width = 240U;
            d.State.Framebuffer.Height = 400U;
            d.State.Framebuffer.ColorWriteEnabled = true;
            return d;
        };
        auto makeUpper = [](uint64_t compId, uint64_t afterSub, uint32_t inAddr, uint32_t outAddr) {
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission t{};
            t.CompletionId = compId;
            t.AfterDrawSubmissionId = afterSub;
            t.InputPhysicalAddress = inAddr;
            t.OutputPhysicalAddress = outAddr;
            t.Transfer.InputSize = (400U << 16U) | 240U;
            t.Transfer.OutputSize = (400U << 16U) | 240U;
            t.Transfer.Flags = 0x00002000U;
            t.SignalInterrupt = true;
            return t;
        };
        // Seed ring slot A (0x18300000) on frame 0 so frame 1 presents A while
        // producing left-eye slot B (0x18346500) + right-eye (0x18400000) before lower draw.
        const auto d0 = makeDraw(1U, 0x180B8000U);
        const auto topA = makeUpper(10U, 1U, 0x180B8000U, 0x18300000U);
        reSkipScheduler.Capture(d0);
        reSkipScheduler.Capture(topA);
        const auto f0 = reSkipScheduler.FinishFrame(topA);
        Require(f0.has_value(), "right-eye skip seed frame 0");
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s0;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*f0, s0), "right-eye skip sample 0");
        reSkipScheduler.BeginPresentation(1U);
        Require(reSkipScheduler.Execute(
                    reSkipBackend, s0, 21U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, &error),
                error);

        const auto dLeft = makeDraw(2U, 0x180B8000U);
        const auto leftB = makeUpper(11U, 2U, 0x180B8000U, 0x18346500U);
        const auto rightEye = makeUpper(12U, 2U, 0x180B8000U, 0x18400000U);
        auto dLower = makeDraw(3U, 0x180B8000U);
        dLower.State.Framebuffer.Height = 320U;
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission lowerXfer{};
        lowerXfer.CompletionId = 13U;
        lowerXfer.AfterDrawSubmissionId = 3U;
        lowerXfer.InputPhysicalAddress = 0x180B8000U;
        lowerXfer.OutputPhysicalAddress = 0x18500000U;
        lowerXfer.Transfer.InputSize = (320U << 16U) | 240U;
        lowerXfer.Transfer.OutputSize = (320U << 16U) | 240U;
        lowerXfer.SignalInterrupt = true;

        reSkipScheduler.Capture(dLeft);
        reSkipScheduler.Capture(leftB);
        reSkipScheduler.Capture(rightEye);
        reSkipScheduler.Capture(dLower);
        reSkipScheduler.Capture(lowerXfer);
        const auto f1 = reSkipScheduler.FinishFrame(topA);
        Require(f1.has_value(), "right-eye skip frame 1");
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample s1;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*f1, s1), "right-eye skip sample 1");
        reSkipScheduler.BeginPresentation(2U);
        Require(reSkipScheduler.Execute(
                    reSkipBackend, s1, 21U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, &error),
                error);
        Require(reSkipScheduler.HasSnapshot(leftB, 21U) &&
                    !reSkipScheduler.HasSnapshot(rightEye, 21U) &&
                    reSkipScheduler.HasSnapshot(lowerXfer, 21U),
                "unpresented right-eye upper LCD transfer overwritten by lower draw must be skipped while deferred left-eye ring slot executes");
    }

    // Bridge packing and zero-copy fast path for canonicalize_normquat (offset 8).
    {
        struct RestoreTitleIdentity {
            StarboardCtr::TitleIdentity Saved = StarboardCtr::GetTitleIdentity();
            ~RestoreTitleIdentity() { StarboardCtr::SetTitleIdentity(Saved); }
        } restoreTitleIdentity;

        struct CaptureVertexUniformBackend final : Sm3dl::Renderer::PicaRenderBackend {
            std::vector<uint8_t> Vertex;
            const uint8_t* VertexPtr = nullptr;
            bool NormquatCanonicalized = false;
            bool FragmentLightingEnabled = false;
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView& draw,
                                std::string*) override {
                VertexPtr = draw.VertexUniformBytes.data();
                Vertex.assign(draw.VertexUniformBytes.begin(),
                              draw.VertexUniformBytes.end());
                NormquatCanonicalized = draw.NormquatCanonicalized;
                FragmentLightingEnabled = draw.FragmentLightingEnabled;
                return true;
            }
            bool ClearPicaRenderTarget(uint64_t, uint32_t, std::string*) override { return true; }
            bool SubmitPicaMemoryFill(const Sm3dl::Renderer::PicaMemoryFillView&,
                                      std::string*) override { return true; }
            bool SubmitPicaDisplayTransfer(const Sm3dl::Renderer::PicaDisplayTransferView&,
                                           std::string*) override { return true; }
        } cap;

        const auto readPackedCanon = [&]() -> int32_t {
            int32_t val = -1;
            std::memcpy(&val,
                        cap.Vertex.data() +
                            Fast::Sm3dl::kPicaPackedVertexCanonicalizeNormquatOffset,
                        sizeof(val));
            return val;
        };
        const auto readPackedPad = [&]() -> uint32_t {
            uint32_t val = 0xDEADBEEFU;
            std::memcpy(&val,
                        cap.Vertex.data() +
                            Fast::Sm3dl::kPicaPackedVertexCanonicalizeNormquatOffset +
                            sizeof(int32_t),
                        sizeof(val));
            return val;
        };

        auto litPlan = firstPlan;
        litPlan.State.Framebuffer.Flipped = true;
        litPlan.VertexShader.Uniforms.FlipViewport = 1;
        litPlan.VertexShader.Uniforms.CanonicalizeNormquat = 0;
        litPlan.VertexShader.Uniforms.PaddingZero = 0U;
        litPlan.FragmentFeatures.FragmentLightingEnabled = true;
        litPlan.FragmentFeatures.FragmentLighting.SchemaVersion =
            Sm3dl::Renderer::kPicaFragmentLightingLayoutSchemaVersion;
        litPlan.FragmentFeatures.FragmentLighting.BumpMode =
            Sm3dl::Renderer::PicaFragmentLightingBumpMode::None;
        litPlan.FragmentFeatures.FragmentLighting.ActiveLightCount = 1U;
        litPlan.FragmentFeatures.FragmentLighting.EnvironmentConfiguration = 0U;
        litPlan.FragmentShader.Uniforms.ProgramRevision = 1U;
        litPlan.FragmentShader.Uniforms.LightingProgram = {};
        litPlan.FragmentShader.Uniforms.LightingProgram.Control = {1U, 0U, 0U, 0U};

        // 1. Title flag OFF -> packed word is 0 even for lit non-bump non-tangent draw.
        {
            auto id = restoreTitleIdentity.Saved;
            id.CanonicalizeVertexNormalQuaternion = false;
            StarboardCtr::SetTitleIdentity(id);
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, litPlan, &error), error);
            Require(readPackedCanon() == 0 && readPackedPad() == 0U &&
                        !cap.NormquatCanonicalized && cap.FragmentLightingEnabled,
                    "title flag off must pack canonicalize_normquat=0 and expose NormquatCanonicalized=false");
            Require(cap.VertexPtr == reinterpret_cast<const uint8_t*>(&litPlan.VertexShader.Uniforms),
                    "title flag off with matching header must hit zero-copy path");
        }

        // 2. Title flag ON:
        {
            auto id = restoreTitleIdentity.Saved;
            id.CanonicalizeVertexNormalQuaternion = true;
            StarboardCtr::SetTitleIdentity(id);

            // 2a. Lit non-bump non-tangent draw -> 1 (falls back to scratch when state had 0).
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, litPlan, &error), error);
            Require(readPackedCanon() == 1 && readPackedPad() == 0U &&
                        cap.NormquatCanonicalized && cap.FragmentLightingEnabled,
                    "lit non-bump non-tangent draw must pack canonicalize_normquat=1 and expose NormquatCanonicalized=true");
            Require(cap.VertexPtr != reinterpret_cast<const uint8_t*>(&litPlan.VertexShader.Uniforms),
                    "mismatched CanonicalizeNormquat=0 vs canon=1 must pack into scratch");

            // 2b. Pre-populated CanonicalizeNormquat=1 hits zero-copy fast path.
            litPlan.VertexShader.Uniforms.CanonicalizeNormquat = 1;
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, litPlan, &error), error);
            Require(readPackedCanon() == 1 && readPackedPad() == 0U,
                    "zero-copy lit draw must expose canonicalize_normquat=1");
            Require(cap.VertexPtr == reinterpret_cast<const uint8_t*>(&litPlan.VertexShader.Uniforms),
                    "matching FlipViewport + CanonicalizeNormquat=1 must hit zero-copy fast path");

            // 2c. Unlit draw -> 0.
            auto unlitPlan = litPlan;
            unlitPlan.FragmentFeatures.FragmentLightingEnabled = false;
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, unlitPlan, &error), error);
            Require(readPackedCanon() == 0 && !cap.NormquatCanonicalized && !cap.FragmentLightingEnabled,
                    "unlit draw must pack canonicalize_normquat=0 and expose FragmentLightingEnabled=false");

            // 2d. Bump-mapped draws (NormalMap=1 and TangentMap=2) -> 0.
            auto bumpNormalPlan = litPlan;
            bumpNormalPlan.FragmentShader.Uniforms.LightingProgram.Control[3] = (1U << 4U);
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, bumpNormalPlan, &error), error);
            Require(readPackedCanon() == 0,
                    "bumpMode=1 (NormalMap) must pack canonicalize_normquat=0");

            auto bumpTangentPlan = litPlan;
            bumpTangentPlan.FragmentShader.Uniforms.LightingProgram.Control[3] = (2U << 4U);
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, bumpTangentPlan, &error), error);
            Require(readPackedCanon() == 0,
                    "bumpMode=2 (TangentMap) must pack canonicalize_normquat=0");

            auto bumpFeaturePlan = litPlan;
            bumpFeaturePlan.FragmentFeatures.FragmentLighting.BumpMode =
                Sm3dl::Renderer::PicaFragmentLightingBumpMode::NormalMap;
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, bumpFeaturePlan, &error), error);
            Require(readPackedCanon() == 0 && !cap.NormquatCanonicalized && cap.FragmentLightingEnabled,
                    "FragmentFeatures BumpMode!=None must pack canonicalize_normquat=0 and expose NormquatCanonicalized=false");

            // 2e. Anisotropic envConfig=8 with enabled CosinePhi (input 5) LUT -> 0.
            auto anisoPlan = litPlan;
            anisoPlan.FragmentShader.Uniforms.LightingProgram.Control = {1U, 8U, 0U, 0U};
            anisoPlan.FragmentShader.Uniforms.LightingProgram.Luts[0] = {5.0F, 1.0F, 1.0F, 1.0F};
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, anisoPlan, &error), error);
            Require(readPackedCanon() == 0,
                    "envConfig=8 with enabled CosinePhi LUT must pack canonicalize_normquat=0");

            // 2f. envConfig=8 where the CosinePhi LUT is disabled (Luts[0][3] == 0) -> 1.
            anisoPlan.FragmentShader.Uniforms.LightingProgram.Luts[0] = {5.0F, 1.0F, 1.0F, 0.0F};
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, anisoPlan, &error), error);
            Require(readPackedCanon() == 1,
                    "envConfig=8 with disabled CosinePhi LUT must pack canonicalize_normquat=1");

            // 2g. envConfig=8 with spot light (Lights[0][1] & 32) and spot LUT input 5 -> 0.
            auto spotAnisoPlan = litPlan;
            spotAnisoPlan.FragmentShader.Uniforms.LightingProgram.Control = {1U, 8U, 0U, 0U};
            spotAnisoPlan.FragmentShader.Uniforms.LightingProgram.Lights[0] = {0U, 32U, 0U, 0U};
            spotAnisoPlan.FragmentShader.Uniforms.LightingProgram.Luts[2] = {5.0F, 1.0F, 1.0F, 1.0F};
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, spotAnisoPlan, &error), error);
            Require(readPackedCanon() == 0,
                    "envConfig=8 with spot light CosinePhi LUT must pack canonicalize_normquat=0");

            // 2h. Minimal-plan (ProgramRevision == kSm3dlPicaProgramUnusedRevision) fallback.
            auto minimalLitPlan = litPlan;
            minimalLitPlan.FragmentShader.Uniforms.ProgramRevision =
                Sm3dlNativeGame::kSm3dlPicaProgramUnusedRevision;
            minimalLitPlan.FragmentShader.Uniforms.LightingProgram.Control = {99U, 8U, 3U, (1U << 4U)}; // stale
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, minimalLitPlan, &error), error);
            Require(readPackedCanon() == 1,
                    "minimal-plan lit non-bump draw must ignore stale LightingProgram and pack 1");
            minimalLitPlan.FragmentFeatures.FragmentLighting.EnvironmentConfiguration = 8U;
            minimalLitPlan.FragmentFeatures.FragmentLighting.LutSamplers[0].Input =
                Sm3dl::Renderer::PicaFragmentLightingLutInput::CosinePhi;
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, minimalLitPlan, &error), error);
            Require(readPackedCanon() == 0,
                    "minimal-plan envConfig=8 CosinePhi draw must conservatively pack 0");
        }
    }

    // Chained 240x400 raw TextureCopy -> Block-to-Linear CopyDisplayTransfer ->
    // Linear-to-Block CopyDisplayTransfer must NEVER be misclassified as an
    // unpresented upper/lower LCD transfer, must survive PlanDeadUpperSkip and
    // presentation transfer pruning, must be detected by HasUncapturedRawCopy,
    // and must be collected by CollectSm3dlPicaFrameCopyReferences.
    {
        RecordingBackend chainBackend;
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler chainScheduler;
        chainScheduler.SetBottomDisplayTransferNeeded(false);

        auto dUpper = plan;
        dUpper.SubmissionId = 1U;
        dUpper.State.Framebuffer.ColorPhysicalAddress = 0x18000000U;
        dUpper.State.Framebuffer.Width = 240U;
        dUpper.State.Framebuffer.Height = 400U;
        dUpper.State.Framebuffer.ColorWriteEnabled = true;

        // C1: Raw TextureCopy 240x400 (0x18000000 -> 0x18400000).
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission rawC1{};
        rawC1.CompletionId = 50U;
        rawC1.AfterDrawSubmissionId = 1U;
        rawC1.InputPhysicalAddress = 0x18000000U;
        rawC1.OutputPhysicalAddress = 0x18400000U;
        rawC1.Transfer.Flags = 0x00000008U;
        rawC1.Transfer.TextureCopyBytes = 240U * 400U * 4U;
        rawC1.SignalInterrupt = true;

        // C2: Block-to-Linear CopyDisplayTransfer 240x400 (0x18400000 -> 0x18480000)
        // referencing C1; has dontSwizzle=0 and 240x400 output just like upper LCD.
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission b2lC2{};
        b2lC2.CompletionId = 51U;
        b2lC2.AfterDrawSubmissionId = 1U;
        b2lC2.InputPhysicalAddress = 0x18400000U;
        b2lC2.OutputPhysicalAddress = 0x18480000U;
        b2lC2.Transfer.InputSize = (400U << 16U) | 240U;
        b2lC2.Transfer.OutputSize = (400U << 16U) | 240U;
        b2lC2.Transfer.Flags = 0x00000000U;
        b2lC2.SignalInterrupt = true;
        b2lC2.InputCopyReferences = {{50U, 1U, 0x18400000U, 240U * 400U * 4U}};

        // C3: Linear-to-Block CopyDisplayTransfer 240x400 (0x18480000 -> 0x18500000)
        // referencing C2.
        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission l2bC3{};
        l2bC3.CompletionId = 52U;
        l2bC3.AfterDrawSubmissionId = 1U;
        l2bC3.InputPhysicalAddress = 0x18480000U;
        l2bC3.OutputPhysicalAddress = 0x18500000U;
        l2bC3.Transfer.InputSize = (400U << 16U) | 240U;
        l2bC3.Transfer.OutputSize = (400U << 16U) | 240U;
        l2bC3.Transfer.Flags = 0x00000002U;
        l2bC3.SignalInterrupt = true;
        l2bC3.InputCopyReferences = {{51U, 1U, 0x18480000U, 240U * 400U * 4U}};

        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission topLcd{};
        topLcd.CompletionId = 53U;
        topLcd.AfterDrawSubmissionId = 1U;
        topLcd.InputPhysicalAddress = 0x18000000U;
        topLcd.OutputPhysicalAddress = 0x18300000U;
        topLcd.Transfer.InputSize = (400U << 16U) | 240U;
        topLcd.Transfer.OutputSize = (400U << 16U) | 240U;
        topLcd.Transfer.Flags = 0x00002000U;
        topLcd.SignalInterrupt = true;

        chainScheduler.Capture(dUpper);
        chainScheduler.Capture(rawC1);
        chainScheduler.Capture(b2lC2);
        chainScheduler.Capture(l2bC3);
        chainScheduler.Capture(topLcd);
        Require(chainScheduler.PendingDisplayTransfers().size() == 4U,
                "PendingDisplayTransfers must expose queued copy display transfers for pinning");
        const auto chainFrame = chainScheduler.FinishFrame(topLcd);
        Require(chainFrame.has_value(), "chained B2L/L2B copy frame finished");

        // CollectSm3dlPicaFrameCopyReferences must include transfer.InputCopyReferences.
        std::vector<Fast::Renderer3ds::PicaTextureCopyReference> frameRefs;
        Sm3dlNativeGame::CollectSm3dlPicaFrameCopyReferences(*chainFrame, frameRefs);
        bool sawC1 = false, sawC2 = false;
        for (const auto& ref : frameRefs) {
            if (ref.CompletionId == 50U) sawC1 = true;
            if (ref.CompletionId == 51U) sawC2 = true;
        }
        Require(sawC1 && sawC2,
                "CollectSm3dlPicaFrameCopyReferences must collect DisplayTransfer InputCopyReferences");

        // HasUncapturedRawCopy must see uncaptured B2L/L2B copy display transfers too.
        Require(chainScheduler.HasUncapturedRawCopy(chainFrame->DisplayTransfers, 2U),
                "HasUncapturedRawCopy must return true before B2L/L2B chain executes");
        const std::array<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission, 1> onlyB2l{b2lC2};
        Require(chainScheduler.HasUncapturedRawCopy(onlyB2l, 2U),
                "HasUncapturedRawCopy must detect uncaptured CopyDisplayTransfer even when TextureCopyBytes==0");

        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample chainSample;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*chainFrame, chainSample),
                "chained B2L/L2B sample");
        chainScheduler.BeginPresentation(1U);
        Require(chainScheduler.Execute(
                    chainBackend, chainSample, 2U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, &error),
                error);
        Require(chainScheduler.HasSnapshot(rawC1, 2U) &&
                    chainScheduler.HasSnapshot(b2lC2, 2U) &&
                    chainScheduler.HasSnapshot(l2bC3, 2U),
                "Execute must submit C1 raw copy + C2 240x400 B2L + C3 240x400 L2B without dropping C2 as upper LCD");
        Require(!chainScheduler.HasUncapturedRawCopy(chainFrame->DisplayTransfers, 2U),
                "HasUncapturedRawCopy must clear once C1, C2, and C3 have all executed");
    }

    // Wave 13B-1 (4B): SubpixelShiftX/Y must apply pure viewport translation
    // without resizing ViewportWidth/ViewportHeight, matching MeasureOrthoScreenBounds sign.
    {
        struct CaptureViewportBackend final : Sm3dl::Renderer::PicaRenderBackend {
            float ViewportX = 0.0F;
            float ViewportY = 0.0F;
            float ViewportWidth = 0.0F;
            float ViewportHeight = 0.0F;
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView& draw,
                                std::string*) override {
                ViewportX = draw.ViewportX;
                ViewportY = draw.ViewportY;
                ViewportWidth = draw.ViewportWidth;
                ViewportHeight = draw.ViewportHeight;
                return true;
            }
            bool ClearPicaRenderTarget(uint64_t, uint32_t, std::string*) override { return true; }
            bool SubmitPicaMemoryFill(const Sm3dl::Renderer::PicaMemoryFillView&, std::string*) override {
                return true;
            }
            bool SubmitPicaDisplayTransfer(const Sm3dl::Renderer::PicaDisplayTransferView&, std::string*) override {
                return true;
            }
        } vpBackend;

        auto shiftedPlan = firstPlan;
        shiftedPlan.State.Viewport.CornerX = 0;
        shiftedPlan.State.Viewport.CornerY = 0;
        shiftedPlan.State.Viewport.HalfWidth = 120.0F;
        shiftedPlan.State.Viewport.HalfHeight = 200.0F;
        // Positive shift (quad shifted -0.5 in PICA fbX/fbY => top=+0.5, bottom=240.5 => shiftX=+0.5).
        shiftedPlan.State.Viewport.SubpixelShiftX = 0.5F;
        shiftedPlan.State.Viewport.SubpixelShiftY = 0.25F;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(vpBackend, shiftedPlan, &error), error);
        Require(std::fabs(vpBackend.ViewportX - 0.5F) < 1e-5F &&
                    std::fabs(vpBackend.ViewportY - 0.25F) < 1e-5F &&
                    std::fabs(vpBackend.ViewportWidth - 240.0F) < 1e-5F &&
                    std::fabs(vpBackend.ViewportHeight - 400.0F) < 1e-5F,
                "positive SubpixelShiftX/Y must purely translate viewport without resizing");

        // Negative shift (quad shifted +0.5 in PICA fbX/fbY => top=-0.5, bottom=239.5 => shiftX=-0.5).
        shiftedPlan.State.Viewport.SubpixelShiftX = -0.5F;
        shiftedPlan.State.Viewport.SubpixelShiftY = -0.375F;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(vpBackend, shiftedPlan, &error), error);
        Require(std::fabs(vpBackend.ViewportX - (-0.5F)) < 1e-5F &&
                    std::fabs(vpBackend.ViewportY - (-0.375F)) < 1e-5F &&
                    std::fabs(vpBackend.ViewportWidth - 240.0F) < 1e-5F &&
                    std::fabs(vpBackend.ViewportHeight - 400.0F) < 1e-5F,
                "negative SubpixelShiftX/Y must purely translate viewport without resizing");
    }

    // Wave 21B: NotifySm3dlPicaDepthPrepassSceneChange() must be lock-free
    // atomic (deferred until consumed on the render thread) so Core-0 stage
    // transitions never race Core-2's DepthPrepassTuner.
    {
        Sm3dlNativeGame::SetSm3dlPicaDepthPrepassMenuValue(0); // Auto
        // Drive the auto tuner from Idle -> Trial -> Hold(A) where plain A
        // (13.0 ms >= EnterMs 12.5 ms) beats prepass B (15.0 ms).
        for (int i = 0; i < 6; ++i) {
            Sm3dlNativeGame::ObserveSm3dlPicaDepthPrepassGpuTime(false, 13.0);
        }
        for (int i = 0; i < 16; ++i) {
            Sm3dlNativeGame::ObserveSm3dlPicaDepthPrepassGpuTime(false, 13.0);
            Sm3dlNativeGame::ObserveSm3dlPicaDepthPrepassGpuTime(true, 15.0);
        }
        const std::string beforeNotify = Sm3dlNativeGame::Sm3dlPicaDepthPrepassAutoReport();
        Require(beforeNotify.find("prepass_state=2") != std::string::npos &&
                    beforeNotify.find("prepass_on=0") != std::string::npos,
                "prepass auto tuner must settle in Hold(A) before scene-change test: " + beforeNotify);

        // Notify from a separate thread; snapshot must stay untouched until the
        // consumer thread consumes the atomic generation counter.
        std::thread notifier([] {
            Sm3dlNativeGame::NotifySm3dlPicaDepthPrepassSceneChange();
        });
        notifier.join();
        const std::string rightAfterNotify = Sm3dlNativeGame::Sm3dlPicaDepthPrepassAutoReport();
        Require(rightAfterNotify.find("prepass_state=2") != std::string::npos,
                "NotifySm3dlPicaDepthPrepassSceneChange must defer tuner mutation to render thread: " +
                    rightAfterNotify);

        // Next consumer-thread observation consumes the scene transition and
        // resets Hold(A) (mean >= EnterMs) back to Idle (prepass_state=0).
        Sm3dlNativeGame::ObserveSm3dlPicaDepthPrepassGpuTime(false, 8.0);
        const std::string afterConsume = Sm3dlNativeGame::Sm3dlPicaDepthPrepassAutoReport();
        Require(afterConsume.find("prepass_state=0") != std::string::npos &&
                    afterConsume.find("prepass_on=0") != std::string::npos,
                "consumer thread must apply pending scene change to reset Hold(A) -> Idle: " +
                    afterConsume);

        // Cross-thread stress: concurrent notifications while consumer observes.
        std::atomic<bool> stopStress{false};
        std::thread stressProducer([&] {
            for (int i = 0; i < 2000; ++i) {
                Sm3dlNativeGame::NotifySm3dlPicaDepthPrepassSceneChange();
            }
            stopStress.store(true, std::memory_order_release);
        });
        while (!stopStress.load(std::memory_order_acquire)) {
            Sm3dlNativeGame::ObserveSm3dlPicaDepthPrepassGpuTime(false, 10.0);
            (void)Sm3dlNativeGame::Sm3dlPicaDepthPrepassAutoReport();
        }
        stressProducer.join();
    }

    // Wave 24: End-to-end segmented depth prepass execution order across a
    // stencil run, tiny-draw prepass skip (keeping normal draw), and
    // TevProgram pointer propagation for specialized minimal-plan draws.
    {
        struct SegmentedOrderBackend final : Sm3dl::Renderer::PicaRenderBackend {
            struct Event {
                uint64_t SubmissionId = 0U;
                bool DepthOnly = false;
                bool HasTevProgram = false;
            };
            std::vector<Event> Events;
            [[nodiscard]] bool SupportsPicaDepthOnlyDraws() const override { return true; }
            [[nodiscard]] bool UsesMinimalPicaDrawView() const noexcept override { return true; }
            [[nodiscard]] bool UsesPicaCompositionSequence() const noexcept override { return false; }
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView& draw, std::string*) override {
                Events.push_back({draw.SubmissionId, draw.DepthOnly, draw.TevProgram != nullptr});
                return true;
            }
            bool ClearPicaRenderTarget(uint64_t, uint32_t, std::string*) override { return true; }
            bool SubmitPicaMemoryFill(const Sm3dl::Renderer::PicaMemoryFillView&, std::string*) override {
                return true;
            }
            bool SubmitPicaDisplayTransfer(const Sm3dl::Renderer::PicaDisplayTransferView&, std::string*) override {
                return true;
            }
        } segBackend;

        constexpr uint32_t kSegTopColor = 0x1808CA00U;
        constexpr uint32_t kSegTopDepth = 0x18200000U;
        auto makeDraw = [&](uint64_t id, uint32_t verts, bool stencil) {
            Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan p = firstPlan;
            p.SubmissionId = id;
            p.VertexCount = verts;
            p.State.Topology = Sm3dlNativeGame::Sm3dlPicaPrimitiveTopology::TriangleList;
            p.State.Framebuffer.ColorPhysicalAddress = kSegTopColor;
            p.State.Framebuffer.DepthPhysicalAddress = kSegTopDepth;
            p.State.Framebuffer.Width = 240U;
            p.State.Framebuffer.Height = 400U;
            p.State.Framebuffer.ColorFormat = 0U;
            p.State.Framebuffer.DepthFormat = 3U;
            p.State.Viewport.HalfWidth = 120.0F;
            p.State.Viewport.HalfHeight = 200.0F;
            p.State.Viewport.DepthRange = -1.0F;
            p.State.Viewport.NearPlane = 0.0F;
            p.State.Viewport.ZBuffering = true;
            p.State.OutputMerger.FragmentOperationMode = 0U;
            p.State.OutputMerger.ColorWriteMask = stencil ? 0U : 0xFU;
            p.State.OutputMerger.Depth.TestEnabled = true;
            p.State.OutputMerger.Depth.WriteEnabled = !stencil;
            p.State.OutputMerger.Depth.Compare = Sm3dlNativeGame::Sm3dlPicaCompareFunction::LessOrEqual;
            p.State.OutputMerger.Stencil.Enabled = stencil;
            p.State.OutputMerger.Blend.Enabled = false;
            p.State.OutputMerger.LogicOperation = Sm3dlNativeGame::Sm3dlPicaLogicOperation::Copy;
            p.FragmentShader.Uniforms.FragmentControl[1] = 0U;
            p.FragmentShader.Source = "void main() { outColor = vec4(1.0); }";
            p.SharedFragmentShaderSource.reset();
            p.FragmentShader.PrewarmedDkshKey = 0U;
            return p;
        };

        const auto d0 = makeDraw(500U, 120U, false);
        const auto d1 = makeDraw(501U, 120U, false);
        const auto st = makeDraw(502U, 36U, true);
        auto d2 = makeDraw(503U, 180U, false);
        // Mark d2 with ProgramRevision == Unused + TevProgramValid == true to verify
        // PicaDrawView::TevProgram still propagates for specialized warm plans.
        d2.FragmentShader.Uniforms.ProgramRevision = Sm3dlNativeGame::kSm3dlPicaProgramUnusedRevision;
        d2.FragmentShader.TevProgramValid = true;
        const auto d3 = makeDraw(504U, 180U, false);
        const auto dTiny = makeDraw(505U, 6U, false); // 2 tris -> no prepass copy, normal draw preserved!

        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sample{};
        sample.TopTransfer.InputPhysicalAddress = kSegTopColor;
        sample.TopTransfer.OutputPhysicalAddress = 0x18400000U;
        sample.TopTransfer.CompletionId = 9001U;
        sample.Draws.push_back({.BasePlan = &d0});
        sample.Draws.push_back({.BasePlan = &d1});
        sample.Draws.push_back({.BasePlan = &st});
        sample.Draws.push_back({.BasePlan = &d2});
        sample.Draws.push_back({.BasePlan = &d3});
        sample.Draws.push_back({.BasePlan = &dTiny});

        const int prevPrepassMode = Sm3dlNativeGame::Sm3dlPicaConfiguredDepthPrepassMenuValue();
        Sm3dlNativeGame::SetSm3dlPicaDepthPrepassMenuValue(2); // On
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler sched;
        sched.BeginPresentation(1U);
        std::string schedErr;
        const bool ok = sched.Execute(
            segBackend, sample, 1U, Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
            /*present=*/false, &schedErr);
        Sm3dlNativeGame::SetSm3dlPicaDepthPrepassMenuValue(prevPrepassMode);
        Require(ok, "segmented prepass Execute failed: " + schedErr);

        // Expected exact draw order:
        // [500(depth), 501(depth), 500(real), 501(real), 502(stencil),
        //  503(depth), 504(depth), 503(real), 504(real), 505(real, no depth copy)]
        Require(segBackend.Events.size() == 10U,
                "segmented prepass must emit 4 depth-only copies + 6 real draws");
        Require(segBackend.Events[0].SubmissionId == 500U && segBackend.Events[0].DepthOnly &&
                    segBackend.Events[1].SubmissionId == 501U && segBackend.Events[1].DepthOnly &&
                    segBackend.Events[2].SubmissionId == 500U && !segBackend.Events[2].DepthOnly &&
                    segBackend.Events[3].SubmissionId == 501U && !segBackend.Events[3].DepthOnly &&
                    segBackend.Events[4].SubmissionId == 502U && !segBackend.Events[4].DepthOnly &&
                    segBackend.Events[5].SubmissionId == 503U && segBackend.Events[5].DepthOnly &&
                    segBackend.Events[6].SubmissionId == 504U && segBackend.Events[6].DepthOnly &&
                    segBackend.Events[7].SubmissionId == 503U && !segBackend.Events[7].DepthOnly &&
                    segBackend.Events[7].HasTevProgram &&
                    segBackend.Events[8].SubmissionId == 504U && !segBackend.Events[8].DepthOnly &&
                    segBackend.Events[9].SubmissionId == 505U && !segBackend.Events[9].DepthOnly,
                "post-stencil prepass copies must run strictly AFTER stencil draw 502, tiny draw 505 must keep normal draw, and TevProgram must propagate");
        Require(sched.Stats().DepthPrepassPictures == 1U &&
                    sched.Stats().DepthPrepassSegments == 2U &&
                    sched.Stats().DepthPrepassDraws == 4U &&
                    sched.Stats().PrepassCensus.PostStencilSegments == 1U &&
                    sched.Stats().PrepassCensus.PostStencilPrepassDraws == 2U,
                "scheduler stats must record segmented prepass counts accurately");
    }

    // Direct-compact v10 fragment UBO packing + FogLut content hashing +
    // generation-tracked frame-stable borrow pointers.
    {
        struct CaptureCompactBackend final : Sm3dl::Renderer::PicaRenderBackend {
            bool Minimal = true;
            [[nodiscard]] bool UsesMinimalPicaDrawView() const noexcept override {
                return Minimal;
            }
            std::vector<uint8_t> FsUbo;
            bool Compact = false;
            bool FrameStable = false;
            uint64_t Gen = 0U;
            const uint64_t* GenPtr = nullptr;
            std::vector<float> FogEntries;
            uint64_t FogIdentity = 0U;
            bool FogAvailable = false;

            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView& draw,
                                std::string*) override {
                FsUbo.assign(draw.FragmentUniformBytes.begin(),
                             draw.FragmentUniformBytes.end());
                Compact = draw.FragmentUniformBytesCompact;
                FrameStable = draw.FragmentUniformBytesFrameStable;
                Gen = draw.FragmentUniformGeneration;
                GenPtr = draw.FragmentUniformGenerationPtr;
                FogEntries.assign(draw.FogLut.Entries.begin(),
                                  draw.FogLut.Entries.end());
                FogIdentity = draw.FogLut.Identity;
                FogAvailable = draw.FogLut.IdentityAvailable;
                return true;
            }
            bool ClearPicaRenderTarget(uint64_t, uint32_t,
                                       std::string*) override { return true; }
            bool SubmitPicaMemoryFill(
                const Sm3dl::Renderer::PicaMemoryFillView&,
                std::string*) override { return true; }
            bool SubmitPicaDisplayTransfer(
                const Sm3dl::Renderer::PicaDisplayTransferView&,
                std::string*) override { return true; }
        } cap;

        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan compactPlan = firstPlan;
        compactPlan.SharedUberFragmentShaderSource.reset();
        compactPlan.FragmentShader.PrewarmedStageFlags =
            Fast::Deko3d::kShaderStageFlagCompactFragmentUbo |
            Fast::Deko3d::kShaderStageFlagFloatLut;
        compactPlan.FragmentShader.Uniforms.ProgramRevision =
            Sm3dlNativeGame::kSm3dlPicaProgramUnusedRevision;
        compactPlan.FragmentShader.Uniforms.LightingRevision = 424242U;
        for (size_t i = 0U; i < 6U; ++i) {
            compactPlan.FragmentShader.Uniforms.TevConstants[i] = {
                0.1F * static_cast<float>(i + 1U),
                0.2F * static_cast<float>(i + 1U),
                0.3F * static_cast<float>(i + 1U),
                0.4F * static_cast<float>(i + 1U)};
        }
        compactPlan.FragmentShader.Uniforms.CombinerBufferColor = {
            0.25F, 0.5F, 0.75F, 1.0F};
        compactPlan.FragmentShader.Uniforms.AlphaReference = 128;
        compactPlan.State.Viewport.DepthRange = -1.0F;
        compactPlan.State.Viewport.NearPlane = 0.0625F;
        compactPlan.State.Viewport.ZBuffering = false;
        compactPlan.FragmentShader.Uniforms.FogColor = {0.9F, 0.4F, 0.2F, 1.0F};
        compactPlan.FragmentShader.Uniforms.TextureLodBias = {1.5F, -0.75F, 0.25F, 0.0F};
        for (size_t i = 0U; i < 8U; ++i) {
            const float f = static_cast<float>(i + 1U) * 0.125F;
            compactPlan.FragmentShader.Uniforms.Lighting.Specular0[i] = {f, f + 0.1F, f + 0.2F, 1.0F};
            compactPlan.FragmentShader.Uniforms.Lighting.Specular1[i] = {f + 0.3F, f, 0.5F, 0.25F};
            compactPlan.FragmentShader.Uniforms.Lighting.Diffuse[i] = {1.0F - f, f, 0.25F, 1.0F};
            compactPlan.FragmentShader.Uniforms.Lighting.Ambient[i] = {0.1F, 0.2F, f, 1.0F};
            compactPlan.FragmentShader.Uniforms.Lighting.Position[i] = {f * 10.0F, -f * 5.0F, 3.0F, 1.0F};
            compactPlan.FragmentShader.Uniforms.Lighting.SpotDirection[i] = {0.0F, -1.0F, f, 0.0F};
            compactPlan.FragmentShader.Uniforms.Lighting.Attenuation[i] = {0.05F, f, 0.0F, 0.0F};
        }
        compactPlan.FragmentShader.Uniforms.Lighting.GlobalAmbient = {0.3F, 0.2F, 0.1F, 1.0F};
        compactPlan.FragmentShader.Uniforms.ShadowTextureBias = 17;
        compactPlan.FragmentShader.Uniforms.ShadowOrthographic = 1;
        compactPlan.FragmentShader.Uniforms.ShadowBiasConstant = 0.0125F;
        compactPlan.FragmentShader.Uniforms.ShadowBiasLinear = 0.03125F;
        for (size_t i = 0U; i < 128U; ++i) {
            compactPlan.FragmentShader.Uniforms.FogLut.Mutable()[i] = {
                static_cast<float>(i) / 128.0F, -0.005F * static_cast<float>(i)};
        }

        // Legacy pack (Minimal = false) + PackCompactPicaFragmentUniforms must
        // match direct-compact packing (Minimal = true) byte-for-byte.
        cap.Minimal = false;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, compactPlan, &error), error);
        Require(!cap.Compact &&
                    cap.FsUbo.size() == Fast::Sm3dl::kPicaPackedFragmentUniformSize,
                "non-minimal backend must continue receiving legacy full fragment UBO");
        const std::vector<uint8_t> legacyBytes = cap.FsUbo;
        std::array<uint8_t, Fast::Sm3dl::kPicaPackedFragmentCompactUniformSize> expectedCompact{};
        const size_t packedSize = Fast::Deko3d::PackCompactPicaFragmentUniforms(
            legacyBytes, expectedCompact.data(), expectedCompact.size());
        Require(packedSize == expectedCompact.size(), "PackCompactPicaFragmentUniforms size mismatch");

        cap.Minimal = true;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, compactPlan, &error), error);
        Require(cap.Compact && cap.FrameStable && cap.Gen != 0U &&
                    cap.GenPtr != nullptr && *cap.GenPtr == cap.Gen &&
                    cap.FsUbo.size() == Fast::Sm3dl::kPicaPackedFragmentCompactUniformSize,
                "direct-compact v10 path must emit 1,088 B compact frame-stable UBO");
        Require(std::memcmp(cap.FsUbo.data(), expectedCompact.data(),
                            expectedCompact.size()) == 0,
                "direct-compact v10 fragment UBO must be byte-for-byte identical to legacy + PackCompactPicaFragmentUniforms");
        Require(cap.FogAvailable &&
                    cap.FogEntries.size() == Fast::Renderer3ds::kPicaFogLutFloatCount &&
                    cap.FogIdentity != 0U,
                "direct-compact path must still provide full FogLut entries and content hash");

        // ClampPicaReplacementFragmentLodBias on direct-compact bytes (offset 144)
        // must produce identical clamped lanes to legacy bytes (offset 1168).
        std::array<float, 4> legacyClamped{};
        std::array<float, 4> compactClamped{};
        const bool legDidClamp = Fast::Deko3d::ClampPicaReplacementFragmentLodBias(
            legacyBytes, 0x3U, legacyClamped, {-2, 0, 0},
            Fast::Sm3dl::kPicaPackedFragmentTextureLodBiasOffset);
        const bool cmpDidClamp = Fast::Deko3d::ClampPicaReplacementFragmentLodBias(
            cap.FsUbo, 0x3U, compactClamped, {-2, 0, 0},
            Fast::Sm3dl::kPicaPackedFragmentCompactTextureLodBiasOffset);
        Require(legDidClamp && cmpDidClamp && legacyClamped == compactClamped,
                "ClampPicaReplacementFragmentLodBias must match between legacy and direct-compact UBOs");

        // Distinct FogLut instances (different MutationIdentity) holding identical
        // float content must produce the exact same content-hashed FogLut.Identity.
        const uint64_t firstFogIdentity = cap.FogIdentity;
        const uint64_t firstCompactGen = cap.Gen;
        auto clonedFogPlan = compactPlan;
        Sm3dlNativeGame::Sm3dlPicaFragmentUniformState::FogLutType freshFog;
        freshFog.Mutable() = compactPlan.FragmentShader.Uniforms.FogLut.Values();
        Require(freshFog.MutationIdentity() !=
                    compactPlan.FragmentShader.Uniforms.FogLut.MutationIdentity(),
                "test setup expected distinct FogLut MutationIdentity");
        clonedFogPlan.FragmentShader.Uniforms.FogLut = freshFog;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, clonedFogPlan, &error), error);
        Require(cap.FogIdentity == firstFogIdentity,
                "identical FogLut content with different MutationIdentity must reuse content hash");
        Require(cap.Gen == firstCompactGen,
                "compact v10 UBO generation must be unaffected by FogLut-only identity churn");

        // Exceeding 256 distinct compact materials must evict slots and bump Generation cleanly.
        const uint64_t* trackedGenPtr = cap.GenPtr;
        const uint64_t trackedGenBefore = *trackedGenPtr;
        bool observedEvictionBump = false;
        for (uint32_t m = 0U; m < 2048U && !observedEvictionBump; ++m) {
            auto matPlan = compactPlan;
            matPlan.FragmentShader.Uniforms.TevConstants[0][0] =
                static_cast<float>(m + 10U) * 0.03125F;
            matPlan.FragmentShader.Uniforms.LightingRevision = 500000U + m;
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(cap, matPlan, &error), error);
            if (*trackedGenPtr != trackedGenBefore) {
                observedEvictionBump = true;
            }
        }
        Require(observedEvictionBump,
                "evicting a compact cache entry must advance its slot Generation");
    }

    // End-to-end single-target dead-epoch pruning through
    // Sm3dlPicaPresentationScheduler::Execute (MemoryFill clears, verified
    // fullscreen PreEvaluatedClipPositions clear quads with/without stencil,
    // and negative partial-coverage / un-cleared-stencil guards).
    {
        struct EpochCaptureBackend final : Sm3dl::Renderer::PicaRenderBackend {
            std::vector<uint64_t> Draws;
            std::vector<uint32_t> FillAddrs;
            std::vector<uint64_t> Transfers;
            [[nodiscard]] bool UsesMinimalPicaDrawView() const noexcept override { return true; }
            [[nodiscard]] bool UsesPicaCompositionSequence() const noexcept override { return false; }
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView& draw, std::string*) override {
                Draws.push_back(draw.SubmissionId);
                return true;
            }
            bool ClearPicaRenderTarget(uint64_t, uint32_t, std::string*) override { return true; }
            bool SubmitPicaMemoryFill(const Sm3dl::Renderer::PicaMemoryFillView& fill,
                                      std::string*) override {
                FillAddrs.push_back(fill.StartPhysicalAddress);
                return true;
            }
            bool SubmitPicaDisplayTransfer(const Sm3dl::Renderer::PicaDisplayTransferView& xfer,
                                           std::string*) override {
                Transfers.push_back(xfer.CompletionId);
                return true;
            }
        };

        constexpr uint32_t kUpperColor = 0x180BB880U;
        constexpr uint32_t kUpperDepth = 0x183CE480U;
        constexpr uint32_t kLcdOut = 0x18000000U;
        constexpr uint32_t kFbBytes = 240U * 400U * 4U;

        auto makeScenePlan = [&](uint64_t id, bool readsStencil) {
            Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan p = firstPlan;
            p.SubmissionId = id;
            p.VertexCount = 36U;
            p.PreEvaluatedClipPositionCount = 0U;
            p.State.Topology = Sm3dlNativeGame::Sm3dlPicaPrimitiveTopology::TriangleList;
            p.State.CullMode = Sm3dlNativeGame::Sm3dlPicaCullMode::KeepAll;
            p.State.Framebuffer.ColorPhysicalAddress = kUpperColor;
            p.State.Framebuffer.DepthPhysicalAddress = kUpperDepth;
            p.State.Framebuffer.Width = 240U;
            p.State.Framebuffer.Height = 400U;
            p.State.Framebuffer.ColorFormat = 0U;
            p.State.Framebuffer.DepthFormat = 3U;
            p.State.Framebuffer.ColorWriteEnabled = true;
            p.State.Framebuffer.DepthStencilWriteEnabled = true;
            p.State.Viewport.CornerX = 0;
            p.State.Viewport.CornerY = 0;
            p.State.Viewport.HalfWidth = 120.0F;
            p.State.Viewport.HalfHeight = 200.0F;
            p.State.Scissor.Mode = Sm3dlNativeGame::Sm3dlPicaScissorMode::Disabled;
            p.State.OutputMerger.FragmentOperationMode = 0U;
            p.State.OutputMerger.ColorWriteMask = 0xFU;
            p.State.OutputMerger.Blend.Enabled = false;
            p.State.OutputMerger.LogicOperation = Sm3dlNativeGame::Sm3dlPicaLogicOperation::Copy;
            p.State.OutputMerger.Depth.TestEnabled = true;
            p.State.OutputMerger.Depth.WriteEnabled = true;
            p.State.OutputMerger.Depth.Compare = Sm3dlNativeGame::Sm3dlPicaCompareFunction::LessOrEqual;
            p.State.OutputMerger.Stencil.Enabled = readsStencil;
            p.State.OutputMerger.Stencil.Compare = readsStencil
                ? Sm3dlNativeGame::Sm3dlPicaCompareFunction::Equal
                : Sm3dlNativeGame::Sm3dlPicaCompareFunction::Always;
            p.State.OutputMerger.Stencil.WriteMask = 0xFFU;
            p.State.OutputMerger.Stencil.Fail = Sm3dlNativeGame::Sm3dlPicaStencilAction::Keep;
            p.State.OutputMerger.Stencil.DepthFail = Sm3dlNativeGame::Sm3dlPicaStencilAction::Keep;
            p.State.OutputMerger.Stencil.Pass = Sm3dlNativeGame::Sm3dlPicaStencilAction::Keep;
            p.FragmentShader.Uniforms.FragmentControl[1] = 0U;
            p.Textures.clear();
            for (auto& tex : p.State.Textures) {
                tex.Enabled = false;
                tex.PhysicalAddress = 0U;
            }
            return p;
        };

        auto makeClearQuadPlan = [&](uint64_t id, float ndcHalfExtent, bool clearStencil) {
            auto p = makeScenePlan(id, false);
            p.VertexCount = 6U;
            p.State.OutputMerger.Depth.TestEnabled = true;
            p.State.OutputMerger.Depth.WriteEnabled = true;
            p.State.OutputMerger.Depth.Compare = Sm3dlNativeGame::Sm3dlPicaCompareFunction::Always;
            p.State.OutputMerger.Stencil.Enabled = clearStencil;
            p.State.OutputMerger.Stencil.Compare = Sm3dlNativeGame::Sm3dlPicaCompareFunction::Always;
            p.State.OutputMerger.Stencil.WriteMask = clearStencil ? 0xFFU : 0U;
            p.State.OutputMerger.Stencil.Pass = clearStencil
                ? Sm3dlNativeGame::Sm3dlPicaStencilAction::Zero
                : Sm3dlNativeGame::Sm3dlPicaStencilAction::Keep;
            p.PreEvaluatedClipPositionCount = 6U;
            const float e = ndcHalfExtent;
            p.PreEvaluatedClipPositions = {{
                {-e, -e, -1.0F, 1.0F},
                { e, -e, -1.0F, 1.0F},
                { e,  e, -1.0F, 1.0F},
                {-e, -e, -1.0F, 1.0F},
                { e,  e, -1.0F, 1.0F},
                {-e,  e, -1.0F, 1.0F},
            }};
            return p;
        };

        auto makeTopTransfer = [&](uint64_t cid, uint64_t afterSub) {
            Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission t{};
            t.CompletionId = cid;
            t.AfterDrawSubmissionId = afterSub;
            t.InputPhysicalAddress = kUpperColor;
            t.OutputPhysicalAddress = kLcdOut;
            t.Transfer.InputSize = 240U | (400U << 16U);
            t.Transfer.OutputSize = 240U | (400U << 16U);
            t.Transfer.Flags = 0U;
            return t;
        };

        auto makeFill = [](uint64_t cid, uint64_t beforeSub, uint32_t startAddr, uint32_t bytes) {
            Sm3dlNativeGame::Sm3dlPicaMemoryFillSubmission f{};
            f.CompletionId = cid;
            f.BeforeDrawSubmissionId = beforeSub;
            f.StartPhysicalAddress = startAddr;
            f.EndPhysicalAddress = startAddr + bytes;
            f.Value = 0U;
            f.Control = 0x200U; // 32-bit fill
            return f;
        };

        const int prevPrepassMode = Sm3dlNativeGame::Sm3dlPicaConfiguredDepthPrepassMenuValue();
        Sm3dlNativeGame::SetSm3dlPicaDepthPrepassMenuValue(0); // Off so draw list is 1:1

        // (1) Single-target 2-epoch frame cleared by MemoryFill: Pass 1 draws + fills skipped.
        {
            const auto d0 = makeScenePlan(100U, false);
            const auto d1 = makeScenePlan(101U, false);
            const auto d2 = makeScenePlan(102U, false);
            const auto d3 = makeScenePlan(103U, false);
            const auto top = makeTopTransfer(9100U, 103U);
            const std::array<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission, 1> xfers{top};
            const std::array<Sm3dlNativeGame::Sm3dlPicaMemoryFillSubmission, 4> fills{
                makeFill(1U, 100U, kUpperColor, kFbBytes),
                makeFill(2U, 100U, kUpperDepth, kFbBytes),
                makeFill(3U, 102U, kUpperColor, kFbBytes),
                makeFill(4U, 102U, kUpperDepth, kFbBytes),
            };
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sample{};
            sample.TopTransfer = top;
            sample.DisplayTransfers = xfers;
            sample.MemoryFills = fills;
            sample.Draws.push_back({.BasePlan = &d0});
            sample.Draws.push_back({.BasePlan = &d1});
            sample.Draws.push_back({.BasePlan = &d2});
            sample.Draws.push_back({.BasePlan = &d3});

            EpochCaptureBackend backend;
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler sched;
            sched.BeginPresentation(1U);
            std::string schedErr;
            Require(sched.Execute(
                        backend, sample, 1U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        /*present=*/false, &schedErr),
                    "single-target MemoryFill epoch Execute failed: " + schedErr);
            Require(backend.Draws.size() == 2U && backend.Draws[0] == 102U &&
                        backend.Draws[1] == 103U,
                    "single-target MemoryFill pruning must skip Pass 1 draws and execute Pass 2");
            Require(backend.FillAddrs.size() == 2U &&
                        backend.FillAddrs[0] == kUpperColor &&
                        backend.FillAddrs[1] == kUpperDepth,
                    "single-target MemoryFill pruning must skip Pass 1 color+depth fills");
        }

        // (2) Single-target 2-epoch frame cleared by fullscreen PreEvaluatedClipPositions
        // clear quads (zero MemoryFills) with D24S8 stencil clear + stencil-reading scene.
        {
            const auto c0 = makeClearQuadPlan(200U, 1.0F, true);
            const auto d0 = makeScenePlan(201U, true);
            const auto c1 = makeClearQuadPlan(202U, 1.0F, true);
            const auto d1 = makeScenePlan(203U, true);
            const auto top = makeTopTransfer(9200U, 203U);
            const std::array<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission, 1> xfers{top};
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sample{};
            sample.TopTransfer = top;
            sample.DisplayTransfers = xfers;
            sample.Draws.push_back({.BasePlan = &c0});
            sample.Draws.push_back({.BasePlan = &d0});
            sample.Draws.push_back({.BasePlan = &c1});
            sample.Draws.push_back({.BasePlan = &d1});

            EpochCaptureBackend backend;
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler sched;
            sched.BeginPresentation(1U);
            std::string schedErr;
            Require(sched.Execute(
                        backend, sample, 1U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        /*present=*/false, &schedErr),
                    "single-target clear-quad epoch Execute failed: " + schedErr);
            Require(backend.Draws.size() == 2U && backend.Draws[0] == 202U &&
                        backend.Draws[1] == 203U,
                    "verified fullscreen clear quad (including unconditional stencil clear) must prune Pass 1");
        }

        // (3) Negative: partial-coverage PreEvaluatedClipPositions [-0.5, 0.5]
        // must NOT trigger overwrite pruning.
        {
            const auto c0 = makeClearQuadPlan(300U, 1.0F, false);
            const auto d0 = makeScenePlan(301U, false);
            const auto cPartial = makeClearQuadPlan(302U, 0.5F, false);
            const auto d1 = makeScenePlan(303U, false);
            const auto top = makeTopTransfer(9300U, 303U);
            const std::array<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission, 1> xfers{top};
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sample{};
            sample.TopTransfer = top;
            sample.DisplayTransfers = xfers;
            sample.Draws.push_back({.BasePlan = &c0});
            sample.Draws.push_back({.BasePlan = &d0});
            sample.Draws.push_back({.BasePlan = &cPartial});
            sample.Draws.push_back({.BasePlan = &d1});

            EpochCaptureBackend backend;
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler sched;
            sched.BeginPresentation(1U);
            std::string schedErr;
            Require(sched.Execute(
                        backend, sample, 1U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        /*present=*/false, &schedErr),
                    "partial clear-quad Execute failed: " + schedErr);
            Require(backend.Draws.size() == 4U,
                    "partial-coverage PreEvaluatedClipPositions quad must never prune earlier draws");
        }

        // (4) Negative: D24S8 sample with stencil-reading draw where Pass 2 clear
        // quad does NOT clear stencil must preserve Pass 1 depth/stencil writers.
        {
            const auto c0 = makeClearQuadPlan(400U, 1.0F, true);
            const auto d0 = makeScenePlan(401U, true);
            const auto c1NoStencil = makeClearQuadPlan(402U, 1.0F, false);
            const auto d1 = makeScenePlan(403U, true);
            const auto top = makeTopTransfer(9400U, 403U);
            const std::array<Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission, 1> xfers{top};
            Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample sample{};
            sample.TopTransfer = top;
            sample.DisplayTransfers = xfers;
            sample.Draws.push_back({.BasePlan = &c0});
            sample.Draws.push_back({.BasePlan = &d0});
            sample.Draws.push_back({.BasePlan = &c1NoStencil});
            sample.Draws.push_back({.BasePlan = &d1});

            EpochCaptureBackend backend;
            Sm3dlNativeGame::Sm3dlPicaPresentationScheduler sched;
            sched.BeginPresentation(1U);
            std::string schedErr;
            Require(sched.Execute(
                        backend, sample, 1U,
                        Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                        /*present=*/false, &schedErr),
                    "stencil-preserved Execute failed: " + schedErr);
            Require(backend.Draws.size() == 4U,
                    "D24S8 clear quad that does not clear stencil must preserve Pass 1 depth/stencil draws when sample reads stencil");
        }

        Sm3dlNativeGame::SetSm3dlPicaDepthPrepassMenuValue(prevPrepassMode);
    }

    // Phase 54A: CanonicalizeSm3dlPicaVertexBoolMask + VertexSpecTracker
    // (64-slot non-bricking overflow, frame-based admission, warm HasReadyKey
    // gate, compile-failure negative cache, and prepass/main family pairing).
    {
        // Build a synthetic PICA200 vertex program exercising nested IFU (b0 -> b1),
        // CALLU (b2 -> subroutine testing b4), and JMPU (b3 normal, b5 inverted),
        // plus 7 independent bools (b6..b12) so 128 canonical masks exist.
        auto makeFlow = [](uint32_t op, uint32_t dest, uint32_t num, uint32_t boolId) noexcept -> uint32_t {
            return (op << 26U) | ((boolId & 0xFU) << 22U) | ((dest & 0xFFFU) << 10U) | (num & 0xFFU);
        };
        constexpr uint32_t kOpNop = 0x21U;
        constexpr uint32_t kOpEnd = 0x22U;
        constexpr uint32_t kOpCallu = 0x26U;
        constexpr uint32_t kOpIfu = 0x27U;
        constexpr uint32_t kOpJmpu = 0x2DU;

        // Program layout:
        // 0: IFU b0 (else=4, num=0)
        // 1:   IFU b1 (else=3, num=0)
        // 2:     NOP
        // 3:   NOP
        // 4: CALLU b2 (target=10, num=3)
        // 5: JMPU b3 (dest=7, num=0 -> jump if b3==1)
        // 6:   IFU b5 (else=7, num=0)  // only reached when b3==0
        // 7: END
        // 10: IFU b4 (else=12, num=0)  // inside CALLU b2
        // 11:   NOP
        // 12: NOP
        std::vector<uint32_t> canonProg(13U, kOpNop << 26U);
        canonProg[0] = makeFlow(kOpIfu, 4U, 0U, 0U);
        canonProg[1] = makeFlow(kOpIfu, 3U, 0U, 1U);
        canonProg[4] = makeFlow(kOpCallu, 10U, 3U, 2U);
        canonProg[5] = makeFlow(kOpJmpu, 7U, 0U, 3U);
        canonProg[6] = makeFlow(kOpIfu, 7U, 0U, 5U);
        canonProg[7] = (kOpEnd << 26U);
        canonProg[10] = makeFlow(kOpIfu, 12U, 0U, 4U);

        // b0=0 -> b1 unreachable (cleared); b2=0 -> b4 unreachable (cleared);
        // b3=1 -> jumps over pc 6 so b5 unreachable (cleared); unused b15 cleared.
        const uint16_t rawSkip = static_cast<uint16_t>(
            (1U << 1U) | (1U << 3U) | (1U << 4U) | (1U << 5U) | (1U << 15U));
        const uint16_t effSkip = Sm3dlNativeGame::CanonicalizeSm3dlPicaVertexBoolMask(
            canonProg, 0U, rawSkip);
        Require(effSkip == (1U << 3U),
                "Phase 54A: CanonicalizeSm3dlPicaVertexBoolMask must clear unreachable IFU/CALLU/JMPU and unused bools");

        // b0=1, b1=1, b2=1, b4=1, b3=0, b5=1 -> all 5 active bools reached & preserved!
        const uint16_t rawReach = static_cast<uint16_t>(
            (1U << 0U) | (1U << 1U) | (1U << 2U) | (1U << 4U) | (1U << 5U) | (1U << 14U));
        const uint16_t effReach = Sm3dlNativeGame::CanonicalizeSm3dlPicaVertexBoolMask(
            canonProg, 0U, rawReach);
        Require(effReach == ((1U << 0U) | (1U << 1U) | (1U << 2U) | (1U << 4U) | (1U << 5U)),
                "Phase 54A: CanonicalizeSm3dlPicaVertexBoolMask must preserve all reached bools and strip unused b14");

        // VertexSpecTracker + Prepass Family Pairing + Non-Bricking 64-Slot Cache tests.
        struct SpecCaptureBackend final : Sm3dl::Renderer::PicaRenderBackend {
            bool SupportsDepth = true;
            uint16_t LastDialect = 0U;
            uint64_t LastKey = 0U;
            uint64_t LastPrewarmedDksh = 0U;
            [[nodiscard]] bool UsesMinimalPicaDrawView() const noexcept override { return true; }
            [[nodiscard]] bool SupportsPicaDepthOnlyDraws() const override { return SupportsDepth; }
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView& draw, std::string*) override {
                LastDialect = draw.VertexShaderDialectFlags;
                LastKey = draw.VertexShaderKey;
                LastPrewarmedDksh = draw.PrewarmedVertexDkshKey;
                return true;
            }
            bool ClearPicaRenderTarget(uint64_t, uint32_t, std::string*) override { return true; }
            bool SubmitPicaMemoryFill(const Sm3dl::Renderer::PicaMemoryFillView&, std::string*) override {
                return true;
            }
            bool SubmitPicaDisplayTransfer(const Sm3dl::Renderer::PicaDisplayTransferView&, std::string*) override {
                return true;
            }
        } specBackend;

        // Build a valid blueprint with 7 reachable bools (b0..b6) so 128 canonical masks exist.
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan specPlan = firstPlan;
        auto bp = std::make_shared<Sm3dlNativeGame::Sm3dlPicaVertexShaderBlueprint>();
        bp->BaseStateKey = 0x54A00001ULL;
        bp->BaseDialectFlags = 0U;
        bp->VertexMainOffset = 0U;
        bp->OutputMask = 0x1U;
        bp->OutputMapRegisters[0] = 0x03020100U;
        bp->SwizzleWords = {0x0000000FU};
        bp->ProgramWords.clear();
        for (uint32_t b = 0U; b < 7U; ++b) {
            const uint32_t pc = static_cast<uint32_t>(bp->ProgramWords.size());
            bp->ProgramWords.push_back(makeFlow(kOpIfu, pc + 2U, 0U, b));
            bp->ProgramWords.push_back(kOpNop << 26U);
        }
        // MOV o0, v0 (opcode 0x13, dest=0(o0), src1=0(v0), desc=0) + END.
        bp->ProgramWords.push_back((0x13U << 26U));
        bp->ProgramWords.push_back(kOpEnd << 26U);
        bp->Stats.UsedBoolMask = 0x007FU;
        bp->Stats.CodeWords = static_cast<uint32_t>(bp->ProgramWords.size());
        specPlan.VertexShader.StateKey = bp->BaseStateKey;
        specPlan.VertexShader.DialectFlags = 0U;
        specPlan.VertexShader.UsedBoolMask = bp->Stats.UsedBoolMask;
        specPlan.VertexShader.CodeWords = bp->Stats.CodeWords;
        specPlan.VertexShader.Blueprint = bp;

        struct MockWarmState {
            std::unordered_map<uint64_t, uint64_t> WarmMap; // (stateKey ^ (dialect<<48)) -> dkshKey
            std::unordered_set<uint64_t> ReadyKeys;
            std::unordered_set<uint64_t> FailedKeys;
            std::unordered_map<uint64_t, Fast::Deko3d::OptionalVertexStageStatus> ProbeStatus; // keyed by (stateKey ^ (dialect<<48))
            uint32_t ProbeCalls = 0U;
        };
        static MockWarmState gMock;
        gMock = {};
        auto& hookSlot = Fast::Deko3d::HostWarmShaderTestHookSlot();
        const auto savedWarmHooks = hookSlot;
        hookSlot.LookupWarmState = [](Fast::Deko3d::ShaderStage stage, uint64_t stateKey,
                                      uint16_t dialectFlags, uint64_t& dkshKeyOut,
                                      uint32_t& usedUniformBytesOut, uint8_t& stageFlagsOut) -> bool {
            if (stage != Fast::Deko3d::ShaderStage::Vertex) return false;
            const auto it = gMock.WarmMap.find(stateKey ^ (static_cast<uint64_t>(dialectFlags) << 48U));
            if (it == gMock.WarmMap.end()) return false;
            dkshKeyOut = it->second;
            usedUniformBytesOut = 256U;
            stageFlagsOut = 0U;
            return true;
        };
        hookSlot.HasReadyKey = [](Fast::Deko3d::ShaderStage stage, uint64_t dkshKey) -> bool {
            return stage == Fast::Deko3d::ShaderStage::Vertex && gMock.ReadyKeys.count(dkshKey) != 0U;
        };
        hookSlot.IsCompileFailed = [](uint64_t dkshKey) -> bool {
            return gMock.FailedKeys.count(dkshKey) != 0U;
        };
        hookSlot.ProbeOrQueue = [](std::string_view, uint64_t stateKey, uint16_t dialectFlags,
                                   uint64_t& dkshKeyOut, uint32_t& usedUniformBytesOut)
            -> Fast::Deko3d::OptionalVertexStageStatus {
            ++gMock.ProbeCalls;
            const uint64_t k = stateKey ^ (static_cast<uint64_t>(dialectFlags) << 48U);
            dkshKeyOut = k ^ 0xD00DULL;
            usedUniformBytesOut = 256U;
            if (const auto it = gMock.ProbeStatus.find(k); it != gMock.ProbeStatus.end()) {
                if (it->second == Fast::Deko3d::OptionalVertexStageStatus::Ready) {
                    gMock.ReadyKeys.insert(dkshKeyOut);
                } else if (it->second == Fast::Deko3d::OptionalVertexStageStatus::Failed) {
                    gMock.FailedKeys.insert(dkshKeyOut);
                }
                return it->second;
            }
            return Fast::Deko3d::OptionalVertexStageStatus::Pending;
        };

        const auto savedTitleHooks = StarboardCtr::GetTitleHooks();
        auto hooksWithSpec = savedTitleHooks;
        hooksWithSpec.EnableRuntimeVertexBoolSpec = false;
        StarboardCtr::SetTitleHooks(hooksWithSpec);
        Sm3dlNativeGame::ResetSm3dlPicaVertexSpecCache();

        // (1) Disabled by default: never specializes even when warm-ready.
        const uint16_t warmMask = 0x0005U;
        const uint64_t warmStateKey = Sm3dlNativeGame::DeriveSm3dlPicaBoolSpecializedVertexStateKey(
            bp->BaseStateKey, warmMask);
        const uint16_t dFull = Fast::Deko3d::kShaderDialectBoolSpecialized;
        const uint16_t dPos = Fast::Deko3d::kShaderDialectBoolSpecialized |
                              Fast::Deko3d::kShaderDialectPositionOnly;
        gMock.WarmMap[warmStateKey ^ (static_cast<uint64_t>(dFull) << 48U)] = 0xAA01ULL;
        gMock.WarmMap[warmStateKey ^ (static_cast<uint64_t>(dPos) << 48U)] = 0xAA02ULL;
        gMock.ReadyKeys.insert(0xAA01ULL);
        gMock.ReadyKeys.insert(0xAA02ULL);
        specPlan.VertexShader.Uniforms.BooleanMask = warmMask;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error), error);
        Require((specBackend.LastDialect & Fast::Deko3d::kShaderDialectBoolSpecialized) == 0U,
                "Phase 54A: EnableRuntimeVertexBoolSpec=false must leave vertex shaders generic");

        // Enable runtime bool spec for the remaining tracker tests.
        hooksWithSpec.EnableRuntimeVertexBoolSpec = true;
        StarboardCtr::SetTitleHooks(hooksWithSpec);
        Sm3dlNativeGame::ResetSm3dlPicaVertexSpecCache();

        // (2) Warm state-map entry WITHOUT HasReadyKey MUST NOT fast-admit on frame 1!
        const uint16_t staleWarmMask = 0x0003U;
        const uint64_t staleWarmKey = Sm3dlNativeGame::DeriveSm3dlPicaBoolSpecializedVertexStateKey(
            bp->BaseStateKey, staleWarmMask);
        gMock.WarmMap[staleWarmKey ^ (static_cast<uint64_t>(dFull) << 48U)] = 0xBB01ULL;
        gMock.WarmMap[staleWarmKey ^ (static_cast<uint64_t>(dPos) << 48U)] = 0xBB02ULL;
        // Intentionally NOT inserted into gMock.ReadyKeys!
        specPlan.VertexShader.Uniforms.BooleanMask = staleWarmMask;
        for (int drawInFrame = 0; drawInFrame < 8; ++drawInFrame) {
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error), error);
            Require((specBackend.LastDialect & Fast::Deko3d::kShaderDialectBoolSpecialized) == 0U,
                    "Phase 54A: 8 draws in 1 frame (and unready warm state-map) must NOT admit bool spec");
        }
        Require(gMock.ProbeCalls == 0U,
                "Phase 54A: frame-based admission must not probe/queue during frame 1 burst");

        // (3) Verified warm-ready entry (BOTH full + pos-only in ReadyKeys) skips frame wait on frame 1!
        specPlan.VertexShader.Uniforms.BooleanMask = warmMask;
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawOverrides depthOv;
        depthOv.DepthOnly = true;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error, 0U, &depthOv), error);
        Require((specBackend.LastDialect & dPos) == dPos && specBackend.LastPrewarmedDksh == 0xAA02ULL,
                "Phase 54A: verified warm-ready pair must immediately specialize prepass on frame 1");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error), error);
        Require((specBackend.LastDialect & dFull) == dFull &&
                    (specBackend.LastDialect & Fast::Deko3d::kShaderDialectPositionOnly) == 0U &&
                    specBackend.LastPrewarmedDksh == 0xAA01ULL,
                "Phase 54A: verified warm-ready pair must immediately specialize main draw on frame 1");

        // (4) Prepass family pairing across cold admission & mid-frame completion:
        //     mode 0 Ready, mode 1 Pending -> BOTH prepass & main stay generic;
        //     even if mode 1 completes mid-frame, main draw STILL stays generic until next frame!
        const uint16_t pairMask = 0x0009U;
        const uint64_t pairKey = Sm3dlNativeGame::DeriveSm3dlPicaBoolSpecializedVertexStateKey(
            bp->BaseStateKey, pairMask);
        gMock.ProbeStatus[pairKey ^ (static_cast<uint64_t>(dFull) << 48U)] =
            Fast::Deko3d::OptionalVertexStageStatus::Ready;
        gMock.ProbeStatus[pairKey ^ (static_cast<uint64_t>(dPos) << 48U)] =
            Fast::Deko3d::OptionalVertexStageStatus::Pending;
        specPlan.VertexShader.Uniforms.BooleanMask = pairMask;
        // Observe across frames 1, 2, 3 (still below 4-frame threshold -> no probe yet).
        for (int f = 0; f < 3; ++f) {
            Sm3dlNativeGame::AdvanceSm3dlPicaVertexSpecFrame();
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error), error);
            Require((specBackend.LastDialect & Fast::Deko3d::kShaderDialectBoolSpecialized) == 0U,
                    "Phase 54A: cold mask must not specialize before 4 distinct frames");
        }
        // Frame 4: admitted! Prepass copy runs first: full=Ready, pos=Pending -> stays generic!
        Sm3dlNativeGame::AdvanceSm3dlPicaVertexSpecFrame();
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error, 0U, &depthOv), error);
        Require((specBackend.LastDialect & Fast::Deko3d::kShaderDialectBoolSpecialized) == 0U,
                "Phase 54A family pairing: prepass must stay generic while pos-only variant is pending");
        // Flip pos-only to Ready MID-FRAME before the main draw: main draw MUST STILL stay generic!
        gMock.ProbeStatus[pairKey ^ (static_cast<uint64_t>(dPos) << 48U)] =
            Fast::Deko3d::OptionalVertexStageStatus::Ready;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error), error);
        Require((specBackend.LastDialect & Fast::Deko3d::kShaderDialectBoolSpecialized) == 0U,
                "Phase 54A family pairing: mid-frame pos-only completion must not split prepass vs main family");
        // Frame 5: now BOTH full and pos-only are Ready -> BOTH prepass AND main switch atomically!
        Sm3dlNativeGame::AdvanceSm3dlPicaVertexSpecFrame();
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error, 0U, &depthOv), error);
        Require((specBackend.LastDialect & dPos) == dPos,
                "Phase 54A family pairing: frame 5 prepass switches atomically to bool-spec pos-only");
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error), error);
        Require((specBackend.LastDialect & dFull) == dFull &&
                    (specBackend.LastDialect & Fast::Deko3d::kShaderDialectPositionOnly) == 0U,
                "Phase 54A family pairing: frame 5 main draw switches atomically to bool-spec full");

        // (5) Compile-failure negative cache: failed compile never retries on subsequent frames.
        const uint16_t failMask = 0x0011U;
        const uint64_t failKey = Sm3dlNativeGame::DeriveSm3dlPicaBoolSpecializedVertexStateKey(
            bp->BaseStateKey, failMask);
        gMock.ProbeStatus[failKey ^ (static_cast<uint64_t>(dFull) << 48U)] =
            Fast::Deko3d::OptionalVertexStageStatus::Failed;
        gMock.ProbeStatus[failKey ^ (static_cast<uint64_t>(dPos) << 48U)] =
            Fast::Deko3d::OptionalVertexStageStatus::Ready;
        specPlan.VertexShader.Uniforms.BooleanMask = failMask;
        for (int f = 0; f < 4; ++f) {
            Sm3dlNativeGame::AdvanceSm3dlPicaVertexSpecFrame();
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error), error);
        }
        const uint32_t probesAfterFail = gMock.ProbeCalls;
        for (int f = 0; f < 3; ++f) {
            Sm3dlNativeGame::AdvanceSm3dlPicaVertexSpecFrame();
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error), error);
            Require((specBackend.LastDialect & Fast::Deko3d::kShaderDialectBoolSpecialized) == 0U,
                    "Phase 54A negative cache: failed mask must stay generic");
        }
        Require(gMock.ProbeCalls == probesAfterFail,
                "Phase 54A negative cache: failed compile must never re-probe on later frames");

        // (6) Non-bricking 64-mask overflow: populate 64 warm-ready masks, then observe 6 more
        //     unseen masks (65..70) -- unseen masks fall back cleanly while slots 0..63 stay active!
        Sm3dlNativeGame::ResetSm3dlPicaVertexSpecCache();
        gMock = {};
        for (uint16_t m = 0U; m < 64U; ++m) {
            const uint64_t sk = Sm3dlNativeGame::DeriveSm3dlPicaBoolSpecializedVertexStateKey(
                bp->BaseStateKey, m);
            const uint64_t dkF = 0x10000ULL + m * 2U;
            const uint64_t dkP = 0x10001ULL + m * 2U;
            gMock.WarmMap[sk ^ (static_cast<uint64_t>(dFull) << 48U)] = dkF;
            gMock.WarmMap[sk ^ (static_cast<uint64_t>(dPos) << 48U)] = dkP;
            gMock.ReadyKeys.insert(dkF);
            gMock.ReadyKeys.insert(dkP);
            specPlan.VertexShader.Uniforms.BooleanMask = m;
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error), error);
            Require((specBackend.LastDialect & dFull) == dFull && specBackend.LastPrewarmedDksh == dkF,
                    "Phase 54A: all 64 hot mask slots must specialize cleanly");
        }
        // Masks 64..69 exceed kMaxMasksPerVs (64): fall back to generic WITHOUT bricking 0..63!
        for (uint16_t m = 64U; m < 70U; ++m) {
            specPlan.VertexShader.Uniforms.BooleanMask = m;
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error), error);
            Require((specBackend.LastDialect & Fast::Deko3d::kShaderDialectBoolSpecialized) == 0U,
                    "Phase 54A: masks beyond 64-slot cap must fall back cleanly to generic");
        }
        specPlan.VertexShader.Uniforms.BooleanMask = 17U;
        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, specPlan, &error), error);
        Require((specBackend.LastDialect & dFull) == dFull &&
                    specBackend.LastPrewarmedDksh == (0x10000ULL + 17U * 2U),
                "Phase 54A: overflow past 64 masks must NEVER brick existing tracked slots");

        // Phase 54B: HasNonFiniteSm3dlPicaVertexFloatUniforms + paired FastVertexMul /
        // PositionOnlySliced (bool-spec & unspec opt-in slot) + non-finite fallback.
        {
            Sm3dlNativeGame::Sm3dlPicaVertexUniformState uFinite{};
            for (size_t r = 0U; r < 96U; ++r) {
                uFinite.Floats[r] = {1.0F, -2.5F, 0.0F, 42.0F};
            }
            Require(!Sm3dlNativeGame::HasNonFiniteSm3dlPicaVertexFloatUniforms(uFinite, 0x00FFFFFFU),
                    "Phase 54B: all-finite float uniforms must report false");
            auto uInf = uFinite;
            uInf.Floats[5][2] = std::numeric_limits<float>::infinity(); // page 1 (rows 4..7)
            Require(!Sm3dlNativeGame::HasNonFiniteSm3dlPicaVertexFloatUniforms(uInf, 1U << 0U),
                    "Phase 54B: masked-out page with +Inf must not trigger non-finite");
            Require(Sm3dlNativeGame::HasNonFiniteSm3dlPicaVertexFloatUniforms(uInf, 1U << 1U),
                    "Phase 54B: active page with +Inf must report true");
            auto uNan = uFinite;
            uNan.Floats[95][3] = std::numeric_limits<float>::quiet_NaN(); // page 23
            Require(Sm3dlNativeGame::HasNonFiniteSm3dlPicaVertexFloatUniforms(uNan, 1U << 23U),
                    "Phase 54B: active page 23 with NaN must report true");
            auto uNegInf = uFinite;
            uNegInf.Floats[0][0] = -std::numeric_limits<float>::infinity(); // page 0
            Require(Sm3dlNativeGame::HasNonFiniteSm3dlPicaVertexFloatUniforms(uNegInf, 1U << 0U),
                    "Phase 54B: active page 0 with -Inf must report true");

            // Paired bool-spec + FastVertexMul + PositionOnlySliced + non-finite fallback.
            Sm3dlNativeGame::ResetSm3dlPicaVertexSpecCache();
            gMock = {};
            auto hooks54B = savedTitleHooks;
            hooks54B.EnableRuntimeVertexBoolSpec = true;
            hooks54B.EnableFastVertexMul = true;
            hooks54B.EnablePositionOnlyVertexSlicing = true;
            StarboardCtr::SetTitleHooks(hooks54B);

            const uint16_t dFull54B = static_cast<uint16_t>(
                Fast::Deko3d::kShaderDialectBoolSpecialized |
                Fast::Deko3d::kShaderDialectFastVertexMul |
                Fast::Deko3d::kShaderDialectPositionOnlySliced);
            const uint16_t dPos54B = static_cast<uint16_t>(
                dFull54B | Fast::Deko3d::kShaderDialectPositionOnly);
            gMock.WarmMap[warmStateKey ^ (static_cast<uint64_t>(dFull54B) << 48U)] = 0x54B1ULL;
            gMock.WarmMap[warmStateKey ^ (static_cast<uint64_t>(dPos54B) << 48U)] = 0x54B2ULL;
            gMock.ReadyKeys.insert(0x54B1ULL);
            gMock.ReadyKeys.insert(0x54B2ULL);

            auto plan54B = specPlan;
            plan54B.VertexShader.Uniforms.BooleanMask = warmMask;
            plan54B.VertexShader.Uniforms.Floats = uFinite.Floats;
            plan54B.VertexFloatUniformNonZeroPageMask = 0x00FFFFFFU;

            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, plan54B, &error, 0U, &depthOv),
                    error);
            Require(specBackend.LastDialect == dPos54B && specBackend.LastPrewarmedDksh == 0x54B2ULL,
                    "Phase 54B: finite prepass must select FastVertexMul + PositionOnlySliced variant");
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, plan54B, &error), error);
            Require(specBackend.LastDialect == dFull54B && specBackend.LastPrewarmedDksh == 0x54B1ULL,
                    "Phase 54B: finite main draw must select paired FastVertexMul + invariant-Position full variant");

            // Inject +Inf into active uniform page 2 -> BOTH prepass & main draw fall back to accurate generic!
            plan54B.VertexShader.Uniforms.Floats[8][1] = std::numeric_limits<float>::infinity();
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, plan54B, &error, 0U, &depthOv),
                    error);
            Require((specBackend.LastDialect & (Fast::Deko3d::kShaderDialectFastVertexMul |
                                                Fast::Deko3d::kShaderDialectPositionOnlySliced |
                                                Fast::Deko3d::kShaderDialectBoolSpecialized)) == 0U,
                    "Phase 54B: +Inf float uniform must fall prepass back to accurate generic VS");
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, plan54B, &error), error);
            Require((specBackend.LastDialect & (Fast::Deko3d::kShaderDialectFastVertexMul |
                                                Fast::Deko3d::kShaderDialectPositionOnlySliced |
                                                Fast::Deko3d::kShaderDialectBoolSpecialized)) == 0U,
                    "Phase 54B: +Inf float uniform must fall main draw back to accurate generic VS");

            // Inject NaN -> BOTH fall back; restore finite -> BOTH resume fast+sliced pair!
            plan54B.VertexShader.Uniforms.Floats[8][1] = std::numeric_limits<float>::quiet_NaN();
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, plan54B, &error), error);
            Require((specBackend.LastDialect & Fast::Deko3d::kShaderDialectFastVertexMul) == 0U,
                    "Phase 54B: NaN float uniform must fall back to accurate generic VS");
            plan54B.VertexShader.Uniforms.Floats[8][1] = 1.0F;
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, plan54B, &error, 0U, &depthOv),
                    error);
            Require(specBackend.LastDialect == dPos54B && specBackend.LastPrewarmedDksh == 0x54B2ULL,
                    "Phase 54B: restoring finite uniforms must resume fast+sliced prepass");
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, plan54B, &error), error);
            Require(specBackend.LastDialect == dFull54B && specBackend.LastPrewarmedDksh == 0x54B1ULL,
                    "Phase 54B: restoring finite uniforms must resume fast+sliced main draw");

            // UnspecOptInSlot: EnableRuntimeVertexBoolSpec=false, FastMul+SlicePosOnly=true.
            Sm3dlNativeGame::ResetSm3dlPicaVertexSpecCache();
            gMock = {};
            hooks54B.EnableRuntimeVertexBoolSpec = false;
            StarboardCtr::SetTitleHooks(hooks54B);
            const uint16_t dUnspecFull = static_cast<uint16_t>(
                Fast::Deko3d::kShaderDialectFastVertexMul |
                Fast::Deko3d::kShaderDialectPositionOnlySliced);
            const uint16_t dUnspecPos = static_cast<uint16_t>(
                dUnspecFull | Fast::Deko3d::kShaderDialectPositionOnly);
            gMock.WarmMap[bp->BaseStateKey ^ (static_cast<uint64_t>(dUnspecFull) << 48U)] = 0x54B3ULL;
            gMock.WarmMap[bp->BaseStateKey ^ (static_cast<uint64_t>(dUnspecPos) << 48U)] = 0x54B4ULL;
            gMock.ReadyKeys.insert(0x54B3ULL);
            gMock.ReadyKeys.insert(0x54B4ULL);
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, plan54B, &error, 0U, &depthOv),
                    error);
            Require(specBackend.LastDialect == dUnspecPos && specBackend.LastPrewarmedDksh == 0x54B4ULL,
                    "Phase 54B: UnspecOptInSlot must bind unspecialized fast+sliced prepass");
            Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDrawPlan(specBackend, plan54B, &error), error);
            Require(specBackend.LastDialect == dUnspecFull && specBackend.LastPrewarmedDksh == 0x54B3ULL,
                    "Phase 54B: UnspecOptInSlot must bind unspecialized fast+sliced full VS");
        }

        Sm3dlNativeGame::ResetSm3dlPicaVertexSpecCache();
        StarboardCtr::SetTitleHooks(savedTitleHooks);
        hookSlot = savedWarmHooks;
    }

    // Direct-RT tiled-to-tiled DisplayTransfer bridge, accumulator & scheduler routing.
    {
        struct CaptureDirectTransferBackend final : Sm3dl::Renderer::PicaRenderBackend {
            std::vector<Sm3dl::Renderer::PicaDisplayTransferView> SeenTransfers;
            bool SubmitPicaDraw(const Sm3dl::Renderer::PicaDrawView&, std::string*) override { return true; }
            bool ClearPicaRenderTarget(uint64_t, uint32_t, std::string*) override { return true; }
            bool SubmitPicaMemoryFill(const Sm3dl::Renderer::PicaMemoryFillView&, std::string*) override {
                return true;
            }
            bool SubmitPicaDisplayTransfer(const Sm3dl::Renderer::PicaDisplayTransferView& transfer,
                                           std::string*) override {
                SeenTransfers.push_back(transfer);
                return true;
            }
        } directBackend;

        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission directSub{};
        directSub.CompletionId = 801U;
        directSub.AfterDrawSubmissionId = 1U;
        directSub.InputPhysicalAddress = 0x18237FC0U;
        directSub.OutputPhysicalAddress = 0x18381180U;
        directSub.Transfer.InputSize = (400U << 16U) | 512U;
        directSub.Transfer.OutputSize = (400U << 16U) | 512U;
        directSub.Transfer.Flags = 0x02000020U; // scaling=2, dontSwizzle=1, RGBA8->RGBA8
        directSub.SignalInterrupt = true;
        directSub.DirectTargetCopy = true;

        Require(Sm3dlNativeGame::SubmitSm3dlPicaVulkanDisplayTransfer(
                    directBackend, directSub, false, &error, 2U, true),
                error);
        Require(directBackend.SeenTransfers.size() == 1U &&
                    directBackend.SeenTransfers[0].DirectTargetCopy &&
                    directBackend.SeenTransfers[0].InputWidth == 512U &&
                    directBackend.SeenTransfers[0].InputHeight == 400U &&
                    directBackend.SeenTransfers[0].OutputWidth == 256U &&
                    directBackend.SeenTransfers[0].OutputHeight == 200U &&
                    directBackend.SeenTransfers[0].MaterializeGuest,
                "bridge must forward DirectTargetCopy=true with shifted 256x200 OutputWidth/OutputHeight");

        // Scheduler: DirectTargetCopy participates in HasPendingRawCopyCompletion,
        // ViewDependencyWork, HasUncapturedRawCopy, and executes cleanly under
        // both DependencyFlush and CurrentFrame (including skipBottomScreen=true).
        Sm3dlNativeGame::Sm3dlPicaPresentationScheduler directSched;
        Sm3dlNativeGame::Sm3dlPicaVulkanDrawPlan dUpper = firstPlan;
        dUpper.SubmissionId = 1U;
        dUpper.State.Framebuffer.ColorPhysicalAddress = 0x18237FC0U;
        dUpper.State.Framebuffer.Width = 512U;
        dUpper.State.Framebuffer.Height = 400U;
        dUpper.State.Framebuffer.ColorWriteEnabled = true;

        Sm3dlNativeGame::Sm3dlPicaDisplayTransferSubmission topLcd{};
        topLcd.CompletionId = 802U;
        topLcd.AfterDrawSubmissionId = 1U;
        topLcd.InputPhysicalAddress = 0x18237FC0U;
        topLcd.OutputPhysicalAddress = 0x18300000U;
        topLcd.Transfer.InputSize = (400U << 16U) | 512U;
        topLcd.Transfer.OutputSize = (400U << 16U) | 240U;
        topLcd.Transfer.Flags = 0x01001000U;
        topLcd.SignalInterrupt = true;

        directSched.Capture(dUpper);
        directSched.Capture(directSub);
        Require(directSched.HasPendingRawCopyCompletion(),
                "HasPendingRawCopyCompletion must detect pending DirectTargetCopy");
        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample depSample;
        Require(directSched.ViewDependencyWork(depSample) && depSample.DisplayTransfers.size() == 1U &&
                    depSample.DisplayTransfers[0].DirectTargetCopy,
                "ViewDependencyWork must surface pending DirectTargetCopy");
        directBackend.SeenTransfers.clear();
        directSched.BeginPresentation(1U);
        Require(directSched.Execute(
                    directBackend, depSample, 1U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::DependencyFlush,
                    false, &error),
                error);
        Require(!directSched.HasPendingRawCopyCompletion() &&
                    directBackend.SeenTransfers.size() == 1U &&
                    directBackend.SeenTransfers[0].DirectTargetCopy &&
                    directBackend.SeenTransfers[0].MaterializeGuest,
                "DependencyFlush must execute DirectTargetCopy with MaterializeGuest=true and clear pending flag");

        directSched.Capture(topLcd);
        const auto frame = directSched.FinishFrame(topLcd);
        Require(frame.has_value(), "FinishFrame with DirectTargetCopy must succeed");
        Require(directSched.HasUncapturedRawCopy(frame->DisplayTransfers, 2U),
                "HasUncapturedRawCopy must detect uncaptured DirectTargetCopy in ns 2");

        Sm3dlNativeGame::Sm3dlPicaVisualFrameViewSample presSample;
        Require(Sm3dlNativeGame::ViewSm3dlPicaVisualFrame(*frame, presSample), "view DirectTargetCopy frame");
        directBackend.SeenTransfers.clear();
        directSched.SetSkipBottomScreen(true);
        directSched.BeginPresentation(1U);
        Require(directSched.Execute(
                    directBackend, presSample, 2U,
                    Sm3dlNativeGame::Sm3dlPicaPresentationExecutionKind::CurrentFrame,
                    true, &error),
                error);
        bool sawDirectInNs2 = false;
        for (const auto& t : directBackend.SeenTransfers) {
            if (t.DirectTargetCopy && t.CompletionId == 801U && !t.MaterializeGuest) {
                sawDirectInNs2 = true;
            }
        }
        Require(sawDirectInNs2 && !directSched.HasUncapturedRawCopy(frame->DisplayTransfers, 2U),
                "CurrentFrame with skipBottomScreen=true must execute DirectTargetCopy in ns 2 without skipping it");
    }

    std::cout << "sm3dl_native_pica_vulkan_bridge_tests: ok\n";
    return 0;
}
