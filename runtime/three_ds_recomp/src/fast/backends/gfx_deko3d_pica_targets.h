#pragma once
// deko3d PICA render targets and display images (Switch), package 5
// (docs/DEKO3D_PROGRESSO.md). A target is the GL backend's PicaGlTarget: a
// colour image (RGBA8) and a depth/stencil image (Z24S8) per PICA target key,
// at the resolution scale (a top-screen target widened by widescreen). A
// display image is PicaGlDisplay: the RGBA8 destination of a display
// transfer, sampled by the scanout. The decisions live in the pure
// fast/backends/gfx_deko3d_pica_pipeline.h.
//
// Lifetime: targets live until Reset/Shutdown (as in GL). A display image
// whose extent changes is retired and destroyed only after the frames in
// flight that may still read it are done.

#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d_pica_pipeline.h"
#include "fast/backends/gfx_pica_raw_texture_copy.h"
#include "fast/renderer3ds/pica_texture_copy_pins.h"
#include "gfx_deko3d_device.h"
#include "gfx_deko3d_pica_resources.h"

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Fast::Deko3d {

[[nodiscard]] inline DkMultisampleState MakeDkMultisampleState(uint8_t samples,
                                                                 bool alphaToCoverage = false) noexcept {
    DkMultisampleState state{};
    dkMultisampleStateDefaults(&state);
    DkMsMode mode = DkMsMode_1x;
    if (samples == 8U) {
        mode = DkMsMode_8x;
    } else if (samples == 4U) {
        mode = DkMsMode_4x;
    } else if (samples == 2U) {
        mode = DkMsMode_2x;
    }
    state.mode = mode;
    state.rasterizerMode = mode;
    state.alphaToCoverageEnable = (samples > 1U && alphaToCoverage) ? 1U : 0U;
    dkMultisampleStateSetLocations(&state, nullptr, 0U);
    return state;
}

struct PicaPendingDirectSnapshot {
    uint64_t TargetNamespace = 0;
    uint32_t OutputAddress = 0;
    uint64_t CompletionId = 0;
    uint64_t CapturedVersion = 0;
    PicaTransferPlan Plan{};
    bool AfterPrimaryPresent = false;
};

struct PicaTarget {
    DkMemBlock Memory = nullptr;
    DkImage Color{};
    DkImageView ColorView{};
    // Drawn extent; below Alloc while dynamic resolution lowers the scale
    // (the bottom-left sub-rectangle of the same images).
    PicaTargetExtent Extent;
    PicaTargetExtent Alloc;
    // Dynamic resolution: the top-screen scene target; FrameSerial its scale
    // was last looked at (gl_pica_dynamic_scale.h).
    bool DynamicEligible = false;
    // Dedicated secondary lower-screen target (e.g. 240x320 transferred out of
    // a 240x400 target): scaled down inside Alloc while shown only as a compact
    // corner/PiP widget, and restored to full Alloc.Scale for full overlays.
    // Never set on shared top+bottom targets (HasPrimaryTopTransfer == true).
    bool HasPrimaryTopTransfer = false;
    bool SecondaryLowerScreen = false;
    float SecondaryDesiredScale = 0.0F;
    uint64_t SecondaryLastPresentFrame = 0U;
    float SecondaryFrameMaxPresentScale = 0.0F;
    uint32_t ScaleSerial = 0;
    // Unique per created target and bumped by every write to Color: the
    // identity of the content a display copy read (GL: Id/Version).
    uint64_t Id = 0;
    uint64_t Version = 0;
    uint64_t WriteSerial = 0;
    // Highest PendingPicaFill serial already observed by this colour surface.
    uint64_t AppliedFillSerial = 0;
    // Size of Memory (colour): the live-memory figure.
    uint64_t Bytes = 0;
    // The last frame a draw, transfer or copy used it (RenderTargetPolicy).
    uint64_t LastUsedFrame = 0;
    // Image descriptor of Color, so the scanout can sample the target itself
    // (kMaxImages: none); the Version the GPU was last told to sample.
    uint32_t ColorSlot = PicaResources::kMaxImages;
    uint64_t SampledVersion = ~0ULL;
    // Last paired depth surface key (used by ClearPicaRenderTarget).
    std::optional<PicaDepthTargetKey> LastDepthKey;
    // Copy-on-write guard for direct-scanout display transfers: armed when a
    // transfer is deferred without copying into PicaDisplay, and materialized
    // into PicaDisplay before the next colour fill/clear/draw overwrites Color.
    std::optional<PicaPendingDirectSnapshot> PendingDirectSnapshot;
    // Latest unpresented plain display transfer observed on this live target
    // (allows exact lazy CPU readback without forcing an upfront blit).
    uint64_t LastUnpresentedTransferCompletionId = 0U;
    uint32_t LastUnpresentedTransferOutputAddress = 0U;
    uint64_t LastUnpresentedTransferVersion = 0U;
    // True once this colour target has been shared across multiple screen
    // outputs or sub-rectangle transfers (e.g. upper 240x400 + lower 240x320
    // sharing the same 240x400 VRAM colour target); auto-expires once inactive.
    bool SharedOutput = false;
    uint64_t SharedOutputLastFrame = 0;
    // Tracks 3D scene draws vs 2D UI draws since the last clear/fill so FXAA
    // runs strictly on 3D geometry before 2D HUD/menus/text are drawn on top.
    bool Saw3dDrawSinceClear = false;
    bool FxaaAppliedSinceClear = false;
    // Set when the post pass was armed by a scene composite (a fullscreen draw
    // of a copy of a 3D scene nobody had post-processed yet, MSR's Mercury
    // Engine) and not by 3D draws: this target's depth is not that scene's, so
    // the pass runs without the depth AO.
    bool PostArmedByComposite = false;
    // Under config/post_repaint, tracks how many full-viewport copy repaints
    // arrived in this clear/frame and the self-calibrated per-frame repaint
    // count so pre-repaint ApplyTargetFxaa runs once after the final repaint.
    bool RepaintedSinceClear = false;
    uint8_t RepaintsSinceClear = 0U;
    uint8_t ExpectedRepaintsPerFrame = 1U;
    uint64_t LastRepaintFrame = 0U;
    // Lazily allocated alternate colour surface for zero-blit ping-pong FXAA.
    DkMemBlock FxaaAltMemory = nullptr;
    DkImage FxaaAltColor{};
    DkImageView FxaaAltView{};
    uint32_t FxaaAltSlot = PicaResources::kMaxImages;
    uint64_t FxaaAltBytes = 0U;
    uint32_t FxaaAltWidth = 0U;
    uint32_t FxaaAltHeight = 0U;
    // True iff Color (and FxaaAltColor, when allocated) uses DkImageFlags_HwCompression
    // in its own dedicated DkMemBlock (never shared mImageSlabs).
    bool HwCompressed = false;
    // Dedicated hardware MSAA colour surface (2DMS, allocated only on eligible
    // primary top-screen targets when hardware MSAA is enabled).
    uint16_t NativeWidth = 0U;
    uint16_t NativeHeight = 0U;
    DkMemBlock MsaaMemory = nullptr;
    DkImage ColorMsaa{};
    DkImageView ColorMsaaView{};
    uint32_t MsaaSampleSlot = PicaResources::kMaxImages;
    uint64_t MsaaBytes = 0U;
    uint8_t MsaaSamples = 1U;
    bool MsaaActive = false;
    bool MsaaPendingActivation = false;
    bool MsaaColorDirty = false;
    bool MsaaPendingColorClear = false;
    std::array<float, 4> MsaaPendingColorClearRgba{0.0F, 0.0F, 0.0F, 0.0F};
    bool Pending1xColorClear = false;
    std::array<float, 4> Pending1xColorClearRgba{0.0F, 0.0F, 0.0F, 0.0F};
    bool MsaaHas1xBackdrop = false;
    bool MsaaDrawnBoundsValid = false;
    int32_t MsaaDrawnMinX = 0;
    int32_t MsaaDrawnMinY = 0;
    int32_t MsaaDrawnMaxX = 0;
    int32_t MsaaDrawnMaxY = 0;
    bool PrimaryTransferRectValid = false;
    PicaRect PrimaryTransferRect{};
    bool PresentedSinceLastRearm = false;
    bool Saw1xColorDrawSinceMsaaExit = false;
    bool RawCopy1xPending = false;
    // Exact color-fill deduplication state: cleared on any draw/copy/post write.
    bool ColorClearValid = false;
    std::array<float, 4> ColorClearRgba{0.0F, 0.0F, 0.0F, 0.0F};
    uint32_t ColorClearWidth = 0U;
    uint32_t ColorClearHeight = 0U;
    // Self-calibrating guard preventing mid-scene depthless draws from splitting
    // the 3D MSAA / post-FX pass prematurely before remaining 3D draws run.
    PicaTargetPostSplitGuard PostSplitGuard{};
};

// Re-arms a colour target's 3D-only post pass (FXAA / remaster grade) and
// hardware MSAA active state. A colour clear or fill does this, and so does
// the start of every device frame: titles that never clear their top-screen
// target (covering it with full-screen background layers every frame)
// otherwise got the pass on their first frame only.
inline void RearmPicaTargetPostPass(PicaTarget& target) noexcept {
    target.PostSplitGuard.OnFrameRearm();
    target.Saw3dDrawSinceClear = false;
    target.FxaaAppliedSinceClear = false;
    target.PostArmedByComposite = false;
    target.RepaintedSinceClear = false;
    target.RepaintsSinceClear = 0U;
    target.PresentedSinceLastRearm = false;
    target.Saw1xColorDrawSinceMsaaExit = false;
    target.RawCopy1xPending = false;
    target.MsaaActive = false;
    target.MsaaPendingActivation = target.MsaaSamples > 1U && target.MsaaMemory != nullptr;
    target.MsaaHas1xBackdrop = false;
    target.MsaaDrawnBoundsValid = false;
}

struct PicaDepthTarget {
    DkMemBlock Memory = nullptr;
    DkImage DepthStencil{};
    DkImageView DepthView{};
    // Monotonic per-allocation image identifiers (1x and MSAA distinct) so
    // hardware ZCULL tracking detects 1x<->MSAA switches and dock/scale
    // recreations even when memory addresses are reused.
    uint64_t ImageId = 0U;
    uint64_t MsaaImageId = 0U;
    PicaTargetExtent Alloc;
    // Active DRS sub-rectangle synced from the paired color target (0 = full Alloc).
    uint32_t ActiveWidth = 0;
    uint32_t ActiveHeight = 0;
    // Highest PendingPicaFill serial already observed by this depth surface.
    uint64_t AppliedFillSerial = 0;
    uint64_t Bytes = 0;
    uint64_t LastUsedFrame = 0;
    // The depth/stencil clear nothing has drawn over yet: the game sends the
    // same depth fill twice in a row before its 2D pass, and the second one
    // clears what is already clear.
    bool DepthClearValid = false;
    float DepthClearDepth = 0.0F;
    uint8_t DepthClearStencilMask = 0;
    uint8_t DepthClearStencil = 0;
    uint32_t DepthClearWidth = 0;
    uint32_t DepthClearHeight = 0;
    // Image descriptor of DepthStencil for the remaster pass's depth AO
    // (kMaxImages: none yet; made on first use by EnsureDepthSampleSlot).
    uint32_t SampleSlot = PicaResources::kMaxImages;
    // Dedicated hardware MSAA depth/stencil surface paired with MSAA top-screen targets.
    bool HwCompressed = false;
    bool MsaaHwCompressed = false;
    DkMemBlock MsaaMemory = nullptr;
    DkImage DepthMsaa{};
    DkImageView DepthMsaaView{};
    uint32_t MsaaSampleSlot = PicaResources::kMaxImages;
    uint64_t MsaaBytes = 0U;
    uint8_t MsaaSamples = 1U;
    bool PendingMsaaClear = false;
    float PendingMsaaClearDepth = 1.0F;
    uint8_t PendingMsaaClearStencilMask = 0xFFU;
    uint8_t PendingMsaaClearStencil = 0U;
    bool Pending1xClear = false;
    float Pending1xClearDepth = 1.0F;
    uint8_t Pending1xClearStencilMask = 0xFFU;
    uint8_t Pending1xClearStencil = 0U;
    // True once DepthMsaaView holds the authoritative 3D depth/stencil contents
    // for this surface (cleared/written in MSAA and not yet reset by a 1x clear).
    bool MsaaAuthoritative = false;
    // True while stencil bit 0x80 is provably 0 across the active depth buffer
    // (freshly zero-cleared or depth-filled with bit 0x80 == 0, and no guest
    // stencil draw has written bit 0x80 since). Enables exact stencil-tagged
    // two-pass cutout prepass on strict Less/Greater depth compares.
    bool StencilHighBitClean = true;
};

struct PicaDisplayCopy {
    uint64_t Target = 0;
    uint64_t Version = 0;
    uint32_t SourceY = 0;
    uint32_t Width = 0;
    uint32_t Height = 0;
    bool Linear = false;

    [[nodiscard]] bool Valid() const noexcept { return Target != 0U; }
    bool operator==(const PicaDisplayCopy&) const = default;
};

struct PicaDisplay {
    PicaResources::ImageSlabBlock Allocation;
    DkImage Image{};
    DkImageView View{};
    uint32_t ImageSlot = 0;
    uint32_t Width = 0; // native output extent
    uint32_t Height = 0;
    uint32_t AllocWidth = 0;
    uint32_t AllocHeight = 0;
    uint32_t ContentWidth = 0;
    uint32_t ContentHeight = 0;
    uint64_t LastCompletionId = 0;
    PicaDisplayCopy LastCopy;
    bool Saw3dDraws = false;
    bool FxaaApplied = false;
    bool MsaaResolved = false;
    uint8_t MsaaSamples = 1U;
    // Always false for shared-slab mDisplays; mirrors source->HwCompressed on
    // the transient direct-scanout view so RenderPicaBloom upgrades its barrier.
    bool HwCompressed = false;
};

struct PicaTargetStats {
    uint64_t TargetsCreated = 0;
    uint64_t TargetBytes = 0;     // created since the last Reset
    uint64_t LiveTargetBytes = 0; // of the targets that exist now
    uint64_t PeakLiveTargetBytes = 0;
    uint64_t TargetsEvicted = 0;  // RenderTargetPolicy
    uint64_t DisplaysCreated = 0;
    uint64_t RawCopiesCaptured = 0;
    uint64_t RawCopiesDerived = 0;
    uint64_t MsaaResolves = 0;
    uint64_t Failures = 0;        // total target/copy failures (OomFailures + CopyRejections)
    uint64_t OomFailures = 0;     // genuine GPU memory / descriptor allocation failures
    uint64_t CopyRejections = 0;  // non-OOM copy-plan or producer-lookup rejections

    constexpr uint64_t RecordFailure(PicaTargetFailureKind kind) noexcept {
        PicaTargetFailureAccounting accounting{Failures, OomFailures, CopyRejections};
        const uint64_t prior = accounting.Record(kind);
        Failures = accounting.Failures;
        OomFailures = accounting.OomFailures;
        CopyRejections = accounting.CopyRejections;
        return prior;
    }
    constexpr uint64_t RecordOomFailure() noexcept {
        return RecordFailure(PicaTargetFailureKind::OomAllocation);
    }
    constexpr uint64_t RecordCopyRejection() noexcept {
        return RecordFailure(PicaTargetFailureKind::NonOomCopyRejection);
    }
};

// Three non-aliasing RGBA16F bloom images per frame-in-flight slot:
// [0] bright extract, [1] horizontal blur, [2] vertical blur final result.
// Optional two non-aliasing 1/16 wide atmospheric halo images (Wide[0..1])
// allocated lazily only when bloomwide > 0.
struct PicaBloomImages {
    static constexpr size_t kImageCount = kPicaBloomImageCount;
    static constexpr size_t kResultIndex = kPicaBloomResultIndex;
    static constexpr size_t kWideImageCount = kPicaBloomWideImageCount;
    DkMemBlock Memory[kImageCount] = {nullptr, nullptr, nullptr};
    DkImage Image[kImageCount]{};
    DkImageView View[kImageCount]{};
    uint32_t Slot[kImageCount] = {PicaResources::kMaxImages, PicaResources::kMaxImages, PicaResources::kMaxImages};
    uint32_t Width = 0;
    uint32_t Height = 0;
    uint64_t Bytes = 0;
    DkMemBlock WideMemory[kWideImageCount] = {nullptr, nullptr};
    DkImage WideImage[kWideImageCount]{};
    DkImageView WideView[kWideImageCount]{};
    uint32_t WideSlot[kWideImageCount] = {PicaResources::kMaxImages, PicaResources::kMaxImages};
    uint32_t WideWidth = 0;
    uint32_t WideHeight = 0;
    uint64_t WideBytes = 0;
    [[nodiscard]] bool Ready(uint32_t width, uint32_t height) const noexcept {
        return Width == width && Height == height &&
               Memory[0] != nullptr && Memory[1] != nullptr && Memory[2] != nullptr &&
               Slot[0] < PicaResources::kMaxImages && Slot[1] < PicaResources::kMaxImages &&
               Slot[2] < PicaResources::kMaxImages;
    }
    [[nodiscard]] bool WideReady(uint32_t width, uint32_t height) const noexcept {
        return WideWidth == width && WideHeight == height &&
               WideMemory[0] != nullptr && WideMemory[1] != nullptr &&
               WideSlot[0] < PicaResources::kMaxImages && WideSlot[1] < PicaResources::kMaxImages;
    }
    [[nodiscard]] uint32_t ResultSlot() const noexcept { return Slot[kResultIndex]; }
};

// Half-resolution RG16F depth crease AO target (shared by every target: only
// the top screen's 3D target runs AO once per frame). Kept uncompressed
// (kDefaultRenderFlags) and cleared on creation so Tegra X1 hardware delta
// compression never corrupts cross-pass textureGather reads.
struct PicaAoImage {
    DkMemBlock Memory = nullptr;
    DkImage Image{};
    DkImageView View{};
    uint32_t Slot = PicaResources::kMaxImages;
    uint32_t Width = 0;
    uint32_t Height = 0;
    uint64_t Bytes = 0;
};

// Lazily allocated full-resolution morphological AA working surfaces (never
// allocated when SMAA is off, FXAA, or hardware MSAA):
//   Edges:   RG8_Unorm   (.r = horizontal edge on top border, .g = vertical edge on left border)
//   Weights: RGBA8_Unorm (.r = wTop, .g = wBot, .b = wLeft, .a = wRight)
//   Stencil: S8          (early-stencil mask: 1 on edge pixels from Pass 1, 0 elsewhere)
struct PicaSmaaTargets {
    DkMemBlock EdgesMemory = nullptr;
    DkImage EdgesImage{};
    DkImageView EdgesView{};
    uint32_t EdgesSlot = PicaResources::kMaxImages;
    DkMemBlock WeightsMemory = nullptr;
    DkImage WeightsImage{};
    DkImageView WeightsView{};
    uint32_t WeightsSlot = PicaResources::kMaxImages;
    DkMemBlock StencilMemory = nullptr;
    DkImage StencilImage{};
    DkImageView StencilView{};
    uint32_t Width = 0;
    uint32_t Height = 0;
    uint64_t Bytes = 0;
    bool HwCompressed = false;

    [[nodiscard]] bool Ready(uint32_t width, uint32_t height, bool hwCompressed) const noexcept {
        return Width == width && Height == height && HwCompressed == hwCompressed &&
               EdgesMemory != nullptr && WeightsMemory != nullptr && StencilMemory != nullptr &&
               EdgesSlot < PicaResources::kMaxImages && WeightsSlot < PicaResources::kMaxImages;
    }
    [[nodiscard]] bool Ready(uint32_t width, uint32_t height) const noexcept {
        return Width == width && Height == height &&
               EdgesMemory != nullptr && WeightsMemory != nullptr && StencilMemory != nullptr &&
               EdgesSlot < PicaResources::kMaxImages && WeightsSlot < PicaResources::kMaxImages;
    }
    [[nodiscard]] bool Allocated() const noexcept {
        return EdgesMemory != nullptr || WeightsMemory != nullptr || StencilMemory != nullptr ||
               EdgesSlot < PicaResources::kMaxImages || WeightsSlot < PicaResources::kMaxImages;
    }
};

class PicaTargets {
  public:
    // scale: config/resolution_scale(_docked); widescreenFactor: > 1 widens
    // the top-screen target (config/widescreen and the window shape).
    bool Init(Device& device, PicaResources& resources, float scale, float widescreenFactor);
    void Shutdown() noexcept;
    // Every target (and display images unless preserveDisplays is true, after the GPU is idle).
    void Reset(bool preserveDisplays = false) noexcept;
    // After Device::BeginFrame: destroys what the frames in flight released.
    void BeginFrame(uint64_t frame);

    // The colour/depth surfaces of a key, created (and cleared like GL: colour
    // 0, depth 1, stencil 0) on first use; nullptr when the memory ran out.
    PicaTarget* Get(const PicaColorTargetKey& key, bool* created);
    uint32_t EnsureColorSlot(PicaTarget& target);
    bool EnsureFxaaAlt(PicaTarget& target);
    // Image slot through which the post pass samples a depth target (kMaxImages: none free).
    uint32_t EnsureDepthSampleSlot(PicaDepthTarget& depth);
    // Image slot through which the 2DMS -> 2D depth resolve pass samples DepthMsaa.
    uint32_t EnsureDepthMsaaSampleSlot(PicaDepthTarget& depth);
    // Image slot through which the sub-rect 2DMS -> 2D colour resolve pass samples ColorMsaa.
    uint32_t EnsureColorMsaaSampleSlot(PicaTarget& target);
    void NoteMsaaResolve() noexcept { ++mStats.MsaaResolves; }
    // True once any target in targetNamespace has latched HasPrimaryTopTransfer.
    [[nodiscard]] bool HasPrimaryTopTargetInNamespace(uint64_t targetNamespace) const noexcept;
    bool EnsureBloom(uint32_t width, uint32_t height);
    bool EnsureBloomWide(uint32_t width, uint32_t height);
    bool EnsureAo(uint32_t width, uint32_t height);
    bool EnsureSmaa(uint32_t width, uint32_t height);
    void ReleaseSmaaIfAllocated() noexcept;
    // Pre-allocates at most one post-process GPU image (FXAA alt, bloom, or
    // half-res AO) per frame on lightweight splash frames before the first 3D
    // frame so the first 3D scanout never stalls on synchronous dkMemBlockCreate.
    void PrewarmOnePostImage(bool wantFxaa, bool wantBloom, bool wantAo = false);
    [[nodiscard]] PicaBloomImages& Bloom() noexcept {
        return mBloom[mDevice != nullptr ? (mDevice->Slot() % kFramesInFlight) : 0U];
    }
    [[nodiscard]] PicaAoImage& Ao() noexcept { return mAo; }
    [[nodiscard]] PicaSmaaTargets& Smaa() noexcept { return mSmaa; }
    PicaDepthTarget* GetDepth(const PicaDepthTargetKey& key, bool* created);
    PicaDepthTarget* FindDepth(const PicaDepthTargetKey& key);
    void BumpTargetWrite(PicaTarget& target) noexcept {
        ++target.Version;
        target.WriteSerial = mNextWriteSerial++;
        target.ColorClearValid = false;
    }
    // The target a display transfer reads: among targets at (namespace, colour
    // address), prefers exact native dimension matches, then containing targets,
    // then the most recently written target (with deterministic key tie-break).
    std::pair<const PicaColorTargetKey*, PicaTarget*> FindColor(uint64_t targetNamespace, uint32_t colorAddress,
                                                                uint32_t inputWidth = 0U, uint32_t inputHeight = 0U,
                                                                uint32_t inputLineOffset = 0U,
                                                                uint32_t outputHeight = 0U,
                                                                uint32_t scaling = 0U);
    template <typename F> void ForEach(F&& visit) {
        for (auto& [key, target] : mTargets) {
            visit(key, target);
        }
    }
    template <typename F> void ForEachDepth(F&& visit) {
        for (auto& [key, depth] : mDepthTargets) {
            visit(key, depth);
        }
    }

    // Dynamic resolution at the frame's first draw into an eligible target
    // (GL: ApplyPicaGlTargetScaleAtDraw): moves the drawn extent to the
    // requested scale and clears the colour (what the frame leaves undrawn is
    // black, not pixels at the other scale). True when the extent changed.
    bool ApplyDynamicScale(const PicaColorTargetKey& key, PicaTarget& target);
    // Returns true when FxaaAltView was cleared and render-target state was rebound.
    bool ApplyDynamicScaleAtColorClear(const PicaColorTargetKey& key, PicaTarget& target);
    bool ApplySecondaryScale(const PicaColorTargetKey& key, PicaTarget& target);
    [[nodiscard]] float NamespaceScale(uint64_t targetNamespace) const noexcept;
    bool SetNamespaceScale(uint64_t targetNamespace, float scale);
    void ReconfigureScale(float scale, float widescreenFactor, bool preserveDisplays = false);
    // The operation mode the targets are made for: HwCompression defaults to
    // enabled on dedicated top-screen Color, FxaaAlt, and non-sampled Depth
    // targets across docked, handheld MSAA, and handheld 1x (shared mImageSlabs
    // and non-top targets stay strictly uncompressed; config/deko3d_fb_compression
    // = 0 disables everywhere).
    void SetDocked(bool docked);
    [[nodiscard]] bool CompressionActive() const noexcept { return mCompressionActive; }
    // True when BeginFrame() will retire and recreate top-screen targets due to
    // a framebuffer compression policy change.
    [[nodiscard]] bool WillBeginFrameRecreateTopTargets() const noexcept;
    // True when SetMsaaSamples(samples) will change mMsaaSamples and retire
    // eligible top-screen targets.
    [[nodiscard]] bool WillSetMsaaSamplesChange(uint8_t samples) const noexcept {
        const uint8_t normalized = (samples == 8U || samples == 4U || samples == 2U) ? samples : 1U;
        return normalized != mMsaaSamples;
    }
    // Hardware MSAA sample count for eligible primary top-screen targets (1 = off, 2 = 2x, 4 = 4x, 8 = 8x).
    // Returns true if the active sample count changed and top-screen targets were retired.
    bool SetMsaaSamples(uint8_t samples);
    [[nodiscard]] uint8_t MsaaSamples() const noexcept { return mMsaaSamples; }
    // Tracks whether any post-processing pass samples Z24S8 depth via TEX
    // (Depth AO or depth-attenuated CAS). When false and FB compression is
    // active, dedicated top-screen DepthMsaa and DepthStencil enable Maxwell
    // HwCompression (CBC). Toggling retires mismatched depth targets cleanly.
    bool SetDepthSamplingEnabled(bool enabled);
    [[nodiscard]] bool DepthSamplingEnabled() const noexcept { return mDepthSamplingEnabled; }
    // Resolves target.ColorMsaa -> target.Color via hardware dkCmdBufResolveImage
    // when target.MsaaColorDirty is set, or materializes a deferred 1x color clear
    // when Pending1xColorClear is set without any MSAA writes. Sets
    // *targetRebound = true if 1x clear bound RTs.
    bool ResolveMsaaIfDirty(PicaTarget& target, bool fullExtent = false, bool* targetRebound = nullptr,
                            bool foldZcull = false);
    // Retires MSAA surfaces on a target reclassified as secondary lower-screen.
    void ReleaseTargetMsaa(PicaTarget& target);
    // Lazily allocates hardware MSAA surfaces on an eligible primary top-screen
    // target (e.g. a shared target promoted back from SecondaryLowerScreen).
    bool EnsureTargetMsaa(const PicaColorTargetKey& key, PicaTarget& target);

    PicaDisplay* GetDisplay(uint64_t targetNamespace, uint32_t outputAddress, uint32_t width, uint32_t height,
                            uint32_t allocWidth, uint32_t allocHeight);
    PicaDisplay* FindDisplay(uint64_t targetNamespace, uint32_t outputAddress) noexcept;
    void InvalidateNonPrimaryDisplays(uint64_t targetNamespace, uint32_t primaryOutputAddress) noexcept {
        // Purge only lower-screen (height <= 320) non-primary snapshots so
        // triple-buffered upper LCD outputs (height 400/416) remain intact
        // across frames when lower-screen overlays are hidden.
        for (auto& [key, display] : mDisplays) {
            if (key.first == targetNamespace && key.second != primaryOutputAddress && display.Height <= 320U) {
                display.LastCompletionId = 0U;
                display.LastCopy = {};
            }
        }
        for (auto& [key, target] : mTargets) {
            if (key.Namespace == targetNamespace && target.PendingDirectSnapshot.has_value() &&
                target.PendingDirectSnapshot->OutputAddress != primaryOutputAddress &&
                target.PendingDirectSnapshot->Plan.OutputHeight <= 320U) {
                target.PendingDirectSnapshot.reset();
            }
        }
    }
    [[nodiscard]] bool ColorAddressShared(uint64_t targetNamespace, uint32_t colorAddress) const noexcept;
    [[nodiscard]] bool HasExactColorKey(const PicaColorTargetKey& key) const noexcept {
        if (mLastTargetValid && mLastTargetKey == key) {
            return true;
        }
        return mTargets.find(key) != mTargets.end();
    }

    struct PicaRawCopyTargets {
        const PicaColorTargetKey* SourceKey = nullptr;
        PicaTarget* SourceTarget = nullptr;
        std::vector<std::pair<const PicaColorTargetKey*, PicaTarget*>> DestinationUpdates;
        std::vector<std::pair<PicaColorTargetKey, PicaTarget*>> RetiredTargets;
    };

    void SetPinnedCopies(std::span<const Renderer3ds::PicaTextureCopyReference> copies);
    bool PlanRawCopy(const GfxNativePicaDisplayTransferView& transfer, PicaRawCopyTargets& targets,
                     PicaRawCopy::RawCopyPlan& plan, bool& alreadyHandled, bool& needsGuestComplete,
                     std::string* error);
    bool CaptureRawCopy(const GfxNativePicaDisplayTransferView& transfer, const PicaRawCopyTargets& targets,
                        PicaRawCopy::RawCopyPlan&& plan, bool* targetRebound, std::string* error);
    // A tiled -> tiled display transfer whose source is owned by copy
    // producers: derives the source with the copy-consumer resolver, runs the
    // optional 2:1 box downscale as a linear GPU blit into a new copy surface
    // and registers it as the transfer's copy producer (no CPU readback).
    bool CaptureCopyDisplayTransfer(const GfxNativePicaDisplayTransferView& transfer, bool* targetRebound,
                                    std::string* error);
    // Returns true when this DirectTargetCopy CompletionId was already captured
    // from an unchanged source target version.
    bool CheckHandledDirectTargetCopy(const GfxNativePicaDisplayTransferView& transfer,
                                      bool& needsGuestComplete);
    struct DirectCopyMsaaShader {
        const DkShader* Vertex = nullptr;
        const DkShader* Fragment = nullptr;
        uint32_t MsaaImageSlot = PicaResources::kMaxImages;
        uint32_t NearestSampler = 0U;
        bool CodeWritten = false;
    };

    // A tiled -> tiled display transfer directly out of a live color render
    // target: blits/downsamples sourceTarget into a pooled CopySurface (with
    // optional vertical PoT padding for zero-copy DirectBind) and registers it
    // under transfer.CompletionId. When msaaShader is supplied, downsamples
    // sample 0 directly from sourceTarget's 2DMS backing via a 3D shader draw
    // without resolving ColorMsaa -> ColorView.
    bool CaptureDirectTargetCopyDisplayTransfer(const GfxNativePicaDisplayTransferView& transfer,
                                                const PicaColorTargetKey& sourceKey, PicaTarget& sourceTarget,
                                                const PicaRawCopy::DirectTargetCopyDisplayTransferPlan& plan,
                                                bool* targetRebound, std::string* error,
                                                const DirectCopyMsaaShader* msaaShader = nullptr);
    bool ReadRawCopyBytes(uint64_t renderTargetNamespace, uint64_t completionId, uint64_t afterDrawSubmissionId,
                          uint32_t physicalAddress, std::span<uint8_t> bytes, std::string* error);
    // Downscales a GPU image view rectangle to native outputWidth x outputHeight
    // RGBA8 via the 2D engine, reads it back synchronously, and encodes it into
    // native PICA linear or 8x8-tiled framebuffer bytes matching DisplayTransfer.
    bool ReadViewAsPicaFramebuffer(const DkImageView& sourceView, const DkImageRect& sourceRect,
                                   uint32_t outputWidth, uint32_t outputHeight, uint8_t outputFormat,
                                   bool outputTiled, bool flipVertically, std::vector<uint8_t>& outEncoded,
                                   std::string* error);
    // unprocessed3d (optional): set to whether the copy holds a 3D scene the
    // post pass has not run on (PicaRawCopy::CopySurfaceMeta::Unprocessed3d).
    // opaqueAlphaOut (optional): set to whether the bound copy image descriptor
    // forces alpha = 1.0 (format carries no alpha channel).
    DkResHandle ResolveCopyTexture(const GfxNativePicaTextureView& texture, uint64_t renderTargetNamespace,
                                   bool* targetRebound, bool* unprocessed3d = nullptr,
                                   bool* opaqueAlphaOut = nullptr);
    [[nodiscard]] bool MayHaveColorAddress(uint32_t colorAddress) const noexcept {
        if (colorAddress == 0U || mColorAddressFilter == 0U) {
            return false;
        }
        const uint64_t mask = PicaColorAddressBloomMask(colorAddress);
        return (mColorAddressFilter & mask) == mask;
    }
    DkResHandle ResolveDirectTargetTexture(const GfxNativePicaTextureView& texture, uint64_t renderTargetNamespace,
                                           bool* unprocessed3d = nullptr, bool* targetRebound = nullptr);

    [[nodiscard]] float Scale() const noexcept { return mScale; }
    [[nodiscard]] float WidescreenFactor() const noexcept { return mWidescreenFactor; }
    [[nodiscard]] size_t LiveTargets() const noexcept { return mTargets.size(); }
    [[nodiscard]] size_t LiveCopySurfaces() const noexcept { return mCopySurfaces.size(); }
    [[nodiscard]] size_t LiveDerivedCopies() const noexcept { return mDerivedCopies.size(); }
    [[nodiscard]] size_t RetiredBlocks() const noexcept { return mRetired.size(); }
    [[nodiscard]] size_t LiveDisplays() const noexcept { return mDisplays.size(); }
    [[nodiscard]] const PicaTargetStats& Stats() const noexcept { return mStats; }

  private:
    struct Retired {
        PicaResources::ImageSlabBlock Allocation;
        uint32_t ImageSlot = 0;
        uint64_t Frame = 0;
    };
    struct PicaCopySurface {
        PicaResources::ImageSlabBlock Allocation;
        DkImage Image{};
        DkImageView View{};
        uint32_t ImageSlot = PicaResources::kMaxImages;
        bool OpaqueAlpha = false;
        uint32_t AllocationBytes = 0U;
        bool CleanBackground = false;
        bool CleanBackgroundOpaqueAlpha = false;
        uint32_t WrittenMinX = 0U;
        uint32_t WrittenMinY = 0U;
        uint32_t WrittenMaxX = 0U;
        uint32_t WrittenMaxY = 0U;
        bool BaseChecked = false;
        bool BaseHasNonZero = false;
        PicaColorTargetKey SourceKey{};
        uint64_t SourceVersion = 0U;
        PicaRawCopy::CopySurfaceMeta Meta;
        std::vector<uint8_t> MaterializedNativeBytes;
    };
    struct PicaDerivedCopy {
        PicaResources::ImageSlabBlock Allocation;
        DkImage Image{};
        DkImageView View{};
        uint32_t ImageSlot = PicaResources::kMaxImages;
        uint32_t ImageWidth = 0U;
        uint32_t ImageHeight = 0U;
        bool OpaqueAlpha = false;
        uint32_t AllocationBytes = 0U;
        bool CleanBackground = false;
        bool CleanBackgroundOpaqueAlpha = false;
        uint32_t WrittenMinX = 0U;
        uint32_t WrittenMinY = 0U;
        uint32_t WrittenMaxX = 0U;
        uint32_t WrittenMaxY = 0U;
        uint64_t LastUsedFrame = 0;
        bool Unprocessed3d = false;
        std::vector<uint64_t> ProducerIdentities;
    };
    struct PooledCopyImage {
        PicaResources::ImageSlabBlock Allocation;
        DkImage Image{};
        uint32_t ImageSlot = PicaResources::kMaxImages;
        PicaCopyImagePoolMeta Meta{};
    };
    struct PicaDirectRttSnapshot {
        PicaResources::ImageSlabBlock Allocation;
        DkImage Image{};
        DkImageView View{};
        uint32_t ImageSlot = PicaResources::kMaxImages;
        uint32_t Width = 0;
        uint32_t Height = 0;
        uint64_t TargetId = 0;
        uint64_t WriteSerial = 0;
        uint64_t LastUsedFrame = 0;
        bool IsOverride = false;
        uint64_t OverrideGeneration = 0;
    };
    void DestroyTarget(PicaTarget& target) noexcept;
    uint64_t RetireTarget(PicaTarget& target);
    void DestroyDepthTarget(PicaDepthTarget& depth) noexcept;
    uint64_t RetireDepthTarget(PicaDepthTarget& depth);
    void RebuildColorAddressFilter() noexcept;
    void EvictIdleTargets();
    void RetireCopySurface(uint64_t identity);
    void RegisterCopyProducer(const PicaRawCopy::ProducerKey& key, uint64_t identity);
    void ReclaimRetiredCopies();
    bool AcquireCopyImage(uint32_t width, uint32_t height, bool opaqueAlpha, const char* label,
                          PicaResources::ImageSlabBlock& allocOut, DkImage& imageOut, uint32_t& slotOut,
                          uint32_t& bytesOut, PicaCopyImagePoolMeta* reusedMetaOut = nullptr);
    void ReleaseCopyImageToPool(const PicaResources::ImageSlabBlock& alloc, const DkImage& image,
                                uint32_t slot, const PicaCopyImagePoolMeta& meta);
    void InvalidateTargetL1() noexcept {
        mLastTargetValid = false;
        mLastTarget = nullptr;
        mLastDepthValid = false;
        mLastDepth = nullptr;
    }

    Device* mDevice = nullptr;
    PicaResources* mResources = nullptr;
    Deko3dFbCompressionMode mCompressionMode = Deko3dFbCompressionMode::DockedOnly;
    bool mDocked = false;
    bool mCompressionActive = false;
    bool mDepthSamplingEnabled = false;
    uint8_t mMsaaSamples = 1U;
    bool mBlitBarrier = false;
    bool mTargetCap = true; // config/deko3d_target_cap containing 0: off
    std::vector<PicaColorTargetKey> mTargetEvictions;
    std::vector<PicaDepthTargetKey> mDepthEvictions;
    float mScale = 1.0F;
    float mWidescreenFactor = 1.0F;
    std::unordered_map<uint64_t, float> mNamespaceScales;
    uint64_t mNextId = 1;
    uint64_t mNextWriteSerial = 1;
    uint64_t mNextCopyIdentity = 1;
    uint64_t mFrame = 0;
    std::unordered_map<PicaColorTargetKey, PicaTarget, PicaColorTargetKeyHash> mTargets;
    // Written render-to-texture targets kept, read-only, across a dock change
    // (PicaKeepRttAcrossScaleChange). Map nodes are moved, never copied:
    // ColorView points at the node's own Color image.
    std::unordered_map<PicaColorTargetKey, PicaTarget, PicaColorTargetKeyHash> mCarriedRttTargets;
    bool mCarriedHitLogged = false;
    std::unordered_map<PicaDepthTargetKey, PicaDepthTarget, PicaDepthTargetKeyHash> mDepthTargets;
    bool mLastTargetValid = false;
    PicaColorTargetKey mLastTargetKey{};
    PicaTarget* mLastTarget = nullptr;
    bool mLastDepthValid = false;
    PicaDepthTargetKey mLastDepthKey{};
    PicaDepthTarget* mLastDepth = nullptr;
    std::map<std::pair<uint64_t, uint32_t>, PicaDisplay> mDisplays;
    std::map<uint64_t, PicaCopySurface> mCopySurfaces;
    std::map<PicaRawCopy::ProducerKey, uint64_t> mCopyProducers;
    std::map<std::pair<uint64_t, uint32_t>, std::pair<uint64_t, bool>> mHandledRawCopies;
    std::map<uint64_t, PicaDerivedCopy> mDerivedCopies;
    std::unordered_map<PicaColorTargetKey, PicaDirectRttSnapshot, PicaColorTargetKeyHash> mDirectRttSnapshots;
    uint64_t mColorAddressFilter = 0U;
    Renderer3ds::PicaTextureCopyPins mCopyPins;
    std::vector<Retired> mRetired;
    std::vector<PooledCopyImage> mCopyImagePool;
    uint64_t mCopyImagePoolBytes = 0U;
    PicaTargetStats mStats{};
    std::array<PicaBloomImages, kFramesInFlight> mBloom{};
    bool EnsureBloomSlot(size_t frameSlot, uint32_t width, uint32_t height);
    bool EnsureBloomWideSlot(size_t frameSlot, uint32_t width, uint32_t height);
    void DestroyBloomWideSlot(size_t frameSlot, bool retire) noexcept;
    void DestroyBloomSlot(size_t frameSlot, bool retire) noexcept;
    void DestroyBloom(bool retire) noexcept;
    PicaAoImage mAo{};
    void DestroyAo(bool retire) noexcept;
    PicaSmaaTargets mSmaa{};
    void DestroySmaa(bool retire) noexcept;
};

} // namespace Fast::Deko3d
#endif
