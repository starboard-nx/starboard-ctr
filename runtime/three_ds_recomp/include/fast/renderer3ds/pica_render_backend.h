#pragma once

#include "fast/renderer3ds/pica_composition.h"
#include "fast/renderer3ds/pica_frame_timing.h"
#include "fast/renderer3ds/pica_native_state.h"
#include "fast/renderer3ds/pica_light_binding.h"
#include "fast/renderer3ds/pica_shader_hooks.h"
#include "fast/renderer3ds/pica_shader_source_identity.h"
#include "fast/renderer3ds/pica_tev_program.h"
#include "fast/renderer3ds/pica_texture_copy_plan.h"
#include "fast/renderer3ds/pica_vertex_artifact.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace Fast::Renderer3ds {

struct PicaDrawView {
    uint64_t SubmissionId = 0;
    uint64_t RenderTargetNamespace = 0;
    uint32_t CommandListAddress = 0;
    uint32_t CommandListOffsetWords = 0;
    PicaCompositionDomain CompositionDomain =
        PicaCompositionDomain::Unknown;
    PicaCompositionAttribution Composition;
    PicaNativeLightBinding LightBinding;
    uint32_t CanonicalDescriptorSchemaVersion = 0;
    uint64_t CanonicalVertexProgramId = 0;
    uint64_t CanonicalFragmentProgramId = 0;
    uint64_t CanonicalRasterStateId = 0;
    uint64_t CanonicalPipelineId = 0;
    uint64_t CanonicalDynamicStateId = 0;
    uint64_t CanonicalFullRegisterStateId = 0;
    uint64_t VertexShaderKey = 0;
    uint64_t FragmentShaderKey = 0;
    std::string_view VertexShaderSource;
    std::string_view FragmentShaderSource;
    PicaShaderSourceIdentity VertexShaderSourceIdentity;
    PicaShaderSourceIdentity FragmentShaderSourceIdentity;
    // Optional prewarmed Deko3D DKSH identity resolved from shader_state_map
    // so warm runs skip CPU GLSL string generation (shgen_ms -> 0.0 ms).
    uint64_t PrewarmedVertexDkshKey = 0;
    uint64_t PrewarmedFragmentDkshKey = 0;
    uint32_t PrewarmedVertexUsedUniformBytes = 0;
    uint32_t PrewarmedFragmentUsedUniformBytes = 0;
    uint16_t VertexShaderDialectFlags = 0;
    uint16_t FragmentShaderDialectFlags = 0;
    uint8_t PrewarmedFragmentStageFlags = 0;
    // Bitmask of texture slots (bits 0..2) bound as PICA fragment-lighting
    // bump/tangent maps (GPUREG_LIGHTING_CONFIG0). Populated even for
    // minimalView backends so texture upscalers never corrupt normal maps.
    uint8_t BumpTextureSlotMask = 0;
    // True when PICA fragment lighting is active on this draw. Populated even
    // for minimalView backends so lightweight passes (such as the Deko3D
    // normquat-alignment geometry shader) know whether pica_normquat is used.
    bool FragmentLightingEnabled = false;
    // PICA lighting Fresnel selector (GPUREG_LIGHTING_CONFIG0 bits 2..3) when
    // FragmentLightingEnabled is true. Populated even for minimalView backends
    // so FragmentPrimaryColor.a (TEV src 1) is provably opaque when bit 0 is 0.
    uint8_t FragmentLightingFresnelSelector = 3U;
    // Static provenance of pica_primary_color.a (output semantic 11) from the
    // active vertex shader variant. Populated even for minimalView backends.
    PicaPrimaryColorAlphaProvenance PrimaryColorAlphaProvenance{};
    // True when PICA distance fog (mode 5) is active on this draw (and not
    // suppressed by fog strength 0%). Populated even for minimalView backends.
    bool FogEnabled = false;
    // Optional CPU-evaluated PICA clip-space positions (cx, cy, cz, cw) for
    // tiny DepthCompare=Always clear-quad candidates (3..6 verts), populated
    // even when TemporalVertexProgram is skipped on native 60 Hz titles.
    std::span<const std::array<float, 4>> PreEvaluatedClipPositions;
    // Optional CPU-verified constant pica_primary_color (post-VS min(abs, 1.0),
    // pre-fragment byteround) for tiny DepthCompare=Always clear-quad candidates.
    // Bit c (0..3 -> R,G,B,A) in PreEvaluatedPrimaryColorMask is set iff every
    // vertex of the primitive evaluated to the identical finite channel value.
    std::array<float, 4> PreEvaluatedPrimaryColor{};
    uint8_t PreEvaluatedPrimaryColorMask = 0U;
    // True when the vertex shader already canonicalizes pica_normquat into a
    // single hemisphere for this draw. Populated even for minimalView backends.
    bool NormquatCanonicalized = false;
    // Optional precompiled read-only-Z/S (ropAlphaTestHandled = true,
    // early_fragment_tests, no discard) fragment variant for depth-writing
    // alpha-tested draws (Less/LEqual/Greater/GEqual). Bound ready-only when
    // the backend statically proves the draw's alpha test always passes.
    uint64_t NoDiscardFragmentShaderKey = 0;
    std::string_view NoDiscardFragmentShaderSource;
    PicaShaderSourceIdentity NoDiscardFragmentShaderSourceIdentity;
    uint64_t PrewarmedNoDiscardFragmentDkshKey = 0;
    uint32_t PrewarmedNoDiscardFragmentUsedUniformBytes = 0;
    uint8_t PrewarmedNoDiscardFragmentStageFlags = 0;
    // Optional pre-canonicalization (v6) or normal full vertex shader GLSL used
    // as a zero-wait fallback while a primary vertex shader compiles in the
    // background.
    std::string_view FallbackVertexShaderSource;
    // Optional prewarmed DKSH key (and trimmed uniform byte count) of a ready
    // fallback vertex shader so FindWithFallback resolves in O(1) even when
    // FallbackVertexShaderSource is empty.
    uint64_t FallbackVertexDkshKey = 0;
    uint32_t FallbackVertexUsedUniformBytes = 0;
    PicaTemporalVertexProgramView TemporalVertexProgram;
    PicaShaderHookLayout FragmentShaderHooks;
    // The always-available program of the same draw (hybrid preparation):
    // its parametric fragment program, drawn while the specialized program
    // above is still being prepared. Empty when the draw has none.
    uint64_t UberFragmentShaderKey = 0;
    std::string_view UberFragmentShaderSource;
    PicaShaderSourceIdentity UberFragmentShaderSourceIdentity;
    PicaShaderHookLayout UberFragmentShaderHooks;
    PicaFragmentFeatureView FragmentFeatures;
    std::span<const uint8_t> VertexUniformBytes;
    std::span<const uint8_t> FragmentUniformBytes;
    // Optional pointer to the draw's decoded PICA TEV program (valid for the
    // duration of SubmitPicaDraw). Populated even on specialized warm paths
    // where FragmentUniformBytes omits trailing parametric program blocks so
    // backends can prove whole-draw alpha-zero no-ops without extra UBO copies.
    const PicaTevProgram* TevProgram = nullptr;
    // Optional exact content generation of FragmentUniformBytes (0 = untracked).
    // Two draws on the same backend thread with equal non-zero generation are
    // guaranteed to carry bit-identical packed fragment uniform bytes.
    uint64_t FragmentUniformGeneration = 0;
    std::span<const PicaVertexBindingView> VertexBindings;
    std::span<const PicaVertexAttributeView> VertexAttributes;
    uint64_t GeometryIdentity = 0;
    uint64_t GeometryContentVersion = 0;
    bool GeometryIdentityAvailable = false;
    uint8_t PositionAttributeLocation = 0xff;
    uint8_t TexCoord0AttributeLocation = 0xff;
    std::span<const uint8_t> IndexBytes;
    bool Indexed = false;
    bool IndicesAre16Bit = false;
    int32_t BaseVertex = 0;
    uint32_t VertexCount = 0;
    std::span<const PicaTextureView> Textures;
    PicaLightingLutView LightingLut;
    PicaFogLutView FogLut;
    PicaTopology Topology = PicaTopology::TriangleList;
    NativeCullMode CullMode = NativeCullMode::KeepAll;
    float ViewportX = 0.0F;
    float ViewportY = 0.0F;
    float ViewportWidth = 0.0F;
    float ViewportHeight = 0.0F;
    // Placement on a widened (widescreen) top-screen target chosen by the
    // title's own layer (the single-screen composer): 0 = the backend's own
    // rules, 1 = stretched over the widened axis like the scene, 2 = native
    // proportions on a canvas of the native size, moved along the target's Y
    // by WidescreenCanvasShift (-1 = at Y 0, 0 = centred, +1 = at the end).
    uint8_t WidescreenPlacement = 0;
    float WidescreenCanvasShift = 0.0F;
    float BottomScrimAlpha = 0.0F;
    float BottomScrimHeightFrac = 0.0F;
    // Dark outline, in guest pixels, drawn under the draw from its own alpha
    // (0 = none).
    float GlyphOutline = 0.0F;
    // Outline coverage gain (1 = off); >= 2 doubles gathered glyph alpha once.
    float GlyphOutlineGain = 1.0F;
    float DepthRange = 0.0F;
    float NearPlane = 0.0F;
    bool WBuffering = false;
    bool FramebufferFlipped = false;
    uint16_t FramebufferWidth = 0;
    uint16_t FramebufferHeight = 0;
    uint32_t FramebufferColorPhysicalAddress = 0;
    uint32_t FramebufferDepthPhysicalAddress = 0;
    uint8_t FramebufferColorFormat = 0;
    uint8_t FramebufferDepthFormat = 0;
    uint8_t ScissorMode = 0;
    uint16_t ScissorX1 = 0;
    uint16_t ScissorY1 = 0;
    uint16_t ScissorX2 = 0;
    uint16_t ScissorY2 = 0;
    uint8_t ColorWriteMask = 0;
    uint8_t FragmentOperationMode = 0;
    PicaLogicOperation LogicOperation = PicaLogicOperation::Copy;
    NativeBlendState Blend;
    bool AlphaTestEnabled = false;
    PicaCompareFunction AlphaCompare = PicaCompareFunction::Always;
    uint8_t AlphaReference = 0;
    bool DepthTestEnabled = false;
    bool DepthWriteEnabled = false;
    PicaCompareFunction DepthCompare = PicaCompareFunction::Always;
    PicaStencilState Stencil;
    std::span<const PicaVertexArtifact> VertexArtifacts;
    // Explicit producer proof of a stationary world surface. Unknown/moving
    // draws must not inherit camera-only history after a correspondence miss.
    bool TemporalCameraOnly = false;
    // Depth-only copy of an opaque draw (config/depth_prepass, issued by the
    // presentation scheduler before the picture's draws): the backend runs a
    // fragment program without outputs, writes no colour, pushes the depth
    // back by a few depth units (polygon offset) and does not count the draw
    // against the published composition sequence. The fragment source fields
    // hold the depth-only text.
    bool DepthOnly = false;
    // Caller guarantees VertexUniformBytes stays immutable and alive until
    // ReleaseFrameStableUniformPointers() or frame end so backends can dedup
    // against it without copying the full vertex uniform block into scratch RAM.
    bool VertexUniformBytesFrameStable = false;
    // True when FragmentUniformBytes is already packed in the v10 compact
    // layout (omitting fog_lut[64] at offset 144, length 1,088 B).
    bool FragmentUniformBytesCompact = false;
    // Caller guarantees FragmentUniformBytes stays alive until
    // ReleaseFrameStableUniformPointers() or frame end. When
    // FragmentUniformGenerationPtr is non-null, *FragmentUniformGenerationPtr
    // remains equal to FragmentUniformGeneration while the bytes stay immutable.
    bool FragmentUniformBytesFrameStable = false;
    const uint64_t* FragmentUniformGenerationPtr = nullptr;
};

// The fragment text of a depth-only draw (PicaDrawView::DepthOnly): no
// inputs, no outputs (canonical GLSL 4.50 like the generated texts; the
// OpenGL backend translates it to 4.30).
inline constexpr std::string_view kPicaDepthOnlyFragmentSource =
    "#version 450\n// depth-only pass\nvoid main() {}\n";
// Depth units the depth-only copy is pushed back by (polygon offset units).
// 4 left a seam of pink pixels in a lava wall of the last castle (course
// 0x41; two eligible draws, cause not found); 500 still did, 4,000 did not
// (2026-11-29). 16,000 (about 0.1% of a 24-bit depth range) keeps the whole
// saving: shaded layers at the start of World 3-2 7.0 -> 4.5 and World 6-1
// 5.6 -> 2.0 with either 4 or 16,000. Copies of far geometry pushed past the
// far plane are dropped, which only forgoes their part of the saving.
inline constexpr float kPicaDepthOnlyBiasUnits = 16000.0F;

// Maximum |NearPlane| (1/64 = +/- 262,144 Z24S8 units) folded to hardware
// polygon-offset depth bias when DepthRange == -1.0F on Z24S8 targets.
inline constexpr float kPicaMaxFoldedDepthBiasNearPlane = 1.0F / 64.0F;
inline constexpr float kPicaZ24DepthBiasUnitsPerUnit = 16777216.0F;

// Global runtime gate for folding out-of-[0, 1] polygon-offset draws
// (DepthRange == -1.0F, 0 < |NearPlane| <= kPicaMaxFoldedDepthBiasNearPlane)
// into hardware depth bias instead of explicit gl_FragDepth.
// Mode: 0 = off, 1 = fold + drop ZCULL frag_depth barrier (default, calibrated
//       on GM20B Tegra X1 silicon at scale=0.5F),
//       2 = fold + keep ZCULL frag_depth barrier (A/B).
namespace detail {
inline std::atomic<uint8_t>& PicaDepthBiasFoldModeSlot() noexcept {
    static std::atomic<uint8_t> mode{1U};
    return mode;
}
} // namespace detail

inline void SetPicaDepthBiasFoldMode(uint8_t mode) noexcept {
    detail::PicaDepthBiasFoldModeSlot().store(mode <= 2U ? mode : 1U,
                                              std::memory_order_release);
}

[[nodiscard]] inline uint8_t PicaDepthBiasFoldMode() noexcept {
    return detail::PicaDepthBiasFoldModeSlot().load(std::memory_order_acquire);
}

[[nodiscard]] inline bool PicaDepthBiasFoldEnabled() noexcept {
    return PicaDepthBiasFoldMode() != 0U;
}

// Projects the full transient draw facade into the compact ordered metadata
// retained by the shared Nintendo 3DS composition scheduler.
[[nodiscard]] inline PicaCompositionDrawReference
BuildPicaCompositionDrawReference(const PicaDrawView& draw) noexcept {
    return {
        draw.SubmissionId,
        {
            draw.RenderTargetNamespace,
            draw.FramebufferColorPhysicalAddress,
            draw.FramebufferDepthPhysicalAddress,
            draw.FramebufferWidth,
            draw.FramebufferHeight,
            draw.FramebufferColorFormat,
            draw.FramebufferDepthFormat,
        },
        draw.CompositionDomain,
        draw.Composition,
    };
}

enum class PicaPresentationMode : uint8_t {
    Replace,
    AlphaOverlay,
    // Over the presented frame in the bottom-right corner of the window
    // (a dual-screen title's 3DS lower screen; PlaceUiPictureInPicture). Never
    // the last presentation.
    PictureInPicture,
    // Over the presented frame centered at ~76% height (PlaceUiCenteredOverlay)
    // for interactive maps, items, gear, and menus.
    CenteredOverlay,
    // Over the presented frame in the top-right corner of the window
    // (PlaceUiPictureInPicture with topRight = true) so bottom dialogue boxes
    // stay unobstructed. Never the last presentation.
    PictureInPictureTopRight,
};

struct PicaDisplayTransferView {
    uint64_t CompletionId = 0;
    uint64_t RenderTargetNamespace = 0;
    uint32_t InputPhysicalAddress = 0;
    uint32_t OutputPhysicalAddress = 0;
    uint16_t InputWidth = 0;
    uint16_t InputHeight = 0;
    uint16_t OutputWidth = 0;
    uint16_t OutputHeight = 0;
    uint32_t Flags = 0;
    bool Present = false;
    PicaPresentationMode PresentationMode = PicaPresentationMode::Replace;
    uint32_t TextureCopyBytes = 0;
    uint64_t AfterDrawSubmissionId = 0;
    // Real ordered execution still owing the guest a visible device write and
    // one completion. Visibility may be backed by an immutable GPU producer
    // plus guarded CPU materialization; it need not mean copying into RAM now.
    // Replays/restored transfers leave this false and never complete twice.
    bool MaterializeGuest = false;
    // Native lines from the start of the render target at
    // InputPhysicalAddress to the source (a sub-rectangle of that target).
    uint16_t InputLineOffset = 0;
    // Visible LCD sub-rectangle inside a padded display transfer output
    // (portrait coordinates, post-scaling). All zeros mean the full transfer.
    uint16_t ScanoutCropX = 0;
    uint16_t ScanoutCropY = 0;
    uint16_t ScanoutCropWidth = 0;
    uint16_t ScanoutCropHeight = 0;
    // The shown rectangle again, in parts of a pixel (same coordinates as
    // ScanoutCrop*; unused while the width or height is zero). It may reach
    // past the transfer, where the edge pixels repeat. A presenter that
    // reads it lets a region that follows something glide instead of
    // stepping a pixel at a time; one that does not shows ScanoutCrop*.
    float ScanoutSourceX = 0.0F;
    float ScanoutSourceY = 0.0F;
    float ScanoutSourceWidth = 0.0F;
    float ScanoutSourceHeight = 0.0F;
    // Optional PiP height fraction (0 = default 1/3 of window height).
    float PictureInPictureHeightFraction = 0.0F;
    // Optional normalized [0..1] window presentation rectangle (origin top-left).
    // Non-positive width or height uses the default placement for PresentationMode.
    float PresentRectX = 0.0F;
    float PresentRectY = 0.0F;
    float PresentRectWidth = 0.0F;
    float PresentRectHeight = 0.0F;
    // > 0: the picture shows through a circle inscribed in the presentation
    // rectangle (soft edge), blended over what is already presented.
    float PresentRoundMask = 0.0F;
    // True when the colour target at InputPhysicalAddress will be overwritten
    // later in the same frame (e.g. a shared upper/lower VRAM colour target),
    // signalling backends to arm copy-on-write snapshot protection immediately.
    bool SharedColorTarget = false;
    // Non-empty for a tiled display transfer whose source is owned by ordered
    // raw GPU copies (Sm3dlNativePicaSubmissionQueue::
    // SetGpuRawCopyDisplayTransfers): the backend derives the source image from
    // those copy producers, runs the transfer on the GPU and registers its
    // output as a copy producer under this transfer's CompletionId, so the
    // consumers sample it without a guest-memory round trip.
    std::span<const PicaTextureCopyReference> InputCopyReferences;
    // True for a tiled -> tiled display transfer directly out of a live GPU
    // color render target (dontSwizzle=1, non-LCD output): the backend blits
    // directly from the color target (resolving MSAA if dirty) into a copy
    // surface and registers it under this transfer's CompletionId.
    bool DirectTargetCopy = false;
};

struct PicaPhysicalMemoryWrite {
    uint32_t Address = 0;
    std::vector<uint8_t> Before;
    std::vector<uint8_t> Bytes;
};

struct PicaMemoryFillView {
    uint64_t RenderTargetNamespace = 0;
    uint32_t StartPhysicalAddress = 0;
    uint32_t EndPhysicalAddress = 0;
    uint32_t Value = 0;
    uint16_t Control = 0;
};

enum class PicaTextureSnapshotFormat : uint8_t {
    Rgba8 = 0,
    R32Uint = 1,
};

// Producer identity of a record an ordered raw PICA TextureCopy produced. The
// triple (RenderTargetNamespace, CompletionId, AfterDrawSubmissionId) is the
// same key the backend registers the copy version under and the same identity a
// sampled draw references, so a restore rebuilds the producer instead of
// guessing it from content.
struct PicaTextureCopyIdentity {
    uint64_t RenderTargetNamespace = 0;
    uint64_t CompletionId = 0;
    uint64_t AfterDrawSubmissionId = 0;
    // Copy source (the native color target the raw copy encoded).
    uint32_t SourcePhysicalAddress = 0;
    uint32_t SourceWidth = 0;
    uint32_t SourceHeight = 0;
    uint8_t SourceNativeFormat = 0;
    // Destination subranges this producer owns.
    std::vector<PicaRawCopySpan> Spans;
    uint8_t ColorEncoding = 0;
    bool SceneEffectsResolved = false;
};

// Portable decoded texture-cache entry. The source PICA identity is retained
// so resumed draws resolve the same immutable texture even after guest memory
// at its original physical address has been reused.
struct PicaTextureCacheEntrySnapshot {
    uint64_t ContentHash = 0;
    uint64_t ReplacementGeneration = 0;
    uint32_t PhysicalAddress = 0;
    uint16_t SourceWidth = 0;
    uint16_t SourceHeight = 0;
    uint8_t NativeFormat = 0;
    uint8_t NativeType = 0;
    uint8_t NativeWrapS = 0;
    uint8_t NativeWrapT = 0;
    bool MinLinear = false;
    bool MagLinear = false;
    bool MipLinear = false;
    int16_t LodBiasRaw = 0;
    uint8_t MinMipLevel = 0;
    uint8_t MaxMipLevel = 0;
    bool CustomReplacement = false;
    uint32_t ImageWidth = 0;
    uint32_t ImageHeight = 0;
    uint8_t MipLevels = 1;
    PicaTextureSnapshotFormat ImageFormat =
        PicaTextureSnapshotFormat::Rgba8;
    uint64_t CustomReplacementHash = 0;
    bool CustomReplacementPending = false;
    bool CustomReplacementReady = false;
    // Ordered raw-copy producer of this record, present only when the record is
    // a GPU copy version. Ownership is never inferred from ContentHash, from
    // the image size or from an absent hash: an entry with HasCopyProducer
    // false is an ordinary texture. ImageWidth/ImageHeight/PixelBytes above
    // remain the full captured GPU image at its internal extent.
    bool HasCopyProducer = false;
    PicaTextureCopyIdentity CopyProducer;
    std::vector<uint8_t> PixelBytes;
};

// Portable color state for an incrementally rendered native PICA target.
// GPU handles and backend layouts deliberately remain outside this contract.
struct PicaRenderTargetColorSnapshot {
    uint64_t RenderTargetNamespace = 0;
    uint32_t ColorPhysicalAddress = 0;
    uint32_t DepthPhysicalAddress = 0;
    uint16_t FramebufferWidth = 0;
    uint16_t FramebufferHeight = 0;
    uint8_t FramebufferColorFormat = 0;
    uint8_t FramebufferDepthFormat = 0;
    // 0 (kPicaGuestExtentRenderScalePermille): stored at the framebuffer's
    // guest extent with colour, depth and stencil only, recreated at the
    // restoring renderer's scale. Otherwise a legacy snapshot at that scale
    // with every guide.
    uint16_t RenderScalePermille = 1000;
    uint32_t ImageWidth = 0;
    uint32_t ImageHeight = 0;
    uint8_t SampleCount = 1;
    bool WBuffering = false;
    // The saved colour is the content a resolved native boundary left, so a
    // display of it before any further draw must not re-run the scene stages.
    bool SceneEffectsResolved = false;
    std::vector<uint8_t> ColorRgba8;
    std::vector<uint8_t> NormalGuideRgba8;
    std::vector<uint8_t> MaterialGuideRgba8;
    std::vector<uint8_t> RigidMotionGuideRgba16FloatLe;
    std::vector<uint8_t> AmbientGuideRgba8;
    std::vector<uint8_t> ShadowR32UintLe;
    std::vector<float> DepthValues;
    std::vector<uint8_t> StencilValues;
};

// Portable scanout state for display images that can outlive their source
// render target contents. This is required by incrementally updated native
// UI surfaces and intentionally excludes backend handles and image layouts.
struct PicaDisplayImageColorSnapshot {
    uint64_t RenderTargetNamespace = 0;
    uint32_t OutputPhysicalAddress = 0;
    uint32_t ImageWidth = 0;
    uint32_t ImageHeight = 0;
    bool Initialized = false;
    // Same meaning as the color-target flag: the saved colour already carries
    // resolved native effects, so a display of this image must not re-run the
    // scene stages even when its source target is gone.
    bool SceneEffectsResolved = false;
    std::vector<uint8_t> ColorRgba8;

    bool HasDepthTarget = false;
    uint64_t DepthTargetNamespace = 0;
    uint32_t DepthTargetColorPhysicalAddress = 0;
    uint32_t DepthTargetDepthPhysicalAddress = 0;
    uint16_t DepthTargetFramebufferWidth = 0;
    uint16_t DepthTargetFramebufferHeight = 0;
    uint8_t DepthTargetFramebufferColorFormat = 0;
    uint8_t DepthTargetFramebufferDepthFormat = 0;
    uint16_t DepthTargetRenderScalePermille = 1000;
};

struct PicaPresentationStateSnapshot {
    std::vector<PicaDisplayImageColorSnapshot> DisplayImages;
    std::optional<PicaDisplayTransferView> LastPresentedTransfer;
};

// Renderer-facing PICA transport shared by Nintendo 3DS title adapters. It
// contains no title gameplay, actor, camera or effect-activation policy.
class PicaRenderBackend {
  public:
    using PhysicalMemoryRead = std::function<bool(uint32_t, std::span<uint8_t>)>;
    using PhysicalMemoryCommit = std::function<bool(std::span<const PicaPhysicalMemoryWrite>)>;
    using PhysicalMemoryDefer = std::function<bool(
        std::span<const PicaRawCopySpan>, PhysicalMemoryRead)>;
    using PhysicalMemoryComplete = std::function<bool(uint64_t)>;
    using PhysicalMemoryBarrier = std::function<bool()>;
    void SetPicaPhysicalMemoryAccess(PhysicalMemoryRead read, PhysicalMemoryCommit commit,
                                     PhysicalMemoryDefer defer, PhysicalMemoryComplete complete,
                                     PhysicalMemoryBarrier barrier) {
        mPhysicalMemoryRead = std::move(read);
        mPhysicalMemoryCommit = std::move(commit);
        mPhysicalMemoryDefer = std::move(defer);
        mPhysicalMemoryComplete = std::move(complete);
        mPhysicalMemoryBarrier = std::move(barrier);
    }
    virtual ~PicaRenderBackend() = default;

    virtual bool PublishPicaCompositionSequence(
        const PicaCompositionSequenceView& sequence,
        std::string* error = nullptr) {
        if (sequence.SchemaVersion !=
            kPicaCompositionSequenceSchemaVersion) {
            if (error != nullptr) {
                *error = "native PICA composition sequence schema is unsupported";
            }
            return false;
        }
        return true;
    }

    virtual bool SubmitPicaDraw(
        const PicaDrawView& draw, std::string* error = nullptr) = 0;
    // Releases any borrowed pointers cached from draws that set
    // PicaDrawView::VertexUniformBytesFrameStable.
    virtual void ReleaseFrameStableUniformPointers() noexcept {}
    // Draws of the published composition sequence can be handed over before
    // the sequence executes, for backend work that must consume them ahead of
    // their native order (geometry another pass needs before the draws that
    // depend on it). The backend selects them from the published metadata.
    // Preparing never rasterizes, consumes the sequence or replaces the later
    // ordered submission of the same draw. A backend that does not prepare
    // keeps the default: no draw is handed over.
    [[nodiscard]] virtual bool WantsPicaSequenceDrawPreparation(
        const PicaCompositionDrawReference&) const {
        return false;
    }
    virtual bool PreparePicaSequenceDraw(
        const PicaDrawView&, std::string* = nullptr) {
        return true;
    }
    // Prepared draws carry their vertex side, and their fragment uniforms and
    // textures only when they run an alpha test. A backend that reads every
    // prepared draw's fragment state ahead of native order (a native overlay's
    // output alpha) asks for it here.
    [[nodiscard]] virtual bool PicaSequenceDrawPreparationNeedsFragmentState() const {
        return false;
    }
    // Whether the backend runs PicaDrawView::DepthOnly draws.
    [[nodiscard]] virtual bool SupportsPicaDepthOnlyDraws() const {
        return false;
    }
    // Backends that consume only the native draw state (and ignore Vulkan/GL
    // canonical-descriptor, hook-offset, light-binding, and fragment-feature
    // metadata) return true so the bridge skips populating those fields per
    // draw.
    [[nodiscard]] virtual bool UsesMinimalPicaDrawView() const noexcept {
        return false;
    }
    // Backends that do not inspect published composition sequences or request
    // ahead-of-order sequence draw preparation return false so the scheduler
    // skips building the per-frame reference list and polling every draw.
    [[nodiscard]] virtual bool UsesPicaCompositionSequence() const noexcept {
        return true;
    }
    virtual bool SubmitPicaDisplayTransfer(
        const PicaDisplayTransferView& transfer,
        std::string* error = nullptr) = 0;
    virtual bool ClearPicaRenderTarget(
        uint64_t renderTargetNamespace, uint32_t colorPhysicalAddress,
        std::string* error = nullptr) = 0;
    // Notifies the backend that a new primary presentation is about to overwrite
    // and present the given colour target in the current execution list, so any
    // post-present copy-on-write snapshot guarding the superseded primary frame
    // on that colour target can be discarded without blitting.
    virtual void DiscardSupersededPrimarySnapshot(
        uint64_t, uint32_t) noexcept {}
    // Clears cached completion/copy metadata on non-primary display snapshots
    // in the given namespace when no lower-screen overlay or modal is active,
    // preventing stale lower-screen buffers from flashing when a menu reopens.
    virtual void InvalidateNonPrimaryPicaDisplaySnapshots(
        uint64_t, uint32_t) noexcept {}
    virtual bool SubmitPicaMemoryFill(
        const PicaMemoryFillView& fill, std::string* error = nullptr) = 0;
    // Copy versions a retained plan can still replay. The backend keeps those
    // GPU producers alive behind a weak completion token plus their retirement
    // fence and must not destroy a version that is still in the set. Replacing
    // the set releases the versions that left it; an empty set is a valid
    // unpin and never an error.
    virtual bool SetPinnedPicaTextureCopies(
        std::span<const PicaTextureCopyReference> copies,
        std::string* error = nullptr) {
        if (copies.empty()) {
            return true;
        }
        if (error != nullptr) {
            *error =
                "rendering backend does not pin native PICA texture copies";
        }
        return false;
    }
    virtual bool CapturePicaTextureCache(
        std::vector<PicaTextureCacheEntrySnapshot>& snapshots,
        std::string* error = nullptr) {
        snapshots.clear();
        if (error != nullptr) {
            *error = "rendering backend does not capture native PICA texture cache";
        }
        return false;
    }
    virtual bool RestorePicaTextureCache(
        std::span<const PicaTextureCacheEntrySnapshot> snapshots,
        std::string* error = nullptr) {
        if (snapshots.empty()) {
            return true;
        }
        if (error != nullptr) {
            *error = "rendering backend does not restore native PICA texture cache";
        }
        return false;
    }
    virtual bool CapturePicaColorTargets(
        std::vector<PicaRenderTargetColorSnapshot>& snapshots,
        std::string* error = nullptr) {
        snapshots.clear();
        if (error != nullptr) {
            *error = "rendering backend does not capture native PICA color targets";
        }
        return false;
    }
    virtual bool RestorePicaColorTargets(
        std::span<const PicaRenderTargetColorSnapshot> snapshots,
        std::string* error = nullptr) {
        if (snapshots.empty()) {
            return true;
        }
        if (error != nullptr) {
            *error = "rendering backend does not restore native PICA color targets";
        }
        return false;
    }
    virtual bool CapturePicaPresentationState(
        PicaPresentationStateSnapshot& snapshot,
        std::string* error = nullptr) {
        snapshot = {};
        if (error != nullptr) {
            *error = "rendering backend does not capture native PICA presentation state";
        }
        return false;
    }
    virtual bool RestorePicaPresentationState(
        const PicaPresentationStateSnapshot& snapshot,
        std::string* error = nullptr) {
        if (snapshot.DisplayImages.empty() &&
            !snapshot.LastPresentedTransfer.has_value()) {
            return true;
        }
        if (error != nullptr) {
            *error = "rendering backend does not restore native PICA presentation state";
        }
        return false;
    }

    // Completion IDs are opaque renderer fence tokens. A title adapter owns
    // their mapping to the guest GSP interrupt/service contract.
    virtual bool QueuePicaCompletion(
        uint64_t, std::string* error = nullptr) {
        if (error != nullptr) {
            *error = "rendering backend does not track PICA completions";
        }
        return false;
    }
    virtual std::vector<uint64_t> TakePicaCompletions() {
        return {};
    }

    // Invalidates all backend state derived from a Nintendo 3DS PICA stream.
    // Title gameplay and guest-service reset policy remain outside this call.
    virtual bool ResetPicaState(std::string* error = nullptr) {
        if (error != nullptr) {
            *error = "rendering backend cannot reset PICA state";
        }
        return false;
    }

    // Re-presents the last preserved top-screen display image after a backend
    // reset (e.g. while a savestate-restored guest renders its first frame) to
    // avoid black flash frames. Returns false when no preserved image exists.
    virtual bool PresentPreservedPicaScanout() {
        return false;
    }

    virtual bool PublishPicaFrameTemporalSample(
        const PicaFrameTemporalSample&) {
        return false;
    }

    // False when no output of the backend depends on the images of the
    // native dependency namespace (no read-back into guest memory, no
    // savestate capture): its replay can then be skipped.
    [[nodiscard]] virtual bool PicaNativeNamespaceObservable() const {
        return true;
    }
    // True when the backend can lazily read back a GPU-captured raw PICA
    // texture copy into guest RAM on demand without disabling skipNativeReplay.
    [[nodiscard]] virtual bool SupportsPicaRawCopyReadback() const {
        return false;
    }
    virtual bool ReadPicaRawTextureCopyBytes(
        uint64_t, uint64_t, uint64_t, uint32_t, std::span<uint8_t>,
        std::string* error = nullptr) {
        if (error != nullptr) {
            *error = "rendering backend does not support raw PICA copy readback";
        }
        return false;
    }
    // True when the backend can lazily read back a GPU-deferred plain display
    // transfer (e.g. linear LCD framebuffer capture) into guest RAM on demand.
    [[nodiscard]] virtual bool SupportsPicaDisplayTransferReadback() const {
        return false;
    }
    virtual bool ReadPicaDisplayTransferBytes(
        const PicaDisplayTransferView&, uint32_t, std::span<uint8_t>,
        std::string* error = nullptr) {
        if (error != nullptr) {
            *error = "rendering backend does not support PICA display transfer readback";
        }
        return false;
    }
    // Host pixels per native pixel of a namespace's images. A namespace can
    // be given a lower scale than the backend's (a cheaper in-between frame);
    // its images are recreated at the next use. False: not supported.
    [[nodiscard]] virtual float PicaNamespaceResolutionScale(
        uint64_t) const noexcept {
        return 1.0F;
    }
    virtual bool SetPicaNamespaceResolutionScale(uint64_t, float) {
        return false;
    }
  protected:
    PhysicalMemoryRead mPhysicalMemoryRead;
    PhysicalMemoryCommit mPhysicalMemoryCommit;
    PhysicalMemoryDefer mPhysicalMemoryDefer;
    PhysicalMemoryComplete mPhysicalMemoryComplete;
    PhysicalMemoryBarrier mPhysicalMemoryBarrier;
};

} // namespace Fast::Renderer3ds
