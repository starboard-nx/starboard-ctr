#pragma once
// GfxRenderingAPI on deko3d (Switch). Package 2 (docs/DEKO3D_PROGRESSO.md):
// device, window image, clears and the present. Package 3: every PICA draw
// resolves its shaders from deko3d.pack (specialized, else parametric).
// Package 4: its textures, LUT, vertex/index streams and uniforms are
// uploaded (gfx_deko3d_pica_resources.h). Package 5: render targets, fills,
// pipeline state, the draw itself, display transfers and the scanout
// (gfx_deko3d_pica_targets.h, gfx_deko3d_pica_draw.cpp).
// Package 6: the TopScreen UI (its two Fast3D programs, RGBA8 textures) and
// ImGui (the FPS counter) drawn on the window (gfx_deko3d_ui.cpp).

#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d_programs.h"
#include "fast/backends/gfx_rendering_api.h"
#include "fast/renderer3ds/pica_program_preparation.h"
#include "gfx_deko3d_device.h"
#include "gfx_deko3d_pica_resources.h"
#include "gfx_deko3d_pica_targets.h"
#include "gfx_deko3d_shaders.h"
#include "fast/backends/gfx_deko3d_ui_plan.h"
#include "fast/sm3dl/gl_widescreen_menu_policy.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

struct ImDrawData;

namespace Fast {

struct Deko3dShaderProgram {
    uint64_t ShaderId0 = 0;
    uint64_t ShaderId1 = 0;
    uint8_t NumInputs = 0;
    bool UsedTextures[2] = {false, false};
};

struct Deko3dFramebuffer {
    uint32_t Width = 0;
    uint32_t Height = 0;
    bool InvertY = false;
    bool HasDepth = false;
};

// Every PICA call that reached the backend (logs/deko3d.txt "pica calls"):
// tells "nothing was routed here" apart from "routed but not drawn".
struct Deko3dPicaCalls {
    uint64_t Draws = 0;
    uint64_t Transfers = 0;
    uint64_t Presents = 0;
    uint64_t Fills = 0;
    uint64_t Clears = 0;
    uint64_t Resets = 0;
    uint64_t CompletionsQueued = 0;
    uint64_t CompletionsTaken = 0;
};

struct Deko3dBackendCounters {
    uint64_t PicaDrawsSkipped = 0;  // no program, no target or no effect
    uint64_t PicaDrawsSkippedCompiling = 0; // the fragment stage was compiling on the console
    uint64_t PicaDrawsPrepared = 0; // program + resources ready
    uint64_t PicaDrawsIssued = 0;   // recorded into the command buffer
    uint64_t ProgramLoadNanoseconds = 0; // first use of a stage: translation, pack lookup, load (prog_ms)
    uint64_t PicaDrawsRejected = 0; // what the GL backend rejects too
    uint64_t PicaShadowProducersSkipped = 0; // FragmentOperationMode 3 (no image store yet)
    uint64_t PicaNoEffectSkipped = 0;
    uint64_t PicaDepthOnlyDraws = 0; // config/depth_prepass
    uint64_t PicaBoolSpecDraws = 0;  // draws rendered with a bool-specialized vertex stage
    uint64_t PicaBoolSpecFallbackDraws = 0; // bool-specialized vertex stage fell back to generic
    uint64_t PicaPosOnlyDraws = 0;   // draws rendered with a position-only vertex stage
    Deko3d::PicaNormquatGsCensus PicaNormquatGs; // embedded pica_normquat alignment GS decision on lit draws, by reason
    Deko3d::PicaCutoutTwoPassCensus PicaCutoutTwoPass; // config/deko3d_cutout_prepass decision on depth-writing cutouts
    uint64_t PicaTransfers = 0;
    uint64_t PicaTransfersRepeated = 0; // identical copy of an unchanged source (GL lean)
    uint64_t PicaTransfersDirect = 0;   // no copy: the scanout samples the target itself
    uint64_t PicaDepthFillsRepeated = 0; // a depth clear of a depth buffer that is already clear
    uint64_t PicaDrawsAlphaZeroDrop = 0; // draws issued with the alpha test "greater than zero"
    uint64_t PicaDrawsAlphaZeroDropVertices = 0;
    uint64_t PicaAlphaZeroSkippedDraws = 0;    // provably constant-zero-alpha blended no-op draws skipped whole
    uint64_t PicaAlphaZeroSkippedVertices = 0;
    uint64_t PicaNoEarlyZAlphaTestDraws = 0;   // draws with shader discard (no early_fragment_tests)
    uint64_t PicaNoEarlyZAlphaTestVertices = 0;
    uint64_t PicaAlphaAlwaysPassDraws = 0;     // alpha-tested draws folded to no-discard Early-Z
    uint64_t PicaAlphaAlwaysPassTrivialDraws = 0;
    uint64_t PicaAlphaAlwaysPassTexDraws = 0;
    uint64_t PicaAlphaAlwaysPassVertices = 0;
    uint64_t PicaAlphaPromoTexOpaqueNoEzDraws = 0; // opaque-tex dynamic alpha-test draws still on discard shader
    uint64_t PicaAlphaPromoPrimaryOpaqueDraws = 0; // draws whose PrimaryColor.a proved opaque in Phase 2
    uint64_t PicaAlphaPromoNoKeyDraws = 0;         // AlwaysPass draws lacking a NoDiscardFragmentShaderKey
    uint64_t PicaAlphaPromoNoStageDraws = 0;       // AlwaysPass draws whose ready NoDiscard stage was unavailable
    uint64_t PicaAlphaPromoWhyNoRead = 0;          // tex_op_no_ez: TEV alpha did not read PrimaryColor.a
    uint64_t PicaAlphaPromoWhyUnknown = 0;         // tex_op_no_ez: PrimaryColor.a provenance Unknown
    uint64_t PicaAlphaPromoWhyUniformLt1 = 0;      // tex_op_no_ez: uniform factor(s) < 1.0
    uint64_t PicaAlphaPromoWhyInputNoAttr = 0;     // tex_op_no_ez: vertex attribute missing/unscanned
    uint64_t PicaAlphaPromoWhyInputLt1 = 0;        // tex_op_no_ez: vertex attribute min |a| < 1.0
    uint64_t PicaAlphaPromoWhyTevConst = 0;        // tex_op_no_ez: primOpaque & texOpaque, TEV reads constant alpha
    uint64_t PicaAlphaPromoWhyFragLit = 0;         // tex_op_no_ez: primOpaque & texOpaque, TEV reads frag lighting alpha
    uint64_t PicaAlphaPromoWhyTevOther = 0;        // tex_op_no_ez: primOpaque & texOpaque, other TEV op/src/ref
    uint64_t PicaAlphaPromoUnkGs = 0;              // unknown sub-reason: geometry shader active
    uint64_t PicaAlphaPromoUnkLoop = 0;            // unknown sub-reason: ununrolled LOOP
    uint64_t PicaAlphaPromoUnkBranch = 0;          // unknown sub-reason: dynamic conditional branch
    uint64_t PicaAlphaPromoUnkOp = 0;              // unknown sub-reason: unsupported op / negate / indexed uniform
    uint64_t PicaAlphaPromoUnkOut = 0;             // unknown sub-reason: semantic 11 output unwritten/invalid
    uint64_t PicaAlphaPromoUnkNoFlat = 0;          // unknown sub-reason: flat/slice unavailable
    uint64_t PicaAlphaTestAlwaysFailSkippedDraws = 0; // provably always-fail alpha-test draws skipped whole
    uint64_t PicaAlphaTestAlwaysFailSkippedVertices = 0;
    uint64_t PicaClearQuadsPromoted = 0;       // fullscreen clear quads promoted to HW fast-clear
    uint64_t PicaNoEarlyZFragDepthDraws = 0;   // draws writing explicit gl_FragDepth (no early_fragment_tests)
    uint64_t PicaNoEarlyZFragDepthVertices = 0;
    uint64_t PicaNoEarlyZFragDepthWBufDraws = 0;
    uint64_t PicaNoEarlyZFragDepthShadowDraws = 0;
    uint64_t PicaNoEarlyZFragDepthOorDraws = 0;
    uint64_t PicaNoEarlyZFragDepthInRangeDraws = 0;
    uint64_t PicaDepthBiasFoldedDraws = 0;     // polygon-offset draws folded into HW Z24S8 depth bias
    uint64_t PicaDepthFoldMismatchDraws = 0;   // draws with no-gl_FragDepth shader but unfolded depth viewport
    Deko3d::PicaZcullBarrierCensus PicaZcull;  // standalone ZCULL invalidation barriers by reason, plus elided ones
    uint64_t PicaFusedSmaaPostFastGi1Passes = 0;
    uint64_t PicaFusedSmaaPostFastGi2Passes = 0;
    uint64_t PicaFusedSmaaPostFastNoGiPasses = 0;
    uint64_t PicaFusedSmaaPostNoAoPasses = 0;
    uint64_t PicaTransfersRejected = 0;
    uint64_t PicaTransfersNonLcdSkipped = 0;
    uint64_t PicaDisplayReadbacks = 0;
    uint64_t PicaScanouts = 0;
    uint64_t PicaBloomPasses = 0; // remaster bloom chains (3 small passes each)
    uint64_t PicaAoPasses = 0;    // remaster passes with the depth crease AO on
    uint64_t PicaFusedMsaaPostPasses = 0; // fused 2x MSAA resolve + post passes into 1x Color
    uint64_t PicaLeanMsaaPostPasses = 0;  // lean 100%-SM-occupancy 2x MSAA Bloom+CAS+Grade post passes
    uint64_t PicaFastMsaaNoGiVibPasses = 0; // specialized low-GPR 2x MSAA NoGI+VibOnly post passes
    uint64_t PicaResolveGradeMsaaPasses = 0; // fast 9-GPR 2x MSAA resolve + grade passes
    uint64_t PicaDirectMsaaAoPasses = 0;  // direct half-res AO passes sampling 2DMS depth
    uint64_t PicaMsaaReenters = 0;       // MSAA re-entries preserving authoritative DepthMsaaView
    uint64_t PicaMsaaPostSplitDeferrals = 0; // premature mid-scene 3D->2D split deferrals
    uint64_t PicaSmaaPasses = 0;          // clean-room analytical SMAA 1x chains
    uint64_t PicaFusedSmaaPostPasses = 0; // fused SMAA Pass 3 blend + 3D remaster post passes
    uint64_t PicaScaleForcePasses = 0; // GPU single-pass xBRZ Freescale texture upscale passes
    uint64_t PicaNoHudPostPasses = 0; // remaster passes run at a HUD-less frame's display transfer
    uint64_t PicaPostCompositeArms = 0; // post passes armed by a fullscreen scene composite
    uint64_t PicaDepthProbeFrames = 0;    // top-screen 3D frames that recorded async GPU depth probes
    uint64_t PicaDepthProbeDraws = 0;     // total hardware SamplesPassed probe draws recorded
    uint64_t PicaDepthProbeVisible = 0;   // completed GPU depth probes resolved as visible
    uint64_t PicaDepthProbeOccluded = 0;  // completed GPU depth probes resolved as occluded
    uint64_t PicaDepthProbeCalibZero = 0; // completed probe polls whose calibration draw returned 0 samples
    uint64_t PicaFills = 0;
    uint64_t PicaClears = 0;
    uint64_t UiDraws = 0;           // TopScreen UI triangles lists drawn
    uint64_t UiDrawsSkipped = 0;    // not on the window, unknown layout, no texture
    uint64_t UiTexturesCreated = 0;
    uint64_t UiTextureFailures = 0;
    uint64_t ImGuiFrames = 0;       // draw data with vertices (FPS counter, windows)
    uint64_t ImGuiCommands = 0;
    uint64_t ImGuiCommandsSkipped = 0; // texture other than the font atlas
    uint64_t WindowClears = 0;
    Deko3d::PicaProgramPickCounters Programs;
};

class GfxRenderingAPIDeko3d final : public GfxRenderingAPI, public Renderer3ds::PicaProgramPreparationBackend {
  public:
    // Hybrid preparation: draws carry their parametric fragment program,
    // drawn while the specialized one is not in deko3d.pack.
    void PrepareNativePicaPrograms(std::span<const Renderer3ds::PicaVertexArtifact> vertices) override;
    [[nodiscard]] bool UsesAlwaysAvailablePrograms() const override {
        return true;
    }
    [[nodiscard]] bool PrefersUberFallback() const override {
        return mShaders.PendingUsesUber();
    }

    GfxRenderingAPIDeko3d();
    ~GfxRenderingAPIDeko3d() override;

    const char* GetName() override;
    int GetMaxTextureSize() override;
    GfxClipParameters GetClipParameters() override;
    void UnloadShader(ShaderProgram* oldPrg) override;
    void LoadShader(ShaderProgram* newPrg) override;
    void ClearShaderCache() override;
    ShaderProgram* CreateAndLoadNewShader(uint64_t shaderId0, uint64_t shaderId1) override;
    ShaderProgram* LookupShader(uint64_t shaderId0, uint64_t shaderId1) override;
    void ShaderGetInfo(ShaderProgram* prg, uint8_t* numInputs, bool usedTextures[2]) override;
    uint32_t NewTexture() override;
    void SelectTexture(int tile, uint32_t textureId) override;
    void UploadTexture(const uint8_t* rgba32Buf, uint32_t width, uint32_t height) override;
    void SetSamplerParameters(int sampler, bool linear_filter, uint32_t cms, uint32_t cmt) override;
    void SetDepthTestAndMask(bool depth_test, bool z_upd) override;
    void SetZmodeDecal(bool decal) override;
    void SetViewport(int x, int y, int width, int height) override;
    void SetScissor(int x, int y, int width, int height) override;
    void SetUseAlpha(bool useAlpha) override;
    bool SetNativeBlendState(const GfxNativeBlendState& state) override;
    bool SetNativeCullMode(GfxNativeCullMode mode) override;
    bool SetNativeSamplerParameters(int sampler, const GfxNativeSamplerState& state) override;
    bool SetSm3dlNativeTransform(const float* row_major_matrix) override;
    void DrawTriangles(float buf_vbo[], size_t buf_vbo_len, size_t buf_vbo_num_tris) override;
    void Init() override;
    void Shutdown() override;
    void OnResize() override;
    void StartFrame() override;
    void EndFrame() override;
    void FinishRender() override;
    int CreateFramebuffer() override;
    void UpdateFramebufferParameters(int fb_id, uint32_t width, uint32_t height, uint32_t msaa_level,
                                     bool opengl_invertY, bool render_target, bool has_depth_buffer,
                                     bool can_extract_depth) override;
    GfxNativePicaBackendStats GetNativePicaBackendStats() const noexcept override;
    void SetNativePicaGeometryCacheEnabled(bool enabled) noexcept override;

    [[nodiscard]] bool SupportsPicaDepthOnlyDraws() const override { return true; }
    [[nodiscard]] bool UsesMinimalPicaDrawView() const noexcept override;
    [[nodiscard]] bool UsesPicaCompositionSequence() const noexcept override {
        return false;
    }
    bool SubmitPicaDraw(const GfxNativePicaDrawView& draw, std::string* error = nullptr) override;
    void ReleaseFrameStableUniformPointers() noexcept override {
        mResources.ClearExternalUniformPointers();
    }
    bool SubmitPicaDisplayTransfer(const GfxNativePicaDisplayTransferView& transfer,
                                   std::string* error = nullptr) override;
    bool ClearPicaRenderTarget(uint64_t renderTargetNamespace, uint32_t colorPhysicalAddress,
                               std::string* error = nullptr) override;
    void DiscardSupersededPrimarySnapshot(uint64_t renderTargetNamespace,
                                          uint32_t colorPhysicalAddress) noexcept override;
    void InvalidateNonPrimaryPicaDisplaySnapshots(uint64_t renderTargetNamespace,
                                                  uint32_t primaryOutputAddress) noexcept override;
    bool SubmitPicaMemoryFill(const GfxNativePicaMemoryFillView& fill, std::string* error = nullptr) override;
    bool SetPinnedPicaTextureCopies(std::span<const Renderer3ds::PicaTextureCopyReference> copies,
                                    std::string* error = nullptr) override;
    bool QueuePicaCompletion(uint64_t completionId, std::string* error = nullptr) override;
    std::vector<uint64_t> TakePicaCompletions() override;
    bool ResetPicaState(std::string* error = nullptr) override;
    bool PresentPreservedPicaScanout() override;
    [[nodiscard]] bool PicaNativeNamespaceObservable() const override {
        return false;
    }
    [[nodiscard]] bool SupportsPicaRawCopyReadback() const override {
        return true;
    }
    bool ReadPicaRawTextureCopyBytes(uint64_t renderTargetNamespace, uint64_t completionId,
                                     uint64_t afterDrawSubmissionId, uint32_t physicalAddress,
                                     std::span<uint8_t> bytes, std::string* error = nullptr) override;
    [[nodiscard]] bool SupportsPicaDisplayTransferReadback() const override {
        return true;
    }
    bool ReadPicaDisplayTransferBytes(const GfxNativePicaDisplayTransferView& transfer, uint32_t physicalAddress,
                                      std::span<uint8_t> bytes, std::string* error = nullptr) override;
    [[nodiscard]] float PicaNamespaceResolutionScale(uint64_t targetNamespace) const noexcept override;
    bool SetPicaNamespaceResolutionScale(uint64_t targetNamespace, float scale) override;

    void StartDrawToFramebuffer(int fbId, float noiseScale) override;
    void CopyFramebuffer(int fbDstId, int fbSrcId, int srcX0, int srcY0, int srcX1, int srcY1, int dstX0, int dstY0,
                         int dstX1, int dstY1) override;
    void ClearFramebuffer(bool color, bool depth) override;
    void ClearDepthRegion(int x, int y, int w, int h) override;
    void ReadFramebufferToCPU(int fbId, uint32_t width, uint32_t height, uint16_t* rgba16Buf) override;
    bool ReadFramebufferRgb8ToCPU(uint32_t width, uint32_t height, uint8_t* rgb) override;
    bool BeginAsyncThumbnailCapture() override;
    bool TryConsumeAsyncThumbnail(std::vector<uint8_t>& outRgba, uint32_t& outWidth, uint32_t& outHeight) override;
    void SetPendingPicaDepthProbes(std::span<const PicaDepthProbeRequest> probes) override;
    size_t TakeReadyPicaDepthProbes(PicaDepthProbeResult* outResults, size_t capacity) override;
    void ResolveMSAAColorBuffer(int fbIdTarger, int fbIdSrc) override;
    std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff>
    GetPixelDepth(int fb_id, const std::set<std::pair<float, float>>& coordinates) override;
    void* GetFramebufferTextureId(int fbId) override;
    void SelectTextureFb(int fbId) override;
    void DeleteTexture(uint32_t texId) override;
    void SetTextureFilter(FilteringMode mode) override;
    FilteringMode GetTextureFilter() override;
    void SetSrgbMode() override;
    ImTextureID GetTextureById(int id) override;
    void SetCurrentPrimDepth(float depth) override;

    // ImGui draw data on the window, in renderer order (Fast3dGui routes a
    // copy here on the render thread). Only the font atlas is sampled.
    void RenderImGui(const ImDrawData* data);

    [[nodiscard]] const Deko3dBackendCounters& Counters() const noexcept {
        return mCounters;
    }

  private:
    // Binds the window image as the render target (acquiring it) and does
    // the clear left pending by the frame-begin ClearFramebuffer.
    void BindWindowTarget();

    struct PicaProgram {
        Deko3d::PicaProgramPick Pick = Deko3d::PicaProgramPick::NoVertex;
        const DkShader* Vertex = nullptr;
        const DkShader* Fragment = nullptr;
        size_t VertexUsedBytes = static_cast<size_t>(-1);
        size_t FragmentUsedBytes = static_cast<size_t>(-1);
        uint8_t FragmentStageFlags = 0U;
        bool VertexStageUsedPreCanonFallback = false;
        bool VertexUsedFallback = false;
    };
    // The shaders of a draw (package 3); no draw ever compiles.
    PicaProgram ResolvePicaProgram(const GfxNativePicaDrawView& draw, bool noColorShader = false,
                                   bool preferNoDiscard = false);
    // Strictly ready-only lookup for the precompiled ropAlphaTestHandled=true
    // Early-Z fragment variant (never compiles on console, never uses uber).
    bool TryResolveNoDiscardFragment(const GfxNativePicaDrawView& draw, PicaProgram& program);
    // config/deko3d_cutout_prepass: the fragment stages of the two passes of a
    // depth-writing alpha cutout. Both set, or both nullptr (single pass).
    struct PicaCutoutStages {
        const DkShader* AlphaOnly = nullptr; // pass 1: AlphaOnlyDiscard stage cut from the draw's own stage
        const DkShader* Color = nullptr;     // pass 2: precompiled no-discard early-Z color stage
    };
    // Everything PlanPicaCutoutTwoPass() needs but the bound depth buffer,
    // alpha-to-coverage and the stage readiness.
    [[nodiscard]] Deko3d::PicaCutoutTwoPassInfo MakePicaCutoutTwoPassInfo(
        const GfxNativePicaDrawView& draw, const PicaProgram& program, const Deko3d::PicaOutputMergerPlan& merger,
        bool noColorShader, bool alphaAlwaysPass) const noexcept;
    // Ready-only for the color stage; the AlphaOnlyDiscard stage is derived
    // once per fragment identity and compiled in the background (never in the
    // DKP1 pack), so the draw stays single-pass until it is ready.
    void ResolvePicaCutoutStages(const GfxNativePicaDrawView& draw, const PicaProgram& program,
                                 PicaCutoutStages& stages);
    [[nodiscard]] bool IsPlainNoSideEffectFragment(const GfxNativePicaDrawView& draw) noexcept;
    Deko3d::PicaStageEntry<DkShader> ResolvePicaStage(Deko3d::ShaderStage stage, std::string_view canonical,
                                                      Renderer3ds::PicaShaderSourceIdentity identity, bool block = true,
                                                      uint64_t waitLimitNs = Deko3d::kUnlimitedWaitNs,
                                                      std::string_view fallbackCanonical = {},
                                                      uint64_t stateKey = 0U, uint16_t dialectFlags = 0U,
                                                      uint64_t prewarmedDkshKey = 0U,
                                                      uint32_t prewarmedUsedBytes = 0U,
                                                      uint8_t prewarmedStageFlags = 0U);
    void LogPicaProgramCounters(const char* when);
    // Package 5 (gfx_deko3d_pica_draw.cpp).
    void InitPica();
    void RunDepthBiasCalibrationProbe();
    void RunZcullFlipCalibrationProbe();
    void RunStripCopyHardwareProbe();
    bool SubmitPicaRawTextureCopy(const GfxNativePicaDisplayTransferView& transfer, std::string* error);
    bool SubmitPicaCopyDisplayTransfer(const GfxNativePicaDisplayTransferView& transfer, std::string* error);
    bool SubmitPicaDirectTargetCopyDisplayTransfer(const GfxNativePicaDisplayTransferView& transfer, std::string* error);
    void BindMultisampleMode(uint8_t samples, bool alphaToCoverage = false);
    bool SeedPicaTargetMsaaFrom1xBackdrop(Deko3d::PicaTarget& target);
    void ActivatePicaTargetMsaa(Deko3d::PicaTarget& target, Deko3d::PicaDepthTarget* depth);
    bool ReenterPicaTargetMsaaFrom1x(Deko3d::PicaTarget& target);
    bool ResolvePicaColorMsaaSubRect(Deko3d::PicaTarget& target, uint32_t resolveW, uint32_t resolveH,
                                     bool foldZcull = false);
    bool ResolvePicaTargetMsaaIfDirty(Deko3d::PicaTarget& target, bool exitMsaa = false, bool fullExtent = false);
    static void FormatDiagnosticSnapshot(void* user, char* outBuf, size_t outBufSize);
    void BindPicaTarget(Deko3d::PicaTarget& target, Deko3d::PicaDepthTarget* depth, bool alphaToCoverage = false);
    void MaterializePendingPicaDepthClear(Deko3d::PicaDepthTarget& depth, bool wantMsaa);
    void BindPicaDepthOnly(Deko3d::PicaDepthTarget& depth, bool useMsaa = false);
    bool ApplyPendingPicaColorFills(const Deko3d::PicaColorTargetKey& key, Deko3d::PicaTarget& target);
    bool ApplyPendingPicaDepthFills(const Deko3d::PicaDepthTargetKey& key, Deko3d::PicaDepthTarget& depth);
    void ApplyPicaColorFill(const GfxNativePicaMemoryFillView& fill, const Deko3d::PicaColorTargetKey& key,
                            Deko3d::PicaTarget& target);
    void ApplyPicaDepthFill(const GfxNativePicaMemoryFillView& fill, const Deko3d::PicaDepthTargetKey& key,
                            Deko3d::PicaDepthTarget& depth);
    void PreservePicaDirectSnapshot(Deko3d::PicaTarget& target);
    void PreservePicaDirectSnapshotsAtAddress(uint64_t targetNamespace, uint32_t colorAddress);
    void SnapshotDirectTargetsForReset(bool submitAndWait = true);
    // Barriers before the next draw: uploads/descriptors/shader code.
    void FlushPicaInvalidations();
    bool RecordPicaDraw(const GfxNativePicaDrawView& draw, const PicaProgram& program,
                        const Deko3d::PicaOutputMergerPlan& merger,
                        Deko3d::PicaTarget& target, Deko3d::PicaDepthTarget* depth, bool anyCopyReference,
                        bool copySourceUnprocessed3d, bool needFxaaClass, bool is2dUi,
                        bool noColorShader = false, bool repaintsPassedScene = false,
                        uint64_t targetNamespace = 0U,
                        Deko3d::PicaAlphaTestEvaluation alphaEval = {},
                        PicaCutoutStages cutoutStages = PicaCutoutStages{nullptr, nullptr},
                        bool* alphaZeroDropOut = nullptr);
    void ApplyTargetFxaa(Deko3d::PicaTarget& target, Deko3d::PicaDepthTarget* sceneDepth);
    // Clean-room analytical SMAA 1x: runs Pass 1 (edge) + Pass 2 (2-texel linear
    // weights), plus Pass 3 (blend into FxaaAlt + swap) only when !fuseWithPost.
    // When fuseWithPost is true, Pass 3 is folded into scanout_post_smaa_fsh.glsl.
    bool RenderPicaSmaa(Deko3d::PicaTarget& target, const Deko3d::PicaScanoutUvParams& uvParams,
                        bool fuseWithPost = false, bool postPassFollows = false);
    // Interleaved fused SMAA Pass 1/2 + Bloom Pass 0/1/2 (and optional wide
    // halo passes 3..5) sharing barriers 1 and 2 to save 2 DkBarrier_Full stalls.
    bool RenderPicaSmaaAndBloomInterleaved(Deko3d::PicaTarget& target, const Deko3d::PicaScanoutUvParams& uvParams,
                                           Deko3d::PicaBloomPlan* planOut, bool applyGrade);
    // 3D bloom pass (config/post_bloom, independent of config/post_grade):
    // threshold + 1/8 downsample of the source content rect, then a separable
    // Gaussian into mTargets.Bloom(). Returns false if shaders/images missing.
    bool RenderPicaBloom(uint32_t sourceSlot, const Deko3d::PicaScanoutUvParams& sourceUv,
                         Deko3d::PicaBloomPlan* planOut = nullptr, bool sourceHwCompressed = false,
                         bool applyGrade = true, bool sourceIsMsaa = false);
    // Half-resolution depth crease AO pass (config/post_ao, independent of
    // config/post_grade): evaluates crease AO at 1/4 pixel count into
    // mTargets.Ao() (RGBA16F), bilaterally upsampled in scanout_post_fsh.glsl
    // (or scanout_post_msaa_fsh.glsl when depthIsMsaa is true).
    bool RenderPicaHalfResAo(uint32_t depthSlot, const Deko3d::PicaTargetExtent& extent,
                             const Deko3d::PicaTargetExtent& alloc, Deko3d::PicaAoPlan* planOut = nullptr,
                             bool depthIsMsaa = false, bool depthAlreadyDrained = false);
    // Hardware 2DMS -> 2D depth resolve pass: copies sample 0 of DepthMsaa into
    // 1x DepthStencil so Depth AO and casfar work alongside hardware 2x/4x/8x MSAA.
    bool ResolvePicaDepthMsaaForSampling(Deko3d::PicaDepthTarget& depth, uint32_t contentW, uint32_t contentH);
    // Real-time GPU single-pass xBRZ Freescale upscaling (and optional
    // sub-tile HD pack compositing) for freshly uploaded or mutated eligible
    // world textures queued during PicaResources::Prepare().
    void ExecutePendingScaleForcePasses();
    [[nodiscard]] bool FrameAnyPostEffectActive() const noexcept {
        const bool bloomMode = mFrameBloomActive && mScanoutPostFragment != nullptr;
        return Deko3d::IsEffectivePicaTitleGradeActive(
                   mFrameGradeActive, mPostTuning, bloomMode, mFrameDisplayColorProfile) ||
               (mFrameSharpenActive && mPostTuning.SharpenStrength > 0.0F) ||
               Deko3d::IsEffectivePicaBloomPostActive(mFrameBloomActive, mPostTuning) ||
               (mFrameAoActive && (mPostTuning.Ao > 0.0F || mPostTuning.AoShine > 0.0F));
    }
    [[nodiscard]] bool SmaaShadersReady() const noexcept {
        return mScanoutVertex != nullptr && mScanoutSmaaEdgeFragment != nullptr &&
               mScanoutSmaaWeightFragment != nullptr && mScanoutSmaaBlendFragment != nullptr;
    }
    [[nodiscard]] bool FusedSmaaPostShadersReady() const noexcept {
        return mScanoutVertex != nullptr && mScanoutSmaaEdgeFragment != nullptr &&
               mScanoutSmaaWeightFragment != nullptr && mScanoutPostSmaaFragment != nullptr;
    }
    // Any of FXAA, SMAA, MSAA edge-only AA, Color grading, Sharpening, Bloom, or AO
    // runs in the 3D-only post pass this frame.
    [[nodiscard]] bool FramePostPassActive() const noexcept {
        return mScanoutVertex != nullptr &&
               ((mFrameFxaaActive && mScanoutFxaaFragment != nullptr) ||
                (mFrameSmaaActive && (SmaaShadersReady() || FusedSmaaPostShadersReady())) ||
                (FrameAnyPostEffectActive() && mScanoutPostFragment != nullptr) ||
                (Deko3d::ShouldEnablePicaMsaaEdgeAa(mTargets.MsaaSamples(), mPostTuning) &&
                 mScanoutPostFragment != nullptr));
    }
    [[nodiscard]] bool FrameDepthSamplingNeeded() const noexcept {
        return (mFrameAoActive && (mPostTuning.Ao > 0.0F || mPostTuning.AoShine > 0.0F)) ||
               (mFrameSharpenActive && mPostTuning.CasFarFade > 0.0F &&
                mPostTuning.SharpenStrength > 0.0F && mPostTuning.AoDepthMode <= 1U);
    }
    void DrawTargetBottomScrim(Deko3d::PicaTarget& target, float alpha, float heightFrac);
    void DrawPicaScanout(const GfxNativePicaDisplayTransferView& transfer, const Deko3d::PicaDisplay& display,
                         const Deko3d::PicaTransferPlan& plan, float allocScale);
    void PollCompletedPicaDepthProbes();
    void RecordPicaDepthProbes(const Deko3d::PicaTarget& target, Deko3d::PicaDepthTarget* sceneDepth);
    void DestroyPicaDepthProbes() noexcept;
    // Opens the device frame (if needed) and starts the resources' frame
    // once per device frame.
    void EnsureFrame();
    // Package 6 (gfx_deko3d_ui.cpp).
    struct UiTexture {
        Deko3d::PicaResources::ImageSlabBlock Allocation;
        DkImage Image{};
        uint32_t ImageSlot = Deko3d::PicaResources::kMaxImages;
        uint32_t Width = 0;
        uint32_t Height = 0;
        uint8_t MipLevels = 1;
        Deko3d::PicaSamplerKey Sampler{};
    };
    struct UiRetired {
        Deko3d::PicaResources::ImageSlabBlock Allocation;
        uint32_t ImageSlot = Deko3d::PicaResources::kMaxImages;
        uint64_t Frame = 0;
    };
    void InitUi();
    void ShutdownUi();
    void SyncCustomImGuiTextures();
    void IngestCustomImGuiTextures(bool allowImmediate);
    void StepCustomImGuiTextureUploads();
    // Frees what the GPU can no longer read (BeginFrame of a device frame).
    void CollectUiRetired();
    void RetireUi(const Deko3d::PicaResources::ImageSlabBlock& allocation, uint32_t imageSlot);
    UiTexture* SelectedUiTexture();
    bool UploadUiTexture(UiTexture& texture, const uint8_t* rgba8, uint32_t width, uint32_t height,
                         uint8_t mipLevels = 1U);
    bool TryUploadCustomUiTextureImmediate(UiTexture& texture, const uint8_t* rgba8, uint32_t width, uint32_t height,
                                           uint8_t mipLevels, uint32_t totalStagingBytes);
    // Records one triangle list on the window (vertices in the UI layout).
    bool RecordUiDraw(const float* vertices, size_t floats, size_t vertexCount, Deko3d::UiVertexLayout layout,
                      const UiTexture* texture, const Deko3d::UiRect& viewport, const Deko3d::UiRect& scissor,
                      float clipYScale, bool blend, const float* transform);
    void LogUiCounters(const char* when);

    Deko3d::Device mDevice;
    Deko3d::ShaderStore mShaders;
    Deko3d::PicaResources mResources;
    uint64_t mResourcesFrame = ~0ULL;
    Deko3d::PicaDrawResources mDrawResources;
    Deko3d::PicaTargets mTargets;
    struct LastDirectPrimaryScanout {
        bool Valid = false;
        uint64_t TargetNamespace = 0U;
        uint32_t InputAddress = 0U;
        uint32_t InputWidth = 0U;
        uint32_t InputHeight = 0U;
        uint32_t InputLineOffset = 0U;
        uint32_t OutputAddress = 0U;
        uint32_t OutputHeight = 0U;
        uint64_t CompletionId = 0U;
        uint64_t SourceVersion = 0U;
        Deko3d::PicaTransferPlan Plan{};
    };
    struct LastDisplayReadbackCache {
        uint64_t Frame = ~0ULL;
        uint64_t TargetNamespace = 0U;
        uint32_t OutputAddress = 0U;
        uint64_t CompletionId = 0U;
        uint16_t OutputWidth = 0U;
        uint16_t OutputHeight = 0U;
        uint32_t Flags = 0U;
        std::vector<uint8_t> Bytes;
    };
    LastDisplayReadbackCache mLastDisplayReadback{};
    struct PreservedTopScanout {
        bool Valid = false;
        uint64_t TargetNamespace = 0U;
        uint32_t OutputAddress = 0U;
        uint32_t Flags = 0U;
        float AllocScale = 1.0F;
    };
    LastDirectPrimaryScanout mLastDirectPrimaryScanout{};
    LastDirectPrimaryScanout mLastDirectOverlayScanout{};
    PreservedTopScanout mPreservedTopScanout{};
    bool mAllowMissingSourceAfterReset = false;
    std::vector<Deko3d::PendingPicaFill> mPendingFills;
    uint64_t mNextFillSerial = 0U;
    // What dkCmdBufBindRenderTargets holds: a PICA colour/depth pair, the
    // window, or nothing known (frame start, after a target was created).
    const void* mBoundTarget = nullptr;
    const void* mBoundDepth = nullptr;
    bool mBoundTargetIsMsaa = false;
    bool mBoundDepthIsMsaa = false;
    uint8_t mMsaaConfigMode = 0U;
    const DkShader* mScanoutVertex = nullptr;
    const DkShader* mScanoutFragment = nullptr;
    const DkShader* mScanoutFxaaFragment = nullptr;
    const DkShader* mScanoutRoundFragment = nullptr; // PresentRoundMask
    const DkShader* mScanoutPostFragment = nullptr;  // config/post_grade
    const DkShader* mScanoutAoFragment = nullptr;    // config/post_ao (half-res crease AO)
    const DkShader* mScanoutBloomDownVertex = nullptr;
    const DkShader* mScanoutBloomDownMsaaVertex = nullptr;
    const DkShader* mScanoutBloomDownFragment = nullptr;
    const DkShader* mScanoutBloomDownMsaaFragment = nullptr;
    const DkShader* mScanoutBloomBlurFragment = nullptr;
    const DkShader* mScanoutXbrzFreescaleFragment = nullptr;
    const DkShader* mScanoutDepthResolveFragment = nullptr;
    const DkShader* mScanoutColorResolveFragment = nullptr;
    const DkShader* mScanoutDirectCopyMsaaFragment = nullptr; // direct 2DMS sample-0 DirectTargetCopy downsample
    const DkShader* mScanoutAoMsaaFragment = nullptr;   // direct half-res MSAA depth AO
    const DkShader* mScanoutPostMsaaFragment = nullptr; // fused 2x MSAA resolve + post
    const DkShader* mScanoutPostMsaaLeanFragment = nullptr; // lean 24-GPR 2x MSAA Bloom+CAS+Grade post
    const DkShader* mScanoutPostMsaaFastNoGiVibFragment = nullptr; // low-GPR 2x MSAA NoGI+VibOnly post
    const DkShader* mScanoutResolveGradeMsaaFragment = nullptr; // fast 9-GPR 2x MSAA resolve + grade
    const DkShader* mScanoutSmaaEdgeFragment = nullptr;   // clean-room SMAA 1x pass 1 (edges)
    const DkShader* mScanoutSmaaWeightFragment = nullptr; // clean-room SMAA 1x pass 2 (weights)
    const DkShader* mScanoutSmaaBlendFragment = nullptr;  // clean-room SMAA 1x pass 3 (blend)
    const DkShader* mScanoutPostSmaaFragment = nullptr;   // fused SMAA 1x blend + 3D remaster post (full fallback)
    const DkShader* mScanoutPostSmaaLeanFragment = nullptr; // lean 21-GPR fused SMAA+post fallback
    const DkShader* mScanoutPostSmaaNoAoFragment = nullptr; // AO=0, Debug=0, FarCas=0 (Gamma+LR+Dynamic GI)
    const DkShader* mScanoutPostSmaaFastNoGiFragment = nullptr; // AO=0, Debug=0, LR=0, FarCas=0, Gamma=1, GI=0
    const DkShader* mScanoutPostSmaaFastGi1Fragment = nullptr;  // AO=0, Debug=0, LR=0, FarCas=0, Gamma=1, GI=1
    const DkShader* mScanoutPostSmaaFastGi2Fragment = nullptr;  // AO=0, Debug=0, LR=0, FarCas=0, Gamma=1, GI=2
    const DkShader* mDepthOnlyFragment = nullptr; // config/depth_prepass
    const DkShader* mPicaNormquatAlignGeometry = nullptr; // embedded normquat alignment GS
    uint8_t mNormquatGsMode = Deko3d::kDeko3dNormquatGsModeAuto; // config/deko3d_normquat_gs
    bool mCutoutPrepass = false; // config/deko3d_cutout_prepass (two-pass early-Z alpha cutouts; off by default)
    uint8_t mDepthBiasFoldMode = Deko3d::kDefaultDeko3dDepthBiasFoldMode; // config/deko3d_depth_bias_fold (0=off, 1=fold [default], 2=fold+keep zcull barrier)
    float mDepthBiasScale = Deko3d::kDefaultDeko3dDepthBiasScale;         // config/deko3d_depth_bias_scale (default 0.5F, GM20B Z24 calibrated)
    // config/deko3d_index_base_reuse: indexed PICA draws above the bound index
    // address use firstIndex instead of a new dkCmdBufBindIdxBuffer ("0": one
    // bind per index address, for hardware A/B).
    bool mIndexBaseReuse = true;
    // Tracks whether the GPU queue currently has a geometry shader bound.
    // Deko3D queue shader state persists across command list submissions, so
    // this MUST only be cleared when UnbindPicaGeometryShaderIfActive() emits
    // dkCmdBufBindShaders(cmd, DkStageFlag_Geometry, nullptr, 0) or at Shutdown().
    bool mGeometryShaderBound = false;
    uint32_t mLinearClampSampler = 0;
    uint32_t mNearestClampSampler = 0; // the post pass's depth taps
    bool mCullInvert = false;    // config/deko3d_cull_invert
    // config/deko3d_barrier (diagnosis): the barrier after new images, as
    // words "full|primitives|fragments|none image descriptors shader l2".
    DkBarrier mImageBarrierMode = DkBarrier_Full;
    uint32_t mImageBarrierFlags = Deko3d::kDefaultPicaImageBarrierFlags;
    bool mFlipY = true;          // config/deko3d_flip_y ("0": the p6 orientation, upside down)
    bool mDynamicDock = true;    // config/deko3d_dynamic_dock containing 0 turns it off
    bool mLeanBarriers = false;  // config/deko3d_lean_barriers
    bool mBlitBarrier = false;   // config/deko3d_blit_barrier
    bool mDirectScanout = true;  // config/deko3d_direct_scanout ("0": copy to a display image first)
    // config/deko3d_scanout_barrier: "fragments" (default) orders prior
    // fragment/ROP writes before scanout samples the render target without
    // draining the full pipeline; "full" restores DkBarrier_Full.
    DkBarrier mScanoutBarrier = DkBarrier_Full;
    bool mDepthFillDedupe = true; // config/deko3d_depth_fill_dedupe ("0": every depth fill clears)
    // config/deko3d_alpha_zero_drop: alpha-blended draws without depth write
    // or stencil test run with the alpha test "greater than zero"
    // (PicaOutputMergerPlan::AlphaZeroKeepsDestination). Off by default.
    bool mAlphaZeroDrop = false;
    uint8_t mPostAaMode = Deko3d::kDeko3dPostAaModeFxaa; // config/fxaa ("0": Off, "1"/absent: FXAA, "2"/"smaa": SMAA)
    bool mGrade = true;          // config/post_grade ("0": disable filmic 3D color grading; matches Settings menu default)
    bool mSharpen = true;        // config/post_sharpen ("0": disable 3D CAS sharpening; matches Settings menu default)
    // Per-frame snapshots of atomic / A/B toggle states so the per-draw hot
    // path avoids repeated atomic loads on every draw call.
    bool mFrameGrassEnabled = false;
    bool mFrameFxaaActive = false;
    bool mFrameSmaaActive = false;
    bool mFrameGradeActive = false;
    bool mFrameSharpenActive = false;
    bool mBloom = true;              // config/post_bloom ("0": disable bloom / fake GI, independent of post_grade)
    bool mAo = true;                 // config/post_ao ("0": disable depth crease AO, independent of post_grade)
    bool mPostNoHud = true;          // config/post_nohud ("0": HUD-less frames keep the depthless scanout grade)
    bool mPostRepaint = false;       // config/post_repaint ("1": a full-viewport copy repaint re-arms the pass)
    uint32_t mPostRepaintLogs = 0;
    // config/post_tune ("lift=1.0 gi=0.4 gisat=0.5 gifade=0.1"): look values for
    // A/B sweeps without a rebuild; the defaults are the shipping constants.
    Deko3d::PicaPostTuning mPostTuning;
    bool mFrameBloomActive = false;
    bool mFrameAoActive = false;  // mAo turned by PicaAbCycle::kAo (independent of grade)
    bool mFrameAlphaZeroDropActive = false;
    int8_t mFrameDisplayBrightnessPercent = 0;
    uint8_t mFrameDisplayColorProfile = Deko3d::kDisplayColorProfileDefault;
    uint8_t mFrameDisplayScreenScalePercent = 100U;
    uint32_t mFrameEffectiveEarlySubmitDraws = 0;
    bool mLastDocked = false;
    uint32_t mDockPollCalls = 0; // StartFrame calls since the dock state was last asked
    struct Deko3dDrawStateCache {
        bool ShadersValid = false;
        const DkShader* VertexShader = nullptr;
        const DkShader* FragmentShader = nullptr;
        const DkShader* GeometryShader = nullptr;
        bool LastDrawUsedUber = false;
        // What dkCmdBufBindUniformBuffer last wrote for PICA draws (Wave C5):
        // DkStage_Vertex slot 0 and DkStage_Fragment slot 4.
        Deko3d::PicaUniformBindSlot VertexUbo{};
        Deko3d::PicaUniformBindSlot FragmentUbo{};
        // Stream addresses of the glyph-outline helper's constant parameter
        // block and constant triangle (Wave C5), keyed by device frame.
        Deko3d::PicaConstantStreamCache OutlineSolidParams{};
        Deko3d::PicaConstantStreamCache OutlineSolidVerts{};
        bool TexturesValid = false;
        std::array<DkResHandle, 3> Textures{};
        DkResHandle LightingLut = 0;
        bool VertexInputValid = false;
        uint64_t VertexInputCacheRevision = 0;
        uint32_t VertexInputLayoutId = 0;
        std::array<DkVtxAttribState, Deko3d::kPicaVertexAttributeCount> Attribs{};
        std::array<DkVtxBufferState, Deko3d::kPicaVertexAttributeCount> Buffers{};
        uint8_t ActiveBufferCount = 0;
        // dkCmdBufBindVtxBuffers per slot (Wave C3): unchanged slots are not rebound.
        Deko3d::PicaVertexExtentCache VtxExtents{};
        bool OutputMergerValid = false;
        uint32_t ColorStateKey = 0; // Deko3d::PackPicaColorStateKey of the bound DkColorState
        bool AlphaRefValid = false;
        float LastAlphaRef = 0.0F;
        uint8_t ColorMask = 0;
        bool BlendStateValid = false;
        uint64_t BlendKey = 0;
        bool BlendConstValid = false;
        std::array<float, 4> BlendConst{};
        bool DepthStencilValid = false;
        uint64_t DepthStencilKey = 0;
        bool StencilDynamicValid = false;
        uint8_t StencilWriteMask = 0;
        uint8_t StencilRef = 0;
        uint8_t StencilCompareMask = 0;
        bool RasterValid = false;
        bool DepthBias = false; // rasterizer state with depth bias enabled (depth-only or folded polygon offset)
        bool DepthBiasValueSet = false;
        float DepthBiasUnits = 0.0F;
        DkFace CullMode = DkFace_None;
        DkFrontFace FrontFace = DkFrontFace_CCW;
        // What dkCmdBufSetViewports last wrote (Wave C4). ApplyDkViewport is the
        // only writer and keeps it, for PICA draws and every other path alike.
        Deko3d::PicaViewportEmitCache HwViewport{};
        bool ViewportSwizzleSet = false;
        bool ScissorValid = false;
        DkScissor Scissor{};
        bool IndexValid = false;
        DkIdxFormat IndexFormat = DkIdxFormat_Uint16;
        // Address dkCmdBufBindIdxBuffer was given; draws above it within the
        // same owning DkMemBlock reach their indices through firstIndex
        // (Wave C4, Deko3d::PlanPicaIndexBind).
        DkGpuAddr IndexBase = DK_GPU_ADDR_INVALID;
        DkGpuAddr IndexBlockBase = DK_GPU_ADDR_INVALID;
        bool MultisampleValid = false;
        uint8_t MultisampleSamples = 1U;
        bool MultisampleAlphaToCoverage = false;

        void Reset() noexcept { *this = Deko3dDrawStateCache{}; }
    };
    bool mWidescreenMenus = true;
    float mLastPaddedTopViewportY = 0.0F;
    bool mLastProjectionValid = false;
    std::array<uint8_t, 64> mLastProjectionBytes{};
    Sm3dl::GlProjectionScales mLastProjectionScales{};
    struct WideViewportCache {
        bool Valid = false;
        bool UniformsAvailable = false;
        bool HasProj = false;
        bool ProjUnknown = false;
        bool AnyCopyReference = false;
        bool TexturesEmpty = false;
        uint8_t WidescreenPlacement = 0;
        uint8_t CompositionDomain = 0;
        uint8_t CompositionLayer = 0;
        uint8_t ScissorMode = 0;
        float WidescreenCanvasShift = 0.0F;
        float ActiveContentOriginY = 0.0F;
        float ViewportX = 0.0F;
        float ViewportY = 0.0F;
        float ViewportWidth = 0.0F;
        float ViewportHeight = 0.0F;
        float ViewportNear = 0.0F;
        float ViewportFar = 1.0F;
        uint32_t ScissorX1 = 0;
        uint32_t ScissorY1 = 0;
        uint32_t ScissorX2 = 0;
        uint32_t ScissorY2 = 0;
        uint32_t FramebufferWidth = 0;
        uint32_t FramebufferHeight = 0;
        uint32_t TargetWidth = 0;
        uint32_t TargetHeight = 0;
        float Scale = 0.0F;
        float ScaleY = 0.0F;
        std::array<uint8_t, 64> ProjBytes{};
        Deko3d::PicaViewportF Viewport{};
        Deko3d::PicaRect Scissor{};
    };
    static constexpr size_t kWideViewportCacheSlots = 4U;
    std::array<WideViewportCache, kWideViewportCacheSlots> mWideViewportCache{};
    struct LastProgramCache {
        bool Valid = false;
        bool DepthOnly = false;
        bool PreferNoDiscard = false;
        Renderer3ds::PicaShaderSourceIdentity VertexId{};
        Renderer3ds::PicaShaderSourceIdentity FragmentId{};
        PicaProgram Program{};
    } mLastProgramCache;
    static constexpr size_t kProgramL1Slots = 64U;
    std::array<LastProgramCache, kProgramL1Slots> mProgramL1{};
    uint64_t mLastBlockingTimeouts = 0U;
    void InvalidateProgramCaches() noexcept {
        mLastProgramCache.Valid = false;
        for (auto& slot : mProgramL1) {
            slot.Valid = false;
        }
        mShadedVertexUsedBytes.Reset();
    }
    struct PlainNoSideEffectFragL1 {
        bool Valid = false;
        bool Plain = false;
        uint64_t Id = 0;
    };
    static constexpr size_t kPlainNoSideEffectFragSlots = 32U;
    std::array<PlainNoSideEffectFragL1, kPlainNoSideEffectFragSlots> mPlainNoSideEffectFragL1{};
    static size_t ProgramL1Index(uint64_t vertexId, uint64_t fragmentId, bool depthOnly,
                                 bool preferNoDiscard = false) noexcept {
        uint64_t h = vertexId ^ (fragmentId * 0x9E3779B97F4A7C15ULL) ^
                     (depthOnly ? 0x517CC1B727220A95ULL : 0ULL) ^
                     (preferNoDiscard ? 0x94D049BB133111EBULL : 0ULL);
        h ^= h >> 33U;
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= h >> 33U;
        return static_cast<size_t>(h) & (kProgramL1Slots - 1U);
    }
    Deko3dDrawStateCache mDrawState;
    Deko3d::PicaZcullTracker mZcullTracker;
    bool mZcullFlipRoSkip = false; // config/deko3d_zcull_flip_ro_skip (default off until zcull_flip_calib passes)
    struct ExplicitDepthSampleKey {
        uint32_t DepthRangeBits = 0U;
        uint32_t NearPlaneBits = 0U;
        uint8_t Flags = 0U;
    };
    static constexpr uint32_t kMaxExplicitDepthSamples = 12U;
    std::array<ExplicitDepthSampleKey, kMaxExplicitDepthSamples> mExplicitDepthSamples{};
    uint32_t mExplicitDepthSampleCount = 0U;
    uint32_t mPackMissFragLogs = 0U;
    // GPU marks: the draws recorded since the last mark tested stencil
    // (Deko3d::Device::GpuMark::Stencil). MarkDrawRun closes the run.
    bool mDrawRunStencil = false;
    void MarkDrawRun();
    // config/deko3d_early_submit (off; the comparison cycle's "submit" and
    // the settings menu turn it): draws per part of the scene handed to the
    // GPU while the rest is recorded (Deko3d::ParseEarlySubmitDraws), the
    // draws recorded since the last part, and the device frame they belong to.
    uint32_t mEarlySubmitDraws = 0;
    // How the steady-state early parts of a frame are capped (the line's
    // second token, Deko3d::ParseEarlySubmitPartsPolicy): a number keeps the
    // fixed cap ("64 1", "64 2": part 2 after a draw), "aligned" allows part 2
    // only at a drained boundary, "auto" (the default) does the same while the
    // adaptive controller holds the cap at 2.
    Deko3d::EarlySubmitPartsPolicy mEarlySubmitPolicy{};
    Deko3d::EarlySubmitAdaptiveController mEarlySubmitAdaptive{};
    uint64_t mRecentGpuBusyNs = 0U;
    // The policy and the controller's cap as the frame uses them (EnsureFrame).
    Deko3d::EarlySubmitFrameParts mFrameEarlySubmitParts{};
    // The frame's aligned part 2 went out, or its window passed without a
    // drained boundary.
    bool mAlignedPartSettled = false;
    uint32_t mDrawsSincePart = 0;
    uint32_t mPartsSubmittedThisFrame = 0;
    uint32_t mDrawsThisFrame = 0;           // total recorded draws of frame mPartFrame (command-pressure safety)
    uint32_t mDrawsPreviousFrame = 0;       // previous frame total draws
    uint32_t mShadedDrawsSincePart = 0;     // non-DepthOnly draws since last part (steady-state early submit)
    uint32_t mPart1DrawsSincePart = 0;      // non-DepthOnly, non-alpha-zero-drop draws for Part 1 kickoff
    uint32_t mShadedDrawsThisFrame = 0;     // non-DepthOnly draws of frame mPartFrame
    uint32_t mShadedDrawsPreviousFrame = 0; // previous frame non-DepthOnly draws
    uint32_t mPrepassDrawsThisFrame = 0;    // DepthOnly prepass draws of frame mPartFrame
    uint64_t mPartFrame = ~uint64_t{0};
    Deko3d::PicaShadedVertexUsedBytesCache mShadedVertexUsedBytes{};
    void BeginScenePartFrame();
    void MaybeSubmitScenePart(bool depthOnly, bool alphaZeroDrop = false);
    void MaybeSubmitAlignedScenePart(bool depthOnly);
    // config/trace_lighting_frames: zero-overhead when absent (0U). When set,
    // logs compact per-frame lighting lines to deko3d.txt for lit primary-target
    // draws (ActiveLightCount >= 2 or BumpMode != None), capped at 200 lines.
    static constexpr uint32_t kTraceLightingMaxLines = 200U;
    uint32_t mTraceLightingFrames = 0U;
    uint32_t mTraceLightingFramesSeen = 0U;
    uint32_t mTraceLightingLinesLogged = 0U;
    uint64_t mTraceLightingLastFrame = ~uint64_t{0};
    uint32_t mTraceLightingLoggedThisFrame = 0U;
    std::array<uint64_t, 4> mTraceLightingFrameHashes{};
    void MaybeTraceLightingDraw(const GfxNativePicaDrawView& draw, const Deko3d::PicaTarget& target,
                                bool isLowerPass, bool noColorShader, uint8_t colorMask);
    void UnbindPicaGeometryShaderIfActive(DkCmdBuf cmd) noexcept {
        if (mGeometryShaderBound) {
            dkCmdBufBindShaders(cmd, DkStageFlag_Geometry, nullptr, 0);
            mGeometryShaderBound = false;
            mDrawState.GeometryShader = nullptr;
        }
    }
    // Every viewport goes through here: deko3d 0.5.0 always flips clip-space
    // y in the viewport (y up, like GL) while OriginUpperLeft stores row 0 at
    // the top, so NDC -1 landed on the last row. A NegativeY viewport swizzle
    // undoes it before the viewport (p6b's negative-height viewport made the
    // hardware viewport clip rect garbage: black screen).
    void ApplyDkViewport(DkCmdBuf cmd, float x, float y, float width, float height,
                         float nearZ = 0.0F, float farZ = 1.0F) noexcept {
        // Wave C4: a viewport that is already in place is not written again
        // (mDrawState.HwViewport; mDrawState.Reset() forgets it).
        if (mDrawState.HwViewport.ShouldEmit(x, y, width, height, nearZ, farZ)) {
            const DkViewport viewport = {x, y, width, height, nearZ, farZ};
            dkCmdBufSetViewports(cmd, 0, &viewport, 1);
        }
        if (!mDrawState.ViewportSwizzleSet) {
            const DkViewportSwizzle swizzle = {DkSwizzle_PositiveX, Deko3d::ClipYSwizzleNegates(mFlipY)
                                                                        ? DkSwizzle_NegativeY
                                                                        : DkSwizzle_PositiveY,
                                               DkSwizzle_PositiveZ, DkSwizzle_PositiveW};
            dkCmdBufSetViewportSwizzles(cmd, 0, &swizzle, 1);
            mDrawState.ViewportSwizzleSet = true;
        }
    }
    // Vertex buffers of a PICA draw: binds only the slots whose address or size
    // differs from what the slot already holds (Deko3d::PicaVertexExtentCache;
    // mDrawState.Reset() forgets every slot).
    void BindPicaVtxBuffersElided(DkCmdBuf cmd, const DkBufExtents* extents, uint32_t bufferCount) noexcept {
        uint32_t dirty = mDrawState.VtxExtents.PlanRebindMask(extents, bufferCount);
        mDrawState.VtxExtents.NoteBound(extents, dirty);
        while (dirty != 0U) {
            const Deko3d::PicaSlotRun run = Deko3d::TakePicaLowestSlotRun(dirty);
            dkCmdBufBindVtxBuffers(cmd, run.First, extents + run.First, run.Count);
        }
    }
    bool mPicaLean = true;       // config/gl_lean (identical display copies skipped)
    Deko3d::PicaStageCache<DkShader> mVertexStages;
    Deko3d::PicaStageCache<DkShader> mFragmentStages;
    struct NoDiscardFragmentCacheEntry {
        bool Available = false;
        const DkShader* Shader = nullptr;
        size_t UsedUniformBytes = static_cast<size_t>(-1);
        uint8_t StageFlags = 0U;
    };
    std::unordered_map<Renderer3ds::PicaShaderSourceIdentity, NoDiscardFragmentCacheEntry,
                       Deko3d::PicaShaderIdentityHash>
        mNoDiscardFragmentCache;
    // config/deko3d_cutout_prepass: the AlphaOnlyDiscard stage per fragment
    // stage identity. Entries are never erased (the canonical text must
    // outlive a pending compile); a full cache keeps new states single-pass.
    struct CutoutStageCacheEntry {
        bool Unavailable = false; // not derivable, alpha not preserved by the color stage, or the compile failed
        std::string AlphaOnlyCanonical;
        Renderer3ds::PicaShaderSourceIdentity AlphaOnlyIdentity;
        const DkShader* AlphaOnly = nullptr;
        size_t AlphaOnlyUsedBytes = static_cast<size_t>(-1);
        uint8_t AlphaOnlyStageFlags = 0U;
        const DkShader* ColorNoDiscard = nullptr;
        size_t ColorNoDiscardUsedBytes = static_cast<size_t>(-1);
        uint8_t ColorNoDiscardStageFlags = 0U;
    };
    std::unordered_map<Renderer3ds::PicaShaderSourceIdentity, CutoutStageCacheEntry,
                       Deko3d::PicaShaderIdentityHash>
        mCutoutStageCache;
    uint32_t mCutoutDiagLogs = 0U;
    // Stages the console compiler is working on (identity -> key, used uniform
    // bytes, and optional ready fallback shader): looked at before the stage cache.
    using PendingStage = Deko3d::PicaPendingStage<DkShader>;
    std::unordered_map<Renderer3ds::PicaShaderSourceIdentity, PendingStage, Deko3d::PicaShaderIdentityHash>
        mPendingFragmentStages;
    // config/shader_compile_vertex (B50, Deko3d::ParseVertexCompilePolicy):
    // default is "wait" (8 ms per-frame cap) so fast vertex compiles complete
    // in-frame while slow ~100 ms UAM compiles finish in the background without
    // stalling gameplay or causing audio dropouts. Explicit "block" or "skip"
    // overrides remain supported via config/shader_compile_vertex.
    Deko3d::VertexCompilePolicy mVertexCompile{Deko3d::VertexCompileMode::Wait,
                                               Deko3d::kDefaultVertexWaitBudgetMs};
    // Time this frame's vertex lookups waited in "wait" mode (reset in EnsureFrame for a new frame).
    uint64_t mVertexWaitSpentNs = 0;
    // Time this frame waited for synchronous shader compiles during a scene/room transition.
    uint64_t mTransitionShaderWaitSpentNs = 0;
    // True on the first PICA frame after boot/reset or a multi-frame zero-draw cut/fade.
    bool mFirstSceneFrame = false;
    // A vertex lookup of this frame: how long it may wait, and the wait added to mVertexWaitSpentNs.
    Deko3d::PicaStageEntry<DkShader> ResolvePicaVertexStage(const GfxNativePicaDrawView& draw);
    void DrainCompletedPendingStages();
    std::unordered_map<Renderer3ds::PicaShaderSourceIdentity, PendingStage, Deko3d::PicaShaderIdentityHash>
        mPendingVertexStages;
    uint64_t mTranslationFailures = 0;
    bool mDeviceReady = false;
    std::vector<Deko3dFramebuffer> mFramebuffers;
    std::vector<std::unique_ptr<Deko3dShaderProgram>> mShaderPrograms;
    uint32_t mNextTextureId = 1;
    std::unordered_map<uint32_t, UiTexture> mUiTextures;
    std::vector<UiRetired> mUiRetired;
    std::array<uint32_t, 2> mUiSelected{};
    int mUiActiveTile = 0;
    std::array<float, 16> mUiTransform{1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F,
                                       0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F};
    std::array<int, 4> mUiViewport{};
    std::array<int, 4> mUiScissor{};
    bool mUiViewportSet = false;
    bool mUiScissorSet = false;
    bool mUiUseAlpha = false;
    const DkShader* mUiSolidVertex = nullptr;
    const DkShader* mUiSolidFragment = nullptr;
    const DkShader* mUiTexturedVertex = nullptr;
    const DkShader* mUiTexturedFragment = nullptr;
    uint32_t mImGuiFontTexture = 0;
    uint64_t mCustomImGuiSyncedGen = 0U;
    std::unordered_map<uint32_t, uint32_t> mCustomImGuiTexIds;
    std::unordered_map<uint32_t, DkResHandle> mCustomImGuiHandles;
    struct PendingCustomUiUpload {
        uint32_t Key = 0U;
        uint32_t Width = 0U;
        uint32_t Height = 0U;
        uint8_t MipLevels = 1U;
        Deko3d::UiCustomMipStripPlan Plan{};
        std::shared_ptr<const std::vector<uint8_t>> Mip0;
        std::array<std::vector<uint8_t>, 2> GeneratedMips{};
        uint64_t MipGenToken = 0U;
        bool MipGenQueued = false;
        DkImageLayout Layout{};
        uint32_t ImageBytes = 0U;
        uint32_t ImageAlignment = 256U;
        bool WaitingForBlock = false;
        bool WaitingForSlab = false;
        uint64_t BlockToken = 0U;
        Deko3d::PicaResources::ImageSlabBlock Allocation{};
        DkImage Image{};
        uint32_t ImageSlot = Deko3d::PicaResources::kMaxImages;
    };
    void AbandonPendingCustomUiUpload(PendingCustomUiUpload& entry, bool retireForGpu) noexcept;
    std::vector<PendingCustomUiUpload> mPendingCustomUiUploads;
    uint64_t mCustomUiImmediateBudgetFrame = ~uint64_t{0};
    uint32_t mCustomUiImmediateBytesThisFrame = 0U;
    uint64_t mCustomUiStripStepFrame = ~uint64_t{0};
    std::vector<float> mImGuiVertices;
    int mCurrentFramebuffer = 0;
    bool mWindowBound = false;
    bool mWindowClearPending = false;
    bool mWindowClearColor = false;
    bool mWindowClearDepth = false;
    std::array<float, 4> mWindowClearRgba{};
    FilteringMode mFilterMode = FILTER_THREE_POINT;
    bool mGeometryCacheEnabled = true;
    std::vector<uint64_t> mCompletions;
    Deko3dBackendCounters mCounters{};
    Deko3dPicaCalls mCalls{};
    std::string mDrawPrepareError;

    // 1-frame-lagged async GPU depth-probe readback (hardware SamplesPassed
    // occlusion queries into a 3-slot CpuUncached ring; 0 GPU stalls, compatible
    // with 1x & 2x MSAA and CBC-compressed Z24S8 depth targets).
    static constexpr uint32_t kDepthProbeReportStride = 16U;
    static constexpr uint32_t kDepthProbeReportsPerSlot = static_cast<uint32_t>(kMaxPicaDepthProbes + 1U);
    static constexpr uint32_t kDepthProbeSlotBytes = kDepthProbeReportsPerSlot * kDepthProbeReportStride;
    struct DepthProbeSlotState {
        DkFence Fence{};
        uint64_t DeviceFrame = 0U;
        uint8_t ProbeCount = 0U;
        uint8_t TargetMsaaSamples = 1U;
        uint32_t CalibPixelCount = 0U;
        std::array<PicaDepthProbeRequest, kMaxPicaDepthProbes> Requests{};
        std::array<PicaDepthProbeScissorPlan, kMaxPicaDepthProbes> Plans{};
    };
    std::mutex mDepthProbeMutex;
    std::atomic<uint32_t> mPendingDepthProbeCountAtomic{0U};
    std::array<PicaDepthProbeRequest, kMaxPicaDepthProbes> mPendingDepthProbes{};
    uint32_t mPendingDepthProbeCount = 0U;
    std::atomic<bool> mHasReadyDepthProbesAtomic{false};
    std::array<PicaDepthProbeResult, kMaxPicaDepthProbes> mReadyDepthProbes{};
    uint32_t mReadyDepthProbeCount = 0U;
    PicaDepthProbeRingTracker mDepthProbeRing{};
    std::array<DepthProbeSlotState, kPicaDepthProbeRingSlots> mDepthProbeSlots{};
    DkMemBlock mDepthProbeMem = nullptr;
    uint8_t* mDepthProbeCpu = nullptr;
    DkGpuAddr mDepthProbeGpu = DK_GPU_ADDR_INVALID;
    uint64_t mDepthProbesRecordedFrame = ~uint64_t{0};
    bool mLastPrimaryTopFlip = true;
};

namespace Deko3d {
// gfx_deko3d_grass.cpp: a scene draw of the frame (opaque world draws become
// grass sources) and the end of the frame (placements).
extern std::atomic<bool> gGrassEnabled;
void GrassObserveDraw(const GfxNativePicaDrawView& draw, uint64_t frame);
void GrassEndFrame(uint64_t frame);
} // namespace Deko3d

inline bool GfxRenderingAPIDeko3d::UsesMinimalPicaDrawView() const noexcept {
    return !Deko3d::gGrassEnabled.load(std::memory_order_relaxed) && mTraceLightingFrames == 0U;
}

} // namespace Fast
#endif
