// GfxRenderingAPI on deko3d (Switch). See gfx_deko3d_api.h and
// docs/DEKO3D_PROGRESSO.md.
#include "fast/backends/gfx_deko3d.h"

#if defined(__SWITCH__)
#include "gfx_deko3d_api.h"
#include "fast/sm3dl/gl_widescreen_policy.h"
#include "fast/renderer3ds/pica_gl_shader_dialect.h"
#include "gfx_opengl_pica_scale.h"
#include "gfx_opengl_pica_uniform_trim.h"
#include "sm3dl/renderer/azahar_texture_pack.h"

#include <chrono>
#include <switch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>

namespace Fast {
// gfx_opengl.cpp: the hook around the blocking window acquire (render-wait
// clock, GPU frame timer); shared by both backends.
using WindowAcquireHook = void (*)(bool after);
WindowAcquireHook GetWindowAcquireHook();

namespace {
std::atomic<uint32_t> gDeko3dWindowWidth{0U};
std::atomic<uint32_t> gDeko3dWindowHeight{0U};
std::atomic<uint64_t> gDeko3dShaderCompileEvents{0U};
std::atomic<uint32_t> gPackMissVertLogs{0U};
thread_local uint64_t gActiveFallbackVertexDkshKey = 0U;
thread_local uint32_t gActiveFallbackVertexUsedBytes = 0U;
thread_local const GfxNativePicaDrawView* gActiveResolveDraw = nullptr;

struct ScopedVertexFallbackDksh {
    uint64_t PrevKey = 0U;
    uint32_t PrevUsed = 0U;
    const GfxNativePicaDrawView* PrevDraw = nullptr;
    ScopedVertexFallbackDksh(uint64_t key, uint32_t used, const GfxNativePicaDrawView* draw = nullptr) noexcept
        : PrevKey(gActiveFallbackVertexDkshKey),
          PrevUsed(gActiveFallbackVertexUsedBytes),
          PrevDraw(gActiveResolveDraw) {
        gActiveFallbackVertexDkshKey = key;
        gActiveFallbackVertexUsedBytes = used;
        if (draw != nullptr) {
            gActiveResolveDraw = draw;
        }
    }
    ~ScopedVertexFallbackDksh() noexcept {
        gActiveFallbackVertexDkshKey = PrevKey;
        gActiveFallbackVertexUsedBytes = PrevUsed;
        gActiveResolveDraw = PrevDraw;
    }
};
} // namespace

uint64_t Deko3dShaderCompileEvents() noexcept {
    return gDeko3dShaderCompileEvents.load(std::memory_order_relaxed);
}

bool Deko3dWindowDimensions(uint32_t* width, uint32_t* height) noexcept {
    const uint32_t w = gDeko3dWindowWidth.load(std::memory_order_acquire);
    const uint32_t h = gDeko3dWindowHeight.load(std::memory_order_acquire);
    if (w == 0U || h == 0U) {
        return false;
    }
    if (width != nullptr) *width = w;
    if (height != nullptr) *height = h;
    return true;
}

GfxRenderingAPI* CreateDeko3dRenderingApi() {
    return new GfxRenderingAPIDeko3d();
}

GfxRenderingAPIDeko3d::GfxRenderingAPIDeko3d() = default;

GfxRenderingAPIDeko3d::~GfxRenderingAPIDeko3d() {
    Shutdown();
}

const char* GfxRenderingAPIDeko3d::GetName() {
    return "deko3d";
}

int GfxRenderingAPIDeko3d::GetMaxTextureSize() {
    return 16384;
}

GfxClipParameters GfxRenderingAPIDeko3d::GetClipParameters() {
    // Origin upper-left: NDC y = -1 is the top row of every image. The
    // window is drawn like a GL framebuffer with invertY.
    const bool invertY = mCurrentFramebuffer >= 0 &&
                         static_cast<size_t>(mCurrentFramebuffer) < mFramebuffers.size() &&
                         mFramebuffers[static_cast<size_t>(mCurrentFramebuffer)].InvertY;
    return {false, invertY};
}

namespace {
// config/deko3d_dock_test "FROM TO" (a test of the dock change in an emulator,
// which cannot change the operation mode while a program runs): from device
// frame FROM up to frame TO the operation mode reads as the opposite of the
// real one. Only read with config/deko3d_dynamic_dock.
struct DockTest {
    bool Set = false;
    uint64_t From = 0;
    uint64_t To = 0;
};

const DockTest& ConfiguredDockTest() {
    static const DockTest test = [] {
        DockTest read;
        if (!Deko3d::ConfigFilePresent("deko3d_dock_test")) {
            return read;
        }
        std::ifstream file(Deko3d::SwitchPath("config/deko3d_dock_test"));
        unsigned long long from = 0;
        unsigned long long to = 0;
        char separator = ' ';
        // "FROM TO", "FROM,TO" or "FROM-TO".
        if (file && (file >> from) && (file >> std::ws) &&
            (std::isdigit(file.peek()) != 0 || (file >> separator)) && (file >> to) && to > from) {
            read = {true, from, to};
        }
        return read;
    }();
    return test;
}

// The operation mode the picture is sized for at device frame `frame`.
bool ReadDocked(uint64_t frame) {
    bool docked = appletGetOperationMode() == AppletOperationMode_Console;
    const DockTest& test = ConfiguredDockTest();
    if (test.Set && frame >= test.From && frame < test.To) {
        docked = !docked;
    }
    return docked;
}
} // namespace

void GfxRenderingAPIDeko3d::Init() {
    const auto initStart = std::chrono::steady_clock::now();
    const auto elapsedMs = [](auto since) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
    };
    Deko3d::ScopedLogBatch logBatch;
    const bool docked = appletGetOperationMode() == AppletOperationMode_Console;
    mLastDocked = docked;
    const uint32_t width = docked ? 1920U : 1280U;
    const uint32_t height = docked ? 1080U : 720U;
    std::string error;
    const auto tDev = std::chrono::steady_clock::now();
    if (!mDevice.Create(width, height, &error)) {
        throw std::runtime_error(error);
    }
    mDevice.SetDiagnosticSnapshotCallback(&GfxRenderingAPIDeko3d::FormatDiagnosticSnapshot, this);
    const double devMs = elapsedMs(tDev);
    Deko3d::Log("backend %s (built %s %s)", kDeko3dBuildTag, __DATE__, __TIME__);
    const auto tShaders = std::chrono::steady_clock::now();
    if (!mShaders.Init(mDevice)) {
        Deko3d::FlushDirectLog();
        throw std::runtime_error("deko3d: shader code memory");
    }
    const double shadersMs = elapsedMs(tShaders);
    const auto tRes = std::chrono::steady_clock::now();
    if (!mResources.Init(mDevice)) {
        Deko3d::Log("init failed: descriptor/fallback memory");
        Deko3d::FlushDirectLog();
        throw std::runtime_error("deko3d: descriptor/fallback memory");
    }
    const double resMs = elapsedMs(tRes);
    mDeviceReady = true;
    gDeko3dWindowWidth.store(width, std::memory_order_release);
    gDeko3dWindowHeight.store(height, std::memory_order_release);
    const auto tPica = std::chrono::steady_clock::now();
    InitPica();
    const double picaMs = elapsedMs(tPica);
    const auto tUi = std::chrono::steady_clock::now();
    InitUi();
    const double uiMs = elapsedMs(tUi);
    Deko3d::Log("init phases: device=%.1fms shaders=%.1fms resources=%.1fms pica=%.1fms ui=%.1fms total=%.1fms",
                devMs, shadersMs, resMs, picaMs, uiMs, elapsedMs(initStart));
    if (mFramebuffers.empty()) {
        mFramebuffers.push_back({width, height, false, true});
    }
}

void GfxRenderingAPIDeko3d::Shutdown() {
    SetDeko3dCutoutPrepassActive(false);
    if (mDeviceReady) {
        LogPicaProgramCounters("shutdown");
        mDevice.WaitIdle();
        ShutdownUi();
        mVertexStages.Clear();
        mFragmentStages.Clear();
        mNoDiscardFragmentCache.clear();
        mCutoutStageCache.clear();
        mCutoutDiagLogs = 0U;
        mLastProgramCache.Valid = false;
        for (auto& slot : mProgramL1) {
            slot.Valid = false;
        }
        mShadedVertexUsedBytes.Reset();
        for (auto& entry : mWideViewportCache) {
            entry.Valid = false;
        }
        mLastProjectionValid = false;
        mTargets.Shutdown();
        mPendingFills.clear();
        mNextFillSerial = 0U;
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mZcullTracker.ResetFrame();
        mResources.Shutdown();
        mResourcesFrame = ~0ULL;
        mPicaNormquatAlignGeometry = nullptr;
        mGeometryShaderBound = false;
        DestroyPicaDepthProbes();
        mShaders.Shutdown();
        mDevice.Destroy();
        mDeviceReady = false;
        gDeko3dWindowWidth.store(0U, std::memory_order_release);
        gDeko3dWindowHeight.store(0U, std::memory_order_release);
    }
}

void GfxRenderingAPIDeko3d::OnResize() {
    if (!mDeviceReady) {
        return;
    }
    const bool docked = ReadDocked(mDevice.Frame());
    const uint32_t width = docked ? 1920U : 1280U;
    const uint32_t height = docked ? 1080U : 720U;
    if (width == mDevice.Width() && height == mDevice.Height() && docked == mLastDocked) {
        return;
    }
    // Preserve the last presented primary/direct scanout into mDisplays before
    // tearing down render targets for the new dock scale, so repeated scanouts
    // while paused (e.g. undocking inside a pause menu) keep the picture intact
    // instead of failing with a missing source target.
    SnapshotDirectTargetsForReset();
    std::string resizeError;
    if (!mDevice.Resize(width, height, &resizeError)) {
        Deko3d::Log("dock change: window resize to %ux%u failed: %s", width, height, resizeError.c_str());
        return;
    }
    {
        mLastDocked = docked;
        gDeko3dWindowWidth.store(width, std::memory_order_release);
        gDeko3dWindowHeight.store(height, std::memory_order_release);
        if (!mFramebuffers.empty()) {
            mFramebuffers[0].Width = width;
            mFramebuffers[0].Height = height;
        }
        const auto readLine = [](const char* configName) -> std::optional<std::string> {
            if (!Deko3d::ConfigFilePresent(configName)) {
                return std::nullopt;
            }
            std::ifstream f(Deko3d::SwitchPath(std::string("config/") + configName));
            std::string line;
            if (!f || !std::getline(f, line)) return std::nullopt;
            return line;
        };
        const auto dockedCfg = readLine("resolution_scale_docked");
        const auto commonCfg = readLine("resolution_scale");
        const float newScale = PicaGlScale::FitResolutionScale(
            PicaGlScale::SelectDeko3dResolutionScale(dockedCfg ? &*dockedCfg : nullptr,
                                                     commonCfg ? &*commonCfg : nullptr, docked),
            16384);
        const float widescreen =
            Sm3dl::GlWidescreenEnabled() ? Sm3dl::GlWidescreenFactor(width, height) : 1.0F;
        mTargets.ReconfigureScale(newScale, widescreen, /*preserveDisplays=*/true);
        mTargets.SetDocked(docked);
        mEarlySubmitAdaptive.NoteRenderScaleChanged();
        {
            const auto remaster = PicaAbCycle::CurrentRemasterSwitches(mGrade, mSharpen, mBloom, mAo);
            const bool depthSampling =
                (remaster.Ao && (mPostTuning.Ao > 0.0F || mPostTuning.AoShine > 0.0F)) ||
                (remaster.Sharpen && mPostTuning.CasFarFade > 0.0F && mPostTuning.SharpenStrength > 0.0F &&
                 mPostTuning.AoDepthMode <= 1U);
            const uint8_t activeMsaaMode = Deko3d::EffectiveDeko3dMsaaMode(
                mMsaaConfigMode, Deko3d::DefaultDeko3dMsaaMode(),
                Deko3d::LiveDeko3dMsaaModeOverride());
            (void)mTargets.SetDepthSamplingEnabled(depthSampling);
            (void)mTargets.SetMsaaSamples(
                Deko3d::ResolveDeko3dMsaaSamples(activeMsaaMode, docked, depthSampling));
        }
        mResources.SetDocked(docked);
        mAllowMissingSourceAfterReset = true;
        mLastDirectPrimaryScanout = {};
        mLastDisplayReadback = {};
        Deko3d::Log("dock change at frame %llu: %s, window %ux%u, resolution scale %.2f, widescreen factor %.3f",
                    static_cast<unsigned long long>(mDevice.Frame()), docked ? "docked" : "handheld", width, height,
                    static_cast<double>(newScale), static_cast<double>(widescreen));
        mPendingFills.clear();
        mNextFillSerial = 0U;
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.Reset();
        mZcullTracker.ResetFrame();
        mResourcesFrame = ~0ULL;
    }
}

void GfxRenderingAPIDeko3d::StartFrame() {
    if (!mDeviceReady) {
        return;
    }
    if (mDynamicDock) {
        // The picture follows the dock while the program runs (on since
        // v57: the fifth console session changed dock four times without a
        // fault; config/deko3d_dynamic_dock containing 0 turns it off).
        // Without it a session started in the dock and carried
        // on in the hand kept drawing 1800x1080 with the handheld GPU clock
        // (the fourth console session: 14 to 18 ms per picture in World 3-2).
        // Asked every 16th call, two to four times a second (one request to
        // the applet service each time). A call counter, not the device's
        // frame number: with two pictures per call that number can stay odd.
        if (++mDockPollCalls >= 16U) {
            mDockPollCalls = 0U;
            if (ReadDocked(mDevice.Frame()) != mLastDocked) {
                OnResize();
            }
        }
    }
    EnsureFrame();
    mWindowBound = false;
}

void GfxRenderingAPIDeko3d::EnsureFrame() {
    mDevice.BeginFrame();
    if (mResourcesFrame != mDevice.Frame()) {
        // Right after the slot's fence wait: evictions are safe here.
        mResourcesFrame = mDevice.Frame();
        mVertexWaitSpentNs = 0;
        mTransitionShaderWaitSpentNs = 0;
        mFirstSceneFrame = Deko3d::IsPostGapFirstSceneFrame(mResourcesFrame, mPartFrame);
        mFrameGrassEnabled = Deko3d::gGrassEnabled.load(std::memory_order_relaxed);
        {
            const uint8_t activePostAaMode = Deko3d::EffectiveDeko3dPostAaMode(
                mPostAaMode, Deko3d::LiveDeko3dPostAaModeOverride(),
                PicaAbCycle::Toggled(PicaAbCycle::kFxaa));
            mFrameFxaaActive = (activePostAaMode == Deko3d::kDeko3dPostAaModeFxaa);
            mFrameSmaaActive = (activePostAaMode == Deko3d::kDeko3dPostAaModeSmaa);
        }
        {
            // Color grading, sharpening, bloom, and depth AO: boot values
            // turned independently by the Settings menu's live rows or A/B cycle.
            const auto remaster = PicaAbCycle::CurrentRemasterSwitches(mGrade, mSharpen, mBloom, mAo);
            mFrameGradeActive = remaster.Grade;
            mFrameSharpenActive = remaster.Sharpen;
            mFrameBloomActive = remaster.Bloom;
            mFrameAoActive = remaster.Ao;
        }
        mFrameAlphaZeroDropActive = mAlphaZeroDrop != PicaAbCycle::Toggled(PicaAbCycle::kAlphaZero);
        mFrameDisplayBrightnessPercent = Deko3d::DisplayBrightnessPercent();
        mFrameDisplayColorProfile = Deko3d::DisplayColorProfile();
        mFrameDisplayScreenScalePercent = Deko3d::DisplayScreenScalePercent();
        mFrameEffectiveEarlySubmitDraws =
            Deko3d::EffectiveEarlySubmitDraws(mEarlySubmitDraws, PicaAbCycle::Toggled(PicaAbCycle::kEarlySubmit));
        {
            // The frame BeginFrame just collected feeds the adaptive cap of
            // "auto" (nothing to learn from while early submit is off).
            Deko3d::EarlySubmitGpuSample sample;
            const bool hasGpuSample = mDevice.TakeEarlySubmitSample(sample);
            if (hasGpuSample) {
                mRecentGpuBusyNs = Deko3d::UpdateRecentGpuBusyNs(mRecentGpuBusyNs, sample.BusyNs);
            }
            if (hasGpuSample && mFrameEffectiveEarlySubmitDraws != 0U &&
                mEarlySubmitPolicy.Mode == Deko3d::EarlySubmitPartsMode::Auto) {
                const Deko3d::EarlySubmitAdaptiveEvent event = mEarlySubmitAdaptive.Observe(sample);
                if (event != Deko3d::EarlySubmitAdaptiveEvent::None &&
                    event != Deko3d::EarlySubmitAdaptiveEvent::Kept) {
                    const auto& window = mEarlySubmitAdaptive.LastWindow();
                    const auto& baseline = mEarlySubmitAdaptive.Baseline();
                    Deko3d::Log("pica: early submit auto: %s (frame %llu; window idle %.2f busy %.2f barrier %.2f ms; "
                                "baseline idle %.2f busy %.2f barrier %.2f ms; holdoff %u frames)",
                                Deko3d::EarlySubmitAdaptiveEventName(event),
                                static_cast<unsigned long long>(mResourcesFrame),
                                static_cast<double>(window.IdleNs) / 1.0e6, static_cast<double>(window.BusyNs) / 1.0e6,
                                static_cast<double>(window.BarrierNs) / 1.0e6,
                                static_cast<double>(baseline.IdleNs) / 1.0e6,
                                static_cast<double>(baseline.BusyNs) / 1.0e6,
                                static_cast<double>(baseline.BarrierNs) / 1.0e6,
                                mEarlySubmitAdaptive.HoldoffFrames());
                }
            }
            mFrameEarlySubmitParts = Deko3d::PlanEarlySubmitFrameParts(
                mEarlySubmitPolicy, mEarlySubmitAdaptive.MaxParts(), mEarlySubmitAdaptive.UnalignedFallback());
            mDevice.NoteEarlySubmitCap(
                mFrameEffectiveEarlySubmitDraws == 0U
                    ? 0U
                    : (mFrameEarlySubmitParts.AlignedSecondPart ? 2U : mFrameEarlySubmitParts.PostDrawMaxParts),
                mEarlySubmitAdaptive.Raises(), mEarlySubmitAdaptive.Rollbacks());
        }
        mResources.BeginFrame(mResourcesFrame, mRecentGpuBusyNs);
        const uint8_t activeMsaaMode = Deko3d::EffectiveDeko3dMsaaMode(
            mMsaaConfigMode, Deko3d::DefaultDeko3dMsaaMode(),
            Deko3d::LiveDeko3dMsaaModeOverride());
        const bool depthSampling = FrameDepthSamplingNeeded();
        const uint8_t desiredMsaa =
            Deko3d::ResolveDeko3dMsaaSamples(activeMsaaMode, mLastDocked, depthSampling);
        const bool willRecreateTopTargets =
            mTargets.WillBeginFrameRecreateTopTargets() ||
            mTargets.WillSetMsaaSamplesChange(desiredMsaa);
        if (willRecreateTopTargets) {
            // Preserve the last presented direct scanout into mDisplays before
            // retiring top-screen targets so live AA/MSAA or compression
            // toggles during loading/pause screens keep presenting cleanly
            // (retired target blocks stay alive for kFramesInFlight).
            SnapshotDirectTargetsForReset(/*submitAndWait=*/false);
        }
        mTargets.BeginFrame(mResourcesFrame);
        const bool depthTargetsRecreated = mTargets.SetDepthSamplingEnabled(depthSampling);
        const bool msaaTargetsRecreated = mTargets.SetMsaaSamples(desiredMsaa);
        if (willRecreateTopTargets || depthTargetsRecreated || msaaTargetsRecreated) {
            mBoundTarget = nullptr;
            mBoundDepth = nullptr;
            mBoundTargetIsMsaa = false;
            mBoundDepthIsMsaa = false;
            mDrawState.Reset();
            mZcullTracker.ResetFrame();
            if (willRecreateTopTargets || msaaTargetsRecreated) {
                mAllowMissingSourceAfterReset = true;
                mLastDirectPrimaryScanout = {};
                mLastDirectOverlayScanout = {};
                mLastDisplayReadback = {};
            }
        }
        if (!mFrameSmaaActive || mTargets.MsaaSamples() > 1U) {
            mTargets.ReleaseSmaaIfAllocated();
        }
        mShaders.NotifyHostFrame(mResourcesFrame);
        if (!mResources.ToppedUpWarmSlabThisFrame()) {
            const bool wantBloom =
                mFrameBloomActive && Deko3d::PicaPostNeedsBloomImage(mPostTuning) && mScanoutPostFragment != nullptr;
            const bool wantAo = mFrameAoActive && (mPostTuning.Ao > 0.0F || mPostTuning.AoShine > 0.0F) &&
                                mScanoutPostFragment != nullptr && mScanoutAoFragment != nullptr;
            const bool fusedMsaaLikely =
                mTargets.MsaaSamples() == 2U && mScanoutPostMsaaFragment != nullptr &&
                (!wantBloom ||
                 (mScanoutBloomDownMsaaVertex != nullptr && mScanoutBloomDownMsaaFragment != nullptr &&
                  mScanoutBloomBlurFragment != nullptr)) &&
                (!wantAo || mScanoutAoMsaaFragment != nullptr);
            const bool wantFxaaAlt =
                !fusedMsaaLikely &&
                (((mFrameFxaaActive || mFrameSmaaActive) && mTargets.MsaaSamples() <= 1U) ||
                 (FrameAnyPostEffectActive() && mScanoutPostFragment != nullptr) ||
                 (Deko3d::ShouldEnablePicaMsaaEdgeAa(mTargets.MsaaSamples(), mPostTuning) &&
                  mScanoutPostFragment != nullptr));
            mTargets.PrewarmOnePostImage(wantFxaaAlt, wantBloom, wantAo);
        }
        // The 3D-only post pass (FXAA / remaster grade) is armed per target by
        // its first 3D draw and spent by its first HUD draw. Re-arm targets
        // whose previous post pass already settled (or that have not drawn 3D
        // yet), while preserving pending post-pass state when a guest frame's
        // 3D draws landed in Host Frame N-1 and its transfer/HUD arrives in
        // Host Frame N.
        mTargets.ForEach([](const Deko3d::PicaColorTargetKey&, Deko3d::PicaTarget& target) {
            if (Deko3d::ShouldRearmPicaTargetPostPassAtBeginFrame(target.Saw3dDrawSinceClear,
                                                                 target.FxaaAppliedSinceClear)) {
                Deko3d::RearmPicaTargetPostPass(target);
            }
        });
        CollectUiRetired();
        StepCustomImGuiTextureUploads();
        PollCompletedPicaDepthProbes();
        DrainCompletedPendingStages();
        // A new command list: nothing is known to be bound.
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.Reset();
        mZcullTracker.OnFrameBoundary();
        // Run hoisted progressive dynamic-atlas ScaleForce passes (or pending
        // HD sub-tile retries) BEFORE the first 3D draw binds/opens the 2x MSAA
        // scene render target so progressive ticks never drain CBC mid-scene.
        if (mResources.HasPendingScaleForceJobs()) [[unlikely]] {
            ExecutePendingScaleForcePasses();
        }
    }
}

void GfxRenderingAPIDeko3d::BindWindowTarget() {
    if (!mDeviceReady) {
        return;
    }
    EnsureFrame();
    // Acquired at its first use (blocking; the work recorded so far goes to
    // the GPU first), bound whenever a PICA target took its place.
    const DkImageView& view = mDevice.AcquireWindow(GetWindowAcquireHook());
    mWindowBound = true;
    DkCmdBuf cmd = mDevice.Cmd();
    BindMultisampleMode(1U);
    if (mBoundTarget != &mDevice) {
        const DkImageView* colors[] = {&view};
        dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
        ApplyDkViewport(cmd, 0.0F, 0.0F, static_cast<float>(mDevice.Width()), static_cast<float>(mDevice.Height()));
        const DkScissor scissor = {0, 0, mDevice.Width(), mDevice.Height()};
        dkCmdBufSetScissors(cmd, 0, &scissor, 1);
        mDrawState.ScissorValid = false;
        mBoundTarget = &mDevice;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
    }
    if (mDevice.WindowCompression()) {
        mDevice.NoteCompressedTargetWrite();
    }
    if (mWindowClearPending) {
        mWindowClearPending = false;
        const DkScissor scissor = {0, 0, mDevice.Width(), mDevice.Height()};
        dkCmdBufSetScissors(cmd, 0, &scissor, 1);
        mDrawState.ScissorValid = false;
        if (mWindowClearColor) {
            dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, mWindowClearRgba[0], mWindowClearRgba[1],
                                    mWindowClearRgba[2], mWindowClearRgba[3]);
            mDevice.NoteRenderTargetWrite();
            ++mCounters.WindowClears;
        }
    }
}

void GfxRenderingAPIDeko3d::EndFrame() {
    if (mDeviceReady) {
        if (mDevice.FrameOpen()) {
            mTargets.ForEach([&](const Deko3d::PicaColorTargetKey&, Deko3d::PicaTarget& target) {
                if (target.MsaaColorDirty || target.Pending1xColorClear) [[unlikely]] {
                    ResolvePicaTargetMsaaIfDirty(target, false);
                }
            });
            if (mResourcesFrame == mDevice.Frame()) {
                const auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
                const bool curtainPreupload =
                    Deko3dOpaqueBlackoutActive() || packRuntime.TransitionCurtainDrainActive();
                if (curtainPreupload) {
                    mResources.PreUploadBootReplacements(8'000'000ULL, 24ULL << 20,
                                                         /*includeScenePrewarm=*/true,
                                                         /*bypassStripQueue=*/true,
                                                         /*publishDeferred=*/true);
                } else if (mResourcesFrame < 180U &&
                           (mPartFrame != mDevice.Frame() || mDrawsThisFrame <= 16U)) {
                    mResources.PreUploadBootReplacements(1'500'000ULL, 2ULL << 20);
                } else if (Deko3d::ShouldRunLiveScenePrewarmTrickle(
                               /*curtainPreupload=*/false,
                               packRuntime.CurrentScenePrewarmReadyRevision(),
                               mResources.LastTrickledScenePrewarmReadyRev(),
                               mResources.PriorFrameUploadNs(),
                               mResources.ReplacementUploadDeferredThisFrame(),
                               mRecentGpuBusyNs,
                               mResources.PendingStripUploadsCount())) {
                    mResources.PreUploadBootReplacements(Deko3d::kLiveScenePrewarmTrickleBudgetNs,
                                                         Deko3d::kLiveScenePrewarmTrickleBytesPerFrame,
                                                         /*includeScenePrewarm=*/true,
                                                         /*bypassStripQueue=*/false,
                                                         /*publishDeferred=*/false);
                }
            }
        }
        mResources.PublishPendingReplacementUploads();
    }
    // Called before the window backend's pacing (Interpreter::EndFrame).
    // config/deko3d_early_tail: the scanout and the overlay go to the GPU
    // now; FinishRender, after the wait, adds only the fence and presents.
    if (mDeviceReady && mDevice.EarlyTail() && mDevice.FrameOpen() && mDevice.WindowAcquired() &&
        !mDevice.SyncCheck()) {
        mDevice.SubmitTail();
    }
}

void GfxRenderingAPIDeko3d::FinishRender() {
    if (!mDeviceReady) {
        return;
    }
    mResources.PublishPendingReplacementUploads();
    mResources.ClearExternalUniformPointers();
    const Deko3d::SwapClock swapClock;
    Deko3d::GrassEndFrame(mDevice.Frame()); // config/grass: this frame's placements
    // After the window backend's pacing (SwapBuffersBegin), like the GL swap.
    if (!mDevice.FrameOpen()) {
        mDevice.BeginFrame();
    }
    if (!mWindowBound && !mWindowClearPending) {
        // Nothing drew to the window this frame: present it cleared.
        mWindowClearPending = true;
        mWindowClearColor = true;
        mWindowClearDepth = false;
        mWindowClearRgba = {mClearColor[0], mClearColor[1], mClearColor[2], mClearColor[3]};
    }
    if (!mDevice.WindowAcquired()) {
        mDevice.CountSwapAcquire();
    }
    BindWindowTarget();
    mDevice.EndFrame(GetWindowAcquireHook());
    mWindowBound = false;
    mBoundTarget = nullptr;
    mBoundDepth = nullptr;
    mBoundTargetIsMsaa = false;
    mBoundDepthIsMsaa = false;
    mZcullTracker.OnFrameBoundary();
    if (Deko3dPicaLogDue(mDevice.Frame())) {
        LogPicaProgramCounters("frame");
    }
}

int GfxRenderingAPIDeko3d::CreateFramebuffer() {
    mFramebuffers.push_back({});
    return static_cast<int>(mFramebuffers.size() - 1U);
}

void GfxRenderingAPIDeko3d::UpdateFramebufferParameters(int fb_id, uint32_t width, uint32_t height, uint32_t,
                                                        bool opengl_invertY, bool, bool has_depth_buffer, bool) {
    if (fb_id < 0) {
        return;
    }
    if (static_cast<size_t>(fb_id) >= mFramebuffers.size()) {
        mFramebuffers.resize(static_cast<size_t>(fb_id) + 1U);
    }
    auto& fb = mFramebuffers[static_cast<size_t>(fb_id)];
    fb.Width = width;
    fb.Height = height;
    fb.InvertY = opengl_invertY;
    fb.HasDepth = has_depth_buffer;
}

void GfxRenderingAPIDeko3d::StartDrawToFramebuffer(int fbId, float) {
    mCurrentFramebuffer = fbId;
}

void GfxRenderingAPIDeko3d::ClearFramebuffer(bool color, bool depth) {
    if (mCurrentFramebuffer != 0) {
        return;
    }
    // The window image is acquired (blocking) at its first real use, as the
    // GL backend's deferred window clear does.
    mWindowClearColor = mWindowClearPending ? (mWindowClearColor || color) : color;
    mWindowClearDepth = mWindowClearPending ? (mWindowClearDepth || depth) : depth;
    if (color) {
        mWindowClearRgba = {mClearColor[0], mClearColor[1], mClearColor[2], mClearColor[3]};
    }
    mWindowClearPending = true;
}

void GfxRenderingAPIDeko3d::ClearDepthRegion(int, int, int, int) {
}

// ---- shaders and textures of the legacy/UI path (package 6) ----

void GfxRenderingAPIDeko3d::UnloadShader(ShaderProgram*) {
}

void GfxRenderingAPIDeko3d::LoadShader(ShaderProgram*) {
}

void GfxRenderingAPIDeko3d::ClearShaderCache() {
}

ShaderProgram* GfxRenderingAPIDeko3d::CreateAndLoadNewShader(uint64_t shaderId0, uint64_t shaderId1) {
    auto program = std::make_unique<Deko3dShaderProgram>();
    program->ShaderId0 = shaderId0;
    program->ShaderId1 = shaderId1;
    auto* raw = program.get();
    mShaderPrograms.push_back(std::move(program));
    return reinterpret_cast<ShaderProgram*>(raw);
}

ShaderProgram* GfxRenderingAPIDeko3d::LookupShader(uint64_t shaderId0, uint64_t shaderId1) {
    for (const auto& program : mShaderPrograms) {
        if (program->ShaderId0 == shaderId0 && program->ShaderId1 == shaderId1) {
            return reinterpret_cast<ShaderProgram*>(program.get());
        }
    }
    return nullptr;
}

void GfxRenderingAPIDeko3d::ShaderGetInfo(ShaderProgram* prg, uint8_t* numInputs, bool usedTextures[2]) {
    const auto* program = reinterpret_cast<const Deko3dShaderProgram*>(prg);
    *numInputs = program != nullptr ? program->NumInputs : 0;
    usedTextures[0] = program != nullptr && program->UsedTextures[0];
    usedTextures[1] = program != nullptr && program->UsedTextures[1];
}

void GfxRenderingAPIDeko3d::SetDepthTestAndMask(bool depth_test, bool z_upd) {
    mCurrentDepthTest = depth_test;
    mCurrentDepthMask = z_upd;
}

void GfxRenderingAPIDeko3d::SetZmodeDecal(bool decal) {
    mCurrentZmodeDecal = decal;
}

bool GfxRenderingAPIDeko3d::SetNativeBlendState(const GfxNativeBlendState&) {
    return true;
}

bool GfxRenderingAPIDeko3d::SetNativeCullMode(GfxNativeCullMode) {
    return true;
}

void GfxRenderingAPIDeko3d::CopyFramebuffer(int, int, int, int, int, int, int, int, int, int) {
}

void GfxRenderingAPIDeko3d::ReadFramebufferToCPU(int, uint32_t width, uint32_t height, uint16_t* rgba16Buf) {
    if (rgba16Buf != nullptr) {
        std::memset(rgba16Buf, 0, static_cast<size_t>(width) * height * sizeof(uint16_t));
    }
}

// --screenshot with a .png path: the window image of this frame.
bool GfxRenderingAPIDeko3d::ReadFramebufferRgb8ToCPU(uint32_t width, uint32_t height, uint8_t* rgb) {
    return mDevice.ReadWindowRgb8(width, height, rgb);
}

bool GfxRenderingAPIDeko3d::BeginAsyncThumbnailCapture() {
    return mDeviceReady && mDevice.BeginAsyncThumbnailCapture();
}

bool GfxRenderingAPIDeko3d::TryConsumeAsyncThumbnail(std::vector<uint8_t>& outRgba,
                                                     uint32_t& outWidth,
                                                     uint32_t& outHeight) {
    if (!mDeviceReady) {
        outWidth = 0U;
        outHeight = 0U;
        return false;
    }
    return mDevice.TryConsumeAsyncThumbnail(outRgba, outWidth, outHeight);
}

void GfxRenderingAPIDeko3d::ResolveMSAAColorBuffer(int, int) {
}

std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff>
GfxRenderingAPIDeko3d::GetPixelDepth(int, const std::set<std::pair<float, float>>& coordinates) {
    std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff> result;
    for (const auto& coordinate : coordinates) {
        result[coordinate] = 0;
    }
    return result;
}

void* GfxRenderingAPIDeko3d::GetFramebufferTextureId(int) {
    return nullptr;
}

void GfxRenderingAPIDeko3d::SelectTextureFb(int) {
}

void GfxRenderingAPIDeko3d::SetTextureFilter(FilteringMode mode) {
    mFilterMode = mode;
}

FilteringMode GfxRenderingAPIDeko3d::GetTextureFilter() {
    return mFilterMode;
}

void GfxRenderingAPIDeko3d::SetSrgbMode() {
    mSrgbMode = true;
}

ImTextureID GfxRenderingAPIDeko3d::GetTextureById(int) {
    return nullptr;
}

void GfxRenderingAPIDeko3d::SetCurrentPrimDepth(float depth) {
    mCurrentPrimDepth = depth;
}

// ---- native PICA path (packages 3-4; the draw itself: gfx_deko3d_pica_draw.cpp) ----

GfxNativePicaBackendStats GfxRenderingAPIDeko3d::GetNativePicaBackendStats() const noexcept {
    GfxNativePicaBackendStats stats;
    stats.Available = mDeviceReady;
    stats.GeometryCacheEnabled = mGeometryCacheEnabled;
    if (mDeviceReady) {
        const auto geom = mResources.GeometryStats();
        const auto& res = mResources.Stats();
        stats.GeometryRegistryHits = geom.Hits;
        stats.GeometryRegistryMisses = geom.Misses;
        stats.GeometryRegistryUpdates = geom.Updates;
        stats.GeometryRegistryEvictions = geom.Evictions;
        stats.GeometryRegistryEntries = geom.Entries;
        stats.GeometryPersistentDraws = res.GeometryPersistentDraws;
        stats.GeometryStreamingDraws = res.GeometryStreamingDraws;
        stats.GeometryPersistentUploads = res.GeometryPersistentUploads;
        stats.GeometryPersistentUploadBytes = res.GeometryPersistentUploadBytes;
        stats.GeometryStreamingUploads = res.GeometryStreamingUploads;
        stats.GeometryStreamingUploadBytes = res.GeometryStreamingUploadBytes;
        stats.UniformUploads = res.UniformUploads;
        stats.UniformUploadBytes = res.UniformBytes;
        stats.TexturesLive = mResources.LiveTextures();
        stats.TextureBytes = res.TextureBytes;
        stats.TextureBudgetBytes = mResources.BudgetBytes();
        stats.LutsLive = mResources.LiveLuts();
        stats.LutBytes = mResources.LutBytes();
        stats.ProgramsLive = mVertexStages.Size() + mFragmentStages.Size();
        stats.TargetsLive = mTargets.LiveTargets();
        stats.TargetBytes = mTargets.Stats().LiveTargetBytes;
        stats.SlabBytes = mResources.SlabBytes();
        stats.DisplaysLive = mTargets.LiveDisplays();
        stats.GeometryBuffersLive = mResources.GeometryBuffersLive();
        stats.GeometryBufferBytes = mResources.GeometryBufferBytes();
        stats.TexturesCreated = res.TexturesCreated;
        stats.TexturesEvicted = res.TexturesEvicted;
        stats.TextureCreateNanoseconds = res.TextureCreateNanoseconds;
        stats.TexturesDecodedOnRenderThread = res.TexturesDecodedOnRenderThread;
        stats.ProgramLoadNanoseconds = mCounters.ProgramLoadNanoseconds;
        stats.OutOfMemoryEvents =
            Deko3d::ComputeDeko3dOutOfMemoryEvents(res.StreamFailures, mTargets.Stats().OomFailures);
        stats.PicaDraws = mCounters.PicaDrawsIssued;
        stats.PicaPresents = mCalls.Presents;
    }
    stats.SkippedDraws = mCounters.PicaDrawsSkipped;
    stats.ShaderCompileActive = mShaders.CompileActive();
    return stats;
}

void GfxRenderingAPIDeko3d::SetNativePicaGeometryCacheEnabled(bool enabled) noexcept {
    mGeometryCacheEnabled = enabled;
}

void GfxRenderingAPIDeko3d::PrepareNativePicaPrograms(std::span<const Renderer3ds::PicaVertexArtifact> vertices) {
    // Nothing to build ahead: every stage is a precompiled DKSH loaded at its
    // first draw (a copy into code memory), or compiled on the console the
    // first time a card meets it (gfx_deko3d_shaders.h).
    Deko3d::Log("programs: hybrid preparation, %zu vertex artifacts, %llu stages in the pack", vertices.size(),
                static_cast<unsigned long long>(mShaders.Stats().PackEntries));
}

void GfxRenderingAPIDeko3d::DrainCompletedPendingStages() {
    auto takeCompiled = [&](uint64_t key, bool* failed) { return mShaders.TakeCompiled(key, failed); };
    auto recordCompiled = [&](Deko3d::ShaderStage stage) {
        return [this, stage](const Deko3d::PicaPendingStage<DkShader>& info) {
            if (info.Key == 0U) {
                return;
            }
            if (info.CanonicalMetaHash != 0U) {
                mShaders.RecordStageMeta(stage, info.CanonicalMetaHash, info.CanonicalMetaSize, info.Key,
                                         info.UsedUniformBytes);
            }
            if (info.StateKey != 0U) {
                mShaders.RecordShaderStateMap(stage, info.StateKey, info.DialectFlags, info.Key,
                                              info.UsedUniformBytes, info.StageFlags);
            }
        };
    };
    const size_t pendingBefore = mPendingVertexStages.size() + mPendingFragmentStages.size();
    if (!mPendingVertexStages.empty()) {
        Deko3d::DrainPendingPicaStages(mVertexStages, mPendingVertexStages, takeCompiled,
                                       recordCompiled(Deko3d::ShaderStage::Vertex));
    }
    if (!mPendingFragmentStages.empty()) {
        Deko3d::DrainPendingPicaStages(mFragmentStages, mPendingFragmentStages, takeCompiled,
                                       recordCompiled(Deko3d::ShaderStage::Fragment));
    }
    if (mPendingVertexStages.size() + mPendingFragmentStages.size() != pendingBefore) {
        InvalidateProgramCaches();
        mDrawState.ShadersValid = false;
        mDrawState.FragmentUbo.Invalidate();
        mDrawState.TexturesValid = false;
    }
}

Deko3d::PicaStageEntry<DkShader> GfxRenderingAPIDeko3d::ResolvePicaStage(
    Deko3d::ShaderStage stage, std::string_view canonical, Renderer3ds::PicaShaderSourceIdentity identity,
    bool block, uint64_t waitLimitNs, std::string_view fallbackCanonical, uint64_t stateKey, uint16_t dialectFlags,
    uint64_t prewarmedDkshKey, uint32_t prewarmedUsedBytes, uint8_t prewarmedStageFlags) {
    if (canonical.empty() && prewarmedDkshKey == 0U) {
        return {};
    }
    if (!identity.Available()) {
        if (canonical.empty()) {
            return {};
        }
        identity = Renderer3ds::IdentifyPicaShaderSource(canonical);
    }
    auto& cache = stage == Deko3d::ShaderStage::Vertex ? mVertexStages : mFragmentStages;
    auto& pendingStages = stage == Deko3d::ShaderStage::Vertex ? mPendingVertexStages : mPendingFragmentStages;
    const size_t pendingBefore = pendingStages.size();
    const uint64_t prewarmedFallbackKey =
        stage == Deko3d::ShaderStage::Vertex ? gActiveFallbackVertexDkshKey : 0U;
    const uint32_t prewarmedFallbackUsed =
        stage == Deko3d::ShaderStage::Vertex ? gActiveFallbackVertexUsedBytes : 0U;
    const auto resolved = Deko3d::ResolvePicaStageWithFallback(
        cache, pendingStages, identity, block, waitLimitNs,
        [&](uint64_t key, bool pollBlock, uint64_t pollWaitLimitNs, bool* failed) -> const DkShader* {
            gDeko3dShaderCompileEvents.fetch_add(1U, std::memory_order_relaxed);
            if (pollBlock) {
                const auto waitStart = std::chrono::steady_clock::now();
                const DkShader* shader = mShaders.WaitCompiled(key, failed, pollWaitLimitNs);
                mCounters.ProgramLoadNanoseconds += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - waitStart)
                        .count());
                return shader;
            }
            return mShaders.TakeCompiled(key, failed);
        },
        [&](Deko3d::PicaPendingStage<DkShader>& pendingInfo) -> Deko3d::PicaStageEntry<DkShader> {
            // Render-thread time of a stage's first use (the hitch log's prog_ms).
            struct LoadTimer {
                uint64_t& Total;
                std::chrono::steady_clock::time_point Start = std::chrono::steady_clock::now();
                ~LoadTimer() {
                    Total += static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - Start)
                            .count());
                }
            } loadTimer{mCounters.ProgramLoadNanoseconds};
            // Fastest path: prewarmed DKSH key resolved directly from persisted
            // shader_state_map before GLSL generation even ran on the CPU.
            if (prewarmedDkshKey != 0U) {
                if (const DkShader* prewarmedShader = mShaders.FindReadyKey(stage, prewarmedDkshKey)) {
                    if (stateKey != 0U) {
                        mShaders.RecordShaderStateMap(stage, stateKey, dialectFlags, prewarmedDkshKey,
                                                      prewarmedUsedBytes, prewarmedStageFlags);
                    }
                    return {prewarmedShader, static_cast<size_t>(prewarmedUsedBytes), false, prewarmedStageFlags};
                }
                if (canonical.empty()) {
                    if (prewarmedFallbackKey != 0U) {
                        if (const DkShader* fallbackShader = mShaders.FindReadyKey(stage, prewarmedFallbackKey)) {
                            const size_t fallbackBytes = prewarmedFallbackUsed != 0U
                                                             ? static_cast<size_t>(prewarmedFallbackUsed)
                                                             : static_cast<size_t>(-1);
                            const bool fallbackPreCanon = Deko3d::IsPreCanonVertexFallback(
                                stage, dialectFlags, canonical, fallbackCanonical);
                            return {fallbackShader, fallbackBytes, false, 0U, fallbackPreCanon};
                        }
                    }
                    return {};
                }
            }
            const uint8_t canonicalStageFlags = Deko3d::ComputeCanonicalShaderStageFlags(stage, canonical);
            // Fast path: warm metadata cache maps canonical PICA shader identity
            // directly to the precompiled DKSH key + uniform trim size, skipping
            // GLSL 4.3 translation, hashing, and uniform scanning on the render thread.
            const uint64_t canonicalMetaHash =
                identity.Available() ? (identity.Id ^ (identity.SecondaryHash * 0x9E3779B97F4A7C15ULL)) : 0U;
            if (canonicalMetaHash != 0U && identity.Size <= UINT32_MAX) {
                uint64_t cachedKey = 0U;
                size_t cachedUsedBytes = 0U;
                if (mShaders.LookupStageMeta(stage, canonicalMetaHash, static_cast<uint32_t>(identity.Size), cachedKey,
                                             cachedUsedBytes) &&
                    mShaders.HasReadyKey(stage, cachedKey)) {
                    if (const DkShader* cachedShader =
                            mShaders.FindKey(stage, cachedKey, {}, block, nullptr, waitLimitNs)) {
                        if (stateKey != 0U) {
                            mShaders.RecordShaderStateMap(
                                stage, stateKey, dialectFlags, cachedKey, cachedUsedBytes, canonicalStageFlags);
                        }
                        return {cachedShader, cachedUsedBytes, false, canonicalStageFlags};
                    }
                }
            }
            // Same text as the GL backend's BuildPicaGlProgram, so the pack made
            // from its shadercache/*.src matches.
            std::string translated;
            std::string error;
            if (!Renderer3ds::TranslatePicaShaderToOpenGl43(canonical, translated, &error)) {
                if (mTranslationFailures++ < 10U) {
                    Deko3d::Log("programs: %s translation failed: %s",
                                stage == Deko3d::ShaderStage::Vertex ? "vertex" : "fragment", error.c_str());
                }
                return {};
            }
            const bool optionalReadyOnly = Deko3d::IsOptionalReadyOnlyVertexVariant(stage, dialectFlags);
            uint64_t fallbackKey = 0U;
            size_t fallbackUsedBytes = static_cast<size_t>(-1);
            bool fallbackIsPreCanon = false;
            std::string translatedFallback;
            if (stage == Deko3d::ShaderStage::Vertex) {
                const uint64_t primaryKey = Deko3d::ShaderTextKey(stage, translated);
                if (!mShaders.HasReadyKey(stage, primaryKey)) {
                    if (prewarmedFallbackKey != 0U && prewarmedFallbackKey != primaryKey &&
                        mShaders.HasReadyKey(stage, prewarmedFallbackKey)) {
                        fallbackKey = prewarmedFallbackKey;
                        fallbackUsedBytes = prewarmedFallbackUsed != 0U
                                                ? static_cast<size_t>(prewarmedFallbackUsed)
                                                : static_cast<size_t>(-1);
                        fallbackIsPreCanon =
                            Deko3d::IsPreCanonVertexFallback(stage, dialectFlags, canonical, fallbackCanonical);
                    } else if (!fallbackCanonical.empty()) {
                        std::string fallbackError;
                        if (Renderer3ds::TranslatePicaShaderToOpenGl43(fallbackCanonical, translatedFallback,
                                                                       &fallbackError)) {
                            const uint64_t candidateKey = Deko3d::ShaderTextKey(stage, translatedFallback);
                            if (candidateKey != primaryKey && mShaders.HasReadyKey(stage, candidateKey)) {
                                fallbackKey = candidateKey;
                                fallbackUsedBytes = PicaGlUniformTrim::VertexUsedBytes(translatedFallback);
                                fallbackIsPreCanon = Deko3d::IsPreCanonVertexFallback(
                                    stage, dialectFlags, canonical, fallbackCanonical);
                            }
                        }
                    }
                }
            }
            const bool stageBlock =
                Deko3d::ShouldBlockForPicaStageResolve(stage, dialectFlags, fallbackKey != 0U, block);
            const uint64_t stageWaitLimitNs = stageBlock ? waitLimitNs : 0U;
            const auto& beforeStats = mShaders.Stats();
            const uint64_t compiledBefore = beforeStats.Compiled;
            const uint64_t failuresBefore = beforeStats.CompileFailures;
            bool pending = false;
            bool usedFallback = false;
            bool resolvedFromOptionalFallback = false;
            uint64_t key = 0;
            const DkShader* shader = nullptr;
            if (optionalReadyOnly) {
                shader = mShaders.FindWithFallback(stage, translated, fallbackKey, stageBlock, &pending, &key,
                                                   stageWaitLimitNs, &usedFallback, /*allowCompile=*/false);
                if (shader == nullptr && !translatedFallback.empty()) {
                    // Neither the optional optimization variant nor its generic
                    // fallback is ready (e.g. no shader pack installed): resolve
                    // only the generic fallback so we never compile the optional
                    // variant.
                    fallbackUsedBytes = PicaGlUniformTrim::VertexUsedBytes(translatedFallback);
                    fallbackIsPreCanon =
                        Deko3d::IsPreCanonVertexFallback(stage, dialectFlags, canonical, fallbackCanonical);
                    shader = mShaders.Find(stage, translatedFallback, block, &pending, &key, waitLimitNs);
                    usedFallback = true;
                }
                resolvedFromOptionalFallback = usedFallback;
            } else {
                shader = fallbackKey != 0U
                             ? mShaders.FindWithFallback(stage, translated, fallbackKey, stageBlock, &pending, &key,
                                                         stageWaitLimitNs, &usedFallback, /*allowCompile=*/true)
                             : mShaders.Find(stage, translated, stageBlock, &pending, &key, stageWaitLimitNs);
            }
            const auto& afterStats = mShaders.Stats();
            const bool triggeredUam =
                pending || afterStats.Compiled != compiledBefore || afterStats.CompileFailures != failuresBefore;
            if (triggeredUam) {
                gDeko3dShaderCompileEvents.fetch_add(1U, std::memory_order_relaxed);
                if (stage == Deko3d::ShaderStage::Fragment && mPackMissFragLogs < 32U) {
                    ++mPackMissFragLogs;
                    const bool explicitDepth = (canonicalStageFlags & Deko3d::kShaderStageFlagNoFragDepth) == 0U;
                    const std::string regs =
                        Deko3d::FormatFragmentPackMissRegs(gActiveResolveDraw, canonical, explicitDepth);
                    if (!regs.empty()) {
                        Deko3d::Log("shaders: pack miss fragment dksh=%016llx state=%016llx dialect=0x%02x flags=0x%x regs=[%s]",
                                    static_cast<unsigned long long>(key), static_cast<unsigned long long>(stateKey),
                                    static_cast<unsigned>(dialectFlags), static_cast<unsigned>(canonicalStageFlags),
                                    regs.c_str());
                    } else {
                        Deko3d::Log("shaders: pack miss fragment dksh=%016llx state=%016llx dialect=0x%02x flags=0x%x",
                                    static_cast<unsigned long long>(key), static_cast<unsigned long long>(stateKey),
                                    static_cast<unsigned>(dialectFlags), static_cast<unsigned>(canonicalStageFlags));
                    }
                } else if (stage == Deko3d::ShaderStage::Vertex &&
                           gPackMissVertLogs.fetch_add(1U, std::memory_order_relaxed) < 32U) {
                    Deko3d::Log("shaders: pack miss vertex dksh=%016llx state=%016llx dialect=0x%02x flags=0x%x",
                                static_cast<unsigned long long>(key), static_cast<unsigned long long>(stateKey),
                                static_cast<unsigned>(dialectFlags), static_cast<unsigned>(canonicalStageFlags));
                }
            }
            const size_t usedBytes =
                stage == Deko3d::ShaderStage::Vertex
                    ? PicaGlUniformTrim::VertexUsedBytes(translated)
                    : ((canonicalStageFlags & Deko3d::kShaderStageFlagCompactFragmentUbo) != 0U
                           ? PicaGlUniformTrim::FragmentUsedBytesCompact(translated)
                           : PicaGlUniformTrim::FragmentUsedBytes(translated));
            // Persist stage_meta / shader_state_map ONLY for stages that are
            // already compiled and ready. Pending compiles defer persistence
            // to onCompiled so failed or interrupted compiles never leave
            // dangling DKSH keys in shader_state_map.v1.cache.
            const bool canRecordStateMap = key != 0U && !resolvedFromOptionalFallback;
            if (canRecordStateMap && !pending && shader != nullptr && !usedFallback) {
                if (canonicalMetaHash != 0U && identity.Size <= UINT32_MAX) {
                    mShaders.RecordStageMeta(stage, canonicalMetaHash, static_cast<uint32_t>(identity.Size), key,
                                             usedBytes);
                }
                if (stateKey != 0U) {
                    mShaders.RecordShaderStateMap(
                        stage, stateKey, dialectFlags, key, usedBytes, canonicalStageFlags);
                }
            }
            const bool entryUsedPreCanonFallback = usedFallback && fallbackIsPreCanon;
            if (pending) {
                if (resolvedFromOptionalFallback) {
                    pendingInfo = {key, fallbackUsedBytes, nullptr, static_cast<size_t>(-1), 0U, 0U, false};
                    return {nullptr, fallbackUsedBytes, true, 0U, false};
                }
                pendingInfo = {key,
                               usedBytes,
                               usedFallback ? shader : nullptr,
                               usedFallback ? fallbackUsedBytes : static_cast<size_t>(-1),
                               canonicalStageFlags,
                               0U,
                               entryUsedPreCanonFallback,
                               (canRecordStateMap && identity.Size <= UINT32_MAX) ? canonicalMetaHash : 0U,
                               identity.Size <= UINT32_MAX ? static_cast<uint32_t>(identity.Size) : 0U,
                               canRecordStateMap ? stateKey : 0U,
                               dialectFlags,
                               canRecordStateMap};
                return {usedFallback ? shader : nullptr, usedFallback ? fallbackUsedBytes : usedBytes, true,
                        usedFallback ? uint8_t{0U} : canonicalStageFlags, entryUsedPreCanonFallback, usedFallback};
            }
            return {shader, usedFallback ? fallbackUsedBytes : usedBytes, false,
                    usedFallback ? uint8_t{0U} : canonicalStageFlags, entryUsedPreCanonFallback, usedFallback};
        },
        [&](const Deko3d::PicaPendingStage<DkShader>& info) {
            if (info.Key == 0U) {
                return;
            }
            if (info.CanonicalMetaHash != 0U) {
                mShaders.RecordStageMeta(stage, info.CanonicalMetaHash, info.CanonicalMetaSize, info.Key,
                                         info.UsedUniformBytes);
            }
            if (info.StateKey != 0U) {
                mShaders.RecordShaderStateMap(stage, info.StateKey, info.DialectFlags, info.Key,
                                              info.UsedUniformBytes, info.StageFlags);
            }
        });
    if (pendingStages.size() != pendingBefore) {
        InvalidateProgramCaches();
    }
    return resolved;
}

Deko3d::PicaStageEntry<DkShader> GfxRenderingAPIDeko3d::ResolvePicaVertexStage(const GfxNativePicaDrawView& draw) {
    const ScopedVertexFallbackDksh fallbackDkshScope(draw.FallbackVertexDkshKey,
                                                     draw.FallbackVertexUsedUniformBytes, &draw);
    const uint64_t allowanceNs = Deko3d::VertexWaitAllowanceNs(mVertexCompile, mVertexWaitSpentNs);
    if (mVertexCompile.Mode != Deko3d::VertexCompileMode::Wait) {
        return ResolvePicaStage(Deko3d::ShaderStage::Vertex, draw.VertexShaderSource, draw.VertexShaderSourceIdentity,
                                allowanceNs != 0U, allowanceNs, draw.FallbackVertexShaderSource, draw.VertexShaderKey,
                                draw.VertexShaderDialectFlags, draw.PrewarmedVertexDkshKey,
                                draw.PrewarmedVertexUsedUniformBytes);
    }
    const auto start = std::chrono::steady_clock::now();
    const auto entry = ResolvePicaStage(Deko3d::ShaderStage::Vertex, draw.VertexShaderSource,
                                        draw.VertexShaderSourceIdentity, allowanceNs != 0U, allowanceNs,
                                        draw.FallbackVertexShaderSource, draw.VertexShaderKey,
                                        draw.VertexShaderDialectFlags, draw.PrewarmedVertexDkshKey,
                                        draw.PrewarmedVertexUsedUniformBytes);
    if (allowanceNs != 0U && !(entry.Pending && entry.Shader != nullptr)) {
        mVertexWaitSpentNs += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
    }
    return entry;
}

bool GfxRenderingAPIDeko3d::IsPlainNoSideEffectFragment(const GfxNativePicaDrawView& draw) noexcept {
    if (draw.FragmentShaderSource.empty()) {
        if (draw.PrewarmedFragmentDkshKey != 0U) {
            return (draw.PrewarmedFragmentStageFlags & Deko3d::kShaderStageFlagPlainNoSideEffect) ==
                   Deko3d::kShaderStageFlagPlainNoSideEffect;
        }
        return false;
    }
    const auto& id = draw.FragmentShaderSourceIdentity;
    if (id.Available()) {
        const size_t slot = static_cast<size_t>((id.Id ^ (id.Id >> 17U)) & (kPlainNoSideEffectFragSlots - 1U));
        auto& entry = mPlainNoSideEffectFragL1[slot];
        if (entry.Valid && entry.Id == id.Id) [[likely]] {
            return entry.Plain;
        }
        const std::string_view src = draw.FragmentShaderSource;
        const bool plain = src.find("discard") == std::string_view::npos &&
                           src.find("gl_FragDepth") == std::string_view::npos &&
                           src.find("imageStore") == std::string_view::npos &&
                           src.find("imageAtomic") == std::string_view::npos;
        entry = {true, plain, id.Id};
        return plain;
    }
    const std::string_view src = draw.FragmentShaderSource;
    return src.find("discard") == std::string_view::npos &&
           src.find("gl_FragDepth") == std::string_view::npos &&
           src.find("imageStore") == std::string_view::npos &&
           src.find("imageAtomic") == std::string_view::npos;
}

bool GfxRenderingAPIDeko3d::TryResolveNoDiscardFragment(const GfxNativePicaDrawView& draw, PicaProgram& program) {
    if (draw.NoDiscardFragmentShaderKey == 0U ||
        (draw.PrewarmedNoDiscardFragmentDkshKey == 0U && draw.NoDiscardFragmentShaderSource.empty())) {
        return false;
    }
    Renderer3ds::PicaShaderSourceIdentity identity = draw.NoDiscardFragmentShaderSourceIdentity;
    if (!identity.Available()) {
        if (draw.NoDiscardFragmentShaderSource.empty()) {
            return false;
        }
        identity = Renderer3ds::IdentifyPicaShaderSource(draw.NoDiscardFragmentShaderSource);
    }
    if (const auto found = mNoDiscardFragmentCache.find(identity); found != mNoDiscardFragmentCache.end()) {
        if (!found->second.Available || found->second.Shader == nullptr) {
            return false;
        }
        program.Fragment = found->second.Shader;
        program.FragmentUsedBytes = found->second.UsedUniformBytes;
        program.FragmentStageFlags = found->second.StageFlags;
        return true;
    }
    if (mNoDiscardFragmentCache.size() >= 4096U) {
        mNoDiscardFragmentCache.clear();
    }
    const auto cacheNegative = [&]() -> bool {
        mNoDiscardFragmentCache.emplace(identity, NoDiscardFragmentCacheEntry{});
        return false;
    };
    const auto cachePositive = [&](const DkShader* shader, size_t usedBytes, uint8_t stageFlags) -> bool {
        if (shader == nullptr || (stageFlags & Deko3d::kShaderStageFlagNoDiscard) == 0U) {
            return cacheNegative();
        }
        mNoDiscardFragmentCache.emplace(identity, NoDiscardFragmentCacheEntry{true, shader, usedBytes, stageFlags});
        program.Fragment = shader;
        program.FragmentUsedBytes = usedBytes;
        program.FragmentStageFlags = stageFlags;
        return true;
    };

    // Fast path 1: prewarmed DKSH key from persisted shader_state_map (zero translation).
    if (draw.PrewarmedNoDiscardFragmentDkshKey != 0U) {
        if (const DkShader* shader =
                mShaders.FindReadyKey(Deko3d::ShaderStage::Fragment, draw.PrewarmedNoDiscardFragmentDkshKey)) {
            const size_t usedBytes = draw.PrewarmedNoDiscardFragmentUsedUniformBytes != 0U
                                         ? static_cast<size_t>(draw.PrewarmedNoDiscardFragmentUsedUniformBytes)
                                         : static_cast<size_t>(-1);
            return cachePositive(shader, usedBytes, draw.PrewarmedNoDiscardFragmentStageFlags);
        }
        if (draw.NoDiscardFragmentShaderSource.empty()) {
            return cacheNegative();
        }
    }

    const std::string_view canonical = draw.NoDiscardFragmentShaderSource;
    if (canonical.empty()) {
        return cacheNegative();
    }
    const uint8_t canonicalStageFlags =
        Deko3d::ComputeCanonicalShaderStageFlags(Deko3d::ShaderStage::Fragment, canonical);
    if ((canonicalStageFlags & Deko3d::kShaderStageFlagNoDiscard) == 0U) {
        return cacheNegative();
    }

    // Fast path 2: warm stage_meta cache (skips GLSL 4.3 translation on render thread).
    const uint64_t canonicalMetaHash =
        identity.Available() ? (identity.Id ^ (identity.SecondaryHash * 0x9E3779B97F4A7C15ULL)) : 0U;
    if (canonicalMetaHash != 0U && identity.Size <= UINT32_MAX) {
        uint64_t cachedKey = 0U;
        size_t cachedUsedBytes = 0U;
        if (mShaders.LookupStageMeta(Deko3d::ShaderStage::Fragment, canonicalMetaHash,
                                     static_cast<uint32_t>(identity.Size), cachedKey, cachedUsedBytes)) {
            if (const DkShader* cachedShader = mShaders.FindReadyKey(Deko3d::ShaderStage::Fragment, cachedKey)) {
                mShaders.RecordShaderStateMap(Deko3d::ShaderStage::Fragment, draw.NoDiscardFragmentShaderKey,
                                              draw.FragmentShaderDialectFlags, cachedKey, cachedUsedBytes,
                                              canonicalStageFlags);
                return cachePositive(cachedShader, cachedUsedBytes, canonicalStageFlags);
            }
        }
    }

    // Cold path: translate canonical GLSL -> OpenGL 4.3 once and probe ready pack/cache ONLY.
    // Strictly read-only: never invokes UAM compile, never triggers uber fallback.
    std::string translated;
    std::string error;
    if (!Renderer3ds::TranslatePicaShaderToOpenGl43(canonical, translated, &error)) {
        return cacheNegative();
    }
    const uint64_t key = Deko3d::ShaderTextKey(Deko3d::ShaderStage::Fragment, translated);
    const DkShader* shader = mShaders.FindReadyKey(Deko3d::ShaderStage::Fragment, key);
    if (shader == nullptr) {
        return cacheNegative();
    }
    const size_t usedBytes = (canonicalStageFlags & Deko3d::kShaderStageFlagCompactFragmentUbo) != 0U
                                 ? PicaGlUniformTrim::FragmentUsedBytesCompact(translated)
                                 : PicaGlUniformTrim::FragmentUsedBytes(translated);
    if (canonicalMetaHash != 0U && identity.Size <= UINT32_MAX) {
        mShaders.RecordStageMeta(Deko3d::ShaderStage::Fragment, canonicalMetaHash,
                                 static_cast<uint32_t>(identity.Size), key, usedBytes);
    }
    mShaders.RecordShaderStateMap(Deko3d::ShaderStage::Fragment, draw.NoDiscardFragmentShaderKey,
                                  draw.FragmentShaderDialectFlags, key, usedBytes, canonicalStageFlags);
    return cachePositive(shader, usedBytes, canonicalStageFlags);
}

void GfxRenderingAPIDeko3d::ResolvePicaCutoutStages(const GfxNativePicaDrawView& draw, const PicaProgram& program,
                                                    PicaCutoutStages& stages) {
    stages = {};
    const Renderer3ds::PicaShaderSourceIdentity identity = draw.FragmentShaderSourceIdentity;
    if (!identity.Available() || program.Fragment == nullptr || draw.NoDiscardFragmentShaderKey == 0U) {
        return;
    }
    auto found = mCutoutStageCache.find(identity);
    if (found == mCutoutStageCache.end()) {
        if (mCutoutStageCache.size() >= 4096U) {
            return;
        }
        // Never poison mCutoutStageCache with Unavailable when a warm-pack draw
        // arrived without canonical sources; wait until a draw with sources fills it.
        if (draw.FragmentShaderSource.empty() || draw.NoDiscardFragmentShaderSource.empty()) {
            if (mCutoutDiagLogs < 8U) {
                ++mCutoutDiagLogs;
                Deko3d::Log("pica: cutout stage deferred (empty_src frag=%u nodisc=%u key=%016llx)",
                            draw.FragmentShaderSource.empty() ? 0U : 1U,
                            draw.NoDiscardFragmentShaderSource.empty() ? 0U : 1U,
                            static_cast<unsigned long long>(draw.FragmentShaderKey));
            }
            return;
        }
        CutoutStageCacheEntry entry;
        // Pass 2 needs the alpha the test looks at on the color output; pass 1
        // is the draw's own canonical stage cut after its hoisted alpha kill.
        const bool keepAlphaOk = Deko3d::PicaNoDiscardFragmentKeepsTestAlpha(draw.NoDiscardFragmentShaderSource);
        const bool alphaOnlyOk =
            keepAlphaOk &&
            Deko3d::BuildPicaAlphaOnlyDiscardFragmentSource(draw.FragmentShaderSource, entry.AlphaOnlyCanonical);
        if (alphaOnlyOk) {
            entry.AlphaOnlyIdentity = Renderer3ds::IdentifyPicaShaderSource(entry.AlphaOnlyCanonical);
            entry.AlphaOnlyStageFlags = Deko3d::ComputeCanonicalShaderStageFlags(
                Deko3d::ShaderStage::Fragment, entry.AlphaOnlyCanonical);
        } else {
            entry.Unavailable = true;
            entry.AlphaOnlyCanonical.clear();
            if (mCutoutDiagLogs < 8U) {
                ++mCutoutDiagLogs;
                Deko3d::Log("pica: cutout stage unavailable (%s key=%016llx)",
                            keepAlphaOk ? "no_alpha_only" : "no_keep_alpha",
                            static_cast<unsigned long long>(draw.FragmentShaderKey));
            }
        }
        found = mCutoutStageCache.emplace(identity, std::move(entry)).first;
    }
    CutoutStageCacheEntry& entry = found->second;
    if (entry.Unavailable) {
        return;
    }
    if (entry.AlphaOnly == nullptr) {
        // Never in the DKP1 pack: the console compiler builds it once in the
        // background (then the DKSH cache has it); single pass until then.
        const Deko3d::PicaStageEntry<DkShader> stage = ResolvePicaStage(
            Deko3d::ShaderStage::Fragment, entry.AlphaOnlyCanonical, entry.AlphaOnlyIdentity, /*block=*/false);
        if (stage.Pending) {
            return;
        }
        if (stage.Shader == nullptr) {
            entry.Unavailable = true;
            if (mCutoutDiagLogs < 8U) {
                ++mCutoutDiagLogs;
                Deko3d::Log("pica: cutout stage unavailable (alpha_compile_fail key=%016llx)",
                            static_cast<unsigned long long>(draw.FragmentShaderKey));
            }
            return;
        }
        entry.AlphaOnly = stage.Shader;
        entry.AlphaOnlyUsedBytes = stage.UsedUniformBytes;
    }
    // Both stages run on the resources prepared for the draw's own stage: same
    // lighting LUT kind, same uniform block layout, no uniform past the
    // prepared bytes.
    constexpr uint8_t kLayoutFlags =
        Deko3d::kShaderStageFlagFloatLut | Deko3d::kShaderStageFlagCompactFragmentUbo;
    constexpr size_t kAllBytes = static_cast<size_t>(-1);
    const size_t preparedBytes = static_cast<size_t>(mDrawResources.FragmentUniformBytes);
    const auto fitsPreparedDraw = [&](size_t usedBytes, uint8_t stageFlags) noexcept {
        if ((stageFlags & kLayoutFlags) != (program.FragmentStageFlags & kLayoutFlags)) {
            return false;
        }
        if (preparedBytes == 0U) {
            return true;
        }
        return usedBytes == kAllBytes ? program.FragmentUsedBytes == kAllBytes : usedBytes <= preparedBytes;
    };
    PicaProgram color = program;
    bool colorReady = TryResolveNoDiscardFragment(draw, color);
    if (!colorReady && !draw.NoDiscardFragmentShaderSource.empty()) {
        if (entry.ColorNoDiscard == nullptr) {
            const Renderer3ds::PicaShaderSourceIdentity noDiscardIdentity =
                Renderer3ds::IdentifyPicaShaderSource(draw.NoDiscardFragmentShaderSource);
            if (noDiscardIdentity.Available()) {
                const Deko3d::PicaStageEntry<DkShader> colorStage = ResolvePicaStage(
                    Deko3d::ShaderStage::Fragment, draw.NoDiscardFragmentShaderSource,
                    noDiscardIdentity, /*block=*/false);
                if (colorStage.Pending) {
                    return;
                }
                if (colorStage.Shader == nullptr) {
                    entry.Unavailable = true;
                    if (mCutoutDiagLogs < 8U) {
                        ++mCutoutDiagLogs;
                        Deko3d::Log("pica: cutout stage unavailable (color_compile_fail key=%016llx)",
                                    static_cast<unsigned long long>(draw.FragmentShaderKey));
                    }
                    return;
                }
                entry.ColorNoDiscard = colorStage.Shader;
                entry.ColorNoDiscardUsedBytes = colorStage.UsedUniformBytes;
                entry.ColorNoDiscardStageFlags = Deko3d::ComputeCanonicalShaderStageFlags(
                    Deko3d::ShaderStage::Fragment, draw.NoDiscardFragmentShaderSource);
            }
        }
        if (entry.ColorNoDiscard != nullptr) {
            color.Fragment = entry.ColorNoDiscard;
            color.FragmentUsedBytes = entry.ColorNoDiscardUsedBytes;
            color.FragmentStageFlags = entry.ColorNoDiscardStageFlags;
            colorReady = true;
        }
    }
    if (!colorReady || color.Fragment == nullptr ||
        color.Fragment == program.Fragment ||
        (color.FragmentStageFlags & Deko3d::kShaderStageFlagPlainNoSideEffect) !=
            Deko3d::kShaderStageFlagPlainNoSideEffect ||
        !fitsPreparedDraw(color.FragmentUsedBytes, color.FragmentStageFlags) ||
        !fitsPreparedDraw(entry.AlphaOnlyUsedBytes, entry.AlphaOnlyStageFlags)) {
        if (mCutoutDiagLogs < 8U) {
            ++mCutoutDiagLogs;
            Deko3d::Log("pica: cutout stage rejected (color_ready=%u same=%u flags=0x%x/0x%x/0x%x used=%zu/%zu/%zu key=%016llx)",
                        colorReady ? 1U : 0U,
                        (color.Fragment == program.Fragment) ? 1U : 0U,
                        static_cast<unsigned>(program.FragmentStageFlags),
                        static_cast<unsigned>(entry.AlphaOnlyStageFlags),
                        static_cast<unsigned>(color.FragmentStageFlags),
                        preparedBytes, entry.AlphaOnlyUsedBytes, color.FragmentUsedBytes,
                        static_cast<unsigned long long>(draw.FragmentShaderKey));
        }
        return;
    }
    stages.AlphaOnly = entry.AlphaOnly;
    stages.Color = color.Fragment;
}

GfxRenderingAPIDeko3d::PicaProgram GfxRenderingAPIDeko3d::ResolvePicaProgram(const GfxNativePicaDrawView& draw,
                                                                             bool noColorShader,
                                                                             bool preferNoDiscard) {
    const ScopedVertexFallbackDksh fallbackDkshScope(draw.FallbackVertexDkshKey,
                                                     draw.FallbackVertexUsedUniformBytes, &draw);
    PicaProgram program;
    // Coupled stencil-write / stencil-test passes (e.g. shadow volumes and
    // their darkening pass) must not be half-skipped while a stage compiles:
    // dropping one pass leaves unbalanced stencil bits and renders a solid
    // black patch. Wait synchronously for stencil draws' shader stages.
    const bool mustComplete = draw.Stencil.Enabled;
    const auto& packRuntime = ::Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
    const bool allowSyncShaderWait =
        packRuntime.SceneTransitionBlockingWait() ||
        (!mShaders.PendingUsesUber() && packRuntime.PreferSyncUiPackDecode());
    const bool transitionShaderSync = Deko3d::ShouldSyncSpecializedFragment(
        false, false, allowSyncShaderWait, mFirstSceneFrame);
    const auto resolveWithTransitionWait = [&](Deko3d::ShaderStage stage, std::string_view canonical,
                                               const Renderer3ds::PicaShaderSourceIdentity& identity,
                                               std::string_view fallbackCanonical = {},
                                               uint64_t stateKey = 0U, uint16_t dialectFlags = 0U,
                                               uint64_t prewarmedDkshKey = 0U, uint32_t prewarmedUsedBytes = 0U,
                                               uint8_t prewarmedStageFlags = 0U) {
        const uint64_t waitNs = Deko3d::RemainingTransitionShaderWaitNs(mTransitionShaderWaitSpentNs);
        if (waitNs == 0U) {
            return ResolvePicaStage(stage, canonical, identity, false, Deko3d::kUnlimitedWaitNs, fallbackCanonical,
                                    stateKey, dialectFlags, prewarmedDkshKey, prewarmedUsedBytes, prewarmedStageFlags);
        }
        const auto start = std::chrono::steady_clock::now();
        const auto entry = ResolvePicaStage(stage, canonical, identity, true, waitNs, fallbackCanonical, stateKey,
                                            dialectFlags, prewarmedDkshKey, prewarmedUsedBytes, prewarmedStageFlags);
        mTransitionShaderWaitSpentNs += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
        return entry;
    };
    if (draw.DepthOnly || noColorShader) {
        if (draw.DepthOnly && !mustComplete && !mShaders.PendingUsesUber() && !mShaders.CompileAlwaysBlocks()) {
            const bool hasRealFragment =
                (!draw.FragmentShaderSource.empty() &&
                 draw.FragmentShaderSource != Renderer3ds::kPicaDepthOnlyFragmentSource) ||
                draw.PrewarmedFragmentDkshKey != 0U;
            if (hasRealFragment) {
                const auto fragment =
                    transitionShaderSync
                        ? resolveWithTransitionWait(Deko3d::ShaderStage::Fragment, draw.FragmentShaderSource,
                                                    draw.FragmentShaderSourceIdentity, {}, draw.FragmentShaderKey,
                                                    draw.FragmentShaderDialectFlags, draw.PrewarmedFragmentDkshKey,
                                                    draw.PrewarmedFragmentUsedUniformBytes,
                                                    draw.PrewarmedFragmentStageFlags)
                        : ResolvePicaStage(Deko3d::ShaderStage::Fragment, draw.FragmentShaderSource,
                                           draw.FragmentShaderSourceIdentity, false, Deko3d::kUnlimitedWaitNs, {},
                                           draw.FragmentShaderKey, draw.FragmentShaderDialectFlags,
                                           draw.PrewarmedFragmentDkshKey, draw.PrewarmedFragmentUsedUniformBytes,
                                           draw.PrewarmedFragmentStageFlags);
                if (fragment.Pending) {
                    ++mCounters.PicaDrawsSkippedCompiling;
                    gDeko3dShaderCompileEvents.fetch_add(1U, std::memory_order_relaxed);
                    return program;
                }
            } else if (!mPendingFragmentStages.empty()) {
                // Depth-only view uses the placeholder empty fragment source:
                // skip prepass draws while any fragment stage is compiling so a
                // skipped color draw cannot leave phantom Z blocking the skybox.
                ++mCounters.PicaDrawsSkippedCompiling;
                gDeko3dShaderCompileEvents.fetch_add(1U, std::memory_order_relaxed);
                return program;
            }
        }
        const auto vertex =
            mustComplete
                ? ResolvePicaStage(Deko3d::ShaderStage::Vertex, draw.VertexShaderSource,
                                   draw.VertexShaderSourceIdentity, true, Deko3d::kUnlimitedWaitNs,
                                   draw.FallbackVertexShaderSource, draw.VertexShaderKey, draw.VertexShaderDialectFlags,
                                   draw.PrewarmedVertexDkshKey, draw.PrewarmedVertexUsedUniformBytes)
                : (transitionShaderSync
                       ? resolveWithTransitionWait(Deko3d::ShaderStage::Vertex, draw.VertexShaderSource,
                                                   draw.VertexShaderSourceIdentity, draw.FallbackVertexShaderSource,
                                                   draw.VertexShaderKey, draw.VertexShaderDialectFlags,
                                                   draw.PrewarmedVertexDkshKey, draw.PrewarmedVertexUsedUniformBytes)
                       : ResolvePicaVertexStage(draw));
        if (vertex.Pending && vertex.Shader == nullptr) {
            ++mCounters.PicaDrawsSkippedCompiling;
            gDeko3dShaderCompileEvents.fetch_add(1U, std::memory_order_relaxed);
        }
        program.Vertex = vertex.Shader;
        program.VertexUsedBytes = vertex.UsedUniformBytes;
        program.VertexStageUsedPreCanonFallback = vertex.UsedPreCanonFallback;
        program.VertexUsedFallback = vertex.UsedFallback;
        // Depth-only copy (config/depth_prepass) or colour-mask-zero
        // stencil/depth pass without discard/gl_FragDepth: bind the empty
        // embedded fragment shader so Maxwell rasterises depth/stencil without
        // executing unused TEV/texture/lighting instructions.
        program.Fragment = program.Vertex != nullptr ? mDepthOnlyFragment : nullptr;
        program.FragmentUsedBytes = 0U;
        program.FragmentStageFlags = Deko3d::kShaderStageFlagPlainNoSideEffect;
        if (draw.DepthOnly) {
            ++mCounters.PicaDepthOnlyDraws;
        } else {
            program.Pick = Deko3d::PickPicaProgram(program.Vertex != nullptr, program.Fragment != nullptr, false);
            mCounters.Programs.Count(program.Pick);
        }
        return program;
    }

    Deko3d::PicaStageEntry<DkShader> specialized;
    bool specializedResolved = false;
    bool blockVertex = mustComplete || mVertexCompile.Mode != Deko3d::VertexCompileMode::Skip;
    if (preferNoDiscard && draw.NoDiscardFragmentShaderKey != 0U) {
        PicaProgram noDiscardFrag;
        if (TryResolveNoDiscardFragment(draw, noDiscardFrag)) {
            specialized = {noDiscardFrag.Fragment, noDiscardFrag.FragmentUsedBytes, false,
                           noDiscardFrag.FragmentStageFlags};
            specializedResolved = true;
        }
    }
    // During transitions, black-screen cuts, room loads, and frame 1 after a
    // 0-draw frame, wait synchronously (bounded per frame) for specialized
    // fragment stages so newly entered scenes render at full speed without
    // popping models in late. If the transition wait budget runs out or a miss
    // happens mid-gameplay, default "uber" mode draws immediately with the
    // precompiled parametric uber shader while the specialized stage compiles
    // asynchronously; opt-in "skip" mode checks non-blocking first so a pending
    // fragment does not waste vertex wait budget on a skipped draw.
    if (!specializedResolved && !mustComplete && !mShaders.CompileAlwaysBlocks()) {
        if (transitionShaderSync) {
            specialized = resolveWithTransitionWait(Deko3d::ShaderStage::Fragment, draw.FragmentShaderSource,
                                                    draw.FragmentShaderSourceIdentity, {}, draw.FragmentShaderKey,
                                                    draw.FragmentShaderDialectFlags, draw.PrewarmedFragmentDkshKey,
                                                    draw.PrewarmedFragmentUsedUniformBytes,
                                                    draw.PrewarmedFragmentStageFlags);
            specializedResolved = true;
            if (specialized.Pending && !mShaders.PendingUsesUber()) {
                blockVertex = false;
            }
        } else if (!mShaders.PendingUsesUber() && blockVertex) {
            specialized = ResolvePicaStage(Deko3d::ShaderStage::Fragment, draw.FragmentShaderSource,
                                           draw.FragmentShaderSourceIdentity, false, Deko3d::kUnlimitedWaitNs, {},
                                           draw.FragmentShaderKey, draw.FragmentShaderDialectFlags,
                                           draw.PrewarmedFragmentDkshKey, draw.PrewarmedFragmentUsedUniformBytes,
                                           draw.PrewarmedFragmentStageFlags);
            specializedResolved = true;
            if (specialized.Pending) {
                blockVertex = false;
            }
        }
    }

    const auto vertex =
        mustComplete
            ? ResolvePicaStage(Deko3d::ShaderStage::Vertex, draw.VertexShaderSource,
                               draw.VertexShaderSourceIdentity, true, Deko3d::kUnlimitedWaitNs,
                               draw.FallbackVertexShaderSource, draw.VertexShaderKey, draw.VertexShaderDialectFlags,
                               draw.PrewarmedVertexDkshKey, draw.PrewarmedVertexUsedUniformBytes)
            : (blockVertex
                   ? (transitionShaderSync
                          ? resolveWithTransitionWait(Deko3d::ShaderStage::Vertex, draw.VertexShaderSource,
                                                      draw.VertexShaderSourceIdentity, draw.FallbackVertexShaderSource,
                                                      draw.VertexShaderKey, draw.VertexShaderDialectFlags,
                                                      draw.PrewarmedVertexDkshKey, draw.PrewarmedVertexUsedUniformBytes)
                          : ResolvePicaVertexStage(draw))
                   : ResolvePicaStage(Deko3d::ShaderStage::Vertex, draw.VertexShaderSource,
                                      draw.VertexShaderSourceIdentity, false, Deko3d::kUnlimitedWaitNs,
                                      draw.FallbackVertexShaderSource, draw.VertexShaderKey,
                                      draw.VertexShaderDialectFlags, draw.PrewarmedVertexDkshKey,
                                      draw.PrewarmedVertexUsedUniformBytes));
    if (vertex.Pending && vertex.Shader == nullptr) {
        if (!specializedResolved) {
            // config/shader_compile_vertex: the vertex stage is compiling; the draw is skipped, and its
            // fragment stage is looked up now so both compile in the same round.
            (void)ResolvePicaStage(Deko3d::ShaderStage::Fragment, draw.FragmentShaderSource,
                                   draw.FragmentShaderSourceIdentity, false, Deko3d::kUnlimitedWaitNs, {},
                                   draw.FragmentShaderKey, draw.FragmentShaderDialectFlags,
                                   draw.PrewarmedFragmentDkshKey, draw.PrewarmedFragmentUsedUniformBytes,
                                   draw.PrewarmedFragmentStageFlags);
        }
        ++mCounters.PicaDrawsSkippedCompiling;
        gDeko3dShaderCompileEvents.fetch_add(1U, std::memory_order_relaxed);
        program.Pick = Deko3d::PickPicaProgram(false, false, false);
        mCounters.Programs.Count(program.Pick);
        return program;
    }
    program.Vertex = vertex.Shader;
    program.VertexUsedBytes = vertex.UsedUniformBytes;
    program.VertexStageUsedPreCanonFallback = vertex.UsedPreCanonFallback;
    program.VertexUsedFallback = vertex.UsedFallback;
    Deko3d::PicaStageEntry<DkShader> uber;
    if (program.Vertex != nullptr) {
        // Not blocking (except coupled stencil draws or transition sync above):
        // a specialized stage the console compiles goes to the worker. Until it
        // is ready the draw uses the precompiled parametric uber program
        // (default "uber": zero invisible models) or is skipped (opt-in "skip").
        if (!specializedResolved) {
            specialized = ResolvePicaStage(Deko3d::ShaderStage::Fragment, draw.FragmentShaderSource,
                                           draw.FragmentShaderSourceIdentity, mustComplete,
                                           Deko3d::kUnlimitedWaitNs, {}, draw.FragmentShaderKey,
                                           draw.FragmentShaderDialectFlags, draw.PrewarmedFragmentDkshKey,
                                           draw.PrewarmedFragmentUsedUniformBytes,
                                           draw.PrewarmedFragmentStageFlags);
        }
        if (specialized.Pending && !mShaders.PendingUsesUber()) {
            ++mCounters.PicaDrawsSkippedCompiling;
            gDeko3dShaderCompileEvents.fetch_add(1U, std::memory_order_relaxed);
            program.Pick = Deko3d::PickPicaProgram(true, false, false);
            mCounters.Programs.Count(program.Pick);
            return program;
        }
        if (specialized.Shader == nullptr) {
            // Never block mid-gameplay compiling an uber fallback while a
            // specialized compile is already in flight; precompiled pack ubers
            // resolve immediately in O(1) without stalling.
            uber = ResolvePicaStage(Deko3d::ShaderStage::Fragment, draw.UberFragmentShaderSource,
                                    draw.UberFragmentShaderSourceIdentity, !specialized.Pending);
            if (specialized.Pending && uber.Shader == nullptr) {
                ++mCounters.PicaDrawsSkippedCompiling;
                gDeko3dShaderCompileEvents.fetch_add(1U, std::memory_order_relaxed);
            }
        }
    }
    program.Pick =
        Deko3d::PickPicaProgram(program.Vertex != nullptr, specialized.Shader != nullptr, uber.Shader != nullptr);
    const auto& chosen = specialized.Shader != nullptr ? specialized : uber;
    program.Fragment = chosen.Shader;
    program.FragmentUsedBytes = chosen.UsedUniformBytes;
    program.FragmentStageFlags = chosen.StageFlags;
    mCounters.Programs.Count(program.Pick);
    return program;
}

void GfxRenderingAPIDeko3d::LogPicaProgramCounters(const char* when) {
    const auto& programs = mCounters.Programs;
    const auto& shaders = mShaders.Stats();
    Deko3d::Log("programs (%s): draws specialized=%llu uber=%llu no_vertex=%llu no_fragment=%llu; "
                "stages vertex=%zu fragment=%zu loaded=%llu missing=%llu code=%llu KiB",
                when, static_cast<unsigned long long>(programs.Specialized),
                static_cast<unsigned long long>(programs.Uber), static_cast<unsigned long long>(programs.NoVertex),
                static_cast<unsigned long long>(programs.NoFragment), mVertexStages.Size(), mFragmentStages.Size(),
                static_cast<unsigned long long>(shaders.Loaded), static_cast<unsigned long long>(shaders.Missing),
                static_cast<unsigned long long>(shaders.CodeBytes >> 10));
    if (shaders.Compiled != 0U || shaders.CachedLoads != 0U || shaders.CompileFailures != 0U) {
        Deko3d::Log("programs (%s): compiled on the console %llu (%.0f ms in all, %llu blocking / %.1f ms wait / max %.1f ms, "
                    "%llu waits cut short, %llu failed), read from the card %llu, draws skipped while compiling %llu",
                    when, static_cast<unsigned long long>(shaders.Compiled),
                    static_cast<double>(shaders.CompileNanoseconds) / 1.0e6,
                    static_cast<unsigned long long>(shaders.BlockingCompiles),
                    static_cast<double>(shaders.BlockingWaitNanoseconds) / 1.0e6,
                    static_cast<double>(shaders.BlockingWaitMaxNanoseconds) / 1.0e6,
                    static_cast<unsigned long long>(shaders.BlockingTimeouts),
                    static_cast<unsigned long long>(shaders.CompileFailures),
                    static_cast<unsigned long long>(shaders.CachedLoads),
                    static_cast<unsigned long long>(mCounters.PicaDrawsSkippedCompiling));
    }
    const auto& resources = mResources.Stats();
    Deko3d::Log("resources (%s): draws prepared=%llu rejected=%llu; textures created=%llu evicted=%llu "
                "live=%llu MiB predecoded=%llu etc2=%llu (tex_etc2_predecoded=%llu tex_etc2_inline=%llu) "
                "slabs_async=%llu slabs_sync=%llu replacements=%llu (%llu MiB) failures=%llu shadow_fallbacks=%llu "
                "unsupported_wraps=%llu luts=%llu samplers=%llu; streamed vertex=%llu index=%llu uniform=%llu KiB, "
                "uniform reuses=%llu, stream failures=%llu",
                when, static_cast<unsigned long long>(mCounters.PicaDrawsPrepared),
                static_cast<unsigned long long>(mCounters.PicaDrawsRejected),
                static_cast<unsigned long long>(resources.TexturesCreated),
                static_cast<unsigned long long>(resources.TexturesEvicted),
                static_cast<unsigned long long>(resources.TextureBytes >> 20),
                static_cast<unsigned long long>(resources.TexturesPredecoded),
                static_cast<unsigned long long>(resources.TexturesEtc2),
                static_cast<unsigned long long>(resources.TexturesEtc2Predecoded),
                static_cast<unsigned long long>(resources.TexturesEtc2Inline),
                static_cast<unsigned long long>(resources.ImageSlabsAdoptedAsync),
                static_cast<unsigned long long>(resources.ImageSlabsSyncMakeBlock),
                static_cast<unsigned long long>(resources.TextureReplacements),
                static_cast<unsigned long long>(resources.TextureReplacementBytes >> 20),
                static_cast<unsigned long long>(resources.TextureFailures),
                static_cast<unsigned long long>(resources.ShadowFallbacks),
                static_cast<unsigned long long>(resources.UnsupportedWraps),
                static_cast<unsigned long long>(resources.LutsCreated),
                static_cast<unsigned long long>(resources.Samplers),
                static_cast<unsigned long long>(resources.VertexBytes >> 10),
                static_cast<unsigned long long>(resources.IndexBytes >> 10),
                static_cast<unsigned long long>(resources.UniformBytes >> 10),
                static_cast<unsigned long long>(resources.UniformReuses),
                static_cast<unsigned long long>(resources.StreamFailures));
    if (mCounters.PicaScaleForcePasses != 0U || resources.ScaleForceBytes != 0U) {
        Deko3d::Log("scaleforce (%s): passes=%llu incr=%llu noops=%llu subtile_blits=%llu cache_hits=%llu dynamic_reuses=%llu static_entries=%llu live=%llu MiB",
                    when, static_cast<unsigned long long>(mCounters.PicaScaleForcePasses),
                    static_cast<unsigned long long>(resources.ScaleForceIncrementalPasses),
                    static_cast<unsigned long long>(resources.ScaleForceDirtyNoOps),
                    static_cast<unsigned long long>(resources.ScaleForceSubTileBlits),
                    static_cast<unsigned long long>(resources.ScaleForceCacheHits),
                    static_cast<unsigned long long>(resources.ScaleForceDynamicReuses),
                    static_cast<unsigned long long>(resources.ScaleForceStaticEntries),
                    static_cast<unsigned long long>(resources.ScaleForceBytes >> 20));
    }
    const auto& targets = mTargets.Stats();
    Deko3d::Log("pica calls (%s): draws=%llu transfers=%llu presents=%llu fills=%llu clears=%llu resets=%llu "
                "completions queued=%llu taken=%llu",
                when, static_cast<unsigned long long>(mCalls.Draws), static_cast<unsigned long long>(mCalls.Transfers),
                static_cast<unsigned long long>(mCalls.Presents), static_cast<unsigned long long>(mCalls.Fills),
                static_cast<unsigned long long>(mCalls.Clears), static_cast<unsigned long long>(mCalls.Resets),
                static_cast<unsigned long long>(mCalls.CompletionsQueued),
                static_cast<unsigned long long>(mCalls.CompletionsTaken));
    Deko3d::Log("pica (%s): draws issued=%llu skipped=%llu shadow_producers=%llu no_effect=%llu; transfers=%llu "
                "repeated=%llu direct=%llu rejected=%llu non_lcd_skipped=%llu disp_readbacks=%llu raw_copies=%llu derived=%llu scanouts=%llu msaa_resolves=%llu "
                "fused_msaa_post=%llu lean_msaa_post=%llu resolve_grade_msaa=%llu direct_msaa_ao=%llu smaa=%llu fused_smaa_post=%llu "
                "fills=%llu depth_fills_repeated=%llu alpha_zero_drop_draws=%llu depth_only_draws=%llu clears=%llu; "
                "targets=%llu (%llu MiB) live=%zu (%llu MiB, peak %llu MiB) displays=%llu failures=%llu copy_rej=%llu; "
                "slabs image=%zu(s=%zu,l=%zu) geometry=%zu (%llu MiB) live_copies=%zu derived=%zu ret=%zu",
                when, static_cast<unsigned long long>(mCounters.PicaDrawsIssued),
                static_cast<unsigned long long>(mCounters.PicaDrawsSkipped),
                static_cast<unsigned long long>(mCounters.PicaShadowProducersSkipped),
                static_cast<unsigned long long>(mCounters.PicaNoEffectSkipped),
                static_cast<unsigned long long>(mCounters.PicaTransfers),
                static_cast<unsigned long long>(mCounters.PicaTransfersRepeated),
                static_cast<unsigned long long>(mCounters.PicaTransfersDirect),
                static_cast<unsigned long long>(mCounters.PicaTransfersRejected),
                static_cast<unsigned long long>(mCounters.PicaTransfersNonLcdSkipped),
                static_cast<unsigned long long>(mCounters.PicaDisplayReadbacks),
                static_cast<unsigned long long>(targets.RawCopiesCaptured),
                static_cast<unsigned long long>(targets.RawCopiesDerived),
                static_cast<unsigned long long>(mCounters.PicaScanouts),
                static_cast<unsigned long long>(targets.MsaaResolves),
                static_cast<unsigned long long>(mCounters.PicaFusedMsaaPostPasses),
                static_cast<unsigned long long>(mCounters.PicaLeanMsaaPostPasses),
                static_cast<unsigned long long>(mCounters.PicaResolveGradeMsaaPasses),
                static_cast<unsigned long long>(mCounters.PicaDirectMsaaAoPasses),
                static_cast<unsigned long long>(mCounters.PicaSmaaPasses),
                static_cast<unsigned long long>(mCounters.PicaFusedSmaaPostPasses),
                static_cast<unsigned long long>(mCounters.PicaFills),
                static_cast<unsigned long long>(mCounters.PicaDepthFillsRepeated),
                static_cast<unsigned long long>(mCounters.PicaDrawsAlphaZeroDrop),
                static_cast<unsigned long long>(mCounters.PicaDepthOnlyDraws),
                static_cast<unsigned long long>(mCounters.PicaClears),
                static_cast<unsigned long long>(targets.TargetsCreated),
                static_cast<unsigned long long>(targets.TargetBytes >> 20), mTargets.LiveTargets(),
                static_cast<unsigned long long>(targets.LiveTargetBytes >> 20),
                static_cast<unsigned long long>(targets.PeakLiveTargetBytes >> 20),
                static_cast<unsigned long long>(targets.DisplaysCreated),
                static_cast<unsigned long long>(targets.OomFailures),
                static_cast<unsigned long long>(targets.CopyRejections), mResources.ImageSlabCount(),
                mResources.SmallImageSlabCount(), mResources.LargeImageSlabCount(),
                mResources.GeometrySlabCount(), static_cast<unsigned long long>(mResources.SlabBytes() >> 20),
                mTargets.LiveCopySurfaces(), mTargets.LiveDerivedCopies(), mTargets.RetiredBlocks());
    if (mCounters.PicaMsaaReenters != 0U || mCounters.PicaMsaaPostSplitDeferrals != 0U ||
        mCounters.PicaFastMsaaNoGiVibPasses != 0U) {
        Deko3d::Log("pica msaa (%s): reenters=%llu deferrals=%llu fast_nogi_vib=%llu", when,
                    static_cast<unsigned long long>(mCounters.PicaMsaaReenters),
                    static_cast<unsigned long long>(mCounters.PicaMsaaPostSplitDeferrals),
                    static_cast<unsigned long long>(mCounters.PicaFastMsaaNoGiVibPasses));
    }
    if (mCounters.PicaBoolSpecDraws != 0U || mCounters.PicaBoolSpecFallbackDraws != 0U ||
        mCounters.PicaPosOnlyDraws != 0U) {
        Deko3d::Log("pica vertex_spec (%s): bool_spec=%llu fallback=%llu pos_only=%llu", when,
                    static_cast<unsigned long long>(mCounters.PicaBoolSpecDraws),
                    static_cast<unsigned long long>(mCounters.PicaBoolSpecFallbackDraws),
                    static_cast<unsigned long long>(mCounters.PicaPosOnlyDraws));
    }
    if (mCounters.PicaDepthProbeFrames != 0U) {
        Deko3d::Log("pica depth probes (%s): frames=%llu draws=%llu vis=%llu occ=%llu calib0=%llu", when,
                    static_cast<unsigned long long>(mCounters.PicaDepthProbeFrames),
                    static_cast<unsigned long long>(mCounters.PicaDepthProbeDraws),
                    static_cast<unsigned long long>(mCounters.PicaDepthProbeVisible),
                    static_cast<unsigned long long>(mCounters.PicaDepthProbeOccluded),
                    static_cast<unsigned long long>(mCounters.PicaDepthProbeCalibZero));
    }
    const uint64_t smaaFastPasses = mCounters.PicaFusedSmaaPostFastGi1Passes +
                                    mCounters.PicaFusedSmaaPostFastGi2Passes +
                                    mCounters.PicaFusedSmaaPostFastNoGiPasses +
                                    mCounters.PicaFusedSmaaPostNoAoPasses;
    const uint64_t smaaOtherPasses =
        mCounters.PicaFusedSmaaPostPasses >= smaaFastPasses
            ? (mCounters.PicaFusedSmaaPostPasses - smaaFastPasses)
            : 0U;
    Deko3d::Log("pica census (%s): alpha_zero_drop=%llu(v=%llu) alpha_zero_skipped=%llu(v=%llu) "
                "alpha_always_pass=%llu(triv=%llu,tex=%llu,v=%llu) alpha_fail_skipped=%llu(v=%llu) "
                "alpha_promo(tex_op_no_ez=%llu,prim_op=%llu,no_key=%llu,no_stage=%llu) "
                "alpha_promo_why(no_read=%llu,unknown=%llu,uniform_lt1=%llu,input_no_attr=%llu,input_lt1=%llu,tev_const=%llu,frag_lit=%llu,tev_other=%llu) "
                "alpha_promo_unk(gs=%llu,loop=%llu,branch=%llu,op=%llu,out=%llu,no_flat=%llu) "
                "no_earlyz_alpha=%llu(v=%llu) "
                "no_earlyz_depth=%llu(v=%llu wbuf=%llu shadow=%llu oor=%llu in_range=%llu) "
                "depth_bias_folded=%llu(mismatch=%llu) "
                "zcull_barriers=%llu(clear=%llu target=%llu(unb=%llu msaa=%llu) pending=%llu(ext=%llu) frag_depth=%llu stencil=%llu "
                "flip=%llu(ro=%llu) elided=%llu) clear_quads_promoted=%llu "
                "smaa_post(fast_gi1=%llu fast_gi2=%llu fast_nogi=%llu no_ao=%llu other=%llu) "
                "normquat_gs=%llu(bump=%llu uncanon=%llu forced=%llu skipped_canon=%llu) "
                "cutout_twopass=%llu(v=%llu off=%llu elig=%llu(ev=%llu) unlit=%llu program=%llu state=%llu depth_func=%llu "
                "alpha_func=%llu no_shader=%llu)",
                when,
                static_cast<unsigned long long>(mCounters.PicaDrawsAlphaZeroDrop),
                static_cast<unsigned long long>(mCounters.PicaDrawsAlphaZeroDropVertices),
                static_cast<unsigned long long>(mCounters.PicaAlphaZeroSkippedDraws),
                static_cast<unsigned long long>(mCounters.PicaAlphaZeroSkippedVertices),
                static_cast<unsigned long long>(mCounters.PicaAlphaAlwaysPassDraws),
                static_cast<unsigned long long>(mCounters.PicaAlphaAlwaysPassTrivialDraws),
                static_cast<unsigned long long>(mCounters.PicaAlphaAlwaysPassTexDraws),
                static_cast<unsigned long long>(mCounters.PicaAlphaAlwaysPassVertices),
                static_cast<unsigned long long>(mCounters.PicaAlphaTestAlwaysFailSkippedDraws),
                static_cast<unsigned long long>(mCounters.PicaAlphaTestAlwaysFailSkippedVertices),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoTexOpaqueNoEzDraws),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoPrimaryOpaqueDraws),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoNoKeyDraws),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoNoStageDraws),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoWhyNoRead),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoWhyUnknown),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoWhyUniformLt1),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoWhyInputNoAttr),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoWhyInputLt1),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoWhyTevConst),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoWhyFragLit),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoWhyTevOther),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoUnkGs),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoUnkLoop),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoUnkBranch),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoUnkOp),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoUnkOut),
                static_cast<unsigned long long>(mCounters.PicaAlphaPromoUnkNoFlat),
                static_cast<unsigned long long>(mCounters.PicaNoEarlyZAlphaTestDraws),
                static_cast<unsigned long long>(mCounters.PicaNoEarlyZAlphaTestVertices),
                static_cast<unsigned long long>(mCounters.PicaNoEarlyZFragDepthDraws),
                static_cast<unsigned long long>(mCounters.PicaNoEarlyZFragDepthVertices),
                static_cast<unsigned long long>(mCounters.PicaNoEarlyZFragDepthWBufDraws),
                static_cast<unsigned long long>(mCounters.PicaNoEarlyZFragDepthShadowDraws),
                static_cast<unsigned long long>(mCounters.PicaNoEarlyZFragDepthOorDraws),
                static_cast<unsigned long long>(mCounters.PicaNoEarlyZFragDepthInRangeDraws),
                static_cast<unsigned long long>(mCounters.PicaDepthBiasFoldedDraws),
                static_cast<unsigned long long>(mCounters.PicaDepthFoldMismatchDraws),
                static_cast<unsigned long long>(mCounters.PicaZcull.Emitted()),
                static_cast<unsigned long long>(mCounters.PicaZcull.Clear),
                static_cast<unsigned long long>(mCounters.PicaZcull.Target),
                static_cast<unsigned long long>(mCounters.PicaZcull.TargetUnbound),
                static_cast<unsigned long long>(mCounters.PicaZcull.TargetMsaa),
                static_cast<unsigned long long>(mCounters.PicaZcull.Pending),
                static_cast<unsigned long long>(mCounters.PicaZcull.PendingExternal),
                static_cast<unsigned long long>(mCounters.PicaZcull.FragDepth),
                static_cast<unsigned long long>(mCounters.PicaZcull.Stencil),
                static_cast<unsigned long long>(mCounters.PicaZcull.Flip),
                static_cast<unsigned long long>(mCounters.PicaZcull.FlipRo),
                static_cast<unsigned long long>(mCounters.PicaZcull.Elided),
                static_cast<unsigned long long>(mCounters.PicaClearQuadsPromoted),
                static_cast<unsigned long long>(mCounters.PicaFusedSmaaPostFastGi1Passes),
                static_cast<unsigned long long>(mCounters.PicaFusedSmaaPostFastGi2Passes),
                static_cast<unsigned long long>(mCounters.PicaFusedSmaaPostFastNoGiPasses),
                static_cast<unsigned long long>(mCounters.PicaFusedSmaaPostNoAoPasses),
                static_cast<unsigned long long>(smaaOtherPasses),
                static_cast<unsigned long long>(mCounters.PicaNormquatGs.Bound()),
                static_cast<unsigned long long>(mCounters.PicaNormquatGs.Bump),
                static_cast<unsigned long long>(mCounters.PicaNormquatGs.Uncanon),
                static_cast<unsigned long long>(mCounters.PicaNormquatGs.Forced),
                static_cast<unsigned long long>(mCounters.PicaNormquatGs.SkippedCanon),
                static_cast<unsigned long long>(mCounters.PicaCutoutTwoPass.TwoPass),
                static_cast<unsigned long long>(mCounters.PicaCutoutTwoPass.TwoPassVertices),
                static_cast<unsigned long long>(mCounters.PicaCutoutTwoPass.SkippedOff),
                static_cast<unsigned long long>(mCounters.PicaCutoutTwoPass.DryRunEligible),
                static_cast<unsigned long long>(mCounters.PicaCutoutTwoPass.DryRunEligibleVertices),
                static_cast<unsigned long long>(mCounters.PicaCutoutTwoPass.SkippedUnlit),
                static_cast<unsigned long long>(mCounters.PicaCutoutTwoPass.SkippedProgram),
                static_cast<unsigned long long>(mCounters.PicaCutoutTwoPass.SkippedState),
                static_cast<unsigned long long>(mCounters.PicaCutoutTwoPass.SkippedDepthFunc),
                static_cast<unsigned long long>(mCounters.PicaCutoutTwoPass.SkippedAlphaFunc),
                static_cast<unsigned long long>(mCounters.PicaCutoutTwoPass.SkippedNoShader));
    const Deko3d::DepthPrepassCensusSnapshot pre = Deko3d::ReadDepthPrepassCensus();
    if (pre.Pictures != 0U || pre.EligibleDraws != 0U || pre.AfterStencilDraws != 0U) {
        Deko3d::Log("pica prepass_census (%s): pics=%llu segs=%llu post_stencil_segs=%llu post_stencil_draws=%llu "
                    "eligible=%llu(v=%llu) excl(afterStencil=%llu/%llu alphaTest=%llu/%llu blend=%llu/%llu "
                    "otherTarget=%llu/%llu discardInShader=%llu/%llu noDepthWrite=%llu/%llu depthFunc=%llu/%llu "
                    "farPlaneOrTinySkipped=%llu/%llu)",
                    when,
                    static_cast<unsigned long long>(pre.Pictures),
                    static_cast<unsigned long long>(pre.Segments),
                    static_cast<unsigned long long>(pre.PostStencilSegments),
                    static_cast<unsigned long long>(pre.PostStencilPrepassDraws),
                    static_cast<unsigned long long>(pre.EligibleDraws),
                    static_cast<unsigned long long>(pre.EligibleVertices),
                    static_cast<unsigned long long>(pre.AfterStencilDraws),
                    static_cast<unsigned long long>(pre.AfterStencilVertices),
                    static_cast<unsigned long long>(pre.AlphaTestDraws),
                    static_cast<unsigned long long>(pre.AlphaTestVertices),
                    static_cast<unsigned long long>(pre.BlendDraws),
                    static_cast<unsigned long long>(pre.BlendVertices),
                    static_cast<unsigned long long>(pre.OtherTargetDraws),
                    static_cast<unsigned long long>(pre.OtherTargetVertices),
                    static_cast<unsigned long long>(pre.DiscardInShaderDraws),
                    static_cast<unsigned long long>(pre.DiscardInShaderVertices),
                    static_cast<unsigned long long>(pre.NoDepthWriteDraws),
                    static_cast<unsigned long long>(pre.NoDepthWriteVertices),
                    static_cast<unsigned long long>(pre.DepthFuncDraws),
                    static_cast<unsigned long long>(pre.DepthFuncVertices),
                    static_cast<unsigned long long>(pre.FarPlaneOrTinySkippedDraws),
                    static_cast<unsigned long long>(pre.FarPlaneOrTinySkippedVertices));
    }
    LogUiCounters(when);
}

bool GfxRenderingAPIDeko3d::QueuePicaCompletion(uint64_t completionId, std::string* error) {
    if (completionId == 0U) {
        if (error != nullptr) {
            *error = "PICA completion identity is invalid";
        }
        return false;
    }
    // Every guest span a submission reads is copied at submit time (as in
    // the GL backend): the completion acknowledges that copy.
    mCompletions.push_back(completionId);
    if (mCalls.CompletionsQueued++ == 0U) {
        Deko3d::Log("pica: first completion queued (%llu)", static_cast<unsigned long long>(completionId));
    }
    return true;
}

std::vector<uint64_t> GfxRenderingAPIDeko3d::TakePicaCompletions() {
    auto result = std::move(mCompletions);
    mCompletions.clear();
    if (!result.empty() && mCalls.CompletionsTaken == 0U) {
        Deko3d::Log("pica: first completions taken (%zu)", result.size());
    }
    mCalls.CompletionsTaken += result.size();
    return result;
}

} // namespace Fast

#else // !__SWITCH__

namespace Fast {
GfxRenderingAPI* CreateDeko3dRenderingApi() {
    return nullptr;
}
void Deko3dRenderImGuiDrawData(const ImDrawData*) {
}
uint32_t Deko3dRegisterImGuiRgba8Texture(uint32_t, const uint8_t*, uint32_t, uint32_t) {
    return 0U;
}
uint32_t Deko3dRegisterImGuiRgba8TextureMove(uint32_t, std::vector<uint8_t>&&, uint32_t, uint32_t) {
    return 0U;
}
void Deko3dUnregisterImGuiTexture(uint32_t) {
}
bool Deko3dIsImGuiTextureReady(uint32_t) noexcept {
    return false;
}
bool Deko3dWindowDimensions(uint32_t*, uint32_t*) noexcept {
    return false;
}
std::string Deko3dPerfReport(unsigned long long) {
    return {};
}
void Deko3dTagFrame(uint8_t, double, uint8_t) {
}
bool Deko3dTakeGpuFrame(Deko3dGpuFrame&) {
    return false;
}
Deko3dSwapTimes Deko3dLastSwapTimes() {
    return {};
}
uint64_t Deko3dShaderCompileEvents() noexcept {
    return 0U;
}
} // namespace Fast

#endif
