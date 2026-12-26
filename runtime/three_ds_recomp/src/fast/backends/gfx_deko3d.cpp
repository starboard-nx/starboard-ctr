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
#include <atomic>
#include <cctype>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>

namespace Fast {
// gfx_opengl.cpp: the hook around the blocking window acquire (render-wait
// clock, GPU frame timer); shared by both backends.
using WindowAcquireHook = void (*)(bool after);
WindowAcquireHook GetWindowAcquireHook();

namespace {
std::atomic<uint32_t> gDeko3dWindowWidth{0U};
std::atomic<uint32_t> gDeko3dWindowHeight{0U};
std::atomic<uint64_t> gDeko3dShaderCompileEvents{0U};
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
    const double devMs = elapsedMs(tDev);
    Deko3d::Log("backend %s (built %s %s)", kDeko3dBuildTag, __DATE__, __TIME__);
    Deko3d::FlushDirectLog();
    const auto tShaders = std::chrono::steady_clock::now();
    if (!mShaders.Init(mDevice)) {
        throw std::runtime_error("deko3d: shader code memory");
    }
    const double shadersMs = elapsedMs(tShaders);
    Deko3d::FlushDirectLog();
    const auto tRes = std::chrono::steady_clock::now();
    if (!mResources.Init(mDevice)) {
        Deko3d::Log("init failed: descriptor/fallback memory");
        throw std::runtime_error("deko3d: descriptor/fallback memory");
    }
    const double resMs = elapsedMs(tRes);
    Deko3d::FlushDirectLog();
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
    if (mDeviceReady) {
        LogPicaProgramCounters("shutdown");
        mDevice.WaitIdle();
        ShutdownUi();
        mVertexStages.Clear();
        mFragmentStages.Clear();
        mLastProgramCache.Valid = false;
        for (auto& slot : mProgramL1) {
            slot.Valid = false;
        }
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
        mResources.Shutdown();
        mResourcesFrame = ~0ULL;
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
        {
            const auto remaster = PicaAbCycle::CurrentRemasterSwitches(mGrade, mBloom, mAo);
            const bool depthSampling =
                remaster.Grade &&
                ((remaster.Ao && (mPostTuning.Ao > 0.0F || mPostTuning.AoShine > 0.0F)) ||
                 (mPostTuning.CasFarFade > 0.0F && mPostTuning.SharpenStrength > 0.0F &&
                  mPostTuning.AoDepthMode <= 1U));
            const uint8_t activeMsaaMode = Deko3d::EffectiveDeko3dMsaaMode(
                mMsaaConfigMode, Deko3d::DefaultDeko3dMsaaMode(),
                Deko3d::LiveDeko3dMsaaModeOverride());
            (void)mTargets.SetMsaaSamples(
                Deko3d::ResolveDeko3dMsaaSamples(activeMsaaMode, docked, depthSampling));
        }
        mResources.SetDocked(docked);
        mAllowMissingSourceAfterReset = true;
        mLastDirectPrimaryScanout = {};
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
        mFrameFxaaActive = mFxaa != PicaAbCycle::Toggled(PicaAbCycle::kFxaa);
        {
            // Remaster look, soft bloom and depth AO: the boot values turned by
            // the settings menu's live rows (or a comparison-cycle variant).
            const auto remaster = PicaAbCycle::CurrentRemasterSwitches(mGrade, mBloom, mAo);
            mFrameGradeActive = remaster.Grade;
            mFrameBloomActive = remaster.Bloom;
            mFrameAoActive = remaster.Ao;
        }
        mFrameAlphaZeroDropActive = mAlphaZeroDrop != PicaAbCycle::Toggled(PicaAbCycle::kAlphaZero);
        mFrameEffectiveEarlySubmitDraws =
            Deko3d::EffectiveEarlySubmitDraws(mEarlySubmitDraws, PicaAbCycle::Toggled(PicaAbCycle::kEarlySubmit));
        mResources.BeginFrame(mResourcesFrame);
        mTargets.BeginFrame(mResourcesFrame);
        const uint8_t activeMsaaMode = Deko3d::EffectiveDeko3dMsaaMode(
            mMsaaConfigMode, Deko3d::DefaultDeko3dMsaaMode(),
            Deko3d::LiveDeko3dMsaaModeOverride());
        (void)mTargets.SetMsaaSamples(
            Deko3d::ResolveDeko3dMsaaSamples(activeMsaaMode, mLastDocked, FrameDepthSamplingNeeded()));
        mShaders.NotifyHostFrame(mResourcesFrame);
        if (!mResources.ToppedUpWarmSlabThisFrame()) {
            const bool wantPost =
                (mFrameFxaaActive && mTargets.MsaaSamples() <= 1U) ||
                (mFrameGradeActive && mScanoutPostFragment != nullptr) ||
                (mTargets.MsaaSamples() > 1U && mPostTuning.EdgeAa > 0.0F && mScanoutPostFragment != nullptr);
            const bool wantBloom = mFrameGradeActive && mFrameBloomActive && mScanoutPostFragment != nullptr;
            const bool wantAo = mFrameGradeActive && mFrameAoActive && mPostTuning.Ao > 0.0F &&
                                mScanoutPostFragment != nullptr && mScanoutAoFragment != nullptr;
            mTargets.PrewarmOnePostImage(wantPost, wantBloom, wantAo);
        }
        // The 3D-only post pass (FXAA / remaster grade) is armed per target by
        // its first 3D draw and spent by its first HUD draw. A colour clear or
        // fill used to be the only reset, so titles that never clear their
        // top-screen colour target (titles that cover it with full-screen
        // background layers every frame) got the pass on their first frame
        // only. Re-arm every target at the start of each frame (a no-op for
        // titles that clear their colour target each frame).
        mTargets.ForEach([](const Deko3d::PicaColorTargetKey&, Deko3d::PicaTarget& target) {
            Deko3d::RearmPicaTargetPostPass(target);
        });
        CollectUiRetired();
        DrainCompletedPendingStages();
        // A new command list: nothing is known to be bound.
        mBoundTarget = nullptr;
        mBoundDepth = nullptr;
        mBoundTargetIsMsaa = false;
        mBoundDepthIsMsaa = false;
        mDrawState.Reset();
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
        mDrawState.ViewportValid = false;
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
        mResources.PublishPendingReplacementUploads();
        if (mDevice.FrameOpen()) {
            mTargets.ForEach([&](const Deko3d::PicaColorTargetKey&, Deko3d::PicaTarget& target) {
                if (target.MsaaColorDirty) [[unlikely]] {
                    ResolvePicaTargetMsaaIfDirty(target, false);
                }
            });
        }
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
        stats.OutOfMemoryEvents = res.StreamFailures + mTargets.Stats().Failures;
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
    const size_t pendingBefore = mPendingVertexStages.size() + mPendingFragmentStages.size();
    if (!mPendingVertexStages.empty()) {
        Deko3d::DrainPendingPicaStages(mVertexStages, mPendingVertexStages, takeCompiled);
    }
    if (!mPendingFragmentStages.empty()) {
        Deko3d::DrainPendingPicaStages(mFragmentStages, mPendingFragmentStages, takeCompiled);
    }
    if (mPendingVertexStages.size() + mPendingFragmentStages.size() != pendingBefore) {
        InvalidateProgramCaches();
        mDrawState.ShadersValid = false;
        mDrawState.FragmentUboValid = false;
        mDrawState.TexturesValid = false;
    }
}

Deko3d::PicaStageEntry<DkShader> GfxRenderingAPIDeko3d::ResolvePicaStage(
    Deko3d::ShaderStage stage, std::string_view canonical, Renderer3ds::PicaShaderSourceIdentity identity,
    bool block, uint64_t waitLimitNs, std::string_view fallbackCanonical, uint64_t stateKey, uint16_t dialectFlags,
    uint64_t prewarmedDkshKey, uint32_t prewarmedUsedBytes) {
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
    return Deko3d::ResolvePicaStageWithFallback(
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
                    return {prewarmedShader, static_cast<size_t>(prewarmedUsedBytes)};
                }
                if (canonical.empty()) {
                    return {};
                }
            }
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
                                stage, stateKey, dialectFlags, cachedKey, cachedUsedBytes,
                                Deko3d::ComputeCanonicalShaderStageFlags(stage, canonical));
                        }
                        return {cachedShader, cachedUsedBytes};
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
            uint64_t fallbackKey = 0U;
            size_t fallbackUsedBytes = static_cast<size_t>(-1);
            if (!fallbackCanonical.empty() && stage == Deko3d::ShaderStage::Vertex) {
                const uint64_t primaryKey = Deko3d::ShaderTextKey(stage, translated);
                if (!mShaders.HasReadyKey(stage, primaryKey)) {
                    std::string translatedFallback;
                    std::string fallbackError;
                    if (Renderer3ds::TranslatePicaShaderToOpenGl43(fallbackCanonical, translatedFallback,
                                                                   &fallbackError)) {
                        const uint64_t candidateKey = Deko3d::ShaderTextKey(stage, translatedFallback);
                        if (mShaders.HasReadyKey(stage, candidateKey)) {
                            fallbackKey = candidateKey;
                            fallbackUsedBytes = PicaGlUniformTrim::VertexUsedBytes(translatedFallback);
                        }
                    }
                }
            }
            const auto& beforeStats = mShaders.Stats();
            const uint64_t compiledBefore = beforeStats.Compiled;
            const uint64_t failuresBefore = beforeStats.CompileFailures;
            bool pending = false;
            bool usedFallback = false;
            uint64_t key = 0;
            const DkShader* shader = fallbackKey != 0U
                                         ? mShaders.FindWithFallback(stage, translated, fallbackKey, block, &pending,
                                                                     &key, waitLimitNs, &usedFallback)
                                         : mShaders.Find(stage, translated, block, &pending, &key, waitLimitNs);
            const auto& afterStats = mShaders.Stats();
            if (pending || afterStats.Compiled != compiledBefore || afterStats.CompileFailures != failuresBefore) {
                gDeko3dShaderCompileEvents.fetch_add(1U, std::memory_order_relaxed);
            }
            const size_t usedBytes = stage == Deko3d::ShaderStage::Vertex
                                         ? PicaGlUniformTrim::VertexUsedBytes(translated)
                                         : PicaGlUniformTrim::FragmentUsedBytes(translated);
            if (key != 0U && ((shader != nullptr && !usedFallback) || pending)) {
                if (canonicalMetaHash != 0U && identity.Size <= UINT32_MAX) {
                    mShaders.RecordStageMeta(stage, canonicalMetaHash, static_cast<uint32_t>(identity.Size), key,
                                             usedBytes);
                }
                if (stateKey != 0U) {
                    mShaders.RecordShaderStateMap(
                        stage, stateKey, dialectFlags, key, usedBytes,
                        Deko3d::ComputeCanonicalShaderStageFlags(stage, canonical));
                }
            }
            if (pending) {
                pendingInfo = {key, usedBytes, usedFallback ? shader : nullptr,
                               usedFallback ? fallbackUsedBytes : static_cast<size_t>(-1)};
                return {usedFallback ? shader : nullptr, usedFallback ? fallbackUsedBytes : usedBytes, true};
            }
            return {shader, usedFallback ? fallbackUsedBytes : usedBytes};
        });
}

Deko3d::PicaStageEntry<DkShader> GfxRenderingAPIDeko3d::ResolvePicaVertexStage(const GfxNativePicaDrawView& draw) {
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

GfxRenderingAPIDeko3d::PicaProgram GfxRenderingAPIDeko3d::ResolvePicaProgram(const GfxNativePicaDrawView& draw,
                                                                             bool noColorShader) {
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
                                               uint64_t prewarmedDkshKey = 0U, uint32_t prewarmedUsedBytes = 0U) {
        const uint64_t waitNs = Deko3d::RemainingTransitionShaderWaitNs(mTransitionShaderWaitSpentNs);
        if (waitNs == 0U) {
            return ResolvePicaStage(stage, canonical, identity, false, Deko3d::kUnlimitedWaitNs, fallbackCanonical,
                                    stateKey, dialectFlags, prewarmedDkshKey, prewarmedUsedBytes);
        }
        const auto start = std::chrono::steady_clock::now();
        const auto entry = ResolvePicaStage(stage, canonical, identity, true, waitNs, fallbackCanonical, stateKey,
                                            dialectFlags, prewarmedDkshKey, prewarmedUsedBytes);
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
                                                    draw.PrewarmedFragmentUsedUniformBytes)
                        : ResolvePicaStage(Deko3d::ShaderStage::Fragment, draw.FragmentShaderSource,
                                           draw.FragmentShaderSourceIdentity, false, Deko3d::kUnlimitedWaitNs, {},
                                           draw.FragmentShaderKey, draw.FragmentShaderDialectFlags,
                                           draw.PrewarmedFragmentDkshKey, draw.PrewarmedFragmentUsedUniformBytes);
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
        // Depth-only copy (config/depth_prepass) or colour-mask-zero
        // stencil/depth pass without discard/gl_FragDepth: bind the empty
        // embedded fragment shader so Maxwell rasterises depth/stencil without
        // executing unused TEV/texture/lighting instructions.
        program.Fragment = program.Vertex != nullptr ? mDepthOnlyFragment : nullptr;
        program.FragmentUsedBytes = 0U;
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
    // During transitions, black-screen cuts, room loads, and frame 1 after a
    // 0-draw frame, wait synchronously (bounded per frame) for specialized
    // fragment stages so newly entered scenes render at full speed without
    // popping models in late. If the transition wait budget runs out or a miss
    // happens mid-gameplay, default "uber" mode draws immediately with the
    // precompiled parametric uber shader while the specialized stage compiles
    // asynchronously; opt-in "skip" mode checks non-blocking first so a pending
    // fragment does not waste vertex wait budget on a skipped draw.
    if (!mustComplete && !mShaders.CompileAlwaysBlocks()) {
        if (transitionShaderSync) {
            specialized = resolveWithTransitionWait(Deko3d::ShaderStage::Fragment, draw.FragmentShaderSource,
                                                    draw.FragmentShaderSourceIdentity, {}, draw.FragmentShaderKey,
                                                    draw.FragmentShaderDialectFlags, draw.PrewarmedFragmentDkshKey,
                                                    draw.PrewarmedFragmentUsedUniformBytes);
            specializedResolved = true;
            if (specialized.Pending && !mShaders.PendingUsesUber()) {
                blockVertex = false;
            }
        } else if (!mShaders.PendingUsesUber() && blockVertex) {
            specialized = ResolvePicaStage(Deko3d::ShaderStage::Fragment, draw.FragmentShaderSource,
                                           draw.FragmentShaderSourceIdentity, false, Deko3d::kUnlimitedWaitNs, {},
                                           draw.FragmentShaderKey, draw.FragmentShaderDialectFlags,
                                           draw.PrewarmedFragmentDkshKey, draw.PrewarmedFragmentUsedUniformBytes);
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
                                   draw.PrewarmedFragmentDkshKey, draw.PrewarmedFragmentUsedUniformBytes);
        }
        ++mCounters.PicaDrawsSkippedCompiling;
        gDeko3dShaderCompileEvents.fetch_add(1U, std::memory_order_relaxed);
        program.Pick = Deko3d::PickPicaProgram(false, false, false);
        mCounters.Programs.Count(program.Pick);
        return program;
    }
    program.Vertex = vertex.Shader;
    program.VertexUsedBytes = vertex.UsedUniformBytes;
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
                                           draw.PrewarmedFragmentUsedUniformBytes);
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
                "live=%llu MiB predecoded=%llu etc2=%llu replacements=%llu (%llu MiB) failures=%llu shadow_fallbacks=%llu "
                "unsupported_wraps=%llu luts=%llu samplers=%llu; streamed vertex=%llu index=%llu uniform=%llu KiB, "
                "uniform reuses=%llu, stream failures=%llu",
                when, static_cast<unsigned long long>(mCounters.PicaDrawsPrepared),
                static_cast<unsigned long long>(mCounters.PicaDrawsRejected),
                static_cast<unsigned long long>(resources.TexturesCreated),
                static_cast<unsigned long long>(resources.TexturesEvicted),
                static_cast<unsigned long long>(resources.TextureBytes >> 20),
                static_cast<unsigned long long>(resources.TexturesPredecoded),
                static_cast<unsigned long long>(resources.TexturesEtc2),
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
                "repeated=%llu direct=%llu rejected=%llu raw_copies=%llu derived=%llu scanouts=%llu msaa_resolves=%llu "
                "fills=%llu depth_fills_repeated=%llu alpha_zero_drop_draws=%llu depth_only_draws=%llu clears=%llu; "
                "targets=%llu (%llu MiB) live=%zu (%llu MiB, peak %llu MiB) displays=%llu failures=%llu; "
                "slabs image=%zu(s=%zu,l=%zu) geometry=%zu (%llu MiB) live_copies=%zu derived=%zu ret=%zu",
                when, static_cast<unsigned long long>(mCounters.PicaDrawsIssued),
                static_cast<unsigned long long>(mCounters.PicaDrawsSkipped),
                static_cast<unsigned long long>(mCounters.PicaShadowProducersSkipped),
                static_cast<unsigned long long>(mCounters.PicaNoEffectSkipped),
                static_cast<unsigned long long>(mCounters.PicaTransfers),
                static_cast<unsigned long long>(mCounters.PicaTransfersRepeated),
                static_cast<unsigned long long>(mCounters.PicaTransfersDirect),
                static_cast<unsigned long long>(mCounters.PicaTransfersRejected),
                static_cast<unsigned long long>(targets.RawCopiesCaptured),
                static_cast<unsigned long long>(targets.RawCopiesDerived),
                static_cast<unsigned long long>(mCounters.PicaScanouts),
                static_cast<unsigned long long>(targets.MsaaResolves),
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
                static_cast<unsigned long long>(targets.Failures), mResources.ImageSlabCount(),
                mResources.SmallImageSlabCount(), mResources.LargeImageSlabCount(),
                mResources.GeometrySlabCount(), static_cast<unsigned long long>(mResources.SlabBytes() >> 20),
                mTargets.LiveCopySurfaces(), mTargets.LiveDerivedCopies(), mTargets.RetiredBlocks());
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
