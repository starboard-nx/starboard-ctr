#include "ctr_single_screen.h"
#include "ctr_flat_rows_classifier.h"

#include "sm3dl_native_pica_draw_state.h"
#include "fast/backends/pica_ab_cycle.h"
#include "starboard_title_hooks.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <cstring>
#include <new>

namespace Sm3dlNativeGame {
bool CtrSingleScreenFarSamplingEnabled();
namespace {

constexpr uint16_t kViewportWidthRegister = 0x41U;
constexpr uint16_t kViewportHeightRegister = 0x43U;
constexpr uint16_t kOutputMapRegister = 0x50U;
constexpr uint16_t kColorBufferAddressRegister = 0x11DU;
// Consecutive frames without the predicted lower pass before the prediction
// is dropped, and the same guard in upper transfers for a stream that has no
// memory fills to hang the prediction on.
constexpr uint32_t kMissedLowerPassesBeforeReset = 3U;
constexpr uint32_t kUpperFramesBeforeReset = 3U;
// Frames between two debug reports (SM3DL_SINGLE_SCREEN_DEBUG_INTERVAL on
// the desktop).
const uint64_t kDebugReportInterval = [] {
    const char* value = std::getenv("SM3DL_SINGLE_SCREEN_DEBUG_INTERVAL");
    const long interval = value != nullptr ? std::atol(value) : 0L;
    return interval > 1L ? static_cast<uint64_t>(interval) : uint64_t{120};
}();

// PICA float24: 1 sign, 7 exponent (bias 63), 16 mantissa bits.
// Nonzero values map to exact normal IEEE-754 float32 exponents [64..191];
// signed zero maps to +0.0F, matching the ldexp formula bit-for-bit.
inline constexpr float Float24(uint32_t raw) noexcept {
    const uint32_t body = raw & 0x7FFFFFU;
    if (body == 0U) return 0.0F;
    const uint32_t sign = (raw & 0x800000U) << 8U;
    return std::bit_cast<float>(sign | ((body << 7U) + 0x20000000U));
}

constexpr uint32_t kRawHalfWidth120 = 0x45E000U;
constexpr uint32_t kRawLowerHalfHeight160 = 0x464000U;
constexpr uint32_t kRawUpperHalfHeight200 = 0x469000U;
static_assert(Float24(kRawHalfWidth120) == kCtrTargetHalfWidth);
static_assert(Float24(kRawLowerHalfHeight160) == kCtrLowerTargetHalfHeight);
static_assert(Float24(kRawUpperHalfHeight200) == kCtrUpperTargetHalfHeight);

uint32_t TransferHeight(uint32_t size) noexcept { return size >> 16U; }

// config/fade_capture (Switch) or SM3DL_FADE_CAPTURE (desktop): lower-
// screen fades that draw a copy of the frame show it over the upper picture
// (ctr_single_screen_layout.h, SetCtrSingleScreenFadeCapture), and raw copies
// of the composed target are withheld until the lower pass has drawn. On
// unless the file or variable starts with '0' (default since 2026-11-29
// night: the file select's rows fade with the logo instead of vanishing a
// picture before the fade; seen on deko3d for the file select fade, the
// map-to-level wipe and a walk across all eight world maps).
bool FadeCaptureConfigured() {
    static const bool configured = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("fade_capture").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_FADE_CAPTURE");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return configured;
}
} // namespace

namespace {
// config/title_parallax (Switch) or SM3DL_TITLE_PARALLAX (desktop):
// Default is Off (clean steady 2D camera, matching 2DS/Switch 3DS remasters
// and avoiding involuntary world motion on a flat screen).
// Opt-in values: "stick" / "peek" (right-stick diorama peek, 0.65x),
// "sway" / "gentle" (gentle 0.35x sway), or a positive number in (0, 1.5].
CtrTitleParallaxConfig TitleParallaxConfigured() {
#if defined(__SWITCH__)
    if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("title_parallax").c_str(), "rb")) {
        char text[32] = {};
        const size_t length = std::fread(text, 1U, sizeof(text) - 1U, file);
        std::fclose(file);
        return ParseCtrTitleParallaxConfig(std::string_view(text, length));
    }
    return {};
#else
    const char* value = std::getenv("SM3DL_TITLE_PARALLAX");
    return value != nullptr ? ParseCtrTitleParallaxConfig(value) : CtrTitleParallaxConfig{};
#endif
}

float UpperPanelScaleSetting(const char* switchName, const char* envName, float fallback) {
#if defined(__SWITCH__)
    (void)envName;
    if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath(switchName).c_str(), "rb")) {
        char text[32] = {};
        const size_t length = std::fread(text, 1U, sizeof(text) - 1U, file);
        std::fclose(file);
        return ParseCtrUpperPanelScale(std::string_view(text, length), fallback);
    }
    return std::clamp(fallback, 0.5F, 1.0F);
#else
    (void)switchName;
    const char* value = std::getenv(envName);
    return value != nullptr ? ParseCtrUpperPanelScale(value, fallback) : std::clamp(fallback, 0.5F, 1.0F);
#endif
}

CtrUpperPanelScaleConfig UpperPanelScaleConfigured() {
    const auto& hooks = StarboardCtr::GetTitleHooks();
    CtrUpperPanelScaleConfig cfg{};
    cfg.TitleLogo = UpperPanelScaleSetting("title_logo_scale", "SM3DL_TITLE_LOGO_SCALE",
                                           hooks.DefaultTitleLogoScale);
    cfg.Banner = UpperPanelScaleSetting("banner_scale", "SM3DL_BANNER_SCALE", 1.0F);
    cfg.IntroCounter = UpperPanelScaleSetting("intro_counter_scale", "SM3DL_INTRO_COUNTER_SCALE",
                                              hooks.DefaultIntroCounterScale);
    return cfg;
}

// A 3D draw: c86-c89 hold a perspective projection (its w row has x, y or z).
bool HasPerspectiveCamera(const std::array<std::array<float, 4>, 96>& floats) {
    const auto& row = floats[89];
    return row[0] != 0.0F || row[1] != 0.0F || row[2] != 0.0F;
}

// Exact LayoutCamera proj (c86..c89) + view (c90..c92) constants used by
// SM3DL's nw::eft 2D HUD effects (e.g. 2DCoinGet). Stereo-invariant: only
// c87[2] and c90[3] shift with the 3D slider.
bool IsSm3dlLayoutEffectCamera(const std::array<std::array<float, 4>, 96>& u) noexcept {
    const auto& c86 = u[86];
    const auto& c87 = u[87];
    const auto& c88 = u[88];
    const auto& c89 = u[89];
    const auto& c90 = u[90];
    const auto& c91 = u[91];
    const auto& c92 = u[92];
    return std::fabs(c86[0]) < 0.01F &&
           std::fabs(c86[1] - 2.4142136F) < 0.02F &&
           std::fabs(c86[2]) < 0.01F &&
           std::fabs(c86[3]) < 0.01F &&
           std::fabs(c87[0] + 1.4485281F) < 0.02F &&
           std::fabs(c87[1]) < 0.01F &&
           std::fabs(c87[2]) < 0.25F &&
           std::fabs(c87[3]) < 0.01F &&
           std::fabs(c88[0]) < 0.01F &&
           std::fabs(c88[1]) < 0.01F &&
           std::fabs(c88[2] - 2.4485281F) < 0.05F &&
           std::fabs(c88[3] - 564.4996F) < 2.0F &&
           std::fabs(c89[0]) < 0.01F &&
           std::fabs(c89[1]) < 0.01F &&
           std::fabs(c89[2] + 1.0F) < 0.01F &&
           std::fabs(c89[3]) < 0.01F &&
           std::fabs(c90[0] - 1.0F) < 0.01F &&
           std::fabs(c90[1]) < 0.01F &&
           std::fabs(c90[2]) < 0.01F &&
           std::fabs(c90[3]) < 32.0F &&
           std::fabs(c91[0]) < 0.01F &&
           std::fabs(c91[1] - 1.0F) < 0.01F &&
           std::fabs(c91[2]) < 0.01F &&
           std::fabs(c91[3]) < 0.01F &&
           std::fabs(c92[0]) < 0.01F &&
           std::fabs(c92[1]) < 0.01F &&
           std::fabs(c92[2] - 1.0F) < 0.01F &&
           std::fabs(c92[3] + 289.70563F) < 1.0F;
}
} // namespace

CtrTitleParallaxConfig ParseCtrTitleParallaxConfig(std::string_view text) noexcept {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' || text.front() == '\n')) {
        text.remove_prefix(1U);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' || text.back() == '\n')) {
        text.remove_suffix(1U);
    }
    if (text.empty()) return {};
    std::string lower;
    lower.reserve(text.size());
    for (char c : text) {
        lower.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    if (lower == "0" || lower == "off" || lower == "none" || lower == "false") {
        return {};
    }
    if (lower == "stick" || lower == "peek" || lower == "rstick" || lower == "manual") {
        return {CtrTitleParallaxMode::RightStick, 0.65F};
    }
    if (lower == "sway" || lower == "gentle") {
        return {CtrTitleParallaxMode::Sway, 0.35F};
    }
    char* end = nullptr;
    const float parsed = std::strtof(lower.c_str(), &end);
    if (end != lower.c_str() && parsed > 0.0F) {
        return {CtrTitleParallaxMode::Sway, std::clamp(parsed, 0.0F, 1.5F)};
    }
    return {};
}

void CtrSingleScreenComposer::SetTitleParallaxStickX(float normalizedX) noexcept {
    constexpr float kDeadzone = 0.12F;
    const float clamped = std::clamp(normalizedX, -1.0F, 1.0F);
    float mapped = 0.0F;
    if (std::fabs(clamped) > kDeadzone) {
        const float mag = (std::fabs(clamped) - kDeadzone) / (1.0F - kDeadzone);
        mapped = clamped < 0.0F ? -mag : mag;
    }
    mTitleParallaxStickTarget.store(mapped, std::memory_order_relaxed);
}

void CtrSingleScreenComposer::SetTitleParallaxConfig(CtrTitleParallaxConfig cfg) noexcept {
    mTitleParallaxMode = cfg.Mode;
    mTitleParallax = cfg.Mode == CtrTitleParallaxMode::Off ? 0.0F : std::clamp(cfg.Amplitude, 0.0F, 1.5F);
    mTitleParallaxStickSmoothed = 0.0F;
    mTitleParallaxFrameWeight = 0.5F;
    mTitleParallaxFrameWeightLatched = false;
    if (!TitleParallaxEnabled()) {
        mStereoOffset.reset();
    }
}

float CtrSingleScreenComposer::ComputeTitleParallaxWeight(double seconds) const noexcept {
    if (mTitleParallaxMode == CtrTitleParallaxMode::RightStick) {
        return 0.5F + mTitleParallax * mTitleParallaxStickSmoothed;
    }
    if (mTitleParallaxMode == CtrTitleParallaxMode::Sway) {
        constexpr double kPeriod = 8.0;
        return 0.5F + mTitleParallax * static_cast<float>(std::sin(seconds * 6.283185307179586 / kPeriod));
    }
    return 0.5F;
}

void CtrSingleScreenComposer::CaptureStereoCamera(const std::array<std::array<float, 4>, 96>& floats,
                                                  const std::array<uint32_t, 0x300>& registers) {
    if (!TitleParallaxActive() || ClassifyPass(registers) != DrawPass::Upper || !HasPerspectiveCamera(floats)) return;
    auto& target = RightEyePassActive() ? mRightCamera : mLeftCamera;
    if (target.has_value()) return;
    CameraRows rows{};
    for (size_t row = 0; row < rows.size(); ++row) rows[row] = floats[86U + row];
    target = rows;
}

CtrSingleScreenComposer::CtrSingleScreenComposer(Sm3dlNativePicaSubmissionQueue& queue,
                                                 const Sm3dlPicaPhysicalMemoryView& memory)
    : mQueue(queue), mMemory(memory) {
    mFlatRows = CtrFlatRowsDetail::FlatRowsConfigured();
    SetTitleParallaxConfig(TitleParallaxConfigured());
    SetUpperPanelScaleConfig(UpperPanelScaleConfigured());
    SetCtrSingleScreenFadeCapture(FadeCaptureConfigured());
}

CtrSingleScreenComposer::DrawPass CtrSingleScreenComposer::ClassifyPass(
    const std::array<uint32_t, 0x300>& registers) noexcept {
    if ((registers[kViewportWidthRegister] & 0xFFFFFFU) != kRawHalfWidth120) return DrawPass::Other;
    const uint32_t rawHeight = registers[kViewportHeightRegister] & 0xFFFFFFU;
    if (rawHeight == kRawUpperHalfHeight200) return DrawPass::Upper;
    if (rawHeight == kRawLowerHalfHeight160) return DrawPass::Lower;
    return DrawPass::Other;
}

bool CtrSingleScreenComposer::TargetsComposedBuffer(const std::array<uint32_t, 0x300>& registers) const noexcept {
    return mComposedTarget.has_value() &&
           (registers[kColorBufferAddressRegister] & 0x0FFFFFFFU) * 8U == *mComposedTarget;
}

bool CtrSingleScreenComposer::LowerPassComesNext() const noexcept {
    return mUpperTransfersPerFrame != 0U && mUpperTransfers == mUpperTransfersPerFrame;
}

bool CtrSingleScreenComposer::RightEyePassActive() const noexcept {
    return mDropRightEye && mUpperTransfersPerFrame == 2U && mUpperTransfers == 1U;
}

bool CtrSingleScreenComposer::ShouldDropDrawEarly(
    const std::array<uint32_t, 0x300>& registers) noexcept {
    if (mHeldFill != HeldFill::None || mLowerPassMispredicted || !RightEyePassActive()) {
        return false;
    }
    if (TitleParallaxActive() && !mRightCamera.has_value()) {
        return false;
    }
    if (ClassifyPass(registers) != DrawPass::Upper) {
        return false;
    }
    mDroppedDrawsThisPass = true;
    ++mStats.DroppedRightEyeDraws;
    return true;
}

bool CtrSingleScreenComposer::SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite& write,
                                                          std::string* error) {
    return mQueue.SubmitHardwareRegisterWrite(write, error);
}

bool CtrSingleScreenComposer::SubmitInterruptAfterGpuWork(Sm3dlPicaInterruptId interrupt,
                                                          std::string* error) {
    return mQueue.SubmitInterruptAfterGpuWork(interrupt, error);
}

bool CtrSingleScreenComposer::IsKnownLeftEyeOutput(uint32_t guestAddress) const noexcept {
    for (size_t index = 0; index < mLeftEyeOutputCount; ++index) {
        if (mLeftEyeOutputs[index] == guestAddress) return true;
    }
    return false;
}

void CtrSingleScreenComposer::StartFrameAfterMissedLowerPass() {
    // A new frame began without a lower pass ending the last one.
    mFrameWillNotCompose = false;
    mUpperTransfers = 0U;
    mFirstUpperTransfer.reset();
    mComposedTarget.reset();
    mComposingLowerPass = false;
    mUpper2dLayoutSeenThisFrame = false;
    mPrevUpperIris = mUpperIris;
    mUpperIris = {};
    mPrevUpperPhotoFrameActive = mUpperPhotoFrameSeenThisFrame;
    mUpperPhotoFrameSeenThisFrame = false;
    mUpperBookWipeSeenThisFrame = false;
    mTitleCenteredLogoThisFrame = false;
    mTitleLogoBlendLatchedThisFrame = false;
    mTitleLogoBlendThisFrame = 0.0F;
    mUpperWhiteFadeApplied = mUpperWhiteFadeMeasured;
    mPublishedUpperFadeAlpha.store(mUpperWhiteFadeApplied, std::memory_order_relaxed);
    mUpperWhiteFadeMeasured = 0.0F;
    ClearLowerElements();
    mPlaced.clear();
    if (++mConsecutiveMissedLowerPasses >= kMissedLowerPassesBeforeReset) ResetPrediction();
    mUpperPhotoIrisRolledOnUpperTransfer = true;
}

bool CtrSingleScreenComposer::FlushWithheldRawCopies(std::string* error) {
    if (mWithheldRawCopies.empty()) return true;
    const auto copies = std::move(mWithheldRawCopies);
    mWithheldRawCopies.clear();
    for (const auto& copy : copies) {
        mQueue.SetNextDisplayTransferSilent();
        if (!mQueue.SubmitDisplayTransfer(copy, nullptr, error, nullptr)) return false;
    }
    return true;
}

bool CtrSingleScreenComposer::SamplesWithheldRawCopy(const std::array<uint32_t, 0x300>& registers) const noexcept {
    if (mWithheldRawCopies.empty()) return false;
    static constexpr std::array<uint16_t, 3> kTextureAddressRegisters{0x085U, 0x095U, 0x09DU};
    const uint32_t enabledMask = registers[0x080U];
    for (size_t slot = 0; slot < 3U; ++slot) {
        if ((enabledMask & (1U << slot)) == 0U) continue;
        const uint32_t texPhys = (registers[kTextureAddressRegisters[slot]] & 0x0FFFFFFFU) * 8U;
        for (const auto& copy : mWithheldRawCopies) {
            const auto outPhys = mMemory.TranslateGuest(copy.OutputAddress, 1U);
            if (outPhys.has_value() && texPhys >= *outPhys && texPhys - *outPhys < copy.TextureCopyBytes) {
                return true;
            }
        }
    }
    return false;
}

// The frame is not going to be composed after all, and nothing has drawn into
// the target since its first upper pass: the withheld transfer still copies
// that pass's image. Queued after the last draw submitted, before the clear
// that the caller puts back next.
void CtrSingleScreenComposer::ReleaseWithheldUpperTransfer() {
    (void)FlushWithheldRawCopies(nullptr);
    if (!mWithheldLeftEye.has_value()) return;
    const auto transfer = *mWithheldLeftEye;
    mWithheldLeftEye.reset();
    // The guest already had its answer, and its interrupt, when the transfer
    // was withheld.
    mQueue.SetNextDisplayTransferSilent();
    (void)mQueue.SubmitDisplayTransfer(transfer, nullptr, nullptr, nullptr);
    ++mStats.ReleasedUpperTransfers;
    mFrameWillNotCompose = true;
}

// Too late to release: other draws went into the target since.
void CtrSingleScreenComposer::DropWithheldUpperTransfer() {
    mWithheldRawCopies.clear();
    if (!mWithheldLeftEye.has_value()) return;
    mWithheldLeftEye.reset();
    ++mStats.LostUpperImages;
}

void CtrSingleScreenComposer::ResetPrediction() {
    if (mHeldFill != HeldFill::None) {
        ReleaseWithheldUpperTransfer();
        mQueue.RestoreHeldColorFill();
        mHeldFill = HeldFill::None;
    }
    mUpperTransfersPerFrame = 0U;
    mUpperTransfers = 0U;
    mFirstUpperTransfer.reset();
    mComposedTarget.reset();
    mComposingLowerPass = false;
    mLowerPassMispredicted = false;
    mDroppedDrawsThisPass = false;
    mConsecutiveMissedLowerPasses = 0U;
    mLastLowerPassComposable = false;
    mClearSinceUpperTransfer = false;
    mFrameWillNotCompose = false;
    DropWithheldUpperTransfer();
    ClearLowerElements();
    mPlaced.clear();
    {
        std::lock_guard guard(mPlacedMutex);
        mLastPlaced.clear();
    }
    mMapSettled.store(false, std::memory_order_relaxed);
    mMapRevealLayerMeasured = false;
    mMapRevealLayerApplied = false;
    mLowerFadeMeasured = 0.0F;
    mLowerFadeApplied = 0.0F;
    mLowerFadeMeasuredAtEnd = false;
    mLowerFadeAppliedAtEnd = false;
    mLowerFadeMeasuredWhite = false;
    mLowerFadeAppliedWhite = false;
    mUpperWhiteFadeMeasured = 0.0F;
    mUpperWhiteFadeApplied = 0.0F;
    mPublishedUpperFadeAlpha.store(0.0F, std::memory_order_relaxed);
    mCourseLivesMinLeftThisFrame = kCtrLowerScreenWidth;
    mCourseStarMedalsMinLeftThisFrame = kCtrLowerScreenWidth;
    mCourseStarMedalsMaxRightThisFrame = 0.0F;
    mCourseStarMedalsMinLeft = kCtrLowerScreenWidth;
    mCourseStarMedalsMaxRight = 0.0F;
    mMapWorldLabelMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapLivesMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapLivesMaxRightThisFrame = 0.0F;
    mPublishedLivesIconValid.store(mLivesIconThisFrame.Valid, std::memory_order_relaxed);
    if (mLivesIconThisFrame.Valid) {
        mPublishedLivesIconRightFrac.store(mLivesIconThisFrame.RightFrac, std::memory_order_relaxed);
        mPublishedLivesIconCenterYFrac.store(mLivesIconThisFrame.CenterYFrac, std::memory_order_relaxed);
        mPublishedLivesIconHeightFrac.store(mLivesIconThisFrame.HeightFrac, std::memory_order_relaxed);
    }
    mLivesIconThisFrame = {};
    mMapMedalTotalMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapMedalTotalMaxRightThisFrame = 0.0F;
    mMapMedalTotalMinTopThisFrame = kCtrUpperScreenHeight;
    mMapMedalTotalMaxBottomThisFrame = 0.0F;
    mMapBottomNoticeThisFrame = false;
    mMapTabsVisibleLastFrame = false;
    mMapUpperHudSeenThisFrame = false;
    mFileModeBannerMinTopThisFrame = kCtrUpperScreenHeight;
    mFileModeBannerMaxBottomThisFrame = 0.0F;
    mFileModeBannerCenterYValid = false;
    mCachedPauseScrimPacket.reset();
    mLastPauseScrimAlpha = 0.0F;
    mPauseScrimAlphaThisFrame = 0.0F;
    mPauseScrimHoldFrames = 0U;
    mPauseScrimOrigin = CtrSingleScreenScene::Unknown;
    mPauseScrimSubmittedThisFrame = false;
    mUpperRawCopySeenThisFrame = false;
    mScopeHudHideProgress = 0.0F;
    mScopeExitHoldFrames = 0U;
    mPublishedScopeHudProgress.store(0.0F, std::memory_order_relaxed);
    mUpperCurtain = {};
    mTitleCenteredLogoThisFrame = false;
    mTitleLogoBlendLatchedThisFrame = false;
    mTitleLogoBlendThisFrame = 0.0F;
    mUpper2dLayoutSeenThisFrame = false;
    mUpperModalWindowActive = false;
    mUpperModalWindowBounds = {};
    mStarMedalPulseActive.fill(false);
    mStarMedalPolledThisPass = false;
    ++mStats.Resets;
}

void CtrSingleScreenComposer::Reset() {
    mQueue.DiscardHeldColorFill();
    mHeldFill = HeldFill::None;

    mUpperTransfers = 0U;
    mUpperTransfersPerFrame = 0U;
    mFirstUpperTransfer.reset();
    mComposedTarget.reset();
    mComposingLowerPass = false;
    mLowerViewportCornerX = 0;
    mLowerViewportCornerY = 0;
    mLowerPassMispredicted = false;
    mDroppedDrawsThisPass = false;
    mWithheldLeftEye.reset();
    mWithheldRawCopies.clear();
    mClearSinceUpperTransfer = false;
    mLastLowerPassComposable = false;
    mFrameWillNotCompose = false;
    mConsecutiveMissedLowerPasses = 0U;
    mLeftEyeOutputs = {};
    mLeftEyeOutputCount = 0U;
    mNextLeftEyeOutput = 0U;
    mRawCopyOutputs = {};
    mRawCopyOutputNext = 0U;

    const CtrSingleScreenScene initialScene = mForcedScene.value_or(CtrSingleScreenScene::Unknown);
    mScene = initialScene;
    mUpperScene = initialScene;
    mStats.Scene = initialScene;
    mDropUpperDraw = false;
    mUpperFlatCandidate = false;
    mCutsceneBarsThisFrame = false;
    mLastUpperCutsceneBars = false;
    mCutsceneCameraZoomBlend = 1.0F;
    mScopeOverlayThisFrame = false;
    mScopeHudHideProgress = 0.0F;
    mScopeExitHoldFrames = 0U;
    mLastCutsceneBars.store(false, std::memory_order_relaxed);
    mLastScopeOverlay.store(false, std::memory_order_relaxed);
    mPublishedScopeHudProgress.store(0.0F, std::memory_order_relaxed);
    {
        std::lock_guard guard(mHudTagMutex);
        mPendingHudTags.clear();
    }
    mStagedHudViewportTag.reset();
    mSubmittedDrawOrdinal = 0U;
    mHudTagEpoch.fetch_add(1U, std::memory_order_release);
    mFileSelectFade = false;
    mResultTransitionFromCourse = false;
    mMapUpperHudTransition = false;
    mUpperIris = {};
    mPrevUpperIris = {};
    mUpperPhotoFrameSeenThisFrame = false;
    mPrevUpperPhotoFrameActive = false;
    mUpperPhotoIrisRolledOnUpperTransfer = false;
    mUpperBookWipeSeenThisFrame = false;
    mUpper2dLayoutSeenThisFrame = false;
    mUpperModalWindowActive = false;
    mUpperModalWindowBounds = {};
    mUpperCurtain = {};
    mTitleCenteredLogoThisFrame = false;
    mTitleLogoBlendLatchedThisFrame = false;
    mTitleLogoBlendThisFrame = 0.0F;
    mStarMedalPulseActive.fill(false);
    mStarMedalPulseStart = {};
    mStarMedalPolledThisPass = false;
    {
        const auto repeatFn = StarboardCtr::GetTitleHooks().Cheats.RepeatStarMedalEvent;
        mLastStarMedalEvent = repeatFn != nullptr ? repeatFn() : 0U;
    }
    mSuppressFileSelectCursor.store(false, std::memory_order_relaxed);
    mUpperPlaced.clear();

    mCourseLivesMinLeftThisFrame = kCtrLowerScreenWidth;
    mCourseLivesAnchorX = 220.0F;
    mCourseStarMedalsMinLeftThisFrame = kCtrLowerScreenWidth;
    mCourseStarMedalsMaxRightThisFrame = 0.0F;
    mCourseStarMedalsMinLeft = kCtrLowerScreenWidth;
    mCourseStarMedalsMaxRight = 0.0F;
    mMapWorldLabelMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapWorldLabelAnchorX = 11.0F;
    mMapLivesMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapLivesMaxRightThisFrame = 0.0F;
    mPublishedLivesIconValid.store(mLivesIconThisFrame.Valid, std::memory_order_relaxed);
    if (mLivesIconThisFrame.Valid) {
        mPublishedLivesIconRightFrac.store(mLivesIconThisFrame.RightFrac, std::memory_order_relaxed);
        mPublishedLivesIconCenterYFrac.store(mLivesIconThisFrame.CenterYFrac, std::memory_order_relaxed);
        mPublishedLivesIconHeightFrac.store(mLivesIconThisFrame.HeightFrac, std::memory_order_relaxed);
    }
    mLivesIconThisFrame = {};
    mMapLivesMinLeft = 340.0F;
    mMapLivesMaxRight = 394.6F;
    mMapMedalTotalMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapMedalTotalMaxRightThisFrame = 0.0F;
    mMapMedalTotalMinLeft = 179.8F;
    mMapMedalTotalMaxRight = 222.2F;
    mMapMedalTotalMinTopThisFrame = kCtrUpperScreenHeight;
    mMapMedalTotalMaxBottomThisFrame = 0.0F;
    mMapMedalTotalMinTop = 220.6F;
    mMapMedalTotalMaxBottom = 240.2F;
    mMapBottomNoticeThisFrame = false;
    mMapTabsVisibleLastFrame = false;
    mMapUpperHudSeenThisFrame = false;
    mMapUpperHudEverSeen = false;
    mFileModeBannerMinTopThisFrame = kCtrUpperScreenHeight;
    mFileModeBannerMaxBottomThisFrame = 0.0F;
    mFileModeBannerCenterY = 36.0F;
    mFileModeBannerCenterYValid = false;

    mCachedPauseScrimPacket.reset();
    mCachedPauseScrimState = {};
    mLastPauseScrimAlpha = 0.0F;
    mPauseScrimAlphaThisFrame = 0.0F;
    mPauseScrimHoldFrames = 0U;
    mPauseScrimOrigin = CtrSingleScreenScene::Unknown;
    mPauseScrimSubmittedThisFrame = false;
    mUpperRawCopySeenThisFrame = false;

    ClearLowerElements();
    mLowerFadeMeasured = 0.0F;
    mLowerFadeApplied = 0.0F;
    mLowerFadeScene = CtrSingleScreenScene::Unknown;
    mLowerFadeMeasuredIndex = 0U;
    mLowerFadeAppliedIndex = 0U;
    mLowerFadeMeasuredAtEnd = false;
    mLowerFadeAppliedAtEnd = false;
    mLowerFadeMeasuredWhite = false;
    mLowerFadeAppliedWhite = false;
    mUpperWhiteFadeMeasured = 0.0F;
    mUpperWhiteFadeApplied = 0.0F;
    mPublishedUpperFadeAlpha.store(0.0F, std::memory_order_relaxed);
    mPieceThisFrame = false;
    mLastLowerFadedOut.store(false, std::memory_order_relaxed);
    mHintStrength.store(1.0F, std::memory_order_relaxed);
    mLastPiecesPlaced.store(false, std::memory_order_relaxed);

    mSelectedWorldTab.store(-1, std::memory_order_relaxed);
    mPublishedFileSelectHighlightedSlot.store(-1, std::memory_order_relaxed);
    mUnlockedWorldTabMask.store(0U, std::memory_order_relaxed);
    mMapTabPreview.store(-1, std::memory_order_relaxed);
    mCharacterButtonShown.store(false, std::memory_order_relaxed);
    mMapFadeHints.store(false, std::memory_order_relaxed);
    mMapSettled.store(false, std::memory_order_relaxed);
    mMapFadePatches.clear();
    mMapFadeArmed = false;
    mMapFadeThisFrame = false;
    mMapFadeOtherPiece = false;
    mMapCurtainWipeThisFrame = false;
    mMapFadePatchesUncoveredThisFrame = false;
    mMapFadeAlpha = 0.0F;
    mMapFadeIdentityEpoch = 0U;
    mMapRevealLayerMeasured = false;
    mMapRevealLayerApplied = false;
    mMapFrames = 0U;

    mTitleParallaxStickSmoothed = 0.0F;
    mTitleParallaxFrameWeight = 0.5F;
    mTitleParallaxFrameWeightLatched = false;
    mLeftCamera.reset();
    mRightCamera.reset();
    mStereoOffset.reset();

    mPlaced.clear();
    {
        std::lock_guard guard(mPlacedMutex);
        mLastPlaced.clear();
        mLastPlacedScene = initialScene;
        mLastPlacedHudScale = HudScale();
        mPublishedUpperCurtain = {};
        mPublishedUpperCurtainActive.store(false, std::memory_order_relaxed);
        mPublishedUpperIris = {};
        mPublishedScene.store(initialScene, std::memory_order_release);
    }

    mScratchDecodedCacheValid = false;
    mScratchDecodedValid = false;
    mMeasureGatheredValid = false;
    mLastMeasureHitSlot = MemoBucketIndex<kMeasureMemoEntries>::kEmpty;
    mLastMeasureHitState = nullptr;
}

void CtrSingleScreenComposer::ResetForStateLoad() {
    const CtrSingleScreenScene prevScene = mScene;
    const uint32_t prevUpperTransfersPerFrame = mUpperTransfersPerFrame;
    const bool prevLastLowerComposable = mLastLowerPassComposable;
    Reset();
    mUpperTransfersPerFrame = prevUpperTransfersPerFrame;
    mLastLowerPassComposable = prevLastLowerComposable;
    if (!mForcedScene.has_value() &&
        (prevScene == CtrSingleScreenScene::Course ||
         prevScene == CtrSingleScreenScene::Map)) {
        mScene = prevScene;
        mUpperScene = prevScene;
        mStats.Scene = prevScene;
        mPublishedScene.store(prevScene, std::memory_order_release);
    }
}

// Decides what happens to a draw, and settles the held colour clear when this
// is the first draw into the composed target since it was held.
CtrSingleScreenComposer::DrawAction CtrSingleScreenComposer::ReceiveDraw(
    const std::array<uint32_t, 0x300>& registers, DrawPass pass) {
    const bool composedTarget = TargetsComposedBuffer(registers);
    if (mHeldFill != HeldFill::None && composedTarget) {
        const HeldFill held = mHeldFill;
        mHeldFill = HeldFill::None;
        if (pass == DrawPass::Lower) {
            // The lower pass (also when the right eye was expected: the frame
            // has one upper pass now). It draws over the upper image.
            mQueue.DiscardHeldColorFill();
            mComposingLowerPass = true;
        } else if (held == HeldFill::RightEye) {
            // The right eye: its draws are dropped, the left image stays.
            mQueue.DiscardHeldColorFill();
        } else {
            // An upper pass where the lower one was expected: it is cleared
            // and drawn as the title sent it. Its transfer shows whether it
            // starts a new frame (SubmitDisplayTransfer).
            ReleaseWithheldUpperTransfer();
            mQueue.RestoreHeldColorFill();
            mLowerPassMispredicted = true;
        }
    }
    if (pass == DrawPass::Upper && !mLowerPassMispredicted && RightEyePassActive()) {
        mDroppedDrawsThisPass = true;
        return DrawAction::Drop;
    }
    if (pass == DrawPass::Lower && composedTarget) return DrawAction::Compose;
    if (pass == DrawPass::Upper && composedTarget && mComposingLowerPass) {
#if !defined(__SWITCH__)
        // Desktop picture gates: SM3DL_UPPER_SIZED_LOWER=forward draws such
        // a draw where the game put it (the behaviour before 2026-11-29).
        static const bool forward = [] {
            const char* value = std::getenv("SM3DL_UPPER_SIZED_LOWER");
            return value != nullptr && std::string_view(value) == "forward";
        }();
        if (forward) return DrawAction::Forward;
#endif
        return DrawAction::ComposeUpperSized;
    }
    return DrawAction::Forward;
}

#if !defined(__SWITCH__)
namespace {
// Desktop diagnostics: SM3DL_STEREO_DEBUG=1 prints the camera rows
// (c86-c92) of the first 3D draw of each upper pass, left eye and dropped
// right eye, for 40 frames.
void DebugStereoRows(const std::array<std::array<float, 4>, 96>& f, bool rightEye) {
    static const bool on = std::getenv("SM3DL_STEREO_DEBUG") != nullptr;
    static int printed = 0;
    static bool leftDone = false;
    static bool rightDone = false;
    if (!on || printed >= 80) return;
    bool& done = rightEye ? rightDone : leftDone;
    if (done) return;
    // A 3D draw: c86-c89 hold a perspective projection (w row non-zero in x, y or z).
    if (f[89][0] == 0.0F && f[89][1] == 0.0F && f[89][2] == 0.0F) return;
    done = true;
    std::fprintf(stderr, "SM3DL_STEREO %s c86=(%.3f %.3f %.3f %.3f) c87=(%.3f %.3f %.3f %.3f) c90=(%.3f %.3f %.3f %.3f) c91w=%.3f c92w=%.3f\n",
                 rightEye ? "right" : "left", f[86][0], f[86][1], f[86][2], f[86][3], f[87][0], f[87][1], f[87][2],
                 f[87][3], f[90][0], f[90][1], f[90][2], f[90][3], f[91][3], f[92][3]);
    ++printed;
    if (leftDone && rightDone) leftDone = rightDone = false;
}
} // namespace
#endif

bool CtrSingleScreenComposer::EnsureScratchDecoded(const DrawView& draw) {
    if (mScratchDecodedValid) return true;
    if (draw.PagedRegisters != nullptr) {
        const uint64_t slabId = draw.PagedRegisters->ImmutableSlabId();
        if (slabId != 0U) {
            const uint64_t slabBase = slabId << 16U;
            const auto pageId = [&](size_t page) noexcept -> uint64_t {
                const uint16_t slot = draw.PagedRegisters->PageSlot(page);
                return slot == 0U ? 0U : (slabBase | uint64_t{slot});
            };
            const uint64_t p2 = pageId(2U);
            const uint64_t p3 = pageId(3U);
            const uint64_t p4 = pageId(4U);
            const uint64_t p8 = pageId(8U);
            const uint64_t p16 = pageId(16U);
            const uint64_t p17 = pageId(17U);
            const uint64_t p18 = pageId(18U);
            const uint64_t p21 = pageId(21U);
            uint8_t dirtyGroups = 0U;
            if (!mScratchDecodedCacheValid) {
                dirtyGroups = Sm3dlPicaDrawStateDirtyGroup::kAll;
            } else {
                const auto& prev = mScratchDecodedPageIds;
                if (((p2 ^ prev[0]) | (p3 ^ prev[1])) != 0U) {
                    dirtyGroups |=
                        Sm3dlPicaDrawStateDirtyGroup::kViewportScissor;
                }
                if (p4 != prev[2]) {
                    dirtyGroups |= Sm3dlPicaDrawStateDirtyGroup::kTextures;
                }
                if (p8 != prev[3]) {
                    dirtyGroups |=
                        Sm3dlPicaDrawStateDirtyGroup::kFramebufferOutput;
                }
                if (p16 != prev[4]) {
                    dirtyGroups |= Sm3dlPicaDrawStateDirtyGroup::kVertexInput;
                } else if (p17 != prev[5]) {
                    dirtyGroups |= Sm3dlPicaDrawStateDirtyGroup::kVertexPage17;
                }
                if (p18 != prev[6]) {
                    dirtyGroups |= Sm3dlPicaDrawStateDirtyGroup::kTopology;
                }
                if (p21 != prev[7]) {
                    dirtyGroups |=
                        Sm3dlPicaDrawStateDirtyGroup::kShaderInterface;
                }
            }
            if (dirtyGroups == 0U) {
                mScratchDecodedState.VertexInput.Indexed = draw.Indexed;
                mScratchDecodedValid = true;
                return true;
            }
            if (!DecodeSm3dlPicaDrawStatePartial(draw.Registers, draw.Indexed,
                                                 dirtyGroups,
                                                 mScratchDecodedState,
                                                 nullptr)) {
                mScratchDecodedCacheValid = false;
                mScratchDecodedValid = false;
                return false;
            }
            mScratchDecodedPageIds = {p2, p3, p4, p8, p16, p17, p18, p21};
            mScratchDecodedCacheValid = true;
            mScratchDecodedValid = true;
            return true;
        }
    }
    mScratchDecodedCacheValid = false;
    mScratchDecodedValid =
        DecodeSm3dlPicaDrawState(draw.Registers, draw.Indexed, mScratchDecodedState, nullptr);
    return mScratchDecodedValid;
}

float CtrSingleScreenComposer::EffectiveScopeHudHideProgress() const noexcept {
    if (mScene != CtrSingleScreenScene::Course) return 0.0F;
    if (mScopeOverlayThisFrame) {
        return std::min(1.0F, mScopeHudHideProgress + kScopeHudEnterStep);
    }
    if (mScopeHudHideProgress >= 0.99F && mScopeExitHoldFrames > 0U) {
        return mScopeHudHideProgress;
    }
    return std::max(0.0F, mScopeHudHideProgress - kScopeHudExitStep);
}

float CtrSingleScreenComposer::UpperScopeHudHideProgress() const noexcept {
    if (mScene != CtrSingleScreenScene::Course || mUpperScene != CtrSingleScreenScene::Course) {
        return 0.0F;
    }
    if (mScopeOverlayThisFrame) {
        return std::min(1.0F, mScopeHudHideProgress + kScopeHudEnterStep);
    }
    if (mScopeHudHideProgress >= 0.99F && mScopeExitHoldFrames > 0U) {
        return mScopeHudHideProgress;
    }
    if (mLastScopeOverlay.load(std::memory_order_relaxed) && mScopeHudHideProgress > 0.001F) {
        return std::min(1.0F, mScopeHudHideProgress + kScopeHudEnterStep);
    }
    return std::max(0.0F, mScopeHudHideProgress - kScopeHudExitStep);
}

void CtrSingleScreenComposer::TakeHudViewportTags(std::deque<CtrHudViewportTag>& out) {
    std::lock_guard guard(mHudTagMutex);
    while (!mPendingHudTags.empty()) {
        out.push_back(mPendingHudTags.front());
        mPendingHudTags.pop_front();
    }
}

void CtrSingleScreenComposer::StageHudViewportTag(const Sm3dlPicaViewportState& expectedViewport,
                                                  const CtrHudViewportLinear& linear) noexcept {
    if (!linear.Active) return;
    CtrHudViewportTag tag{};
    tag.ExpectedViewport = expectedViewport;
    tag.Linear = linear;
    mStagedHudViewportTag = tag;
}

template <typename RawSubmitFn>
bool CtrSingleScreenComposer::ForwardDrawToQueue(RawSubmitFn&& rawSubmit, std::string* error) {
    bool pushedTag = false;
    const uint64_t ordinal = mSubmittedDrawOrdinal;
    if (mStagedHudViewportTag.has_value()) {
        std::lock_guard guard(mHudTagMutex);
        if (mPendingHudTags.size() >= 1024U) {
            mPendingHudTags.pop_front();
        }
        CtrHudViewportTag tag = *mStagedHudViewportTag;
        tag.Epoch = mHudTagEpoch.load(std::memory_order_relaxed);
        tag.DrawOrdinal = ordinal;
        mPendingHudTags.push_back(tag);
        pushedTag = true;
    }
    mStagedHudViewportTag.reset();
    if (!rawSubmit(error)) {
        if (pushedTag) {
            std::lock_guard guard(mHudTagMutex);
            if (!mPendingHudTags.empty() && mPendingHudTags.back().DrawOrdinal == ordinal) {
                mPendingHudTags.pop_back();
            }
        }
        return false;
    }
    ++mSubmittedDrawOrdinal;
    return true;
}

template <typename SubmitFn>
bool CtrSingleScreenComposer::SubmitDrawView(const DrawView& view, SubmitFn&& submit, std::string* error) {
    mStagedHudViewportTag.reset();
    mScratchDecodedValid = false;
    mMeasureGatheredValid = false;
    mLastMeasureHitSlot = MemoBucketIndex<kMeasureMemoEntries>::kEmpty;
    mLastMeasureHitState = nullptr;
    const DrawPass pass = ClassifyPass(view.Registers);
#if !defined(__SWITCH__)
    if (pass == DrawPass::Upper) DebugStereoRows(view.FloatUniforms, RightEyePassActive());
#endif
    CaptureStereoCamera(view.FloatUniforms, view.Registers);
    switch (ReceiveDraw(view.Registers, pass)) {
    case DrawAction::Drop:
        ++mStats.DroppedRightEyeDraws;
        return true;
    case DrawAction::Compose:
        return HandleLowerDraw(view, mComposingLowerPass, submit, error);
    case DrawAction::ComposeUpperSized:
        return HandleUpperSizedLowerDraw(view, submit, error);
    default:
        if (pass == DrawPass::Upper && PlacesUpperDraws(view.Registers)) {
            PlaceUpperDraw(view);
            if (mDropUpperDraw) {
                ++mStats.HiddenUpperDraws;
                return true;
            }
            if (mUpperFlatCandidate && FlatRowsActive() && EnsureScratchDecoded(view)) {
                NoteFlatRows(view, mScratchDecodedState);
            }
        }
        if (SamplesWithheldRawCopy(view.Registers) && !FlushWithheldRawCopies(error)) return false;
        if (mScratchDecodedValid) mQueue.SetNextDrawDecodedState(&mScratchDecodedState);
        return submit(error);
    }
}

bool CtrSingleScreenComposer::SubmitDrawPacket(const Sm3dlPicaDrawPacket& packet, std::string* error) {
    packet.Registers.CopyTo(mScratchRegisters);
    packet.VertexShader.FloatUniforms.CopyTo(mScratchFloatUniforms);
    const DrawView view{mScratchRegisters, packet.VertexShader, mScratchFloatUniforms, packet.DefaultAttributes,
                        packet.Indexed, &packet.Registers};
    return SubmitDrawView(
        view,
        [&](std::string* submitError) {
            return ForwardDrawToQueue(
                [&](std::string* innerError) { return mQueue.SubmitDrawPacket(packet, innerError); }, submitError);
        },
        error);
}

bool CtrSingleScreenComposer::SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& source,
                                                     std::string* error) {
    const std::array<uint32_t, 0x300>* registersPtr = source.Registers;
    if (registersPtr == nullptr) {
        source.PagedRegisters->CopyTo(mScratchRegisters);
        registersPtr = &mScratchRegisters;
    }
    const std::array<std::array<float, 4>, 96>* floatsPtr = source.VertexFloatUniforms;
    if (floatsPtr == nullptr) {
        source.VertexShader->FloatUniforms.CopyTo(mScratchFloatUniforms);
        floatsPtr = &mScratchFloatUniforms;
    }
    const DrawView view{*registersPtr, *source.VertexShader, *floatsPtr, *source.DefaultAttributes, source.Indexed,
                        source.PagedRegisters};
    return SubmitDrawView(
        view,
        [&](std::string* submitError) {
            return ForwardDrawToQueue(
                [&](std::string* innerError) { return mQueue.SubmitDrawPacketSource(source, innerError); },
                submitError);
        },
        error);
}

bool CtrSingleScreenComposer::SubmitLazyDrawPacketSource(const Sm3dlPicaLazyDrawSource& lazy,
                                                         std::string* error) {
    if (lazy.Registers == nullptr || lazy.VertexShader == nullptr ||
        lazy.VertexFloatUniforms == nullptr || lazy.DefaultAttributes == nullptr) {
        return SubmitDrawPacketSource(lazy.MaterializeSource(), error);
    }
    const DrawView view{*lazy.Registers, *lazy.VertexShader, *lazy.VertexFloatUniforms,
                        *lazy.DefaultAttributes, lazy.Indexed, lazy.PagedRegisters};
    return SubmitDrawView(
        view,
        [&](std::string* submitError) {
            return ForwardDrawToQueue(
                [&](std::string* innerError) {
                    return mQueue.SubmitDrawPacketSource(lazy.MaterializeSource(), innerError);
                },
                submitError);
        },
        error);
}


// config/lower_fade (desktop SM3DL_LOWER_FADE): on unless it starts with 0.
static bool LowerFadeEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("lower_fade").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_LOWER_FADE");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

// config/map_fade (desktop SM3DL_MAP_FADE): on unless it starts with 0.
static bool MapFadeEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("map_fade").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_MAP_FADE");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

// config/lower_iris (desktop SM3DL_LOWER_IRIS): on unless it starts with 0.
static bool LowerIrisEnabled() {
    static const bool enabled = [] {
#if defined(__SWITCH__)
        if (std::FILE* file = std::fopen(StarboardCtr::GetTitleHooks().Identity.SwitchConfigPath("lower_iris").c_str(), "rb")) {
            const int first = std::fgetc(file);
            std::fclose(file);
            return first != '0';
        }
        return true;
#else
        const char* value = std::getenv("SM3DL_LOWER_IRIS");
        return value == nullptr || value[0] != '0';
#endif
    }();
    return enabled;
}

// The circle's radius as a part of the hole's half width (desktop
// SM3DL_LOWER_IRIS_RATIO to try another).
static float UpperIrisHoleRatio() {
    static const float ratio = [] {
#if !defined(__SWITCH__)
        if (const char* value = std::getenv("SM3DL_LOWER_IRIS_RATIO")) return std::strtof(value, nullptr);
#endif
        return 1.0F;
    }();
    return ratio;
}

// The closing or opening circle (see mUpperIris): 24 vertices, square bounds
// wider than the screen: four black quads around a square hole that holds
// the circle. The hole is the second and the second-last distinct coordinate
// of the vertices on each axis.
void CtrSingleScreenComposer::NoteUpperIris(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state,
                                           const CtrLowerScreenRect& upper) {
    if (state.VertexInput.VertexCount != 24U || !LowerIrisEnabled()) return;
    const float width = upper.Right - upper.Left;
    const float height = upper.Bottom - upper.Top;
    if (width < kCtrUpperScreenWidth || std::fabs(width - height) > 0.02F * width) return;
    mUpperIrisPoints.clear();
    if (mUpperIrisPoints.capacity() < 24U) mUpperIrisPoints.reserve(24U);
    const NdcBounds bounds = MeasureNdcUncached(draw, state, false, nullptr, &mUpperIrisPoints);
    if (!bounds.Known || mUpperIrisPoints.size() < 8U || mUpperIrisPoints.size() > 24U) return;
    // Presented x = (1 - ndc y) * 200, presented y = (1 - ndc x) * 120.
    const auto inner = [&](size_t axis, float scale, float& low, float& high) {
        std::array<float, 24> values{};
        const size_t n = mUpperIrisPoints.size();
        for (size_t i = 0U; i < n; ++i) values[i] = (1.0F - mUpperIrisPoints[i][axis]) * scale;
        std::sort(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(n));
        std::array<float, 24> distinct{};
        size_t distinctCount = 0U;
        for (size_t i = 0U; i < n; ++i) {
            if (distinctCount == 0U || values[i] - distinct[distinctCount - 1U] > 0.5F) {
                distinct[distinctCount++] = values[i];
            }
        }
        if (distinctCount < 4U) return false;
        low = distinct[1];
        high = distinct[distinctCount - 2U];
        return high > low;
    };
    float left = 0.0F, right = 0.0F, top = 0.0F, bottom = 0.0F;
    if (!inner(1U, kCtrUpperTargetHalfHeight, left, right) || !inner(0U, kCtrTargetHalfWidth, top, bottom)) return;
    // The game's circle: a square hole, and quads that reach 811 upper pixels
    // further than the hole across (405.5 on each side) at every size. All
    // 14,190 detections in a sweep of the 136 courses (116 courses with a
    // circle) had a square hole and that margin within 0.2 (2026-12-02, sweep
    // sw61); another 24-vertex draw of that size is not taken for the circle.
    constexpr float kIrisMargin = 811.0F;
    if (std::fabs((right - left) - (bottom - top)) > 1.0F || std::fabs(width - (right - left) - kIrisMargin) > 2.0F) {
        return;
    }
    const float wideFactor = std::max(mWideFactor, 1.0F);
    mUpperIris.CenterX = (left + right) * 0.5F * wideFactor;
    mUpperIris.CenterY = (top + bottom) * 0.5F;
    mUpperIris.RadiusY = (bottom - top) * 0.5F * UpperIrisHoleRatio();
    mUpperIris.RadiusX = (right - left) * 0.5F * UpperIrisHoleRatio() * wideFactor;
    if (mDebug) {
        std::fprintf(stderr,
                     "SM3DL_UPPER_IRIS frame=%llu hole=(%.1f,%.1f)-(%.1f,%.1f) centre=(%.1f,%.1f) radius=%.1f "
                     "outer width=%.1f\n",
                     static_cast<unsigned long long>(mStats.Frames), left, top, right, bottom, mUpperIris.CenterX,
                     mUpperIris.CenterY, mUpperIris.RadiusY, width);
    }
}

bool CtrSingleScreenComposer::OutsideUpperIris(float presentedX, float presentedY) const noexcept {
    if (!(mUpperIris.RadiusX > 0.0F) || !(mUpperIris.RadiusY > 0.0F)) return false;
    const float dx = (presentedX - mUpperIris.CenterX) / mUpperIris.RadiusX;
    const float dy = (presentedY - mUpperIris.CenterY) / mUpperIris.RadiusY;
    return dx * dx + dy * dy > 1.0F;
}

static std::array<float, 4> EvaluateBackdropTevColor(
    std::span<const uint32_t> registers,
    const std::array<float, 4>& vertexColor) noexcept;

void CtrSingleScreenComposer::NoteUpperCurtain(const DrawView& draw,
                                               const Sm3dlPicaDecodedDrawState& state,
                                               const CtrLowerScreenRect& upper) {
    if (!upper.Valid() || state.VertexInput.VertexCount == 0U ||
        state.VertexInput.VertexCount > 12U) {
        return;
    }
    const float wideFactor = std::max(mWideFactor, 1.0F);
    const float width = upper.Right - upper.Left;
    const float height = upper.Bottom - upper.Top;
    const bool isWipeCurtain =
        state.Textures[0].Enabled && state.Textures[0].Width == 32U && state.Textures[0].Height == 32U &&
        width >= 740.0F && width <= 860.0F && height >= 230.0F && height <= 284.0F &&
        upper.Top >= -24.0F && upper.Top <= 14.0F && upper.Bottom >= 226.0F && upper.Bottom <= 276.0F &&
        upper.Right > 0.0F && upper.Left < kCtrUpperScreenWidth;
    if (isWipeCurtain) {
        const float centred = (wideFactor - 1.0F) * kCtrUpperScreenWidth * 0.5F;
        const bool fillsView =
            (upper.Left <= 1.0F && upper.Right >= kCtrUpperScreenWidth - 1.0F) ||
            upper.Right <= 0.0F || upper.Left >= kCtrUpperScreenWidth;
        const float presentedLeft = fillsView ? upper.Left * wideFactor : upper.Left + centred;
        const float presentedRight = fillsView ? upper.Right * wideFactor : upper.Right + centred;
        if (!mUpperCurtain.Active) {
            mUpperCurtain.Active = true;
            mUpperCurtain.Left = presentedLeft;
            mUpperCurtain.Right = presentedRight;
            mUpperCurtain.RawCenterX = upper.CenterX();
        } else {
            mUpperCurtain.Left = std::min(mUpperCurtain.Left, presentedLeft);
            mUpperCurtain.Right = std::max(mUpperCurtain.Right, presentedRight);
            mUpperCurtain.RawCenterX = upper.CenterX();
        }
        return;
    }
    // Solid opaque yellow fullscreen curtain quad before WipeCurtain begins
    // sliding (e.g. notice dismissal -> Title transition): arm mUpperCurtain
    // across the full presented width so lower-screen prompts stay hidden until
    // the curtain clears.
    const bool transitionOrTitle =
        mUpperScene == CtrSingleScreenScene::Title || mScene == CtrSingleScreenScene::Title ||
        mUpperScene == CtrSingleScreenScene::Unknown || mUpperScene == CtrSingleScreenScene::Window ||
        mUpperScene == CtrSingleScreenScene::Dialog;
    if (!transitionOrTitle) {
        return;
    }
    if (state.Textures[0].Enabled &&
        (state.Textures[0].Width > 32U || state.Textures[0].Height > 32U)) {
        return;
    }
    if (upper.Left > 4.0F || upper.Top > 4.0F ||
        upper.Right < kCtrUpperScreenWidth - 4.0F || upper.Bottom < kCtrUpperScreenHeight - 4.0F) {
        return;
    }
    if (const auto color = MeasureVertexColor(draw, state)) {
        const auto evaluated = EvaluateBackdropTevColor(draw.Registers, *color);
        const bool opaqueYellow =
            evaluated[0] >= 0.85F && evaluated[1] >= 0.65F &&
            evaluated[2] <= 0.30F && evaluated[3] >= 0.95F;
        if (opaqueYellow) {
            const float fullRight = kCtrUpperScreenWidth * wideFactor;
            if (!mUpperCurtain.Active) {
                mUpperCurtain.Active = true;
                mUpperCurtain.Left = 0.0F;
                mUpperCurtain.Right = fullRight;
                mUpperCurtain.RawCenterX = kCtrUpperScreenWidth * 0.5F;
            } else {
                mUpperCurtain.Left = std::min(mUpperCurtain.Left, 0.0F);
                mUpperCurtain.Right = std::max(mUpperCurtain.Right, fullRight);
            }
        }
    }
}

bool CtrSingleScreenComposer::CoveredByUpperCurtain(float presentedX) const noexcept {
    return mUpperCurtain.Active && presentedX >= mUpperCurtain.Left && presentedX <= mUpperCurtain.Right;
}

void CtrSingleScreenComposer::NoteUpperFade(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state,
                                            const CtrLowerScreenRect& upper) {
    if (mUpperScene != CtrSingleScreenScene::Course || !upper.Valid() ||
        state.VertexInput.VertexCount == 0U || state.VertexInput.VertexCount > 12U) {
        return;
    }
    if (state.OutputMerger.Stencil.Enabled || state.OutputMerger.Depth.WriteEnabled ||
        state.OutputMerger.ColorWriteMask != 0x0FU || state.OutputMerger.FragmentOperationMode != 0U) {
        return;
    }
    if (upper.Left > 4.0F || upper.Top > 4.0F ||
        upper.Right < kCtrUpperScreenWidth - 4.0F || upper.Bottom < kCtrUpperScreenHeight - 4.0F) {
        return;
    }
    if (state.Textures[0].Enabled &&
        (state.Textures[0].Width > 16U || state.Textures[0].Height > 16U)) {
        return;
    }
    const auto color = MeasureVertexColor(draw, state);
    if (!color.has_value()) {
        return;
    }
    const auto evaluated = EvaluateBackdropTevColor(draw.Registers, *color);
    const bool isWhite = evaluated[0] > 0.95F && evaluated[1] > 0.95F && evaluated[2] > 0.95F;
    if (!isWhite) {
        return;
    }
    float alpha = std::clamp(evaluated[3], 0.0F, 1.0F);
    const auto& blend = state.OutputMerger.Blend;
    if (!blend.Enabled) {
        if (state.OutputMerger.LogicOperation != Sm3dlPicaLogicOperation::Copy) {
            return;
        }
    } else {
        if (blend.ColorEquation != Sm3dlPicaBlendEquation::Add) {
            return;
        }
        using BF = Sm3dlPicaBlendFactor;
        const bool isStandardAlpha =
            blend.SourceColor == BF::SourceAlpha && blend.DestinationColor == BF::OneMinusSourceAlpha;
        const bool isConstAlpha =
            blend.SourceColor == BF::ConstantAlpha && blend.DestinationColor == BF::OneMinusConstantAlpha;
        const bool isInvConstAlpha =
            blend.SourceColor == BF::OneMinusConstantAlpha && blend.DestinationColor == BF::ConstantAlpha;
        const bool isOpaqueReplace =
            blend.SourceColor == BF::One && blend.DestinationColor == BF::Zero;
        if (isStandardAlpha) {
            if (blend.SourceAlpha == BF::ConstantAlpha) {
                alpha *= std::clamp(blend.ConstantColor[3], 0.0F, 1.0F);
            }
        } else if (isConstAlpha) {
            alpha *= std::clamp(blend.ConstantColor[3], 0.0F, 1.0F);
        } else if (isInvConstAlpha) {
            alpha *= (1.0F - std::clamp(blend.ConstantColor[3], 0.0F, 1.0F));
        } else if (!isOpaqueReplace) {
            return;
        }
    }
    if (alpha > 0.001F) {
        mUpperWhiteFadeMeasured = std::max(mUpperWhiteFadeMeasured, alpha);
    }
}

// The world map's own fade layer: a white quad over the whole lower screen
// with an 8x64 texture (a vertical gradient). At a world change its vertex
// alpha rises from 0 to 1 over the copy of the picture; on the new map it is
// the last draw of the pass, alpha 1, and the gradient uncovers the screen
// from the top.
static bool IsMapFadeLayer(const CtrLowerScreenElement& element) noexcept {
    constexpr float kTolerance = 2.0F;
    return element.BoundsKnown && element.ColorKnown && element.TextureWidth == 8U && element.TextureHeight == 64U &&
           element.VertexCount <= 6U && element.Bounds.Left <= kTolerance && element.Bounds.Top <= kTolerance &&
           element.Bounds.Right >= kCtrLowerScreenWidth - kTolerance &&
           element.Bounds.Bottom >= kCtrLowerScreenHeight - kTolerance && element.Color[0] >= 0.99F &&
           element.Color[1] >= 0.99F && element.Color[2] >= 0.99F;
}

// Evaluate the 6-stage PICA TEV combiner for a lower-screen backdrop assuming
// unit white texture samples (e.g. NW4C's 8x8 white MyBase.bclim). NW4C modal
// scrims such as WindowSaving's PicBG leave vertex color at (1, 1, 1, 1) and
// apply their black/alpha tint via TEV constant registers; evaluating TEV lets
// IsCtrLowerScreenDimOverlay distinguish dark TEV scrims from white/bright
// transition fades while leaving unprogrammed synthetic register banks intact.
static std::array<float, 4> EvaluateBackdropTevColor(
    std::span<const uint32_t> registers,
    const std::array<float, 4>& vertexColor) noexcept {
    constexpr std::array<uint16_t, 6> kStageRegs{
        0x0C0U, 0x0C8U, 0x0D0U, 0x0D8U, 0x0F0U, 0x0F8U};
    if (registers.size() <= 0x0FDU) {
        return vertexColor;
    }
    bool anyProgrammed = false;
    for (const uint16_t base : kStageRegs) {
        if (registers[base] != 0U || registers[base + 1U] != 0U ||
            registers[base + 2U] != 0U || registers[base + 3U] != 0U) {
            anyProgrammed = true;
            break;
        }
    }
    if (!anyProgrammed) {
        return vertexColor;
    }
    const auto decodeRgba8 = [](uint32_t raw) noexcept -> std::array<float, 4> {
        return {
            static_cast<float>(raw & 0xFFU) / 255.0F,
            static_cast<float>((raw >> 8U) & 0xFFU) / 255.0F,
            static_cast<float>((raw >> 16U) & 0xFFU) / 255.0F,
            static_cast<float>((raw >> 24U) & 0xFFU) / 255.0F,
        };
    };
    const auto clamp01 = [](float v) noexcept -> float {
        return std::clamp(v, 0.0F, 1.0F);
    };
    constexpr std::array<float, 4> kWhite{1.0F, 1.0F, 1.0F, 1.0F};
    std::array<float, 4> combinerBuffer{0.0F, 0.0F, 0.0F, 0.0F};
    std::array<float, 4> nextBuffer = decodeRgba8(registers[0x0FDU]);
    std::array<float, 4> previous{0.0F, 0.0F, 0.0F, 0.0F};
    const uint32_t bufferUpdate = registers[0x0E0U];

    const auto selectSource = [&](uint32_t selector, const std::array<float, 4>& stageConst) noexcept
        -> std::array<float, 4> {
        switch (selector) {
            case 0U: return vertexColor;
            case 1U: return kWhite;
            case 2U: return {0.0F, 0.0F, 0.0F, 0.0F};
            case 3U:
            case 4U:
            case 5U:
            case 6U: return kWhite;
            case 13U: return combinerBuffer;
            case 14U: return stageConst;
            case 15U: return previous;
            default: return {0.0F, 0.0F, 0.0F, 0.0F};
        }
    };
    const auto colorOp = [](const std::array<float, 4>& v, uint32_t op) noexcept -> std::array<float, 3> {
        std::array<float, 3> out{v[0], v[1], v[2]};
        switch (op & 14U) {
            case 2U: out = {v[3], v[3], v[3]}; break;
            case 4U: out = {v[0], v[0], v[0]}; break;
            case 8U: out = {v[1], v[1], v[1]}; break;
            case 12U: out = {v[2], v[2], v[2]}; break;
            default: break;
        }
        if ((op & 1U) != 0U) {
            out = {1.0F - out[0], 1.0F - out[1], 1.0F - out[2]};
        }
        return out;
    };
    const auto alphaOp = [](const std::array<float, 4>& v, uint32_t op) noexcept -> float {
        const float raw = op < 2U ? v[3] : (op < 4U ? v[0] : (op < 6U ? v[1] : v[2]));
        return (op & 1U) != 0U ? (1.0F - raw) : raw;
    };
    const auto combineScalar = [](uint32_t op, float a, float b, float c) noexcept -> float {
        switch (op) {
            case 0U: return a;
            case 1U: return a * b;
            case 2U: return a + b;
            case 3U: return a + b - 0.5F;
            case 4U: return a * c + b * (1.0F - c);
            case 5U: return a - b;
            case 8U: return a * b + c;
            case 9U: return std::min(a + b, 1.0F) * c;
            default: return 0.0F;
        }
    };

    for (size_t stage = 0U; stage < kStageRegs.size(); ++stage) {
        const uint16_t base = kStageRegs[stage];
        const uint32_t srcWord = registers[base + 0U];
        const uint32_t opWord = registers[base + 1U];
        const uint32_t combWord = registers[base + 2U];
        const auto stageConst = decodeRgba8(registers[base + 3U]);
        const uint32_t scaleWord = registers[base + 4U];

        std::array<std::array<float, 3>, 3> cIn{};
        std::array<float, 3> aIn{};
        for (uint32_t i = 0U; i < 3U; ++i) {
            uint32_t rgbSel = (srcWord >> (i * 4U)) & 15U;
            uint32_t alphaSel = (srcWord >> (16U + i * 4U)) & 15U;
            if (stage == 0U && i < 2U) {
                if (rgbSel == 15U) rgbSel = (srcWord >> 8U) & 15U;
                if (alphaSel == 15U) alphaSel = (srcWord >> 24U) & 15U;
            }
            cIn[i] = colorOp(selectSource(rgbSel, stageConst), (opWord >> (i * 4U)) & 15U);
            aIn[i] = alphaOp(selectSource(alphaSel, stageConst), (opWord >> (12U + i * 4U)) & 7U);
        }

        const uint32_t rgbCombine = combWord & 15U;
        const uint32_t alphaCombine = (combWord >> 16U) & 15U;
        std::array<float, 3> rgbOut{};
        if (rgbCombine == 6U || rgbCombine == 7U) {
            const float dot = ((cIn[0][0] - 0.5F) * (cIn[1][0] - 0.5F) +
                               (cIn[0][1] - 0.5F) * (cIn[1][1] - 0.5F) +
                               (cIn[0][2] - 0.5F) * (cIn[1][2] - 0.5F)) * 4.0F;
            const float clamped = clamp01(dot);
            rgbOut = {clamped, clamped, clamped};
        } else {
            for (size_t k = 0U; k < 3U; ++k) {
                rgbOut[k] = clamp01(combineScalar(rgbCombine, cIn[0][k], cIn[1][k], cIn[2][k]));
            }
        }
        const float alphaOut =
            (rgbCombine == 7U) ? rgbOut[0] : clamp01(combineScalar(alphaCombine, aIn[0], aIn[1], aIn[2]));
        const uint32_t rgbScaleBits = scaleWord & 3U;
        const uint32_t alphaScaleBits = (scaleWord >> 16U) & 3U;
        const float rgbScale = static_cast<float>(rgbScaleBits < 3U ? (1U << rgbScaleBits) : 1U);
        const float alphaScale = static_cast<float>(alphaScaleBits < 3U ? (1U << alphaScaleBits) : 1U);
        previous = {
            clamp01(rgbOut[0] * rgbScale),
            clamp01(rgbOut[1] * rgbScale),
            clamp01(rgbOut[2] * rgbScale),
            clamp01(alphaOut * alphaScale),
        };
        combinerBuffer = nextBuffer;
        if (stage < 4U) {
            if ((bufferUpdate & (1U << (8U + stage))) != 0U) {
                nextBuffer[0] = previous[0];
                nextBuffer[1] = previous[1];
                nextBuffer[2] = previous[2];
            }
            if ((bufferUpdate & (1U << (12U + stage))) != 0U) {
                nextBuffer[3] = previous[3];
            }
        }
    }
    return previous;
}

static bool IsLowerCurtainWipe(const CtrLowerScreenElement& element) noexcept {
    if (!element.AfterFrameCapture || !element.BoundsKnown ||
        element.TextureWidth != 32U || element.TextureHeight != 32U ||
        element.VertexCount == 0U || element.VertexCount > 12U) {
        return false;
    }
    const float width = element.Bounds.Right - element.Bounds.Left;
    const float height = element.Bounds.Bottom - element.Bounds.Top;
    return width >= 740.0F && width <= 860.0F &&
           height >= 230.0F && height <= 254.0F &&
           element.Bounds.Top >= -14.0F && element.Bounds.Top <= 14.0F &&
           element.Bounds.Bottom >= 226.0F && element.Bounds.Bottom <= 254.0F;
}

// The fade a placed piece takes: last frame's fade layer, in the same scene.
// Not the file select's fade after a file is chosen (fade capture places the
// frame copy and the layer itself) and not a window or a notice.
float CtrSingleScreenComposer::LowerFadeFor(const CtrLowerScreenElement& element, bool frameCapture) const noexcept {
    if (!LowerFadeEnabled()) return 0.0F;
    if (frameCapture || element.AfterFrameCapture || element.AfterDimOverlay || element.InWindow) return 0.0F;
    if (mScene == CtrSingleScreenScene::Dialog || mScene == CtrSingleScreenScene::Window) return 0.0F;
    // The same scene, or the frame before was still "unknown" (same pass).
    const auto sameScene = [&](CtrSingleScreenScene scene) {
        return mScene == scene || scene == CtrSingleScreenScene::Unknown;
    };
    float fade = 0.0F;
    // Only pieces drawn before the layer in the pass (a darkening layer under
    // a menu leaves the menu as it is), except when the fade layer covered all
    // pieces at the end of the previous pass (so newly appearing pieces as a
    // menu populates still inherit the fade) or FileSelect's white fade layer
    // (which is drawn before the back button and cursor corner brackets).
    const bool coversElement = mLowerFadeAppliedAtEnd || mElements.size() <= mLowerFadeAppliedIndex ||
                               ((mScene == CtrSingleScreenScene::FileSelect || mScene == CtrSingleScreenScene::Course) &&
                                mLowerFadeAppliedWhite);
    if (mLowerFadeApplied > 0.001F && sameScene(mLowerFadeScene) && coversElement) {
        fade = mLowerFadeApplied;
    }
    if (mScene == CtrSingleScreenScene::Course && mUpperWhiteFadeApplied > 0.001F) {
        fade = std::max(fade, mUpperWhiteFadeApplied);
    }
    // While the new world map's 8x64 vertical white wipe layer is still active
    // on the lower screen, keep relocated map pieces hidden so they do not
    // appear on top of the white wipe covering the lower portion of the screen.
    if (mScene == CtrSingleScreenScene::Map && mMapRevealLayerApplied && MapFadeEnabled()) {
        return 1.0F;
    }
    // A map that has just appeared: its pieces come in over kMapAppearFrames
    // game steps once the vertical white reveal wipe finishes.
    if (mScene == CtrSingleScreenScene::Map && mMapFrames < kMapAppearFrames && MapFadeEnabled()) {
        fade = std::max(fade, 1.0F - static_cast<float>(mMapFrames + 1U) / static_cast<float>(kMapAppearFrames + 1U));
    }
    return fade;
}


void CtrSingleScreenComposer::PollStarMedalPulseEvents(std::chrono::steady_clock::time_point now) noexcept {
    const auto pollFn = StarboardCtr::GetTitleHooks().Cheats.RepeatStarMedalEvent;
    if (pollFn != nullptr) {
        const uint64_t ev = pollFn();
        const uint64_t seq = ev >> 2U;
        const uint64_t lastSeq = mLastStarMedalEvent >> 2U;
        if (seq > lastSeq) {
            mLastStarMedalEvent = ev;
            const uint8_t slot = static_cast<uint8_t>(ev & 3U);
            if (slot < mStarMedalPulseActive.size()) {
                mStarMedalPulseStart[slot] = now;
                mStarMedalPulseActive[slot] = true;
            }
        }
    }
    for (size_t i = 0U; i < mStarMedalPulseActive.size(); ++i) {
        if (!mStarMedalPulseActive[i]) continue;
        const float elapsedMs =
            std::chrono::duration<float, std::milli>(now - mStarMedalPulseStart[i]).count();
        if (elapsedMs < 0.0F || elapsedMs >= kStarMedalPulseDurationMs) {
            mStarMedalPulseActive[i] = false;
        }
    }
}

// The elements of the lower pass and the running facts about them.
void CtrSingleScreenComposer::ClearLowerElements() noexcept {
    mElements.clear();
    mPassBackdrops = 0U;
    mPassDimOverlay = false;
    mPassWindowPiece = false;
    mPassFrameCapture = false;
    mPassFileSelectRightBrackets = {};
    mPassFileSelectLeftBrackets = {};
    mStarMedalPolledThisPass = false;
}

CtrLowerScreenElement CtrSingleScreenComposer::Measure(const DrawView& draw,
                                                       const Sm3dlPicaDecodedDrawState& state) const {
    CtrLowerScreenElement element;
    for (const auto& texture : state.Textures) {
        if (texture.Enabled) {
            element.TextureWidth = texture.Width;
            element.TextureHeight = texture.Height;
            break;
        }
    }
    element.VertexCount = state.VertexInput.VertexCount;
    const NdcBounds bounds = MeasureNdc(draw, state, /*cornersOnly=*/false, /*allowFarProbe=*/false);
    if (bounds.Any) {
        // The same rectangle as including each vertex's point: the mapping
        // is separate and monotonic per axis.
        element.Bounds.Include(CtrLowerScreenPointFromNdc(bounds.MinX, bounds.MinY));
        element.Bounds.Include(CtrLowerScreenPointFromNdc(bounds.MaxX, bounds.MaxY));
    }
    element.BoundsKnown = bounds.Known && element.Bounds.Valid();
    return element;
}

bool CtrSingleScreenComposer::SamplesRawCopy(const Sm3dlPicaDecodedDrawState& state) const noexcept {
    for (const auto& texture : state.Textures) {
        if (!texture.Enabled) continue;
        for (const auto& [start, bytes] : mRawCopyOutputs) {
            if (bytes != 0U && texture.PhysicalAddress >= start && texture.PhysicalAddress - start < bytes) {
                return true;
            }
        }
    }
    return false;
}

void CtrSingleScreenComposer::EmitPauseScrimBeforeUpper2d(const Sm3dlPicaDecodedDrawState& upperState) {
    if (mPauseScrimSubmittedThisFrame || mUpperRawCopySeenThisFrame ||
        !mCachedPauseScrimPacket.has_value() || mLastPauseScrimAlpha <= 0.01F) {
        return;
    }
    // The scrim goes in front of the first piece of the 2D layer, so that it
    // dims the whole scene and nothing of the layer. A draw that tests the
    // stencil is not such a piece: it is the scene's shadow pass (the quad
    // that darkens what the shadow volumes marked), and the scene goes on
    // after it with enemies, coins and blocks, which a scrim put here left at
    // full brightness on a dimmed course.
    if (upperState.OutputMerger.Stencil.Enabled) {
        return;
    }
    Sm3dlPicaDecodedDrawState scrimState = mCachedPauseScrimState;
    scrimState.Framebuffer = upperState.Framebuffer;
    CtrSingleScreenPlacement scrimPlacement;
    scrimPlacement.Scale = kCtrUpperScreenWidth / kCtrLowerScreenWidth;
    scrimPlacement.WideStretch = true;
    const auto placed = CtrSingleScreenViewportFor(scrimPlacement);
    Sm3dlPicaViewportState viewport = upperState.Viewport;
    viewport.HalfWidth = placed.HalfWidth;
    viewport.HalfHeight = placed.HalfHeight;
    viewport.CornerX = placed.CornerX;
    viewport.CornerY = placed.CornerY;
    mQueue.SetNextDrawViewport(viewport);
    if (mWideFactor > 1.0F) {
        mQueue.SetNextDrawWidescreen(1U, 0.0F);
    }
    const float dim = 0.44F * std::clamp(mLastPauseScrimAlpha, 0.0F, 1.0F);
    mQueue.SetNextDrawBlendDim(1.0F - dim * 1.05F, 1.0F - dim * 1.00F, 1.0F - dim * 0.88F);
    mQueue.SetNextDrawDecodedState(&scrimState);
    if (mQueue.SubmitDrawPacket(*mCachedPauseScrimPacket)) {
        if (mDebug && (mStats.Frames % kDebugReportInterval) == 1U) {
            // What the scrim went in front of: everything drawn after it
            // keeps its full brightness.
            std::fprintf(stderr,
                         "SM3DL_SINGLE_SCREEN pause scrim frame=%llu before_draw=%llu alpha=%.2f trigger: vertices=%u "
                         "tex0=%d:%ux%u depth_test=%d depth_write=%d depth_compare=%d stencil=%d blend=%d\n",
                         static_cast<unsigned long long>(mStats.Frames),
                         static_cast<unsigned long long>(mSubmittedDrawOrdinal),
                         static_cast<double>(mLastPauseScrimAlpha),
                         static_cast<unsigned>(upperState.VertexInput.VertexCount),
                         upperState.Textures[0].Enabled ? 1 : 0, static_cast<unsigned>(upperState.Textures[0].Width),
                         static_cast<unsigned>(upperState.Textures[0].Height),
                         upperState.OutputMerger.Depth.TestEnabled ? 1 : 0,
                         upperState.OutputMerger.Depth.WriteEnabled ? 1 : 0,
                         static_cast<int>(upperState.OutputMerger.Depth.Compare),
                         upperState.OutputMerger.Stencil.Enabled ? 1 : 0,
                         upperState.OutputMerger.Blend.Enabled ? 1 : 0);
        }
        ++mSubmittedDrawOrdinal;
        mPauseScrimSubmittedThisFrame = true;
    }
}

namespace {

struct FloatViewportRect {
    float HalfWidth = 0.0F;
    float HalfHeight = 0.0F;
    float CornerX = 0.0F;
    float CornerY = 0.0F;
    float Scale = 1.0F;
};

[[nodiscard]] FloatViewportRect FloatLowerViewportFor(const CtrSingleScreenPlacement& placement) noexcept {
    const float scale = placement.Scale;
    return {
        kCtrTargetHalfWidth * scale,
        kCtrLowerTargetHalfHeight * scale,
        kCtrUpperScreenHeight - kCtrLowerScreenHeight * scale - placement.TargetY + scale * placement.AnchorY,
        kCtrUpperScreenWidth - kCtrLowerScreenWidth * scale - placement.TargetX + scale * placement.AnchorX,
        scale,
    };
}

[[nodiscard]] FloatViewportRect FloatUpperViewportFor(const CtrUpperScreenPlacement& placement,
                                                      float wideFactor) noexcept {
    const float scale = placement.Scale;
    const float factor = wideFactor > 1.0F ? wideFactor : 1.0F;
    const float halfUpper = kCtrUpperScreenWidth * 0.5F;
    const float effectiveTargetX = placement.TargetX + placement.WideSide * (factor - 1.0F) * halfUpper;
    return {
        kCtrTargetHalfWidth * scale,
        kCtrUpperTargetHalfHeight * scale,
        kCtrUpperScreenHeight - placement.TargetY - scale * (kCtrUpperScreenHeight - placement.AnchorY),
        (halfUpper - effectiveTargetX - scale * (halfUpper - placement.AnchorX)) / factor +
            halfUpper * (1.0F - scale),
        scale,
    };
}

[[nodiscard]] CtrHudViewportLinear BuildHudViewportLinear(const FloatViewportRect& vpAt1,
                                                          const FloatViewportRect& vpAt075,
                                                          bool hideable,
                                                          float maxScale = kCtrHudMaxScale) noexcept {
    constexpr float kInvDelta = 1.0F / (1.0F - 0.75F);
    const bool scalesWithHud =
        std::fabs(vpAt1.HalfWidth - vpAt075.HalfWidth) > 1.0e-4F ||
        std::fabs(vpAt1.HalfHeight - vpAt075.HalfHeight) > 1.0e-4F ||
        std::fabs(vpAt1.CornerX - vpAt075.CornerX) > 1.0e-4F ||
        std::fabs(vpAt1.CornerY - vpAt075.CornerY) > 1.0e-4F;
    CtrHudViewportLinear out{};
    if (!scalesWithHud && !hideable) {
        return out;
    }
    out.Active = true;
    out.Hideable = hideable;
    out.MaxScale = maxScale;
    out.RefHalfWidth = vpAt1.HalfWidth;
    out.RefHalfHeight = vpAt1.HalfHeight;
    out.RefCornerX = vpAt1.CornerX;
    out.RefCornerY = vpAt1.CornerY;
    if (scalesWithHud) {
        out.SlopeHalfWidth = (vpAt1.HalfWidth - vpAt075.HalfWidth) * kInvDelta;
        out.SlopeHalfHeight = (vpAt1.HalfHeight - vpAt075.HalfHeight) * kInvDelta;
        out.SlopeCornerX = (vpAt1.CornerX - vpAt075.CornerX) * kInvDelta;
        out.SlopeCornerY = (vpAt1.CornerY - vpAt075.CornerY) * kInvDelta;
    }
    return out;
}

} // namespace

void CtrSingleScreenComposer::SetUpperViewport(const Sm3dlPicaViewportState& original,
                                               const CtrSingleScreenViewport& moved,
                                               const CtrHudViewportLinear* hudLinear) {
    Sm3dlPicaViewportState viewport = original;
    viewport.HalfWidth = moved.HalfWidth;
    viewport.HalfHeight = moved.HalfHeight;
    viewport.CornerX = moved.CornerX;
    viewport.CornerY = moved.CornerY;
    mQueue.SetNextDrawViewport(viewport);
    if (hudLinear != nullptr) {
        StageHudViewportTag(viewport, *hudLinear);
    }
    ++mStats.MovedUpperDraws;
}

void CtrSingleScreenComposer::RefineUpperPlacement(const Sm3dlPicaDecodedDrawState& state,
                                                   const CtrLowerScreenRect& upper,
                                                   bool hideUpperHud, float hudScale, bool stretched,
                                                   CtrUpperScreenPlacement& placement,
                                                   bool recordStats) noexcept {
    // Once the transition WipeCurtain is active on the upper screen, all
    // subsequent layout draws belong to the curtain overlay (world title,
    // lives, Star Medals, Best Time pill and text) and must never be refined
    // by underlying World Map, Course, or File Select HUD rules.
    if (mUpperCurtain.Active) {
        return;
    }
    if (mUpperScene == CtrSingleScreenScene::Course && !stretched && placement.Moves) {
        const float scopeProgress = UpperScopeHudHideProgress();
        if (scopeProgress >= 0.99F) {
            placement.Hidden = true;
            placement.Moves = false;
            return;
        }
        if (scopeProgress > 0.001F && placement.TargetY < kCtrUpperScreenHeight * 0.5F) {
            const float ease = ScopeHudSlideEaseFor(scopeProgress);
            const float slideUp =
                placement.TargetY > 28.0F ? kScopeTopRow2SlideY : kScopeTopRow1SlideY;
            placement.TargetY -= slideUp * ease;
        }
    } else if (mUpperScene == CtrSingleScreenScene::Map || mUpperScene == CtrSingleScreenScene::MapPause ||
               (mUpperScene == CtrSingleScreenScene::Unknown && mMapUpperHudTransition &&
                !mUpperCurtain.Active)) {
        const uint16_t texW = state.Textures[0].Width;
        const uint16_t texH = state.Textures[0].Height;
        if (recordStats && !stretched && state.Textures[0].Enabled &&
            IsCtrMessageFontSheet(texW, texH) &&
            upper.Top >= 204.0F && upper.Bottom <= 248.0F &&
            upper.Height() <= 40.0F && upper.Width() < 380.0F) {
            mMapBottomNoticeThisFrame = true;
        }
        const bool isMapUpperHudDraw =
            (placement.Moves || (hideUpperHud && placement.Hidden)) &&
            (upper.Bottom <= 108.0F ||
             (upper.Top >= 170.0F && upper.Bottom <= 256.0F && upper.Left >= 90.0F && upper.Right <= 310.0F));
        if (recordStats && isMapUpperHudDraw) {
            mMapUpperHudSeenThisFrame = true;
            mMapUpperHudEverSeen = true;
        }
        if (!stretched && placement.Moves) {
            constexpr float kMapHudRightEdge = kCtrUpperScreenWidth - kCtrHudSafeMarginX;
            constexpr float kMapLivesScale = 0.70F;
            constexpr float kMapMedalTotalScale = 0.80F;
            constexpr float kMapMedalTotalNormalHeight = 19.6F;
            const float medalTotalHeight = std::max(1.0F, mMapMedalTotalMaxBottom - mMapMedalTotalMinTop);
            const float medalTotalNorm = std::clamp(kMapMedalTotalNormalHeight / medalTotalHeight, 0.45F, 1.15F);
            const float effectiveMedalScale = kMapMedalTotalScale * medalTotalNorm * hudScale;
            const float hudScaleClamped = ClampCtrHudScale(hudScale);
            const float mapLivesShift = LivesSecondaryIconShift() * hudScaleClamped;
            const float statColWidth = std::max(
                std::max(0.0F, mMapLivesMaxRight - mMapLivesMinLeft) * (kMapLivesScale * hudScale) + mapLivesShift,
                std::max(0.0F, mMapMedalTotalMaxRight - mMapMedalTotalMinLeft) * effectiveMedalScale);
            const float statColLeft = kMapHudRightEdge - statColWidth;
            if (upper.Top >= -4.0F && upper.Bottom <= 44.0F && upper.Left >= -4.0F && upper.Right <= 122.0F) {
                if (recordStats) {
                    mMapWorldLabelMinLeftThisFrame = std::min(mMapWorldLabelMinLeftThisFrame, upper.Left);
                }
                placement.AnchorX = mMapWorldLabelAnchorX;
            } else if (upper.Top >= -4.0F && upper.Bottom <= 38.0F && upper.Left >= 276.0F && upper.Right <= 406.0F) {
                if (recordStats) {
                    mMapLivesMinLeftThisFrame = std::min(mMapLivesMinLeftThisFrame, upper.Left);
                    mMapLivesMaxRightThisFrame = std::max(mMapLivesMaxRightThisFrame, upper.Right);
                }
                placement.AnchorX = mMapLivesMinLeft;
                placement.TargetX = statColLeft;
                const float livesIconLeft = std::min(mMapLivesMinLeft, mMapLivesMinLeftThisFrame);
                const bool isMapLivesValue = upper.Left >= livesIconLeft + 12.0F;
                if (mapLivesShift > 0.0F && isMapLivesValue) {
                    placement.TargetX += mapLivesShift;
                } else if (recordStats && !isMapLivesValue && upper.Width() >= 10.0F && upper.Height() >= 10.0F) {
                    const float wf = std::max(mWideFactor, 1.0F);
                    const auto vp = CtrUpperScreenViewportFor(placement, wf);
                    const float ndcYRight = 1.0F - upper.Right / kCtrUpperTargetHalfHeight;
                    const float targetYRight =
                        wf * static_cast<float>(vp.CornerY) +
                        vp.Scale * kCtrUpperTargetHalfHeight * (ndcYRight + wf);
                    const float presentedRight = kCtrUpperScreenWidth * wf - targetYRight;
                    const float movedCenterY = CtrUpperToMovedUpper(vp, {upper.CenterX(), upper.CenterY()}).Y;
                    mLivesIconThisFrame = {
                        true,
                        presentedRight / (kCtrUpperScreenWidth * wf),
                        movedCenterY / kCtrUpperScreenHeight,
                        (upper.Height() * placement.Scale) / kCtrUpperScreenHeight,
                    };
                }
            } else if (upper.Top >= 170.0F && upper.Bottom <= 256.0F && upper.Left >= 90.0F && upper.Right <= 310.0F) {
                if (recordStats) {
                    mMapMedalTotalMinLeftThisFrame = std::min(mMapMedalTotalMinLeftThisFrame, upper.Left);
                    mMapMedalTotalMaxRightThisFrame = std::max(mMapMedalTotalMaxRightThisFrame, upper.Right);
                    mMapMedalTotalMinTopThisFrame = std::min(mMapMedalTotalMinTopThisFrame, upper.Top);
                    mMapMedalTotalMaxBottomThisFrame = std::max(mMapMedalTotalMaxBottomThisFrame, upper.Bottom);
                }
                const bool verticalJump =
                    upper.Top < mMapMedalTotalMinTop - 6.0F || upper.Bottom > mMapMedalTotalMaxBottom + 6.0F;
                if (!verticalJump) {
                    placement.Scale = effectiveMedalScale;
                    const float medalTotalCenterY = (mMapMedalTotalMinTop + mMapMedalTotalMaxBottom) * 0.5F;
                    placement.AnchorY = medalTotalCenterY - 1.4F / medalTotalNorm;
                }
                placement.AnchorX = mMapMedalTotalMinLeft;
                placement.TargetX = statColLeft;
            }
        }
    } else if (!stretched &&
               (mUpperScene == CtrSingleScreenScene::FileSelect || mUpperScene == CtrSingleScreenScene::FileInfo) &&
               placement.Moves && placement.TargetX > 250.0F) {
        if (recordStats) {
            mFileModeBannerMinTopThisFrame = std::min(mFileModeBannerMinTopThisFrame, upper.Top);
            mFileModeBannerMaxBottomThisFrame = std::max(mFileModeBannerMaxBottomThisFrame, upper.Bottom);
        }
        if (mFileModeBannerCenterYValid &&
            upper.Top >= mFileModeBannerCenterY - 45.0F && upper.Bottom <= mFileModeBannerCenterY + 45.0F) {
            placement.AnchorY = mFileModeBannerCenterY;
        }
    }
}

// A draw of the title's 2D layer with a perspective projection: measured
// whole, and moved if the scene has a rule for where it lies. wide: it is
// stretched over the widened target with its projection narrowed.
bool CtrSingleScreenComposer::MoveUpperLayoutDraw(const DrawView& draw, bool wide, bool isLayoutRow) {
    if (!EnsureScratchDecoded(draw)) return false;
    const Sm3dlPicaDecodedDrawState& state = mScratchDecodedState;
    const NdcBounds bounds = MeasureNdc(draw, state);
    if (!bounds.Known) return false;
    const CtrLowerScreenRect upper{
        (1.0F - bounds.MaxY) * kCtrUpperTargetHalfHeight, (1.0F - bounds.MaxX) * kCtrTargetHalfWidth,
        (1.0F - bounds.MinY) * kCtrUpperTargetHalfHeight, (1.0F - bounds.MinX) * kCtrTargetHalfWidth};
    if (IsCtrUpperScreenCutsceneFrame(upper, state.VertexInput.VertexCount)) mCutsceneBarsThisFrame = true;
    if (mUpperScene == CtrSingleScreenScene::Course &&
        IsCtrUpperScreenScopeOverlay(upper, state.Textures[0].Width, state.Textures[0].Height,
                                     state.Textures[0].Enabled)) {
        mScopeOverlayThisFrame = true;
    }
    bool isTitleLogoPieceThisDraw = false;
    if (isLayoutRow) {
        NoteUpperIris(draw, state, upper);
        NoteUpperCurtain(draw, state, upper);
        NoteUpperFade(draw, state, upper);
        const bool titleLogoTex =
            state.Textures[0].Enabled &&
            IsCtrTitleLogoPicaTexture(state.Textures[0].Width, state.Textures[0].Height,
                                      state.Textures[0].Format);
        const bool unknownSplashEligible =
            mUpperScene == CtrSingleScreenScene::Unknown &&
            !mResultTransitionFromCourse && !mMapUpperHudTransition &&
            !mUpperPhotoFrameSeenThisFrame && !mPrevUpperPhotoFrameActive &&
            !mUpperBookWipeSeenThisFrame &&
            titleLogoTex;
        if (mUpperPanelScale.TitleLogo < 0.999F &&
            (mUpperScene == CtrSingleScreenScene::Title || unknownSplashEligible)) {
            const bool isCenteredShaTitle =
                upper.Width() >= 380.0F && upper.Left >= -40.0F && upper.Right <= 416.0F &&
                upper.Top >= 5.0F && upper.Bottom <= 238.0F;
            const float estimatedNativeScale =
                titleLogoTex
                    ? EstimateCtrTitleLogoNativeScale(upper, state.Textures[0].Width,
                                                      state.Textures[0].Height)
                    : 0.0F;
            if (estimatedNativeScale > 0.0F) {
                isTitleLogoPieceThisDraw = true;
                if (!mTitleLogoBlendLatchedThisFrame) {
                    mTitleLogoBlendThisFrame = ComputeCtrTitleLogoScaleBlend(estimatedNativeScale);
                    mTitleLogoBlendLatchedThisFrame = true;
                }
                if (mTitleLogoBlendThisFrame > 0.001F) {
                    mTitleCenteredLogoThisFrame = true;
                }
            } else if (isCenteredShaTitle) {
                isTitleLogoPieceThisDraw = true;
                if (!mTitleLogoBlendLatchedThisFrame) {
                    mTitleLogoBlendThisFrame = 1.0F;
                    mTitleLogoBlendLatchedThisFrame = true;
                }
                if (mTitleLogoBlendThisFrame > 0.001F) {
                    mTitleCenteredLogoThisFrame = true;
                }
            }
        }
        if (IsCtrUpperScreenModalWindowFrame(upper, state.Textures[0].Width, state.Textures[0].Height,
                                             state.Textures[0].Enabled, state.VertexInput.VertexCount)) {
            mUpperModalWindowActive = true;
            mUpperModalWindowBounds.Include({upper.Left, upper.Top});
            mUpperModalWindowBounds.Include({upper.Right, upper.Bottom});
        }
    }
    if (isLayoutRow && mUpperModalWindowActive) {
        const auto modalPlacement = PlaceCtrUpperScreenModalElement(
            upper, mUpperModalWindowBounds, state.Textures[0].Width, state.Textures[0].Height,
            state.Textures[0].Enabled, state.VertexInput.VertexCount, mUpperPanelScale.Banner);
        if (modalPlacement.Moves) {
            if (mUpperScene == CtrSingleScreenScene::Pause || mUpperScene == CtrSingleScreenScene::MapPause ||
                mScene == CtrSingleScreenScene::Window || mPauseScrimHoldFrames > 0U) {
                EmitPauseScrimBeforeUpper2d(state);
            }
            if ((mDebug || mUiDrawDumper.Enabled()) && mUpperPlaced.size() < 256U) {
                UpperPlaced placed;
                placed.Left = upper.Left;
                placed.Right = upper.Right;
                placed.Top = upper.Top;
                placed.Bottom = upper.Bottom;
                placed.Known = true;
                placed.Moved = true;
                placed.Placement.Stretch = wide;
                placed.VertexCount = state.VertexInput.VertexCount;
                if (state.Textures[0].Enabled) {
                    placed.Tex0Width = state.Textures[0].Width;
                    placed.Tex0Height = state.Textures[0].Height;
                    placed.Tex0Addr = state.Textures[0].PhysicalAddress;
                }
                mUpperPlaced.push_back(placed);
            }
            const float wf = wide ? mWideFactor : 1.0F;
            SetUpperViewport(state.Viewport, CtrUpperScreenViewportFor(modalPlacement, wf), nullptr);
            return true;
        }
    }
    const bool coveredByWindow =
        (mScene == CtrSingleScreenScene::Window || mScene == CtrSingleScreenScene::Dialog);
    const bool scopeActive = mScopeOverlayThisFrame || mLastScopeOverlay.load(std::memory_order_relaxed);
    const bool effectiveScopeActive =
        scopeActive && !(mUpperScene == CtrSingleScreenScene::Course && !coveredByWindow &&
                         UpperScopeHudHideProgress() > 0.001F);
    const float hudScale = HudScale();
    const bool hideUpperHud = HideHud() && !coveredByWindow;
    CtrSingleScreenScene effectiveUpperScene = mUpperScene;
    if (effectiveUpperScene == CtrSingleScreenScene::Unknown && mTitleCenteredLogoThisFrame &&
        !mResultTransitionFromCourse && !mMapUpperHudTransition &&
        !mUpperPhotoFrameSeenThisFrame && !mPrevUpperPhotoFrameActive &&
        !mUpperBookWipeSeenThisFrame &&
        mUpperPanelScale.TitleLogo < 0.999F && state.Textures[0].Enabled &&
        IsCtrTitleLogoPicaTexture(state.Textures[0].Width, state.Textures[0].Height,
                                  state.Textures[0].Format)) {
        effectiveUpperScene = CtrSingleScreenScene::Title;
    } else if (effectiveUpperScene == CtrSingleScreenScene::Unknown && mMapUpperHudTransition &&
        !mUpperCurtain.Active &&
        ((upper.Top >= -4.0F && upper.Bottom <= 46.0F) ||
         (upper.Left >= 318.0F && upper.Top >= 26.0F && upper.Bottom <= 108.0F) ||
         (upper.Left >= 90.0F && upper.Right <= 310.0F && upper.Top >= 200.0F && upper.Bottom <= 256.0F))) {
        effectiveUpperScene = CtrSingleScreenScene::Map;
    }
    const bool titleLogoDrawActive =
        isTitleLogoPieceThisDraw && mTitleCenteredLogoThisFrame && mTitleLogoBlendThisFrame > 0.001F;
    auto placement = PlaceCtrUpperScreenElement(effectiveUpperScene, upper, state.Textures[0].Width,
                                                state.Textures[0].Height, coveredByWindow, effectiveScopeActive,
                                                mResultTransitionFromCourse, hudScale, hideUpperHud,
                                                state.VertexInput.VertexCount, &mUpperPanelScale,
                                                titleLogoDrawActive, mUpperCurtain.Active,
                                                mUpperCurtain.RawCenterX, mTitleLogoBlendThisFrame,
                                                isTitleLogoPieceThisDraw, CourseHiddenHudElementsMask());
    if (isLayoutRow && SamplesRawCopy(state)) {
        mUpperRawCopySeenThisFrame = true;
    }
    if (mUpperScene == CtrSingleScreenScene::Pause || mUpperScene == CtrSingleScreenScene::MapPause ||
        mScene == CtrSingleScreenScene::Window || mPauseScrimHoldFrames > 0U) {
        EmitPauseScrimBeforeUpper2d(state);
    }
    RefineUpperPlacement(state, upper, hideUpperHud, hudScale, false, placement);
    if ((mDebug || mUiDrawDumper.Enabled()) && mUpperPlaced.size() < 256U) {
        UpperPlaced placed;
        placed.Left = upper.Left;
        placed.Right = upper.Right;
        placed.Top = upper.Top;
        placed.Bottom = upper.Bottom;
        placed.Known = true;
        placed.Moved = placement.Moves;
        placed.Placement.Stretch = wide;
        placed.VertexCount = state.VertexInput.VertexCount;
        if (state.Textures[0].Enabled) {
            placed.Tex0Width = state.Textures[0].Width;
            placed.Tex0Height = state.Textures[0].Height;
            placed.Tex0Addr = state.Textures[0].PhysicalAddress;
        }
        mUpperPlaced.push_back(placed);
    }
    if (placement.Hidden) {
        mDropUpperDraw = true;
        return true;
    }
    if (!placement.Moves) return false;
    const float wf = wide ? mWideFactor : 1.0F;
    CtrHudViewportLinear hudLinear{};
    if (!mUpperCurtain.Active &&
        (effectiveUpperScene == CtrSingleScreenScene::Course || effectiveUpperScene == CtrSingleScreenScene::Pause ||
         effectiveUpperScene == CtrSingleScreenScene::Map || effectiveUpperScene == CtrSingleScreenScene::MapPause ||
         (effectiveUpperScene == CtrSingleScreenScene::Unknown && mResultTransitionFromCourse))) {
        auto p1 = PlaceCtrUpperScreenElement(effectiveUpperScene, upper, state.Textures[0].Width,
                                             state.Textures[0].Height, coveredByWindow, effectiveScopeActive,
                                             mResultTransitionFromCourse, 1.0F, false, state.VertexInput.VertexCount,
                                             &mUpperPanelScale, mTitleCenteredLogoThisFrame, mUpperCurtain.Active,
                                             mUpperCurtain.RawCenterX);
        auto p0 = PlaceCtrUpperScreenElement(effectiveUpperScene, upper, state.Textures[0].Width,
                                             state.Textures[0].Height, coveredByWindow, effectiveScopeActive,
                                             mResultTransitionFromCourse, 0.75F, false, state.VertexInput.VertexCount,
                                             &mUpperPanelScale, mTitleCenteredLogoThisFrame, mUpperCurtain.Active,
                                             mUpperCurtain.RawCenterX);
        RefineUpperPlacement(state, upper, false, 1.0F, false, p1, false);
        RefineUpperPlacement(state, upper, false, 0.75F, false, p0, false);
        if (p1.Moves && p0.Moves) {
            const bool hideable =
                (effectiveUpperScene == CtrSingleScreenScene::Course ||
                 effectiveUpperScene == CtrSingleScreenScene::Map) &&
                !coveredByWindow;
            hudLinear =
                BuildHudViewportLinear(FloatUpperViewportFor(p1, wf), FloatUpperViewportFor(p0, wf), hideable);
        }
    }
    SetUpperViewport(state.Viewport, CtrUpperScreenViewportFor(placement, wf), &hudLinear);
    return true;
}

void CtrSingleScreenComposer::PlaceUpperDraw(const DrawView& draw) {
    constexpr uint16_t kVertexMainOffsetRegister = 0x2BAU;
    constexpr uint16_t kVertexOutputMaskRegister = 0x2BDU;
    const auto& registers = draw.Registers;
    const auto& shader = draw.VertexShader;
    // Position output register and its components from the output map, as
    // FindPositionOutput (identity components only).
    // Without widescreen this runs only for a scene that moves 2D pieces of
    // the upper screen (PlacesUpperDraws); nothing is told to the queue then
    // except such a move.
    const bool wide = mWideFactor > 1.0F;
    const bool movesUpper = mMeasureEveryUpperLayoutDraw || UpperRuleMayApply(registers);
    mDropUpperDraw = false;
    mUpperFlatCandidate = false;
    uint32_t positionRegister = 0xFFU;
    {
        uint32_t outputMask = registers[kVertexOutputMaskRegister] & 0xFFFFU;
        unsigned mapIndex = 0;
        while (outputMask != 0U && mapIndex < 7U) {
            const unsigned reg = static_cast<unsigned>(std::countr_zero(outputMask));
            outputMask &= outputMask - 1U;
            const uint32_t map = registers[kOutputMapRegister + mapIndex++];
            if ((map & 0x1F1F1F1FU) == 0x03020100U) {
                positionRegister = reg;
                break;
            }
        }
    }
    const uint32_t entryPoint = registers[kVertexMainOffsetRegister] & 0xFFFFU;
    const size_t words = shader.ProgramWordCount;
    ProjectionRows rows;
    if (positionRegister != 0xFFU && words != 0U && words <= shader.Program.size()) {
        const uint64_t progId = shader.Program.MutationIdentity();
        const uint64_t swizId = shader.Swizzles.MutationIdentity();
        if (mLastProjectionLookup.Valid &&
            mLastProjectionLookup.ProgramIdentity == progId &&
            mLastProjectionLookup.SwizzleIdentity == swizId &&
            mLastProjectionLookup.ProgramWordCount == words &&
            mLastProjectionLookup.SwizzleWordCount == shader.SwizzleWordCount &&
            mLastProjectionLookup.EntryPoint == entryPoint &&
            mLastProjectionLookup.PositionRegister == positionRegister) {
            rows = mLastProjectionLookup.Rows;
        } else {
            // Enough of the program to tell the handful a title uses apart.
            uint64_t fingerprint = (uint64_t{words} << 48U) ^ (uint64_t{entryPoint} << 32U) ^
                                   (uint64_t{positionRegister} << 44U) ^ shader.SwizzleWordCount;
            const auto mix = [&](size_t index) {
                fingerprint = (fingerprint ^ shader.Program[std::min(index, words - 1U)]) * 0x9E3779B97F4A7C15ULL;
            };
            mix(entryPoint);
            mix(words - 1U);
            mix(words / 2U);
            mix(words / 3U);
            mix(0U);
            const auto cached = std::find_if(mProjectionRows.begin(), mProjectionRows.end(),
                                             [&](const auto& entry) { return entry.Fingerprint == fingerprint; });
            if (cached != mProjectionRows.end()) {
                rows = *cached;
            } else {
                const auto found =
                    FindCtrProjectionRows({shader.Program.data(), words},
                                       {shader.Swizzles.data(),
                                        std::min<size_t>(shader.SwizzleWordCount, shader.Swizzles.size())},
                                       positionRegister);
                rows.Fingerprint = fingerprint;
                rows.Found = found.Found;
                rows.FirstRow = found.FirstRow;
                rows.Selector = found.Selector;
                if (mProjectionRows.size() >= 64U) mProjectionRows.clear();
                mProjectionRows.push_back(rows);
                if (mDebug) {
                    std::fprintf(stderr,
                                 "SM3DL_SINGLE_SCREEN vertex program words=%zu entry=%u: projection rows %s c%u\n",
                                 words, entryPoint, rows.Found ? "at" : "not found,", rows.FirstRow);
                }
            }
            mLastProjectionLookup = {progId, swizId, words, shader.SwizzleWordCount,
                                     entryPoint, positionRegister, rows, true};
        }
    }
    if (rows.Found) {
        // w = dot(row3, position): a perspective projection takes it from
        // the position's x, y or z, an orthographic one from its 1.
        const auto& wRow = draw.FloatUniforms[rows.FirstRow + 3U];
        const bool perspective = wRow[rows.Selector[0]] != 0.0F || wRow[rows.Selector[1]] != 0.0F ||
                                 wRow[rows.Selector[2]] != 0.0F;
        if (perspective) {
            mUpperFlatCandidate = CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow);
            if (mUpperFlatCandidate) {
                mUpper2dLayoutSeenThisFrame = true;
            }
            if (rows.FirstRow == 86U && TitleParallaxActive() && mStereoOffset.has_value()) {
                // Latch once per frame so every 3D draw in the frame shares the
                // exact same camera phase (zero intra-frame shear).
                if (!mTitleParallaxFrameWeightLatched) {
                    const double seconds = std::chrono::duration<double>(
                                               std::chrono::steady_clock::now().time_since_epoch())
                                               .count();
                    mTitleParallaxFrameWeight = ComputeTitleParallaxWeight(seconds);
                    mTitleParallaxFrameWeightLatched = true;
                }
                const float weight = mTitleParallaxFrameWeight;
                CameraRows add{};
                for (size_t row = 0; row < add.size(); ++row)
                    for (size_t component = 0; component < 4U; ++component)
                        add[row][component] = (*mStereoOffset)[row][component] * weight;
                mQueue.AddToNextDrawVertexUniformRows(86U, add);
            }
#if !defined(__SWITCH__)
            if (!mUpperFlatCandidate) DumpParticleRows(draw);
            // SM3DL_UPPER_DRAW_DUMP=1: the viewport, scissor and vertex
            // count of every perspective draw of the upper pass on the map,
            // each distinct combination once (to find a model the game draws
            // into a piece of its 2D layer, like the stored item's).
            static const bool dumpUpper = [] {
                const char* value = std::getenv("SM3DL_UPPER_DRAW_DUMP");
                return value != nullptr && value[0] == '1';
            }();
            if (dumpUpper && mUpperScene == CtrSingleScreenScene::Map) {
                Sm3dlPicaDecodedDrawState dumped;
                if (DecodeSm3dlPicaDrawState(registers, draw.Indexed, dumped, nullptr)) {
                    static std::vector<std::array<int, 10>> seen;
                    const std::array<int, 10> key{
                        static_cast<int>(dumped.Viewport.HalfWidth), static_cast<int>(dumped.Viewport.HalfHeight),
                        dumped.Viewport.CornerX, dumped.Viewport.CornerY, static_cast<int>(dumped.Scissor.Mode),
                        static_cast<int>(dumped.Scissor.X1), static_cast<int>(dumped.Scissor.Y1),
                        static_cast<int>(dumped.Scissor.X2), static_cast<int>(dumped.Scissor.Y2),
                        static_cast<int>(rows.FirstRow) +
                            1000 * static_cast<int>(std::lround(
                                       (draw.FloatUniforms[rows.FirstRow][0] * 7.0F +
                                        draw.FloatUniforms[rows.FirstRow][3] * 13.0F +
                                        draw.FloatUniforms[rows.FirstRow + 1U][1] * 17.0F +
                                        draw.FloatUniforms[rows.FirstRow + 1U][3] * 19.0F) *
                                       100.0F))};
                    if (std::find(seen.begin(), seen.end(), key) == seen.end() && seen.size() < 200U) {
                        seen.push_back(key);
                        std::fprintf(stderr,
                                     "SM3DL_UPPER_DRAW viewport half=%dx%d corner=(%d,%d) scissor mode=%d "
                                     "(%d,%d)-(%d,%d) projection_row=%d vertices=%u\n",
                                     key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7], key[8], key[9],
                                     static_cast<unsigned>(dumped.VertexInput.VertexCount));
                        for (unsigned row = 0; row < 4U; ++row) {
                            const auto& r = draw.FloatUniforms[rows.FirstRow + row];
                            std::fprintf(stderr, "    row %u: %.4f %.4f %.4f %.4f\n", row, r[0], r[1], r[2], r[3]);
                        }
                    }
                    // Draws that lie wholly in the upper right quarter: where
                    // they are and their vertex program's other rows.
                    static unsigned printed = 0;
                    const NdcBounds b = MeasureNdc(draw, dumped);
                    if (b.Known && printed < 60U) {
                        const float left = (1.0F - b.MaxY) * kCtrUpperTargetHalfHeight;
                        const float right = (1.0F - b.MinY) * kCtrUpperTargetHalfHeight;
                        const float top = (1.0F - b.MaxX) * kCtrTargetHalfWidth;
                        const float bottom = (1.0F - b.MinX) * kCtrTargetHalfWidth;
                        if (rows.FirstRow >= 4U && left > 280.0F && bottom < 130.0F && right < 420.0F && top > 0.0F) {
                            ++printed;
                            std::fprintf(stderr,
                                         "SM3DL_UPPER_DRAW corner piece rect=(%.1f,%.1f)-(%.1f,%.1f) vertices=%u "
                                         "program_words=%zu entry=%u tex0=%ux%u depth_test=%d\n",
                                         left, top, right, bottom,
                                         static_cast<unsigned>(dumped.VertexInput.VertexCount), words, entryPoint,
                                         static_cast<unsigned>(dumped.Textures[0].Width),
                                         static_cast<unsigned>(dumped.Textures[0].Height),
                                         static_cast<int>(dumped.Viewport.ZBuffering));
                            for (unsigned row = 0; row < 12U; ++row) {
                                const auto& r = draw.FloatUniforms[rows.FirstRow - 4U + row];
                                std::fprintf(stderr, "    c%u: %.4f %.4f %.4f %.4f\n", rows.FirstRow - 4U + row, r[0],
                                             r[1], r[2], r[3]);
                            }
                        }
                    }
                }
            }
#endif
            // The title's 2D layer has a perspective projection too: its
            // pieces take the scene's upper-screen rule, if it has one.
            const bool layoutPiece =
                movesUpper && CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow) &&
                MoveUpperLayoutDraw(draw, wide, /*isLayoutRow=*/true);
            // CounterCoin's pickup shine (2DCoinGet starburst + sparkles) is
            // emitted by nw::eft after 2D layout draws through LayoutCamera at
            // c86..c92 (2-attribute 32x32 depth-non-writing billboards, <= 48
            // vertices) over the native top-left coin icon. Relocate it with
            // the moved coin counter so the sparkle follows the compact HUD.
            bool coinShinePiece = false;
            constexpr uint16_t kVertexCountRegister = 0x228U;
            if (!layoutPiece && movesUpper && mUpper2dLayoutSeenThisFrame && rows.FirstRow == 86U &&
                (mUpperScene == CtrSingleScreenScene::Course || mUpperScene == CtrSingleScreenScene::Pause) &&
                registers[kVertexCountRegister] <= 48U &&
                IsSm3dlLayoutEffectCamera(draw.FloatUniforms) &&
                EnsureScratchDecoded(draw)) {
                const auto& st = mScratchDecodedState;
                if (!st.OutputMerger.Depth.WriteEnabled && st.VertexInput.AttributeCount == 2U &&
                    st.Textures[0].Enabled && st.Textures[0].Width == 32U && st.Textures[0].Height == 32U) {
                    coinShinePiece = MoveUpperLayoutDraw(draw, wide, /*isLayoutRow=*/false);
                }
            }
            // The world map's stored item: a model (744 vertices for the
            // Super Leaf) drawn into the white disc at the top right through
            // a camera of its own, about eight times narrower than the
            // scene's (projection scale 22.9 against 2.75) and 8,000 units
            // away. The disc is a 2D piece that the map's rule halves; the
            // model takes the same rule, or it stays at full size beside the
            // disc (the owner's fifth console run). Only such a narrow camera
            // is measured.
            if (!layoutPiece && !coinShinePiece && !CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow) &&
                (mUpperScene == CtrSingleScreenScene::Map || mUpperScene == CtrSingleScreenScene::MapPause)) {
                constexpr float kNarrowCameraScale = 8.0F;
                const auto& xRow = draw.FloatUniforms[rows.FirstRow];
                const float scale = std::max({std::fabs(xRow[rows.Selector[0]]), std::fabs(xRow[rows.Selector[1]]),
                                              std::fabs(xRow[rows.Selector[2]])});
                if (scale >= kNarrowCameraScale) (void)MoveUpperLayoutDraw(draw, wide, /*isLayoutRow=*/false);
            }
            if (mDropUpperDraw) return;
            const bool inCourseCameraScene =
                mUpperScene == CtrSingleScreenScene::Course ||
                mUpperScene == CtrSingleScreenScene::Pause;
            const bool cutsceneBarsActive =
                mCutsceneBarsThisFrame || mLastUpperCutsceneBars ||
                mLastCutsceneBars.load(std::memory_order_relaxed);
            const bool applyCourseCamera =
                inCourseCameraScene && !cutsceneBarsActive &&
                !CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow) && !coinShinePiece;
            const float zoomBlend = applyCourseCamera ? mCutsceneCameraZoomBlend : 0.0F;
            const float targetCamZoom = mCourseCameraZoom.load(std::memory_order_relaxed);
            const float targetCamPitch = mCourseCameraPitch.load(std::memory_order_relaxed);
            const float camZoom = applyCourseCamera
                                      ? (1.0F + (targetCamZoom - 1.0F) * zoomBlend)
                                      : 1.0F;
            const float camPitch = applyCourseCamera
                                       ? (targetCamPitch * zoomBlend)
                                       : 0.0F;
            if (!wide && camZoom == 1.0F && camPitch == 0.0F) return;
            // Stretched over the widened target; the row of the presented
            // horizontal axis (clip y on the rotated screen) shrinks by the
            // same factor, so the scene keeps its proportions and shows more
            // at the sides.
            if (wide) {
                mQueue.SetNextDrawWidescreen(1U, 0.0F);
            }
            // Except quads placed in front of the camera to span the native
            // view from side to side exactly (a fade, a backdrop, the black
            // bars of a cutscene): widened, they would stop short of the
            // sides. They are stretched with the picture instead. So are
            // quads that span it from top to bottom and lie wholly beside
            // it: the wipe curtain the game keeps there (title, file select,
            // map; 6 vertices, y 1.04 to 5.0) would show its edge in the
            // extra width; stretched, it stays outside as on a 3DS. A quad
            // partly in view keeps the widened projection, so it stays
            // aligned with the scene (the last castle has 12-vertex quads of
            // full height beside the view).
            constexpr uint32_t kMaximumScreenQuadVertices = 12U;
            constexpr uint32_t kScreenWindowFrameVertices = 24U;
            bool fillsView = false;
            const uint32_t vertexCount = registers[kVertexCountRegister];
            const bool isLayoutProj = CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow);
            const bool irisActive =
                mUpperIris.RadiusY > 0.0F || mPrevUpperIris.RadiusY > 0.0F;
            const bool photoCardScene =
                wide && isLayoutProj && !coinShinePiece &&
                (mUpperScene == CtrSingleScreenScene::PhotoAlbumMenu ||
                 mUpperPhotoFrameSeenThisFrame || mPrevUpperPhotoFrameActive ||
                 mUpperBookWipeSeenThisFrame);
            // On a story/album postcard, character layers (PicLuigi, PicKoopa,
            // PicTeresa, etc. using 128x128/128x256/256x256 sprites) draw before
            // the white WinFrame (mUpperPhotoFrameSeenThisFrame), while the
            // closing iris wipe (WinWipeRingC + WinWipeRingLT) draws after it.
            // Keep pre-WinFrame postcard layers stretched with photoCardScene so
            // pressing A never snaps characters horizontally by 15/16 mid-fade.
            const bool irisMaskPhase =
                irisActive && (!photoCardScene || mUpperPhotoFrameSeenThisFrame ||
                               mUpperIris.RadiusY > 0.0F);
            if (!coinShinePiece &&
                !(layoutPiece &&
                  (mUpperModalWindowActive || mTitleCenteredLogoThisFrame ||
                   mUpperScene == CtrSingleScreenScene::Title ||
                   mUpperScene == CtrSingleScreenScene::FileSelect ||
                   mUpperScene == CtrSingleScreenScene::FileInfo)) &&
                (vertexCount <= kMaximumScreenQuadVertices ||
                 (vertexCount == kScreenWindowFrameVertices && isLayoutProj))) {
                if (EnsureScratchDecoded(draw)) {
                    const auto& st = mScratchDecodedState;
                    if (vertexCount == kScreenWindowFrameVertices) {
                        // A 1-frame nw::lyt::Window border matching the exact 400x240
                        // native screen (e.g. cutscene photo white WinFrame: 24 vertices,
                        // hollow 4-bar border whose inner vertices sit inside the screen,
                        // so cornersOnly MUST be false). Stretching it (and all sibling
                        // photo layers) to 16:9 keeps characters, parallax backgrounds,
                        // and the white frame locked in exact registration with zero
                        // sidebars or sliced sprites. Oversized WinWipeRing iris frames
                        // exceed +/-1.05 NDC and stay excluded.
                        const bool frameTexOk =
                            !st.Textures[0].Enabled ||
                            (st.Textures[0].Width <= 32U && st.Textures[0].Height <= 32U);
                        if (frameTexOk) {
                            const NdcBounds bounds = MeasureNdc(draw, st, /*cornersOnly=*/false);
                            const bool isExactPhotoFrame =
                                bounds.Known &&
                                bounds.MinY <= -0.99F && bounds.MinY >= -1.03F &&
                                bounds.MaxY >= 0.99F && bounds.MaxY <= 1.03F &&
                                bounds.MinX <= -0.99F && bounds.MinX >= -1.03F &&
                                bounds.MaxX >= 0.99F && bounds.MaxX <= 1.03F;
                            if (isExactPhotoFrame) {
                                mUpperPhotoFrameSeenThisFrame = true;
                                fillsView = true;
                            }
                        }
                    } else if ((irisMaskPhase || (photoCardScene && mUpperPhotoFrameSeenThisFrame)) &&
                               isLayoutProj &&
                               st.Textures[0].Enabled && !st.Textures[1].Enabled && !st.Textures[2].Enabled &&
                               (st.Textures[0].Format == 11U || st.Textures[0].Format == 8U) &&
                               ((st.Textures[0].Width == 128U &&
                                 (st.Textures[0].Height == 128U || st.Textures[0].Height == 256U)) ||
                                (st.Textures[0].Width == 256U && st.Textures[0].Height == 256U))) {
                        // Keep the 128x128 / 128x256 / 256x256 A4/A8 iris ring center unstretched so it
                        // matches the 24-vertex outer black frame (which always takes 1/mWideFactor)
                        // at every radius without horizontal overlap bars or ovalizing, including on
                        // Frame 0 of WinWipeRing::DrawContent() right after WinFrame before DrawFrame()
                        // arms mUpperIris, while never misclassifying ETC1A4 (format 13) postcard
                        // character sprites as iris masks.
                        fillsView = false;
                    } else if (photoCardScene) {
                        // Photo Album & story cutscene photo cards: stretch every layout
                        // layer (PicBG, PicBody, PicKuribo, PicPeach, PicLeaf, WinFrame,
                        // PicFlash) together by the same 16:9 factor so parallax artwork
                        // and foreground sprites stay aligned cleanly inside WinFrame.
                        fillsView = true;
                    } else {
                        // WipeBook's PicBookCover is a 16x16 textured 6-vertex quad
                        // spanning y=-30..270 (NDC X +/-1.25) drawn before its sibling
                        // emblem/border/corner panes. Measure with cornersOnly=false
                        // because while sliding in horizontally its leading edge sits
                        // inside (-1, +1) NDC Y, where cornersOnly bails out early.
                        const bool mayBeBookCover =
                            wide && isLayoutProj && !irisMaskPhase && vertexCount <= 6U &&
                            st.Textures[0].Enabled && st.Textures[0].Width == 16U &&
                            st.Textures[0].Height == 16U;
                        const NdcBounds bounds = MeasureNdc(draw, st, /*cornersOnly=*/!mayBeBookCover);
                        const bool isBookCoverWipe =
                            mayBeBookCover && bounds.Known &&
                            bounds.MinX <= -1.20F && bounds.MaxX >= 1.20F;
                        if (isBookCoverWipe) {
                            mUpperBookWipeSeenThisFrame = true;
                            fillsView = true;
                        } else {
                            fillsView = bounds.Known &&
                                        ((bounds.MinY <= -0.995F && bounds.MaxY >= 0.995F) ||
                                         (bounds.MinX <= -0.995F && bounds.MaxX >= 0.995F &&
                                          (bounds.MinY >= 1.0F || bounds.MaxY <= -1.0F)) ||
                                         (isLayoutProj && !irisMaskPhase &&
                                          (bounds.MinY >= 0.995F || bounds.MaxY <= -0.995F)));
                        }
                    }
                }
            } else if (photoCardScene && !irisMaskPhase) {
                fillsView = true;
            }
            if (!fillsView && wide && isLayoutProj && !coinShinePiece && !irisMaskPhase &&
                vertexCount > kMaximumScreenQuadVertices && vertexCount <= 256U &&
                EnsureScratchDecoded(draw)) {
                const NdcBounds bounds = MeasureNdc(draw, mScratchDecodedState, /*cornersOnly=*/false);
                if (bounds.Known && (bounds.MinY >= 0.995F || bounds.MaxY <= -0.995F)) {
                    fillsView = true;
                }
            }
            if (fillsView) {
                if (CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow) &&
                    EnsureScratchDecoded(draw) && SamplesRawCopy(mScratchDecodedState)) {
                    mUpperRawCopySeenThisFrame = true;
                }
                if (wide) ++mWideViewFillingQuads;
            } else {
                bool skipCameraForPostProcess = false;
                if ((camZoom != 1.0F || camPitch != 0.0F) && EnsureScratchDecoded(draw)) {
                    skipCameraForPostProcess = SamplesRawCopy(mScratchDecodedState);
                }
                if ((camZoom == 1.0F && camPitch == 0.0F) || skipCameraForPostProcess) {
                    if (wide) {
                        mQueue.ScaleNextDrawVertexUniformRow(static_cast<uint8_t>(rows.FirstRow + 1U),
                                                             1.0F / mWideFactor);
                    }
                } else {
                    mQueue.TransformNextDrawProjectionRows(rows.FirstRow, camZoom, camPitch,
                                                           camZoom / mWideFactor);
                }
            }
            if (wide) ++mWidePerspectiveDraws;
            return;
        }
        if (!CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow)) {
            // Orthographic draw through a 3D-scene projection shader (c86+,
            // e.g. SM3DL's multi-hundred-draw TitleStage shader/model warmup
            // pass or an orthographic 3D mesh): not a 2D nw::lyt UI element.
            // Small <= 12-vertex quads still fall through to the 2D path in
            // case a 3D shader draws a fullscreen post-process quad.
            constexpr uint16_t kVertexCountRegister = 0x228U;
            constexpr uint32_t kMaximumOrtho3dQuadVertices = 12U;
            if (registers[kVertexCountRegister] > kMaximumOrtho3dQuadVertices) {
                mUpperFlatCandidate = false;
                if (wide) {
                    mQueue.SetNextDrawWidescreen(1U, 0.0F);
                    mQueue.ScaleNextDrawVertexUniformRow(
                        static_cast<uint8_t>(rows.FirstRow + 1U), 1.0F / mWideFactor);
                    ++mWidePerspectiveDraws;
                }
                return;
            }
        }
    } else if (wide) {
        ++mWideUnknownProgramDraws;
    }
    // A 2D draw (or a program whose projection was not found): measured.
    UpperPlaced placed;
    if (!EnsureScratchDecoded(draw)) {
        if (wide) mQueue.SetNextDrawWidescreen(2U, 0.0F);
        return;
    }
    const Sm3dlPicaDecodedDrawState& state = mScratchDecodedState;
    if (rows.Found && CtrSingleScreenIsLayoutProjectionRow(rows.FirstRow) &&
        !state.OutputMerger.Stencil.Enabled) {
        mUpper2dLayoutSeenThisFrame = true;
    }
    placed.VertexCount = state.VertexInput.VertexCount;
    mUpperFlatCandidate = true;
    bool placedPerspective = false;
    if (SamplesRawCopy(state)) {
        // A captured frame (screen wipe): the copy holds the whole widened
        // picture (already carrying any hoisted pause scrim baked into it).
        placed.Placement.Stretch = true;
        mUpperRawCopySeenThisFrame = true;
    } else {
        const NdcBounds bounds = MeasureNdc(draw, state);
        placed.Known = bounds.Known;
        placedPerspective = bounds.Perspective;
        if (bounds.FarOutside && CtrSingleScreenFarSamplingEnabled()) {
            // Not seen in any picture: its flat rows are not tracked.
            mUpperFlatCandidate = false;
            ++mFlatFarSkipped;
        }
        if (bounds.Known) {
            placed.Left = (1.0F - bounds.MaxY) * kCtrUpperTargetHalfHeight;
            placed.Right = (1.0F - bounds.MinY) * kCtrUpperTargetHalfHeight;
            placed.Top = (1.0F - bounds.MaxX) * kCtrTargetHalfWidth;
            placed.Bottom = (1.0F - bounds.MinX) * kCtrTargetHalfWidth;
        }
        // Perspective through a program whose projection rows were not
        // found: stretched with the scene (6.7% wider at 16:9) rather than
        // cut at the native picture's sides.
        if (bounds.Perspective || !bounds.Known) {
            // Also what could not be measured: stretched 6.7% is less wrong
            // than a full-screen layer that stops at the native picture.
            placed.Placement.Stretch = true;
        } else if (state.OutputMerger.Stencil.Enabled) {
            // Stencil-tested upper-screen quads (such as SM3DL's shadow-volume
            // darken pass) belong to the 3D scene: near-fullscreen quads
            // stretch edge-to-edge across 16:9, while sub-fullscreen bounding
            // quads stay centered in 5:3 registration (Shift = 0, never edge-
            // anchored to HUD corners).
            placed.Placement.Stretch =
                placed.Left <= 6.0F && placed.Right >= kCtrUpperScreenWidth - 6.0F;
            placed.Placement.Shift = 0.0F;
        } else {
            placed.Placement = PlaceCtrWidescreenElement(placed.Known, placed.Left, placed.Right);
            // Sides only in a level, where the upper screen's own 2D pieces
            // are the HUD (coins, timer). Elsewhere a title, a panel or a
            // line of text may be several draws that must stay together.
            if (mScene != CtrSingleScreenScene::Course && mScene != CtrSingleScreenScene::Pause) {
                placed.Placement.Shift = 0.0F;
            }
        }
    }
    if (placed.Known &&
        IsCtrUpperScreenCutsceneFrame(CtrLowerScreenRect{placed.Left, placed.Top, placed.Right, placed.Bottom},
                                      placed.VertexCount)) {
        mCutsceneBarsThisFrame = true;
    }
    if (placed.Known && mUpperScene == CtrSingleScreenScene::Course &&
        IsCtrUpperScreenScopeOverlay(CtrLowerScreenRect{placed.Left, placed.Top, placed.Right, placed.Bottom},
                                     state.Textures[0].Width, state.Textures[0].Height,
                                     state.Textures[0].Enabled)) {
        mScopeOverlayThisFrame = true;
    }
    if (placed.Known && !placedPerspective) {
        const CtrLowerScreenRect upperRect{placed.Left, placed.Top, placed.Right, placed.Bottom};
        NoteUpperIris(draw, state, upperRect);
        NoteUpperCurtain(draw, state, upperRect);
        if (IsCtrUpperScreenModalWindowFrame(upperRect, state.Textures[0].Width, state.Textures[0].Height,
                                             state.Textures[0].Enabled, placed.VertexCount)) {
            mUpperModalWindowActive = true;
            mUpperModalWindowBounds.Include({upperRect.Left, upperRect.Top});
            mUpperModalWindowBounds.Include({upperRect.Right, upperRect.Bottom});
        }
        // Pin WinWipeRingC (128x128), WipeMario (128x256), and WipeLuigi
        // (256x256) iris center quads to WidePlacement = 1, Shift = 0 so
        // off-center shrinking irises never flip WideCanvasShift 0 -> +/-1
        // or separate from WinWipeRingLT mid-wipe.
        const bool irisActive =
            mUpperIris.RadiusY > 0.0F || mPrevUpperIris.RadiusY > 0.0F;
        if (irisActive && state.Textures[0].Enabled &&
            !state.Textures[1].Enabled && !state.Textures[2].Enabled &&
            (state.Textures[0].Format == 11U || state.Textures[0].Format == 8U) &&
            ((state.Textures[0].Width == 128U &&
              (state.Textures[0].Height == 128U || state.Textures[0].Height == 256U)) ||
             (state.Textures[0].Width == 256U && state.Textures[0].Height == 256U)) &&
            placed.VertexCount <= 12U) {
            const float w = placed.Right - placed.Left;
            const float h = placed.Bottom - placed.Top;
            if (w > 0.0F && h > 0.0F &&
                std::fabs(w - h) <= std::max(4.0F, 0.1F * std::max(w, h))) {
                placed.Placement.Stretch = true;
                placed.Placement.Shift = 0.0F;
            }
        }
    }
    // A scene's rule for pieces of the upper screen's 2D layer.
    if ((mUpperScene == CtrSingleScreenScene::Pause || mUpperScene == CtrSingleScreenScene::MapPause ||
         mScene == CtrSingleScreenScene::Window || mPauseScrimHoldFrames > 0U) &&
        placed.Known && !placed.Placement.Stretch) {
        EmitPauseScrimBeforeUpper2d(state);
    }
    const bool coveredByWindow =
        (mScene == CtrSingleScreenScene::Window || mScene == CtrSingleScreenScene::Dialog);
    const bool hideUpperHud = HideHud() && !coveredByWindow;
    const bool checkStretchedMapStrip = hideUpperHud && mUpperScene == CtrSingleScreenScene::Map;
    bool modalOrthoMoved = false;
    if (!state.OutputMerger.Stencil.Enabled && movesUpper && placed.Known && !placedPerspective &&
        mUpperModalWindowActive) {
        const CtrLowerScreenRect upper{placed.Left, placed.Top, placed.Right, placed.Bottom};
        const auto modalPlacement = PlaceCtrUpperScreenModalElement(
            upper, mUpperModalWindowBounds, state.Textures[0].Width, state.Textures[0].Height,
            state.Textures[0].Enabled, placed.VertexCount);
        if (modalPlacement.Moves) {
            placed.Placement.Stretch = false;
            placed.Placement.Shift = 0.0F;
            SetUpperViewport(state.Viewport, CtrUpperScreenViewportFor(modalPlacement), nullptr);
            placed.Moved = true;
            modalOrthoMoved = true;
        }
    }
    if (!state.OutputMerger.Stencil.Enabled && !placedPerspective && !modalOrthoMoved && movesUpper && placed.Known &&
        (!placed.Placement.Stretch || checkStretchedMapStrip)) {
        const bool scopeActive = mScopeOverlayThisFrame || mLastScopeOverlay.load(std::memory_order_relaxed);
        const bool effectiveScopeActive =
            scopeActive && !(mUpperScene == CtrSingleScreenScene::Course && !coveredByWindow &&
                             UpperScopeHudHideProgress() > 0.001F);
        const float hudScale = HudScale();
        const CtrLowerScreenRect upper{placed.Left, placed.Top, placed.Right, placed.Bottom};
        CtrSingleScreenScene effectiveUpperScene = mUpperScene;
        if (effectiveUpperScene == CtrSingleScreenScene::Unknown && mMapUpperHudTransition &&
            !mUpperCurtain.Active &&
            ((upper.Top >= -4.0F && upper.Bottom <= 46.0F) ||
             (upper.Left >= 318.0F && upper.Top >= 26.0F && upper.Bottom <= 108.0F) ||
             (upper.Left >= 90.0F && upper.Right <= 310.0F && upper.Top >= 200.0F && upper.Bottom <= 256.0F))) {
            effectiveUpperScene = CtrSingleScreenScene::Map;
        }
        auto placement = PlaceCtrUpperScreenElement(
            effectiveUpperScene, upper, state.Textures[0].Width, state.Textures[0].Height, coveredByWindow,
            effectiveScopeActive, mResultTransitionFromCourse, hudScale, hideUpperHud, placed.VertexCount,
            nullptr, false, mUpperCurtain.Active, mUpperCurtain.RawCenterX, 1.0F, false,
            CourseHiddenHudElementsMask());
        RefineUpperPlacement(state, upper, hideUpperHud, hudScale, placed.Placement.Stretch, placement);
        if (placement.Hidden) {
            mDropUpperDraw = true;
            return;
        }
        if (!placed.Placement.Stretch && placement.Moves) {
            CtrHudViewportLinear hudLinear{};
            if (!mUpperCurtain.Active &&
                (effectiveUpperScene == CtrSingleScreenScene::Course ||
                 effectiveUpperScene == CtrSingleScreenScene::Pause ||
                 effectiveUpperScene == CtrSingleScreenScene::Map ||
                 effectiveUpperScene == CtrSingleScreenScene::MapPause ||
                 (effectiveUpperScene == CtrSingleScreenScene::Unknown && mResultTransitionFromCourse))) {
                auto p1 = PlaceCtrUpperScreenElement(effectiveUpperScene, upper, state.Textures[0].Width,
                                                     state.Textures[0].Height, coveredByWindow, effectiveScopeActive,
                                                     mResultTransitionFromCourse, 1.0F, false, placed.VertexCount,
                                                     nullptr, false, mUpperCurtain.Active, mUpperCurtain.RawCenterX);
                auto p0 = PlaceCtrUpperScreenElement(effectiveUpperScene, upper, state.Textures[0].Width,
                                                     state.Textures[0].Height, coveredByWindow, effectiveScopeActive,
                                                     mResultTransitionFromCourse, 0.75F, false, placed.VertexCount,
                                                     nullptr, false, mUpperCurtain.Active, mUpperCurtain.RawCenterX);
                RefineUpperPlacement(state, upper, false, 1.0F, false, p1, false);
                RefineUpperPlacement(state, upper, false, 0.75F, false, p0, false);
                if (p1.Moves && p0.Moves) {
                    const bool hideable =
                        (effectiveUpperScene == CtrSingleScreenScene::Course ||
                         effectiveUpperScene == CtrSingleScreenScene::Map) &&
                        !coveredByWindow;
                    hudLinear = BuildHudViewportLinear(FloatUpperViewportFor(p1, 1.0F), FloatUpperViewportFor(p0, 1.0F),
                                                       hideable);
                }
            }
            SetUpperViewport(state.Viewport, CtrUpperScreenViewportFor(placement), &hudLinear);
            if (placement.WideSide != 0.0F) placed.Placement.Shift = placement.WideSide;
            placed.Moved = true;
        }
    }
    if (wide) {
        if (placed.Placement.Stretch) mQueue.SetNextDrawWidescreen(1U, 0.0F);
        // Presented left is the end of the target's Y axis.
        else mQueue.SetNextDrawWidescreen(2U, -placed.Placement.Shift);
    }
    if ((mDebug || mUiDrawDumper.Enabled()) && mUpperPlaced.size() < 256U) {
        if (state.Textures[0].Enabled) {
            placed.Tex0Width = state.Textures[0].Width;
            placed.Tex0Height = state.Textures[0].Height;
            placed.Tex0Addr = state.Textures[0].PhysicalAddress;
        }
        mUpperPlaced.push_back(placed);
    }
}

// compose false: the frame is still being learned; the draw is measured for
// the scene and forwarded as it is.
template <typename SubmitFn>
bool CtrSingleScreenComposer::HandleLowerDraw(const DrawView& draw, bool compose, SubmitFn&& submit,
                                              std::string* error) {
    if (!EnsureScratchDecoded(draw)) {
        if (SamplesWithheldRawCopy(draw.Registers) && !FlushWithheldRawCopies(error)) return false;
        return submit(error);
    }
    const Sm3dlPicaDecodedDrawState& state = mScratchDecodedState;
    auto element = Measure(draw, state);
    // NW4C layout text draws place their foreground tint in TEV stage 3
    // (0x00DB: e.g. 0xFF140A00 unlocked, 0xFF000000 selected, 0xFFC8C8C8
    // locked on CourseSelectWorld) and their outline tint in TEV stage 4
    // (0x00F3: 0x00FFFFFF).
    constexpr uint32_t kTevTextForegroundConstantRegister = 0x00DBU;
    constexpr uint32_t kTevTextOutlineConstantRegister = 0x00F3U;
    element.TevStage0Constant = draw.Registers[kTevTextForegroundConstantRegister];
    element.TevStage1Constant = draw.Registers[kTevTextOutlineConstantRegister];
    mLowerViewportCornerX = state.Viewport.CornerX;
    mLowerViewportCornerY = state.Viewport.CornerY;
    // What the pass has drawn so far (kept as running facts: a menu has 80
    // elements, and each used to scan all earlier ones).
    element.Layer = static_cast<uint8_t>(std::min<uint32_t>(element.Layer + mPassBackdrops, 255U));
    element.AfterDimOverlay = mPassDimOverlay;
    element.InWindow = mPassWindowPiece;
    element.AfterFrameCapture = mPassFrameCapture;
    const bool backdrop = IsCtrLowerScreenBackdrop(element);
    if (backdrop) {
        ++mPassBackdrops;
        element.Layer = static_cast<uint8_t>(std::min<uint32_t>(element.Layer + 1U, 255U));
        if (const auto color = MeasureVertexColor(draw, state)) {
            element.Color = EvaluateBackdropTevColor(draw.Registers, *color);
            element.ColorKnown = true;
        }
    }
    if (IsCtrLowerScreenDimOverlay(element)) mPassDimOverlay = true;
    if (IsCtrLowerScreenFrameCapture(element)) mPassFrameCapture = true;
    if (IsCtrLowerScreenWindowPiece(element)) {
        element.InWindow = true;
        mPassWindowPiece = true;
    }
    mElements.push_back(element);
    if (!compose) {
        if (SamplesWithheldRawCopy(draw.Registers) && !FlushWithheldRawCopies(error)) return false;
        mQueue.SetNextDrawDecodedState(&state);
        return submit(error);
    }

    if (mScene == CtrSingleScreenScene::Course && !mStarMedalPolledThisPass) {
        mStarMedalPolledThisPass = true;
        mStarMedalPassNow = std::chrono::steady_clock::now();
        PollStarMedalPulseEvents(mStarMedalPassNow);
    }

    const bool isDarkScrimBackdrop =
        backdrop && mPassBackdrops >= 2U &&
        !IsCtrLowerScreenWindowPiece(element) &&
        !IsCtrLowerScreenFrameCapture(element);
    if ((mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Pause ||
         mScene == CtrSingleScreenScene::Map || mScene == CtrSingleScreenScene::MapPause ||
         mScene == CtrSingleScreenScene::Window || mScene == CtrSingleScreenScene::Dialog) &&
        isDarkScrimBackdrop) {
        const float alpha = element.ColorKnown ? std::clamp(element.Color[3], 0.0F, 1.0F) : 1.0F;
        mPauseScrimAlphaThisFrame =
            1.0F - (1.0F - mPauseScrimAlphaThisFrame) * (1.0F - alpha);
        if (!mCachedPauseScrimPacket.has_value()) {
            Sm3dlPicaDrawPacket packet{};
            packet.Registers = draw.Registers;
            packet.VertexShader = draw.VertexShader;
            packet.VertexShader.FloatUniforms = draw.FloatUniforms;
            packet.DefaultAttributes = draw.DefaultAttributes;
            packet.Indexed = draw.Indexed;
            mCachedPauseScrimPacket = std::move(packet);
            mCachedPauseScrimState = state;
        }
    }

    const float hudScale = HudScale();
    const auto* rule = FindCtrSingleScreenRegionRule(mScene, element);
    auto placement = PlaceCtrLowerScreenElement(
        mScene, element, mCourseTimerHidden.load(std::memory_order_relaxed), hudScale);
    const float livesBaseTargetX = placement.TargetX;
    const float livesShift = LivesSecondaryIconShift();
    if ((mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Pause ||
         mScene == CtrSingleScreenScene::TitleMenu) &&
        rule != nullptr && rule->Name == "lives" && !placement.Hidden && element.BoundsKnown) {
        if (element.Bounds.Left >= 192.0F && element.Bounds.Left <= 315.0F) {
            mCourseLivesMinLeftThisFrame = std::min(mCourseLivesMinLeftThisFrame, element.Bounds.Left);
        }
        placement.AnchorX = mCourseLivesAnchorX;
        const float livesIconLeft = std::min(mCourseLivesAnchorX, mCourseLivesMinLeftThisFrame);
        const bool isLivesValue = IsCtrCourseLivesValueElement(element, livesIconLeft);
        if (livesShift > 0.0F && isLivesValue) {
            placement.TargetX += livesShift * ClampCtrHudScale(hudScale);
        } else if (!isLivesValue && element.Bounds.Width() >= 10.0F && element.Bounds.Height() >= 10.0F &&
                   !(mScene == CtrSingleScreenScene::Course &&
                     (HideHud() || (HiddenHudElementsMask() & kCtrHudElementLives) != 0U))) {
            // A hidden Course lives counter publishes no icon slot (nothing
            // may be drawn next to an icon that is not on the picture).
            const float wf = std::max(mWideFactor, 1.0F);
            const auto placedBounds = CtrLowerToUpper(CtrSingleScreenViewportFor(placement), element.Bounds);
            mLivesIconThisFrame = {
                true,
                placedBounds.Right / (kCtrUpperScreenWidth * wf),
                placedBounds.CenterY() / kCtrUpperScreenHeight,
                placedBounds.Height() / kCtrUpperScreenHeight,
            };
        }
    }
    if (mScene == CtrSingleScreenScene::Map && rule != nullptr && !placement.Hidden && element.BoundsKnown) {
        // A world chosen with L and R and not tapped yet: the arrow and the
        // selected tab's light square (a 40 x 40 piece at the top) move by
        // whole tabs to it, so the choice shows before the world changes.
        // Measure the element's own drawn tab column instead of the previous
        // frame's selected tab so the switch frame never overshoots into an
        // adjacent tab or over the [L] button.
        const int preview = mMapTabPreview.load(std::memory_order_relaxed);
        if (preview >= 0) {
            constexpr float kTab = 40.0F;
            constexpr float kSlack = 4.0F;
            const auto& bounds = element.Bounds;
            const bool pointer = rule->Name == "map_tab_pointer";
            const bool selectedSquare = rule->Name == "map_tabs" && std::fabs(bounds.Width() - kTab) <= kSlack &&
                                        std::fabs(bounds.Height() - kTab) <= kSlack && std::fabs(bounds.Top) <= kSlack;
            if (pointer || selectedSquare) {
                const int drawnTab = std::clamp(static_cast<int>(bounds.CenterX() / kTab), 0, 7);
                if (preview != drawnTab) {
                    placement.TargetX += static_cast<float>(preview - drawnTab) * kTab * placement.Scale;
                }
            }
        }
    }
    const bool frameCapture = CtrSingleScreenFadeCapture() && IsCtrLowerScreenFrameCapture(element);
    if (mMapFadeArmed && CtrSingleScreenFadeCapture() && MapFadeEnabled() && !HideHud()) {
        // The world map's fade at a world change (see mMapFadePatches).
        if (frameCapture && mElements.size() == 1U) {
            mMapFadeThisFrame = true;
            return DrawMapFadePatches(draw, state, placement, true, submit, error);
        }
        if (mMapFadeThisFrame) {
            // Only the world change's own layer, or a level-entry wipe curtain
            // sweeping across the upper screen while the lower pass draws the
            // captured picture + matching curtain. A black/white 8x8 fade layer
            // (character switch under the closing circle) still disarms patches.
            if (element.AfterFrameCapture && IsMapFadeLayer(element)) {
                mMapFadeAlpha = std::clamp(element.Color[3], 0.0F, 1.0F);
                return DrawMapFadePatches(draw, state, placement, false, submit, error);
            }
            if ((mUpperCurtain.Active || IsLowerCurtainWipe(element)) &&
                element.AfterFrameCapture && !IsCtrLowerScreenFadeLayer(element)) {
                mMapCurtainWipeThisFrame = true;
                ++mStats.HiddenDraws;
                return true;
            }
            mMapFadeOtherPiece = true;
            if (mDebug) {
                std::fprintf(stderr, "SM3DL_MAP_FADE other piece: after_capture=%d color_known=%d layer=%d tex=%ux%u\n",
                             element.AfterFrameCapture ? 1 : 0, element.ColorKnown ? 1 : 0,
                             IsCtrLowerScreenFadeLayer(element) ? 1 : 0, static_cast<unsigned>(element.TextureWidth),
                             static_cast<unsigned>(element.TextureHeight));
            }
        }
    }
    if (CtrSingleScreenFadeCapture()) {
        // Only the white fade after a file is chosen: the level-entry card
        // (yellow WipeCurtainD) and death screen (black WipeFadeBlackD) draw a
        // frame copy first as well, and placed over the picture they cover the
        // upper card's text (StageStartInfo / CounterMarioInfo).
        if (mScene == CtrSingleScreenScene::FileSelect || mScene == CtrSingleScreenScene::Dialog) {
            if (frameCapture) mFileSelectFade = true;
        } else if (mScene != CtrSingleScreenScene::Unknown) {
            mFileSelectFade = false;
        }
        if (mFileSelectFade && element.AfterFrameCapture && element.ColorKnown) {
            const bool whiteFade =
                element.Color[0] > 0.95F && element.Color[1] > 0.95F && element.Color[2] > 0.95F;
            if (!whiteFade) {
                mFileSelectFade = false;
            }
        }
        if (!mFileSelectFade && (frameCapture || element.AfterFrameCapture)) placement.Hidden = true;
    }
    // Fades of the lower screen: a white or black layer over the whole lower
    // screen, drawn after the pieces (the title after A: alpha 0 to 1 in five
    // frames; a level's start: 1 while the level card shows, then 1 to 0 in
    // eight frames). The layer stays hidden, as every backdrop; the pieces
    // placed before it take its alpha in the next frame (they are drawn
    // first). Without it "Press A" stayed opaque on the white picture after A
    // for about 0.3 s and the level's status pieces lay over the level card.
    // Measured also while the pieces are hidden (the scene is still being
    // learned: at a level's start the first frames are "unknown" with the
    // layer already at 1, and the first "course" frame would draw the pieces
    // at full strength for one picture).
    if (placement.Hidden && mPieceThisFrame && IsCtrLowerScreenFadeLayer(element)) {
        const float alpha = std::clamp(element.Color[3], 0.0F, 1.0F);
        // Ignore inactive (alpha 0) layers when a stronger fade layer was
        // already seen in this pass (FileSelect keeps an alpha-0 8x8 layer
        // before its back button and cursor brackets).
        if (alpha > 0.001F && alpha >= mLowerFadeMeasured) {
            mLowerFadeMeasured = alpha;
            mLowerFadeMeasuredIndex = mElements.size() - 1U;
            mLowerFadeMeasuredAtEnd = true;
            mLowerFadeMeasuredWhite = element.Color[0] > 0.98F && element.Color[1] > 0.98F && element.Color[2] > 0.98F;
        }
    } else if (placement.Hidden && mPieceThisFrame && !mMapFadeThisFrame && IsMapFadeLayer(element) &&
               element.Color[3] > 0.01F) {
        mMapRevealLayerMeasured = true;
    }
    if (!IsCtrLowerScreenBackdrop(element)) {
        mPieceThisFrame = true;
        if (mLowerFadeMeasured > 0.001F) mLowerFadeMeasuredAtEnd = false;
    }
    if (!element.BoundsKnown) ++mStats.UnknownBoundsDraws;
    if (mCutsceneBarsThisFrame && CtrSingleScreenSceneHidesUnderCutsceneBars(mScene)) placement.Hidden = true;
    const float scopeProgress = EffectiveScopeHudHideProgress();
    float scopeSlideDeltaY = 0.0F;
    if (mScene == CtrSingleScreenScene::Course && scopeProgress > 0.001F && !placement.Hidden) {
        if (scopeProgress >= 0.99F) {
            placement.Hidden = true;
        } else {
            const float ease = ScopeHudSlideEaseFor(scopeProgress);
            if (rule != nullptr && rule->Name == "reserve_item") {
                scopeSlideDeltaY = kScopeReserveSlideY * ease;
            } else if (placement.TargetY < kCtrUpperScreenHeight * 0.5F) {
                const float slideUp =
                    placement.TargetY > 28.0F ? kScopeTopRow2SlideY : kScopeTopRow1SlideY;
                scopeSlideDeltaY = -slideUp * ease;
            } else {
                scopeSlideDeltaY = kScopeReserveSlideY * ease;
            }
            placement.TargetY += scopeSlideDeltaY;
        }
    }
    if (mMapBottomNoticeThisFrame &&
        (mScene == CtrSingleScreenScene::Map || mScene == CtrSingleScreenScene::MapPause) &&
        rule != nullptr && (rule->Name == "map_tabs" || rule->Name == "map_tab_pointer")) {
        placement.Hidden = true;
    }
    const bool mapHudWaiting =
        mScene == CtrSingleScreenScene::Map &&
        (!mMapTabsVisibleLastFrame || (mMapUpperHudEverSeen && !mMapUpperHudSeenThisFrame));
    if (mapHudWaiting) placement.Hidden = true;
    if (HideHud() && (mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Map)) {
        placement.Hidden = true;
    }
    // Per-element Course HUD hiding: the element was already recorded above
    // (mElements), so scene classification and the reserve item shortcut stay.
    if (mScene == CtrSingleScreenScene::Course && rule != nullptr &&
        CtrCourseHudRuleHiddenByMask(rule->Name, HiddenHudElementsMask())) {
        placement.Hidden = true;
    }
    // Record SM3DL's real native FileSelect highlighted slot BEFORE hiding the
    // animated cursor bracket so CtrDockedTouchNav keeps closed-loop slot sync.
    if (mScene == CtrSingleScreenScene::FileSelect) {
        const int bracketSlot = CtrFileSelectCursorBracketSlot(element);
        if (bracketSlot >= 0) {
            if (element.Bounds.Left >= 290.0F) {
                ++mPassFileSelectRightBrackets[static_cast<size_t>(bracketSlot)];
            } else {
                ++mPassFileSelectLeftBrackets[static_cast<size_t>(bracketSlot)];
            }
        }
    }
    if (((mScene == CtrSingleScreenScene::FileSelect &&
          mSuppressFileSelectCursor.load(std::memory_order_relaxed)) ||
         mScene == CtrSingleScreenScene::FileInfo) &&
        IsCtrFileSelectCursorBracket(element)) {
        placement.Hidden = true;
    }
    if (placement.Hidden) {
        ++mStats.HiddenDraws;
        return true;
    }
    const bool checkUpperCurtain =
        mUpperCurtain.Active &&
        (mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Title);
    if ((mUpperIris.RadiusY > 0.0F || checkUpperCurtain) &&
        element.BoundsKnown && !placement.WideStretch) {
        // Outside the upper screen's circle or behind a fullscreen wipe
        // curtain: test multi-glyph HUD counters (lives, star medals) at a
        // shared group centre so individual digits do not linger behind, and
        // hide the title start prompt whenever the yellow curtain covers it.
        const auto upper = CtrLowerToUpper(CtrSingleScreenViewportFor(placement), element.Bounds);
        const float wideFactor = std::max(mWideFactor, 1.0F);
        const float shift = (wideFactor - 1.0F) * kCtrUpperScreenWidth * 0.5F * (1.0F + placement.WideSide);
        float testX = upper.CenterX() + shift;
        float testY = upper.CenterY();
        if (rule != nullptr && rule->Name == "lives") {
            testX = livesBaseTargetX + (20.0F + livesShift * 0.5F) * hudScale + shift;
            testY = placement.TargetY;
        } else if (rule != nullptr && rule->Name == "star_medals") {
            testX = placement.TargetX - 22.0F * hudScale + shift;
            testY = placement.TargetY;
        } else if (rule != nullptr && rule->Name == "title_prompt") {
            testX = placement.TargetX + shift;
            testY = placement.TargetY;
        }
        const bool coveredByCurtain =
            checkUpperCurtain &&
            (CoveredByUpperCurtain(testX) ||
             (mScene == CtrSingleScreenScene::Title &&
              (CoveredByUpperCurtain(upper.Left + shift) || CoveredByUpperCurtain(upper.Right + shift))));
        if (OutsideUpperIris(testX, testY) || coveredByCurtain) {
            ++mStats.HiddenDraws;
            return true;
        }
    }
    std::optional<UniformComponents> fadeComponents;
    const float fade = LowerFadeFor(element, frameCapture);
    // Under a layer that covers the screen the piece is left out (no search:
    // a level card keeps the layer at 1 for about 2.7 s).
    if (fade > 0.99F) {
        ++mStats.HiddenDraws;
        return true;
    }
    if (fade > 0.001F) {
        fadeComponents = AlphaColorComponents(draw, state);
        // A piece whose alpha cannot be scaled (the item ring: its texture
        // gives the alpha, or cursor corner brackets with fixed vertex alpha)
        // stays hidden until the fade passes its cutoff. Course's Reserve Item
        // uses a 0.50 cutoff so it does not pop out early during flagpole fade.
        const float nonScalableFadeCutoff =
            (mScene == CtrSingleScreenScene::Course && rule != nullptr && rule->Name == "reserve_item")
                ? 0.50F
                : 0.15F;
        if (!fadeComponents && fade > nonScalableFadeCutoff) {
            ++mStats.HiddenDraws;
            return true;
        }
    }
    if (SamplesWithheldRawCopy(draw.Registers) && !FlushWithheldRawCopies(error)) return false;
    const auto placed = CtrSingleScreenViewportFor(placement);
    Sm3dlPicaViewportState viewport = state.Viewport;
    viewport.HalfWidth = placed.HalfWidth;
    viewport.HalfHeight = placed.HalfHeight;
    viewport.CornerX = placed.CornerX;
    viewport.CornerY = placed.CornerY;
    if (frameCapture) {
        // The copy's quad reaches lower x -80 to 400: clip y -1.5 to 1.5 of
        // the lower viewport, which the GPU would cut at 1. Its clip y row
        // is scaled by 2/3 and the viewport made 1.5 times as wide about the
        // same centre: the same placement, nothing cut, so the copy covers
        // the whole upper picture.
        uint8_t clipYRow = 0;
        if (FindLowerClipYRow(draw, clipYRow)) {
            constexpr float kWiden = 1.5F;
            mQueue.ScaleNextDrawVertexUniformRow(clipYRow, 1.0F / kWiden);
            viewport.CornerY = static_cast<int16_t>(
                std::lround(static_cast<float>(placed.CornerY) - (kWiden - 1.0F) * placed.HalfHeight));
            viewport.HalfHeight = placed.HalfHeight * kWiden;
        }
    }
    CtrHudViewportLinear hudTagLinear{};
    if (!frameCapture && rule != nullptr &&
        (mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Pause ||
         mScene == CtrSingleScreenScene::TitleMenu || mScene == CtrSingleScreenScene::Map ||
         mScene == CtrSingleScreenScene::MapPause)) {
        const bool timerHidden = mCourseTimerHidden.load(std::memory_order_relaxed);
        const auto makeRefPlacement = [&](float refScale) noexcept {
            auto ref = ScaleCtrSingleScreenRegionPlacement(mScene, *rule, timerHidden, refScale);
            if ((mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Pause ||
                 mScene == CtrSingleScreenScene::TitleMenu) &&
                rule->Name == "lives" && !ref.Hidden && element.BoundsKnown) {
                ref.AnchorX = mCourseLivesAnchorX;
                const float livesIconLeft = std::min(mCourseLivesAnchorX, mCourseLivesMinLeftThisFrame);
                if (livesShift > 0.0F && IsCtrCourseLivesValueElement(element, livesIconLeft)) {
                    ref.TargetX += livesShift * ClampCtrHudScale(refScale);
                }
            }
            if (mScene == CtrSingleScreenScene::Map && !ref.Hidden && element.BoundsKnown) {
                const int preview = mMapTabPreview.load(std::memory_order_relaxed);
                if (preview >= 0) {
                    constexpr float kTab = 40.0F;
                    constexpr float kSlack = 4.0F;
                    const auto& bounds = element.Bounds;
                    const bool pointer = rule->Name == "map_tab_pointer";
                    const bool selectedSquare =
                        rule->Name == "map_tabs" && std::fabs(bounds.Width() - kTab) <= kSlack &&
                        std::fabs(bounds.Height() - kTab) <= kSlack && std::fabs(bounds.Top) <= kSlack;
                    if (pointer || selectedSquare) {
                        const int drawnTab = std::clamp(static_cast<int>(bounds.CenterX() / kTab), 0, 7);
                        if (preview != drawnTab) {
                            ref.TargetX += static_cast<float>(preview - drawnTab) * kTab * ref.Scale;
                        }
                    }
                }
            }
            ref.TargetY += scopeSlideDeltaY;
            return ref;
        };
        const auto p1 = makeRefPlacement(1.0F);
        const auto p0 = makeRefPlacement(0.75F);
        if (!p1.Hidden && !p0.Hidden) {
            const float maxScale =
                ((mScene == CtrSingleScreenScene::Map || mScene == CtrSingleScreenScene::MapPause) &&
                 (rule->Name == "map_tabs" || rule->Name == "map_tab_pointer"))
                    ? (0.50F / 0.45F)
                    : kCtrHudMaxScale;
            const bool hideable =
                mScene == CtrSingleScreenScene::Course || mScene == CtrSingleScreenScene::Map;
            hudTagLinear = BuildHudViewportLinear(FloatLowerViewportFor(p1), FloatLowerViewportFor(p0),
                                                  hideable, maxScale);
        }
    }
    if (mScene == CtrSingleScreenScene::Course && !frameCapture &&
        rule != nullptr && rule->Name == "star_medals" && element.BoundsKnown) {
        if (element.Bounds.Left >= 96.0F && element.Bounds.Right <= 224.0F) {
            mCourseStarMedalsMinLeftThisFrame =
                std::min(mCourseStarMedalsMinLeftThisFrame, element.Bounds.Left);
            mCourseStarMedalsMaxRightThisFrame =
                std::max(mCourseStarMedalsMaxRightThisFrame, element.Bounds.Right);
        }
        float unionLeft = mCourseStarMedalsMinLeft;
        float unionRight = mCourseStarMedalsMaxRight;
        if (mCourseStarMedalsMinLeftThisFrame < mCourseStarMedalsMaxRightThisFrame) {
            if (unionLeft >= unionRight) {
                unionLeft = mCourseStarMedalsMinLeftThisFrame;
                unionRight = mCourseStarMedalsMaxRightThisFrame;
            } else {
                unionLeft = std::min(unionLeft, mCourseStarMedalsMinLeftThisFrame);
                unionRight = std::max(unionRight, mCourseStarMedalsMaxRightThisFrame);
            }
        }
        const CtrStarMedalSlots slots = ComputeCtrStarMedalSlotsForBounds(
            unionLeft, unionRight, element.Bounds.Left, element.Bounds.Right);
        constexpr float kSlotOverlapMargin = 2.0F;
        const auto slotOverlapsDraw = [&](const CtrStarMedalSlotRect& slot) noexcept {
            return element.Bounds.Right > slot.ClipLeft + kSlotOverlapMargin &&
                   element.Bounds.Left < slot.ClipRight - kSlotOverlapMargin;
        };
        bool anySlotActive = false;
        std::array<float, 3> slotScale{1.0F, 1.0F, 1.0F};
        for (uint8_t s = 0U; s < slots.Count; ++s) {
            if (mStarMedalPulseActive[s] && slotOverlapsDraw(slots.Slots[s])) {
                const float elapsedMs =
                    std::chrono::duration<float, std::milli>(mStarMedalPassNow - mStarMedalPulseStart[s]).count();
                slotScale[s] = ComputeStarMedalPulseScale(elapsedMs);
                anySlotActive = true;
            }
        }
        uint8_t firstRow = 0U;
        if (anySlotActive && FindLowerProjectionFirstRow(draw, firstRow)) {
            float presentedShift = 0.0F;
            if (mWideFactor > 1.0F && !placement.WideStretch) {
                presentedShift = placement.WideSide * (mWideFactor - 1.0F) * kCtrUpperScreenWidth * 0.5F;
            }
            const float baseTop = element.Bounds.Top - 3.0F;
            const float baseBottom = element.Bounds.Bottom + 3.0F;
            // Map lower-screen clip bounds directly through the moved upper-screen
            // viewport and clamp only at the upper-screen target edges (0..239 x 0..399),
            // never at lower-screen y=0: when a medal pulses upward past lower y=0,
            // it still sits ~20 px below the top of the upper screen and stays unclipped.
            const auto toMovedTargetClip = [&](float clipL, float clipT, float clipR, float clipB,
                                               bool roundInnerLeft, bool roundInnerRight) noexcept {
                Sm3dlPicaScissorState moved{};
                if (!(viewport.HalfWidth > 0.0F) || !(viewport.HalfHeight > 0.0F)) {
                    return moved;
                }
                const float scaleX = viewport.HalfWidth / kCtrTargetHalfWidth;
                const float scaleY = viewport.HalfHeight / kCtrLowerTargetHalfHeight;
                const float left = static_cast<float>(viewport.CornerX) + (kCtrLowerScreenHeight - clipB) * scaleX;
                const float right = static_cast<float>(viewport.CornerX) + (kCtrLowerScreenHeight - clipT) * scaleX;
                const float top = static_cast<float>(viewport.CornerY) + (kCtrLowerScreenWidth - clipR) * scaleY;
                const float bottom = static_cast<float>(viewport.CornerY) + (kCtrLowerScreenWidth - clipL) * scaleY;
                constexpr float kMaxX = kCtrUpperScreenHeight - 1.0F;
                constexpr float kMaxY = kCtrUpperScreenWidth - 1.0F;
                if (right <= 0.0F || bottom <= 0.0F ||
                    left >= kCtrUpperScreenHeight || top >= kCtrUpperScreenWidth) {
                    return moved;
                }
                const float x1 = std::clamp(std::floor(left), 0.0F, kMaxX);
                const float x2 = std::clamp(std::ceil(right) - 1.0F, 0.0F, kMaxX);
                // On an inner neighbor seam of a pulsing medal, round to nearest
                // upper-screen pixel instead of outward floor/ceil so a +1 upper-px
                // quantization jump can never uncover the neighbor medal's scaled outline.
                const float y1 = std::clamp(roundInnerRight ? std::round(top) : std::floor(top), 0.0F, kMaxY);
                const float y2 =
                    std::clamp((roundInnerLeft ? std::round(bottom) : std::ceil(bottom)) - 1.0F, 0.0F, kMaxY);
                if (x2 < x1 || y2 < y1) {
                    return moved;
                }
                moved.Mode = Sm3dlPicaScissorMode::Include;
                moved.X1 = static_cast<uint16_t>(x1);
                moved.X2 = static_cast<uint16_t>(x2);
                moved.Y1 = static_cast<uint16_t>(y1);
                moved.Y2 = static_cast<uint16_t>(y2);
                return moved;
            };
            const auto emitSlot = [&](uint8_t s, bool pulsing) -> bool {
                const auto& slot = slots.Slots[s];
                const float p = pulsing ? slotScale[s] : 1.0F;
                const float mx = slot.CenterX;
                const float my = slot.CenterY;
                // Medal glyphs have pitch 30.0 and disc+outline radius ~13.0 in
                // 320x240 lower coords (neighbor outline starts at ~16.1 from mx).
                // Tightening pulsing inner seams to 14.3 keeps >0.25 upper-px
                // clearance outside the pulsing medal and >0.53 upper-px clearance
                // away from the adjacent medal's scaled outline across all scales.
                constexpr float kPulsingInnerHalfWidth = 14.3F;
                const bool hasLeftNeighbor = s > 0U;
                const bool hasRightNeighbor = static_cast<uint8_t>(s + 1U) < slots.Count;
                const float baseClipL = (pulsing && hasLeftNeighbor) ? (mx - kPulsingInnerHalfWidth) : slot.ClipLeft;
                const float baseClipR = (pulsing && hasRightNeighbor) ? (mx + kPulsingInnerHalfWidth) : slot.ClipRight;
                const float clipL = pulsing ? (mx + (baseClipL - mx) * p) : baseClipL;
                const float clipR = pulsing ? (mx + (baseClipR - mx) * p) : baseClipR;
                const float clipT = pulsing ? (my + (baseTop - my) * p) : baseTop;
                const float clipB = pulsing ? (my + (baseBottom - my) * p) : baseBottom;
                const Sm3dlPicaScissorState movedClip = toMovedTargetClip(
                    clipL, clipT, clipR, clipB, pulsing && hasLeftNeighbor, pulsing && hasRightNeighbor);
                if (movedClip.Mode != Sm3dlPicaScissorMode::Include) {
                    return true;
                }
                mQueue.SetNextDrawViewport(viewport);
                if (hudTagLinear.Active) {
                    StageHudViewportTag(viewport, hudTagLinear);
                }
                if (mWideFactor > 1.0F) {
                    if (placement.WideStretch) {
                        mQueue.SetNextDrawWidescreen(1U, 0.0F);
                    } else {
                        mQueue.SetNextDrawWidescreen(2U, -placement.WideSide);
                    }
                }
                NoteFlatRows(draw, state);
                if (fadeComponents) {
                    mQueue.ScaleNextDrawVertexUniformComponents(*fadeComponents, 1.0F - fade);
                }
                if (pulsing) {
                    const float ndcX = 1.0F - my / kCtrTargetHalfWidth;
                    const float ndcY = 1.0F - mx / kCtrLowerTargetHalfHeight;
                    mQueue.TransformNextDrawProjectionRows(
                        firstRow, p, (1.0F - p) * ndcX, p, (1.0F - p) * ndcY);
                }
                mQueue.SetNextDrawTargetClip(movedClip);
                mQueue.SetNextDrawDecodedState(&state);
                if (!submit(error)) return false;
                ++mStats.RelocatedDraws;
                return true;
            };
            // Emit non-pulsing slots first, then pulsing slot(s) last so an
            // enlarged pulsing medal renders cleanly over adjacent medals.
            // Skip slots that do not overlap this draw (split filled/empty draws).
            for (uint8_t s = 0U; s < slots.Count; ++s) {
                if (!slotOverlapsDraw(slots.Slots[s])) continue;
                if (!mStarMedalPulseActive[s] && !emitSlot(s, false)) return false;
            }
            for (uint8_t s = 0U; s < slots.Count; ++s) {
                if (!slotOverlapsDraw(slots.Slots[s])) continue;
                if (mStarMedalPulseActive[s] && !emitSlot(s, true)) return false;
            }
            mPlaced.push_back({element.Bounds, placed, rule->Name, presentedShift});
            return true;
        }
    }
    mQueue.SetNextDrawViewport(viewport);
    if (hudTagLinear.Active) {
        StageHudViewportTag(viewport, hudTagLinear);
    }
    if (element.BoundsKnown) {
        // The element's bounds in the lower pass's framebuffer (240 x 320:
        // a lower pixel (px, py) is target pixel (240 - py, 320 - px)),
        // grown by two pixels, for the tight clip.
        constexpr float kMargin = 2.0F;
        const auto pixel = [](float value, float limit) {
            return static_cast<uint16_t>(std::clamp(value, 0.0F, limit));
        };
        Sm3dlPicaScissorState clip;
        clip.Mode = Sm3dlPicaScissorMode::Include;
        clip.X1 = pixel(std::floor(kCtrLowerScreenHeight - element.Bounds.Bottom - kMargin), kCtrLowerScreenHeight - 1.0F);
        clip.X2 = pixel(std::ceil(kCtrLowerScreenHeight - element.Bounds.Top + kMargin), kCtrLowerScreenHeight - 1.0F);
        clip.Y1 = pixel(std::floor(kCtrLowerScreenWidth - element.Bounds.Right - kMargin), kCtrLowerScreenWidth - 1.0F);
        clip.Y2 = pixel(std::ceil(kCtrLowerScreenWidth - element.Bounds.Left + kMargin), kCtrLowerScreenWidth - 1.0F);
        mQueue.SetNextDrawSourceClip(clip);
    }
    float presentedShift = 0.0F;
    if (mWideFactor > 1.0F) {
        // The element's rule names its side (a menu's pieces stay together
        // in the middle). Presented left is the end of the target's Y axis.
        if (placement.WideStretch) {
            mQueue.SetNextDrawWidescreen(1U, 0.0F);
        } else {
            mQueue.SetNextDrawWidescreen(2U, -placement.WideSide);
            presentedShift = placement.WideSide * (mWideFactor - 1.0F) * kCtrUpperScreenWidth * 0.5F;
        }
    }
    NoteFlatRows(draw, state);
    if (fadeComponents) mQueue.ScaleNextDrawVertexUniformComponents(*fadeComponents, 1.0F - fade);
    mQueue.SetNextDrawDecodedState(&state);
    if (!submit(error)) return false;
    mPlaced.push_back(
        {element.Bounds, placed, rule != nullptr ? rule->Name : std::string_view{}, presentedShift});
    ++mStats.RelocatedDraws;
    return true;
}

// One submit of the draw per patch: the copy (placed pixel for pixel over the
// picture, as the file select's fade places it) or the white layer after it
// (over the whole picture), cut to the patch.
template <typename SubmitFn>
bool CtrSingleScreenComposer::DrawMapFadePatches(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state,
                                                 const CtrSingleScreenPlacement& placement, bool copy,
                                                 SubmitFn&& submit, std::string* error) {
    if (SamplesWithheldRawCopy(draw.Registers) && !FlushWithheldRawCopies(error)) return false;
    const auto placed = CtrSingleScreenViewportFor(placement);
    const float wide = std::max(mWideFactor, 1.0F);
    uint8_t clipYRow = 0;
    const bool widen = copy && FindLowerClipYRow(draw, clipYRow);
    if (copy && !widen && mDebug) {
        // The copy is then cut at the lower viewport: the world list's patch
        // (from x 6) would stay empty (cloud review B08, item 2).
        std::fprintf(stderr, "SM3DL_MAP_FADE copy without its clip row frame=%llu\n",
                     static_cast<unsigned long long>(mStats.Frames));
    }
    bool anyDrawn = false;
    for (size_t patchIndex = 0U; patchIndex < mMapFadePatches.size(); ++patchIndex) {
        const auto& patch = mMapFadePatches[patchIndex];
        float clippedLeft = patch.Left;
        float clippedRight = patch.Right;
        if (mUpperCurtain.Active) {
            if (mUpperCurtain.Left <= clippedLeft && mUpperCurtain.Right >= clippedRight) {
                clippedRight = clippedLeft;
            } else if (mUpperCurtain.Left > clippedLeft && mUpperCurtain.Left < clippedRight) {
                clippedRight = std::min(clippedRight, mUpperCurtain.Left);
            } else if (mUpperCurtain.Left <= clippedLeft && mUpperCurtain.Right > clippedLeft) {
                clippedLeft = std::max(clippedLeft, mUpperCurtain.Right);
            }
        }
        if (clippedRight - clippedLeft <= 0.5F) {
            continue;
        }
        // The patch on the target: presented (x right, y down) is target
        // pixel (240 - y, 400 - x); a stretched draw's 400 target lines span
        // the widened picture.
        const auto line = [](float value, float last) {
            return static_cast<uint16_t>(std::clamp(value, 0.0F, last));
        };
        Sm3dlPicaScissorState clip;
        clip.Mode = Sm3dlPicaScissorMode::Include;
        clip.X1 = line(std::floor(kCtrUpperScreenHeight - patch.Bottom), kCtrUpperScreenHeight - 1.0F);
        clip.X2 = line(std::ceil(kCtrUpperScreenHeight - patch.Top) - 1.0F, kCtrUpperScreenHeight - 1.0F);
        clip.Y1 = line(std::floor(kCtrUpperScreenWidth - clippedRight / wide), kCtrUpperScreenWidth - 1.0F);
        clip.Y2 = line(std::ceil(kCtrUpperScreenWidth - clippedLeft / wide) - 1.0F, kCtrUpperScreenWidth - 1.0F);
        if (clip.X2 < clip.X1 || clip.Y2 < clip.Y1) {
            continue;
        }
        Sm3dlPicaViewportState viewport = state.Viewport;
        if (copy) {
            viewport.HalfWidth = placed.HalfWidth;
            viewport.HalfHeight = placed.HalfHeight;
            viewport.CornerX = placed.CornerX;
            viewport.CornerY = placed.CornerY;
        } else {
            // The layer: the lower screen stretched over the whole upper
            // picture (320 to 400 across, 240 to 240 down), so its gradient
            // is at the same height as the upper screen's own.
            viewport.HalfWidth = kCtrTargetHalfWidth;
            viewport.HalfHeight = kCtrUpperTargetHalfHeight;
            viewport.CornerX = 0;
            viewport.CornerY = 0;
        }
        if (widen) {
            // As HandleLowerDraw does for the copy: its quad reaches lower x
            // -80 to 400, which the lower viewport would cut.
            constexpr float kWiden = 1.5F;
            mQueue.ScaleNextDrawVertexUniformRow(clipYRow, 1.0F / kWiden);
            viewport.CornerY = static_cast<int16_t>(
                std::lround(static_cast<float>(placed.CornerY) - (kWiden - 1.0F) * placed.HalfHeight));
            viewport.HalfHeight = placed.HalfHeight * kWiden;
        }
        mQueue.SetNextDrawViewport(viewport);
        if (mWideFactor > 1.0F) mQueue.SetNextDrawWidescreen(1U, 0.0F);
        mQueue.SetNextDrawTargetClip(clip);
        mQueue.SetNextDrawTemporalIdentity({
            0x4D41504641444550ULL, // "MAPFADEP"
            1ULL,
            copy ? 1ULL : 2ULL,
            static_cast<uint64_t>(patchIndex),
            std::max<uint64_t>(1ULL, mMapFadeIdentityEpoch),
        });
        mQueue.SetNextDrawDecodedState(&state);
        if (!submit(error)) return false;
        ++mStats.RelocatedDraws;
        anyDrawn = true;
    }
    if (copy) {
        mMapFadePatchesUncoveredThisFrame = anyDrawn;
    }
    if (!anyDrawn) {
        ++mStats.HiddenDraws;
    }
    return true;
}

template <typename SubmitFn>
bool CtrSingleScreenComposer::HandleUpperSizedLowerDraw(const DrawView& draw, SubmitFn&& submit,
                                                        std::string* error) {
    std::optional<CtrSingleScreenPlacement> placement = PlaceCtrReserveItem(mScene, HudScale());
    const float scopeProgress = EffectiveScopeHudHideProgress();
    if ((scopeProgress >= 0.99F || HideHud() ||
         (HiddenHudElementsMask() & kCtrHudElementReserveItem) != 0U ||
         (mCutsceneBarsThisFrame && CtrSingleScreenSceneHidesUnderCutsceneBars(mScene))) &&
        mScene == CtrSingleScreenScene::Course) {
        ++mStats.HiddenDraws;
        return true;
    }
    if (mScene == CtrSingleScreenScene::Course && LowerFadeEnabled() &&
        (mLowerFadeScene == mScene || mLowerFadeScene == CtrSingleScreenScene::Unknown) && mLowerFadeApplied > 0.50F) {
        // The stored item's model under a fade layer, matching the ring's
        // non-scalable fade cutoff so both appear and fade out together.
        ++mStats.HiddenDraws;
        return true;
    }
    if (!placement.has_value() || placement->Hidden || !EnsureScratchDecoded(draw)) {
        // No item box in this scene: on a 3DS the draw only reaches the lower
        // screen, so it is not drawn over the picture.
        ++mStats.HiddenDraws;
        return true;
    }
    float scopeSlideDeltaY = 0.0F;
    if (mScene == CtrSingleScreenScene::Course && scopeProgress > 0.001F) {
        scopeSlideDeltaY = kScopeReserveSlideY * ScopeHudSlideEaseFor(scopeProgress);
        placement->TargetY += scopeSlideDeltaY;
    }
    const Sm3dlPicaDecodedDrawState& state = mScratchDecodedState;
    if (mUpperIris.RadiusY > 0.0F || (mUpperCurtain.Active && mScene == CtrSingleScreenScene::Course)) {
        // With its ring: left out once the ring's middle is outside the upper
        // screen's circle (see mUpperIris) or behind a fullscreen yellow wipe.
        const auto ring = CtrLowerToUpper(CtrSingleScreenViewportFor(*placement), CtrCourseReserveItemTouchPoint());
        const float wideFactor = std::max(mWideFactor, 1.0F);
        const float shift = (wideFactor - 1.0F) * kCtrUpperScreenWidth * 0.5F * (1.0F + placement->WideSide);
        if (OutsideUpperIris(ring.X + shift, ring.Y) ||
            (mScene == CtrSingleScreenScene::Course && CoveredByUpperCurtain(ring.X + shift))) {
            ++mStats.HiddenDraws;
            return true;
        }
    }
    if (SamplesWithheldRawCopy(draw.Registers) && !FlushWithheldRawCopies(error)) return false;
    // The lower pass's own draws go from their viewport (corner C, half H) to
    // the placed one (corner P, half H * s): target pixel t -> P + s (t - C).
    // The same map takes this draw's viewport (corner c, half h) to
    // P + s (c - C) with half h * s.
    const auto placed = CtrSingleScreenViewportFor(*placement);
    const float scale = placed.Scale;
    Sm3dlPicaViewportState viewport = state.Viewport;
    viewport.CornerX = static_cast<int16_t>(std::lround(
        static_cast<float>(placed.CornerX) +
        scale * static_cast<float>(state.Viewport.CornerX - mLowerViewportCornerX)));
    viewport.CornerY = static_cast<int16_t>(std::lround(
        static_cast<float>(placed.CornerY) +
        scale * static_cast<float>(state.Viewport.CornerY - mLowerViewportCornerY)));
    viewport.HalfWidth = state.Viewport.HalfWidth * scale;
    viewport.HalfHeight = state.Viewport.HalfHeight * scale;
    mQueue.SetNextDrawViewport(viewport);
    {
        auto p1 = PlaceCtrReserveItem(mScene, 1.0F);
        auto p0 = PlaceCtrReserveItem(mScene, 0.75F);
        if (p1.has_value() && p0.has_value() && !p1->Hidden && !p0->Hidden) {
            p1->TargetY += scopeSlideDeltaY;
            p0->TargetY += scopeSlideDeltaY;
            const auto makeUpperSizedFloat = [&](const CtrSingleScreenPlacement& p) noexcept -> FloatViewportRect {
                const auto f = FloatLowerViewportFor(p);
                return {
                    state.Viewport.HalfWidth * f.Scale,
                    state.Viewport.HalfHeight * f.Scale,
                    f.CornerX + f.Scale * static_cast<float>(state.Viewport.CornerX - mLowerViewportCornerX),
                    f.CornerY + f.Scale * static_cast<float>(state.Viewport.CornerY - mLowerViewportCornerY),
                    f.Scale,
                };
            };
            const bool hideable = mScene == CtrSingleScreenScene::Course;
            StageHudViewportTag(viewport, BuildHudViewportLinear(makeUpperSizedFloat(*p1), makeUpperSizedFloat(*p0),
                                                                 hideable));
        }
    }
    if (mWideFactor > 1.0F) mQueue.SetNextDrawWidescreen(2U, -placement->WideSide);
    mQueue.SetNextDrawDecodedState(&state);
    if (!submit(error)) return false;
    ++mStats.RelocatedDraws;
    return true;
}

bool CtrSingleScreenComposer::SubmitMemoryFill(const Sm3dlPicaMemoryFillCommand& command,
                                               bool* deferredToGpu, std::string* error) {
    HeldFill predicted = HeldFill::None;
    if (mHeldFill == HeldFill::None && mFirstUpperTransfer.has_value() && mComposedTarget.has_value()) {
        if (RightEyePassActive()) predicted = HeldFill::RightEye;
        else if (LowerPassComesNext()) predicted = HeldFill::Lower;
    }
    if (predicted != HeldFill::None) {
        // Keep the upper image in the target: the pass that follows either
        // draws nothing (right eye) or draws the lower elements over it. Depth
        // is still cleared and the command's interrupt is still delivered. The
        // first draw of the pass settles it (ReceiveDraw).
        mQueue.HoldNextColorFill(mFirstUpperTransfer->InputAddress);
    }
    const Sm3dlPicaMemoryFillCommand* effectiveCommand = &command;
    Sm3dlPicaMemoryFillCommand remappedCommand;
    if (predicted == HeldFill::None &&
        (mUpperScene == CtrSingleScreenScene::Map || mUpperScene == CtrSingleScreenScene::MapPause)) {
        bool needsRemap = false;
        for (const auto& fill : command.Fills) {
            if (fill.StartAddress != 0U && (fill.Control & 1U) != 0U &&
                (fill.Control & (1U << 9U)) != 0U && fill.Value == 0x0000FFFFU) {
                needsRemap = true;
                break;
            }
        }
        if (needsRemap) {
            remappedCommand = command;
            for (auto& fill : remappedCommand.Fills) {
                if (fill.StartAddress != 0U && (fill.Control & 1U) != 0U &&
                    (fill.Control & (1U << 9U)) != 0U && fill.Value == 0x0000FFFFU) {
                    fill.Value = 0xD1FBFFFFU;
                }
            }
            effectiveCommand = &remappedCommand;
        }
    }
    bool deferred = false;
    const bool submitted = mQueue.SubmitMemoryFill(*effectiveCommand, &deferred, error);
    if (deferredToGpu != nullptr) *deferredToGpu = deferred;
    if (predicted != HeldFill::None && mQueue.HasHeldColorFill()) mHeldFill = predicted;
    if (submitted && deferred && mFirstUpperTransfer.has_value()) {
        for (const auto& fill : command.Fills) {
            if (fill.StartAddress == mFirstUpperTransfer->InputAddress) mClearSinceUpperTransfer = true;
        }
    }
    return submitted;
}

bool CtrSingleScreenComposer::SubmitDisplayTransfer(const Sm3dlPicaDisplayTransfer& transfer,
                                                    bool* deferredToGpu, std::string* error,
                                                    bool* cpuCopySuppressed) {
    if (transfer.TextureCopyBytes != 0U) {
        // Textures are named by physical address.
        const auto outputPhysical = mMemory.TranslateGuest(transfer.OutputAddress, 1U);
        if (outputPhysical.has_value()) {
            mRawCopyOutputs[mRawCopyOutputNext] = {*outputPhysical, transfer.TextureCopyBytes};
            mRawCopyOutputNext = (mRawCopyOutputNext + 1U) % mRawCopyOutputs.size();
        }
        // When a screen wipe captures *mComposedTarget before the lower pass
        // has drawn its relocated pieces into it, withhold the raw copy until
        // right after the lower draws (or release it with mWithheldLeftEye if
        // the frame turns out not to be composed).
        // Off unless SM3DL_WITHHOLD_RAW_COPIES=1 (2026-11-27): it mends a
        // one-frame flaw (the file rows are missing from the copy a fade
        // uses), the caller is told the copy was not deferred (so no
        // deferred write covers its destination), and it has not been run on
        // deko3d with 60 fps. Checked on Linux Vulkan at 30 fps only.
        static const bool withholdRawCopies = [] {
            const char* value = std::getenv("SM3DL_WITHHOLD_RAW_COPIES");
            return (value != nullptr && value[0] == '1') || FadeCaptureConfigured();
        }();
        if (withholdRawCopies && mWithheldLeftEye.has_value() && mComposedTarget.has_value() &&
            outputPhysical.has_value() && mQueue.DefersRawTextureCopies() &&
            mMemory.TranslateGuest(transfer.InputAddress, 1U) == mComposedTarget) {
            if (deferredToGpu != nullptr) *deferredToGpu = false;
            if (cpuCopySuppressed != nullptr) *cpuCopySuppressed = true;
            mWithheldRawCopies.push_back(transfer);
            ++mStats.WithheldRawCopies;
            return true;
        }
        return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
    }
    if ((transfer.Flags & 0x20U) != 0U) {
        return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
    }
    const uint32_t outputHeight = TransferHeight(transfer.OutputSize);
    if (outputHeight == static_cast<uint32_t>(kCtrUpperScreenWidth)) {
        mUpper2dLayoutSeenThisFrame = false;
        if (mHeldFill != HeldFill::None) {
            // The pass ended without a draw into the composed target.
            const HeldFill held = mHeldFill;
            mHeldFill = HeldFill::None;
            if (held == HeldFill::RightEye) {
                mQueue.DiscardHeldColorFill();
            } else {
                ReleaseWithheldUpperTransfer();
                mQueue.RestoreHeldColorFill();
                mLowerPassMispredicted = true;
            }
        }
        const bool startsFrame = IsKnownLeftEyeOutput(transfer.OutputAddress);
        if (startsFrame) {
            mUpperPhotoIrisRolledOnUpperTransfer = false;
        }
        if (startsFrame && mWithheldLeftEye.has_value()) {
            // The previous frame's upper image was withheld for a lower pass
            // that never came, and nothing showed the mistake in time to
            // release it (a stream without colour clears): that picture is
            // lost. Stop predicting until a lower pass returns.
            DropWithheldUpperTransfer();
            ResetPrediction();
        }
        if (mDroppedDrawsThisPass && startsFrame) {
            // The pass dropped as the right eye was a frame's first pass: the
            // prediction is wrong, stop before it costs another frame.
            ResetPrediction();
        }
        mDroppedDrawsThisPass = false;
        if (mLowerPassMispredicted) {
            mLowerPassMispredicted = false;
            ++mStats.MissedLowerPasses;
            // Otherwise the frame has one more upper pass than the last one
            // had; it is counted below and the frame goes on.
            if (startsFrame) StartFrameAfterMissedLowerPass();
        }
        if (!mUpperPhotoIrisRolledOnUpperTransfer &&
            mUpperTransfersPerFrame == 0U && startsFrame && mUpperTransfers != 0U) {
            // Nothing is predicted and frames have no lower pass to end them:
            // count the upper passes of this frame only, so that the first
            // frame with a lower pass teaches the right number.
            mUpperTransfers = 0U;
            mFirstUpperTransfer.reset();
            mComposedTarget.reset();
            mPrevUpperIris = mUpperIris;
            mUpperIris = {};
            mPrevUpperPhotoFrameActive = mUpperPhotoFrameSeenThisFrame;
            mUpperPhotoFrameSeenThisFrame = false;
            mUpperBookWipeSeenThisFrame = false;
            mTitleCenteredLogoThisFrame = false;
            mTitleLogoBlendLatchedThisFrame = false;
            mTitleLogoBlendThisFrame = 0.0F;
            mUpperWhiteFadeApplied = mUpperWhiteFadeMeasured;
            mPublishedUpperFadeAlpha.store(mUpperWhiteFadeApplied, std::memory_order_relaxed);
            mUpperWhiteFadeMeasured = 0.0F;
            ClearLowerElements();
            mUpperPhotoIrisRolledOnUpperTransfer = true;
        }
        if (mUpperTransfers == 0U) {
            mFirstUpperTransfer = transfer;
            mComposedTarget = mMemory.TranslateGuest(transfer.InputAddress, 1U);
        }
        ++mUpperTransfers;
        if (mUpperTransfersPerFrame != 0U &&
            mUpperTransfers > mUpperTransfersPerFrame * kUpperFramesBeforeReset) {
            // No lower pass for a while: stop predicting until one returns.
            ResetPrediction();
        }
        mClearSinceUpperTransfer = false;
        if (mUpperTransfersPerFrame != 0U && mComposedTarget.has_value() && mLastLowerPassComposable &&
            !mFrameWillNotCompose) {
            // A composed frame presents one upper transfer only: the one that
            // replaces the lower transfer, after the lower elements are drawn.
            // The renderer ends a guest frame at every transfer of the upper
            // target that later draws follow, so an upper transfer forwarded
            // here would split the frame and the elements would be presented
            // alone over a stale target. The guest still gets its interrupt
            // (not deferred, CPU copy suppressed: the GSP service signals it).
            if (deferredToGpu != nullptr) *deferredToGpu = false;
            if (cpuCopySuppressed != nullptr) *cpuCopySuppressed = true;
            if (mUpperTransfers == 1U) mWithheldLeftEye = transfer;
            ++mStats.WithheldUpperTransfers;
            return true;
        }
        return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
    }
    if (outputHeight == static_cast<uint32_t>(kCtrLowerScreenWidth)) {
        mLowerPassMispredicted = false;
        mDroppedDrawsThisPass = false;
        if (mHeldFill != HeldFill::None) {
            // A lower pass with no draw: the upper image is presented as it is.
            mHeldFill = HeldFill::None;
            mQueue.DiscardHeldColorFill();
            mComposingLowerPass = true;
        }
        bool submitted = false;
        if (mComposingLowerPass && mFirstUpperTransfer.has_value()) {
            // The target now holds the upper image plus the relocated lower
            // elements: flush any withheld raw copies so screen wipes capture
            // the composed picture, then present where the upper image went.
            if (!FlushWithheldRawCopies(error)) return false;
            mWithheldLeftEye.reset();
            submitted = mQueue.SubmitDisplayTransfer(*mFirstUpperTransfer, deferredToGpu, error,
                                                     cpuCopySuppressed);
            ++mStats.ComposedFrames;
        } else {
            // The lower pass drew into the target as the title sent it: a
            // withheld upper image can no longer be copied.
            DropWithheldUpperTransfer();
            submitted = mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
        }
        FinishFrame(transfer);
        return submitted;
    }
    return mQueue.SubmitDisplayTransfer(transfer, deferredToGpu, error, cpuCopySuppressed);
}

void CtrSingleScreenComposer::FinishFrame(const Sm3dlPicaDisplayTransfer& lowerTransfer) {
    ++mStats.Frames;
    mLastLowerFadedOut.store(mLowerFadeMeasured > 0.5F, std::memory_order_relaxed);
    {
        // The world map's fade (or an active level-entry wipe curtain while at
        // least one map patch remains uncovered): this frame drew patches and
        // nothing unexpected.
        const bool mapCurtainWipe =
            mMapFadeArmed && mMapFadeThisFrame && mMapCurtainWipeThisFrame && !mMapFadeOtherPiece;
        const bool mapFade =
            mMapFadeArmed && mMapFadeThisFrame && !mMapFadeOtherPiece &&
            (!mUpperCurtain.Active || mMapFadePatchesUncoveredThisFrame);
        if (mScene == CtrSingleScreenScene::Map && !mPlaced.empty() && !mMapFadeThisFrame) {
            // The map's pieces, gathered into the strip's and the track's
            // rectangle on the presented picture.
            const float centred = (std::max(mWideFactor, 1.0F) - 1.0F) * kCtrUpperScreenWidth * 0.5F;
            CtrLowerScreenRect strip{1.0e9F, 1.0e9F, -1.0e9F, -1.0e9F};
            CtrLowerScreenRect track = strip;
            for (const auto& piece : mPlaced) {
                const auto upper = CtrLowerToUpper(piece.Viewport, piece.Bounds);
                auto& group = piece.Rule == "map_track" ? track : strip;
                group.Left = std::min(group.Left, upper.Left + centred + piece.PresentedShift);
                group.Right = std::max(group.Right, upper.Right + centred + piece.PresentedShift);
                group.Top = std::min(group.Top, upper.Top);
                group.Bottom = std::max(group.Bottom, upper.Bottom);
            }
            mMapFadePatches.clear();
            for (auto group : {strip, track}) {
                if (group.Right <= group.Left || group.Bottom <= group.Top) continue;
                group.Left -= 1.0F;
                group.Top -= 1.0F;
                group.Right += 1.0F;
                group.Bottom += 1.0F;
                mMapFadePatches.push_back(group);
            }
            const bool wasArmed = mMapFadeArmed;
            mMapFadeArmed = !mMapFadePatches.empty();
            if (mMapFadeArmed && !wasArmed) {
                ++mMapFadeIdentityEpoch;
            }
        } else if (!mapFade) {
            mMapFadeArmed = false;
        }
        if (mDebug && (mapFade || mMapFadeThisFrame || mMapFadeOtherPiece)) {
            std::fprintf(stderr, "SM3DL_MAP_FADE frame=%llu armed=%d this=%d other=%d alpha=%.3f patches=%zu elements=%zu\n",
                         static_cast<unsigned long long>(mStats.Frames), mMapFadeArmed ? 1 : 0,
                         mMapFadeThisFrame ? 1 : 0, mMapFadeOtherPiece ? 1 : 0, mMapFadeAlpha,
                         mMapFadePatches.size(), mElements.size());
            for (const auto& patch : mMapFadePatches) {
                std::fprintf(stderr, "    patch (%.1f,%.1f)-(%.1f,%.1f)\n", patch.Left, patch.Top, patch.Right, patch.Bottom);
            }
        }
        const bool cutsceneHidden = mCutsceneBarsThisFrame && CtrSingleScreenSceneHidesUnderCutsceneBars(mScene);
        const bool mapRevealWipe = mScene == CtrSingleScreenScene::Map && mMapRevealLayerMeasured && MapFadeEnabled();
        const bool mapHudWaiting =
            mScene == CtrSingleScreenScene::Map && !mapFade &&
            (!mMapTabsVisibleLastFrame || (mMapUpperHudEverSeen && !mMapUpperHudSeenThisFrame));
        bool mapFadeHints = mapFade;
        if (mapFade && mapCurtainWipe) {
            const int tab = mSelectedWorldTab.load(std::memory_order_relaxed);
            const uint8_t mask = mUnlockedWorldTabMask.load(std::memory_order_relaxed);
            const bool charBtn = mCharacterButtonShown.load(std::memory_order_relaxed);
            const float wide = std::max(mWideFactor, 1.0F);
            const float hudScale = HudScale();
            auto hints = CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, tab, charBtn, wide, mask, hudScale);
            if (hints.empty()) {
                // Fallback to the L-hint X position when tab metadata was not populated.
                hints = CtrSingleScreenButtonHints(CtrSingleScreenScene::Map, 1, false, wide, 0x03U, hudScale);
            }
            mapFadeHints = false;
            for (const auto& hint : hints) {
                if (!CoveredByUpperCurtain(hint.Center.X)) {
                    mapFadeHints = true;
                    break;
                }
            }
        }
        mMapFadeHints.store(mapFadeHints, std::memory_order_relaxed);
        const float scopeProgressThisFrame = EffectiveScopeHudHideProgress();
        // A full-screen 8x8 backdrop/dim layer drawn BEFORE active UI (e.g.
        // Title's backdrop before "Press A" or Pause's scrim before menu rows)
        // does not fade the UI drawn after it; only a fade layer at the end of
        // the pass (or FileSelect's white fade) covers hints.
        const bool lowerFadeCoversHints =
            mLowerFadeMeasuredAtEnd ||
            (mScene == CtrSingleScreenScene::FileSelect && mLowerFadeMeasuredWhite);
        const float effectiveLowerFade =
            lowerFadeCoversHints ? std::clamp(mLowerFadeMeasured, 0.0F, 1.0F) : 0.0F;
        float strength = mapFade ? 1.0F - mMapFadeAlpha : 1.0F - effectiveLowerFade;
        if (mapRevealWipe || cutsceneHidden || mapHudWaiting) {
            strength = 0.0F;
        } else if (mScene == CtrSingleScreenScene::Map && mMapFrames < kMapAppearFrames && MapFadeEnabled()) {
            strength *= static_cast<float>(mMapFrames + 1U) / static_cast<float>(kMapAppearFrames + 1U);
        }
        if (mScene == CtrSingleScreenScene::Course && scopeProgressThisFrame > 0.001F) {
            strength *= 1.0F - ScopeHudSlideEaseFor(scopeProgressThisFrame);
        }
        mHintStrength.store(strength, std::memory_order_relaxed);
        // The map's own pause menu keeps the world list and the level track
        // on screen: it does not restart their ramp (closing it made them
        // drop to a tenth and come back over ten steps). A message window,
        // dialog, cutscene bars, or the world-change vertical white reveal
        // wipe hides them, so the ramp starts cleanly once they finish.
        if (mScene == CtrSingleScreenScene::Map && !cutsceneHidden && !mapRevealWipe && !mMapRevealLayerApplied &&
            !mapHudWaiting) {
            mMapFrames = std::min<uint32_t>(mMapFrames + 1U, 1000U);
        } else if (mScene != CtrSingleScreenScene::MapPause) {
            mMapFrames = 0U;
        }
        mMapSettled.store(mScene == CtrSingleScreenScene::Map && !mapFade && !mMapFadeThisFrame && !mapRevealWipe &&
                              !cutsceneHidden && !mapHudWaiting && (mMapFrames > kMapAppearFrames || !MapFadeEnabled()),
                          std::memory_order_relaxed);
        mLastPiecesPlaced.store(mapFade || !mPlaced.empty(), std::memory_order_relaxed);
        mMapFadeThisFrame = false;
        mMapFadeOtherPiece = false;
        mMapCurtainWipeThisFrame = false;
        mMapFadePatchesUncoveredThisFrame = false;
        mMapFadeAlpha = 0.0F;
        mMapRevealLayerApplied = mMapRevealLayerMeasured;
        mMapRevealLayerMeasured = false;
    }
    const CtrSingleScreenScene shown = ClassifyCtrSingleScreenScene(mElements, mScene);
    {
        bool mapTabsVisibleThisFrame = false;
        if (shown == CtrSingleScreenScene::Map || shown == CtrSingleScreenScene::MapPause) {
            for (const auto& element : mElements) {
                const auto* rule = FindCtrSingleScreenRegionRule(CtrSingleScreenScene::Map, element);
                if (rule != nullptr && rule->Name == "map_tabs" && element.Bounds.Bottom > 4.0F) {
                    mapTabsVisibleThisFrame = true;
                    break;
                }
            }
        }
        mMapTabsVisibleLastFrame = mapTabsVisibleThisFrame;
        mMapUpperHudSeenThisFrame = false;
    }
    mLowerFadeApplied = mLowerFadeMeasured;
    mLowerFadeAppliedIndex = mLowerFadeMeasuredIndex;
    mLowerFadeAppliedAtEnd = mLowerFadeMeasuredAtEnd;
    mLowerFadeAppliedWhite = mLowerFadeMeasuredWhite;
    mUpperWhiteFadeApplied = mUpperWhiteFadeMeasured;
    mPublishedUpperFadeAlpha.store(mUpperWhiteFadeApplied, std::memory_order_relaxed);
    mUpperWhiteFadeMeasured = 0.0F;
    mLowerFadeScene = mForcedScene.value_or(shown);
    mLowerFadeMeasured = 0.0F;
    mLowerFadeMeasuredIndex = 0U;
    mLowerFadeMeasuredAtEnd = false;
    mLowerFadeMeasuredWhite = false;
    mPieceThisFrame = false;
    if (mCutsceneBarsThisFrame && CtrSingleScreenSceneHidesUnderCutsceneBars(mScene)) ++mStats.CutsceneBarFrames;
    // Published before it is cleared: the button hints wait while a cutscene's
    // bars hide the pieces they belong to (it was stored after the clear, so
    // it was always false and the hints stayed over cutscenes).
    mLastCutsceneBars.store(mCutsceneBarsThisFrame && CtrSingleScreenSceneHidesUnderCutsceneBars(mScene),
                            std::memory_order_relaxed);
    mLastUpperCutsceneBars = mCutsceneBarsThisFrame;
    if (mCutsceneBarsThisFrame) {
        mCutsceneCameraZoomBlend = 0.0F;
    } else if (mCutsceneCameraZoomBlend < 1.0F) {
        mCutsceneCameraZoomBlend = std::min(1.0F, mCutsceneCameraZoomBlend + kCutsceneCameraZoomRestoreStep);
    }
    mCutsceneBarsThisFrame = false;
    mLastScopeOverlay.store(mScopeOverlayThisFrame, std::memory_order_relaxed);
    const CtrSingleScreenScene nextSceneForScope = mForcedScene.value_or(shown);
    if (mScene == CtrSingleScreenScene::Course && nextSceneForScope == CtrSingleScreenScene::Course) {
        if (mScopeOverlayThisFrame) {
            mScopeHudHideProgress = std::min(1.0F, mScopeHudHideProgress + kScopeHudEnterStep);
            mScopeExitHoldFrames = kScopeExitHoldFrames;
        } else if (mScopeHudHideProgress >= 0.99F && mScopeExitHoldFrames > 0U) {
            --mScopeExitHoldFrames;
        } else {
            mScopeExitHoldFrames = 0U;
            mScopeHudHideProgress = std::max(0.0F, mScopeHudHideProgress - kScopeHudExitStep);
        }
    } else {
        if (mScene == CtrSingleScreenScene::Course && mScopeHudHideProgress > 0.001F) {
            mHintStrength.store(1.0F - std::clamp(mLowerFadeApplied, 0.0F, 1.0F), std::memory_order_relaxed);
        }
        mScopeHudHideProgress = 0.0F;
        mScopeExitHoldFrames = 0U;
    }
    mPublishedScopeHudProgress.store(mScopeHudHideProgress, std::memory_order_relaxed);
    mScopeOverlayThisFrame = false;
    if (mCourseLivesMinLeftThisFrame < kCtrLowerScreenWidth - 1.0F && mCourseLivesMinLeftThisFrame >= 192.0F) {
        mCourseLivesAnchorX = mCourseLivesMinLeftThisFrame;
    }
    mCourseLivesMinLeftThisFrame = kCtrLowerScreenWidth;
    if (mCourseStarMedalsMinLeftThisFrame < mCourseStarMedalsMaxRightThisFrame) {
        mCourseStarMedalsMinLeft = mCourseStarMedalsMinLeftThisFrame;
        mCourseStarMedalsMaxRight = mCourseStarMedalsMaxRightThisFrame;
    } else if (nextSceneForScope != CtrSingleScreenScene::Course) {
        mCourseStarMedalsMinLeft = kCtrLowerScreenWidth;
        mCourseStarMedalsMaxRight = 0.0F;
    }
    mCourseStarMedalsMinLeftThisFrame = kCtrLowerScreenWidth;
    mCourseStarMedalsMaxRightThisFrame = 0.0F;
    if (mMapWorldLabelMinLeftThisFrame < 120.0F && mMapWorldLabelMinLeftThisFrame >= -4.0F) {
        mMapWorldLabelAnchorX = mMapWorldLabelMinLeftThisFrame;
    }
    mMapWorldLabelMinLeftThisFrame = kCtrUpperScreenWidth;
    if (mMapLivesMinLeftThisFrame < mMapLivesMaxRightThisFrame &&
        mMapLivesMinLeftThisFrame >= 276.0F && mMapLivesMaxRightThisFrame <= 406.0F) {
        mMapLivesMinLeft = mMapLivesMinLeftThisFrame;
        mMapLivesMaxRight = mMapLivesMaxRightThisFrame;
    }
    mMapLivesMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapLivesMaxRightThisFrame = 0.0F;
    mPublishedLivesIconValid.store(mLivesIconThisFrame.Valid, std::memory_order_relaxed);
    if (mLivesIconThisFrame.Valid) {
        mPublishedLivesIconRightFrac.store(mLivesIconThisFrame.RightFrac, std::memory_order_relaxed);
        mPublishedLivesIconCenterYFrac.store(mLivesIconThisFrame.CenterYFrac, std::memory_order_relaxed);
        mPublishedLivesIconHeightFrac.store(mLivesIconThisFrame.HeightFrac, std::memory_order_relaxed);
    }
    mLivesIconThisFrame = {};
    if (mMapMedalTotalMinLeftThisFrame < mMapMedalTotalMaxRightThisFrame &&
        mMapMedalTotalMinLeftThisFrame >= 90.0F && mMapMedalTotalMaxRightThisFrame <= 310.0F) {
        mMapMedalTotalMinLeft = mMapMedalTotalMinLeftThisFrame;
        mMapMedalTotalMaxRight = mMapMedalTotalMaxRightThisFrame;
    }
    mMapMedalTotalMinLeftThisFrame = kCtrUpperScreenWidth;
    mMapMedalTotalMaxRightThisFrame = 0.0F;
    if (mMapMedalTotalMinTopThisFrame < mMapMedalTotalMaxBottomThisFrame &&
        mMapMedalTotalMinTopThisFrame >= 170.0F && mMapMedalTotalMaxBottomThisFrame <= 256.0F) {
        mMapMedalTotalMinTop = mMapMedalTotalMinTopThisFrame;
        mMapMedalTotalMaxBottom = mMapMedalTotalMaxBottomThisFrame;
    }
    mMapMedalTotalMinTopThisFrame = kCtrUpperScreenHeight;
    mMapMedalTotalMaxBottomThisFrame = 0.0F;
    if (mFileModeBannerMinTopThisFrame < mFileModeBannerMaxBottomThisFrame) {
        mFileModeBannerCenterY = (mFileModeBannerMinTopThisFrame + mFileModeBannerMaxBottomThisFrame) * 0.5F;
        mFileModeBannerCenterYValid = true;
    } else {
        mFileModeBannerCenterYValid = false;
    }
    mFileModeBannerMinTopThisFrame = kCtrUpperScreenHeight;
    mFileModeBannerMaxBottomThisFrame = 0.0F;
    constexpr uint8_t kPauseScrimHoldFrames = 3U;
    mPauseScrimSubmittedThisFrame = false;
    const bool upperRawCopySeen = mUpperRawCopySeenThisFrame;
    mUpperRawCopySeenThisFrame = false;
    const bool pauseOrModalScene =
        shown == CtrSingleScreenScene::Pause || shown == CtrSingleScreenScene::MapPause ||
        shown == CtrSingleScreenScene::Window || shown == CtrSingleScreenScene::Dialog;
    if (pauseOrModalScene && mPauseScrimAlphaThisFrame > 0.01F) {
        mLastPauseScrimAlpha = mPauseScrimAlphaThisFrame;
        mPauseScrimHoldFrames = kPauseScrimHoldFrames;
        if (shown == CtrSingleScreenScene::Pause || shown == CtrSingleScreenScene::MapPause) {
            mPauseScrimOrigin = shown;
        }
    } else if (!upperRawCopySeen && mPauseScrimHoldFrames > 0U && mLastPauseScrimAlpha > 0.01F &&
               mCachedPauseScrimPacket.has_value() &&
               (pauseOrModalScene || shown == CtrSingleScreenScene::Unknown)) {
        --mPauseScrimHoldFrames;
        if (mPauseScrimHoldFrames == 0U) {
            mCachedPauseScrimPacket.reset();
            mLastPauseScrimAlpha = 0.0F;
            mPauseScrimOrigin = CtrSingleScreenScene::Unknown;
        }
    } else {
        mCachedPauseScrimPacket.reset();
        mLastPauseScrimAlpha = 0.0F;
        mPauseScrimHoldFrames = 0U;
        mPauseScrimOrigin = CtrSingleScreenScene::Unknown;
    }
    mPauseScrimAlphaThisFrame = 0.0F;
    if (!mUpperPhotoIrisRolledOnUpperTransfer || mUpperIris.RadiusY > 0.0F) {
        mPrevUpperIris = mUpperIris;
    }
    mUpperIris = {};
    if (!mUpperPhotoIrisRolledOnUpperTransfer || mUpperPhotoFrameSeenThisFrame) {
        mPrevUpperPhotoFrameActive = mUpperPhotoFrameSeenThisFrame;
    }
    mUpperPhotoFrameSeenThisFrame = false;
    mUpperPhotoIrisRolledOnUpperTransfer = false;
    mUpperBookWipeSeenThisFrame = false;
    mUpper2dLayoutSeenThisFrame = false;
    mUpperModalWindowActive = false;
    mUpperModalWindowBounds = {};
    const UpperCurtain publishedUpperCurtain = mUpperCurtain;
    mUpperCurtain = {};
    mTitleCenteredLogoThisFrame = false;
    mTitleLogoBlendLatchedThisFrame = false;
    mTitleLogoBlendThisFrame = 0.0F;
    if (mDebug && (mWideFactor > 1.0F || !mUpperPlaced.empty()) && (mStats.Frames % kDebugReportInterval) == 1U) {
        std::fprintf(stderr,
                     "SM3DL_WIDESCREEN frame=%llu factor=%.4f perspective_draws=%llu view_filling_quads=%llu "
                     "unknown_program_draws=%llu upper_2d=%zu\n",
                     static_cast<unsigned long long>(mStats.Frames), static_cast<double>(mWideFactor),
                     static_cast<unsigned long long>(mWidePerspectiveDraws),
                     static_cast<unsigned long long>(mWideViewFillingQuads),
                     static_cast<unsigned long long>(mWideUnknownProgramDraws), mUpperPlaced.size());
        for (size_t index = 0; index < mUpperPlaced.size(); ++index) {
            const auto& placed = mUpperPlaced[index];
            std::fprintf(stderr,
                         "  upper 2d %zu: known=%d rect=(%.1f,%.1f)-(%.1f,%.1f) vtx=%u %s shift=%.0f "
                         "moved=%d\n",
                         index, placed.Known ? 1 : 0, placed.Left, placed.Top, placed.Right, placed.Bottom,
                         placed.VertexCount, placed.Placement.Stretch ? "stretch" : "canvas",
                         static_cast<double>(placed.Placement.Shift), placed.Moved ? 1 : 0);
        }
    }
    if (mUiDrawDumper.Enabled()) {
        mUiDrawDumper.BeginFrame(mStats.Frames);
        if (mUiDrawDumper.FrameActive()) {
            for (size_t index = 0; index < mUpperPlaced.size(); ++index) {
                const auto& placed = mUpperPlaced[index];
                UiDrawDumpRecord rec{};
                rec.Frame = mStats.Frames;
                rec.Pass = "upper";
                rec.DrawIdx = static_cast<uint32_t>(index);
                rec.Action = placed.Placement.Stretch ? "stretch" : (placed.Moved ? "shift" : "keep");
                rec.Src = {placed.Left, placed.Top, placed.Right, placed.Bottom};
                rec.WideSide = placed.Placement.Shift;
                rec.Tex0Width = placed.Tex0Width;
                rec.Tex0Height = placed.Tex0Height;
                rec.Tex0Addr = placed.Tex0Addr;
                rec.VertexCount = placed.VertexCount;
                mUiDrawDumper.Record(rec);
            }
            for (size_t index = 0; index < mElements.size(); ++index) {
                const auto& element = mElements[index];
                const auto placement = PlaceCtrLowerScreenElement(
                    mScene, element, mCourseTimerHidden.load(std::memory_order_relaxed), HudScale());
                UiDrawDumpRecord rec{};
                rec.Frame = mStats.Frames;
                rec.Pass = "lower";
                rec.DrawIdx = static_cast<uint32_t>(index);
                rec.Action = placement.Hidden ? "hide" : "relocate";
                rec.Src = {element.Bounds.Left, element.Bounds.Top, element.Bounds.Right, element.Bounds.Bottom};
                if (!placement.Hidden) {
                    const auto upper = CtrLowerToUpper(CtrSingleScreenViewportFor(placement), element.Bounds);
                    rec.HasDst = true;
                    rec.Dst = {upper.Left, upper.Top, upper.Right, upper.Bottom};
                }
                rec.Tex0Width = element.TextureWidth;
                rec.Tex0Height = element.TextureHeight;
                rec.VertexCount = element.VertexCount;
                mUiDrawDumper.Record(rec);
            }
            mUiDrawDumper.EndFrame();
        }
    }
    mUpperPlaced.clear();
    if (mDebug && (mStats.Frames % kDebugReportInterval) == 1U) {
        std::fprintf(stderr, "SM3DL_SINGLE_SCREEN frame=%llu submitted_draws=%llu\n",
                     static_cast<unsigned long long>(mStats.Frames),
                     static_cast<unsigned long long>(mSubmittedDrawOrdinal));
        const std::string_view sceneName = CtrSingleScreenSceneName(mScene);
        const std::string_view shownName = CtrSingleScreenSceneName(shown);
        std::fprintf(stderr,
                     "SM3DL_SINGLE_SCREEN frame=%llu layout_scene=%.*s this_frame_scene=%.*s forced=%d "
                     "upper_transfers=%u composed=%d elements=%zu relocated=%llu hidden=%llu unknown=%llu "
                     "right_eye_dropped=%llu missed_lower=%llu resets=%llu cutscene_bar_frames=%llu\n",
                     static_cast<unsigned long long>(mStats.Frames), static_cast<int>(sceneName.size()),
                     sceneName.data(), static_cast<int>(shownName.size()), shownName.data(),
                     mForcedScene.has_value() ? 1 : 0, mUpperTransfers, mComposingLowerPass ? 1 : 0,
                     mElements.size(), static_cast<unsigned long long>(mStats.RelocatedDraws),
                     static_cast<unsigned long long>(mStats.HiddenDraws),
                     static_cast<unsigned long long>(mStats.UnknownBoundsDraws),
                     static_cast<unsigned long long>(mStats.DroppedRightEyeDraws),
                     static_cast<unsigned long long>(mStats.MissedLowerPasses),
                     static_cast<unsigned long long>(mStats.Resets),
                     static_cast<unsigned long long>(mStats.CutsceneBarFrames));
        std::fprintf(stderr, "  measure memo: hits=%llu misses=%llu corner_calls=%llu corner_direct=%llu large=%llu "
                     "far_sampled=%llu flat_far_skipped=%llu version_hits=%llu\n",
                     static_cast<unsigned long long>(mMeasureMemoHits),
                     static_cast<unsigned long long>(mMeasureMemoMisses),
                     static_cast<unsigned long long>(mMeasureCornerCalls),
                     static_cast<unsigned long long>(mMeasureCornerDirect),
                     static_cast<unsigned long long>(mMeasureLargeDraws),
                     static_cast<unsigned long long>(mMeasureFarSampled),
                     static_cast<unsigned long long>(mFlatFarSkipped),
                     static_cast<unsigned long long>(mMeasureVersionHits));
        // Vertex programs evaluated on the CPU, by place: the measurement, the
        // fade search (probe, first pass, one pass per uniform row), a
        // vertex colour, the flat rows.
        std::fprintf(stderr, "  evaluations: measure=%llu fade_probe=%llu fade_base=%llu fade_rows=%llu color=%llu flat=%llu\n",
                     static_cast<unsigned long long>(mEvaluations[0]), static_cast<unsigned long long>(mEvaluations[1]),
                     static_cast<unsigned long long>(mEvaluations[2]), static_cast<unsigned long long>(mEvaluations[3]),
                     static_cast<unsigned long long>(mEvaluations[4]), static_cast<unsigned long long>(mEvaluations[5]));
        // What the orientation assumptions rest on: where the lower transfer
        // reads from, relative to the upper one, and both transfers' flags.
        std::fprintf(stderr,
                     "  lower transfer: input=0x%08X output=0x%08X in_size=0x%08X out_size=0x%08X flags=0x%08X; "
                     "first upper transfer: input=0x%08X flags=0x%08X\n",
                     lowerTransfer.InputAddress, lowerTransfer.OutputAddress, lowerTransfer.InputSize,
                     lowerTransfer.OutputSize, lowerTransfer.Flags,
                     mFirstUpperTransfer.has_value() ? mFirstUpperTransfer->InputAddress : 0U,
                     mFirstUpperTransfer.has_value() ? mFirstUpperTransfer->Flags : 0U);
        for (size_t index = 0; index < mElements.size(); ++index) {
            const auto& element = mElements[index];
            const auto* rule = FindCtrSingleScreenRegionRule(mScene, element);
            const auto placement = PlaceCtrLowerScreenElement(
                mScene, element, mCourseTimerHidden.load(std::memory_order_relaxed), HudScale());
            const std::string_view ruleName = rule != nullptr ? rule->Name : std::string_view{"default"};
            std::fprintf(stderr,
                         "  element %zu: known=%d rect=(%.1f,%.1f)-(%.1f,%.1f) tex=%ux%u vtx=%u layer=%u after_dim=%d "
                         "rule=%.*s",
                         index, element.BoundsKnown ? 1 : 0, element.Bounds.Left, element.Bounds.Top,
                         element.Bounds.Right, element.Bounds.Bottom, element.TextureWidth,
                         element.TextureHeight, element.VertexCount, static_cast<unsigned>(element.Layer),
                         element.AfterDimOverlay ? 1 : 0, static_cast<int>(ruleName.size()),
                         ruleName.data());
            if (element.ColorKnown) {
                std::fprintf(stderr, " color=(%.3f,%.3f,%.3f,%.3f)", static_cast<double>(element.Color[0]),
                             static_cast<double>(element.Color[1]), static_cast<double>(element.Color[2]),
                             static_cast<double>(element.Color[3]));
            }
            if (placement.Hidden) {
                std::fprintf(stderr, " hidden\n");
            } else {
                const auto upper = CtrLowerToUpper(CtrSingleScreenViewportFor(placement), element.Bounds);
                std::fprintf(stderr, " upper=(%.1f,%.1f)-(%.1f,%.1f)\n", upper.Left, upper.Top, upper.Right,
                             upper.Bottom);
            }
        }
    }
    const CtrSingleScreenScene placedScene = mScene;
    const CtrSingleScreenScene previousUpperScene = mUpperScene;
    mScene = mForcedScene.value_or(shown);
    if (mScene != CtrSingleScreenScene::Course) {
        mStarMedalPulseActive.fill(false);
    }
    // The upper screen's pieces keep the placement of the screen a message
    // window or a notice was opened over (the file select's logo stays on
    // the left behind "You don't have any usable Mii characters").
    if (mScene != CtrSingleScreenScene::Window && mScene != CtrSingleScreenScene::Dialog) mUpperScene = mScene;
    if (mUpperScene == CtrSingleScreenScene::Unknown) {
        if (previousUpperScene == CtrSingleScreenScene::Course) mResultTransitionFromCourse = true;
        if (previousUpperScene == CtrSingleScreenScene::Map ||
            previousUpperScene == CtrSingleScreenScene::MapPause) {
            mMapUpperHudTransition = true;
        }
    } else {
        mResultTransitionFromCourse = false;
        mMapUpperHudTransition = false;
    }
    mStats.Scene = mScene;
    mUpperTransfersPerFrame = mUpperTransfers;
    mUpperTransfers = 0U;
    mLastLowerPassComposable = mComposingLowerPass || mClearSinceUpperTransfer;
    mClearSinceUpperTransfer = false;
    mFrameWillNotCompose = false;
    mComposingLowerPass = false;
    mConsecutiveMissedLowerPasses = 0U;
    if (mFirstUpperTransfer.has_value() && !IsKnownLeftEyeOutput(mFirstUpperTransfer->OutputAddress)) {
        mLeftEyeOutputs[mNextLeftEyeOutput] = mFirstUpperTransfer->OutputAddress;
        mNextLeftEyeOutput = (mNextLeftEyeOutput + 1U) % mLeftEyeOutputs.size();
        mLeftEyeOutputCount = std::min(mLeftEyeOutputCount + 1U, mLeftEyeOutputs.size());
    }
    mFirstUpperTransfer.reset();
    mComposedTarget.reset();
    // The selected world tab (CourseSelectWorld: PicCursorWn, 40 x 40 at
    // lower (40 n, 0)). Kept while it is not seen on the map (it scales in
    // its push animation), cleared elsewhere.
    const bool titleParallaxNow = TitleParallaxEnabled() && mScene == CtrSingleScreenScene::Title;
    if (mLeftCamera.has_value() && mRightCamera.has_value()) {
        CameraRows offset{};
        for (size_t row = 0; row < offset.size(); ++row)
            for (size_t component = 0; component < 4U; ++component)
                offset[row][component] = (*mRightCamera)[row][component] - (*mLeftCamera)[row][component];
        mStereoOffset = offset;
    } else if (!titleParallaxNow) {
        mStereoOffset.reset();
        mTitleParallaxStickSmoothed = 0.0F;
    }
    if (titleParallaxNow && mTitleParallaxMode == CtrTitleParallaxMode::RightStick) {
        const float target = mTitleParallaxStickTarget.load(std::memory_order_relaxed);
        constexpr float kEase = 0.18F;
        mTitleParallaxStickSmoothed += (target - mTitleParallaxStickSmoothed) * kEase;
        if (std::fabs(target) < 1e-4F && std::fabs(mTitleParallaxStickSmoothed) < 1e-3F) {
            mTitleParallaxStickSmoothed = 0.0F;
        }
    }
    mTitleParallaxFrameWeightLatched = false;
    mLeftCamera.reset();
    mRightCamera.reset();
    if (mScene == CtrSingleScreenScene::Map) {
        constexpr float kTab = 40.0F;
        constexpr float kSlack = 4.0F;
        // The Mario/Luigi button (ButtonLuigi: lower (266, 169)-(318, 215)).
        bool characterButton = false;
        for (const auto& element : mElements) {
            if (!element.BoundsKnown) continue;
            const auto& bounds = element.Bounds;
            if (std::fabs(bounds.Left - 266.0F) <= 8.0F && std::fabs(bounds.Right - 318.0F) <= 8.0F &&
                std::fabs(bounds.Top - 169.0F) <= 8.0F && std::fabs(bounds.Bottom - 215.0F) <= 8.0F) {
                characterButton = true;
            }
        }
        mCharacterButtonShown.store(characterButton, std::memory_order_relaxed);
        int detectedSelectedTab = -1;
        for (const auto& element : mElements) {
            if (!element.BoundsKnown) continue;
            const auto& bounds = element.Bounds;
            if (std::fabs(bounds.Width() - kTab) > kSlack || std::fabs(bounds.Height() - kTab) > kSlack ||
                std::fabs(bounds.Top) > kSlack) {
                continue;
            }
            const int tab = static_cast<int>(std::lround(bounds.Left / kTab));
            if (tab >= 0 && tab < 8 && std::fabs(bounds.Left - static_cast<float>(tab) * kTab) <= kSlack) {
                detectedSelectedTab = tab;
                mSelectedWorldTab.store(tab, std::memory_order_relaxed);
            }
        }
        const int activeTab =
            detectedSelectedTab >= 0 ? detectedSelectedTab : mSelectedWorldTab.load(std::memory_order_relaxed);
        const uint8_t unlockedMask = DetectCtrUnlockedWorldTabMask(mElements, activeTab);
        if (mMapBottomNoticeThisFrame) {
            // Suppress L/R bottom-strip button hints while a "Saving..." /
            // "Save complete" notice occupies the bottom strip.
            mUnlockedWorldTabMask.store(0U, std::memory_order_relaxed);
        } else if (unlockedMask != 0U) {
            mUnlockedWorldTabMask.store(unlockedMask, std::memory_order_relaxed);
        } else if (activeTab >= 0 && activeTab < 8) {
            const uint8_t prevMask = mUnlockedWorldTabMask.load(std::memory_order_relaxed);
            if (prevMask != 0U) {
                mUnlockedWorldTabMask.store(static_cast<uint8_t>(prevMask | (1U << activeTab)),
                                            std::memory_order_relaxed);
            }
        }
    } else if (!mMapFadeHints.load(std::memory_order_relaxed)) {
        // (Kept during the map's fade at a world change: its hints stay.)
        mSelectedWorldTab.store(-1, std::memory_order_relaxed);
    mPublishedFileSelectHighlightedSlot.store(-1, std::memory_order_relaxed);
        mUnlockedWorldTabMask.store(0U, std::memory_order_relaxed);
        mCharacterButtonShown.store(false, std::memory_order_relaxed);
    }
    int observedFileSelectHighlightedSlot = -1;
    if (mScene == CtrSingleScreenScene::FileSelect) {
        uint8_t bestCount = 0U;
        for (int s = 0; s < 3; ++s) {
            if (mPassFileSelectRightBrackets[static_cast<size_t>(s)] > bestCount) {
                bestCount = mPassFileSelectRightBrackets[static_cast<size_t>(s)];
                observedFileSelectHighlightedSlot = s;
            }
        }
        if (observedFileSelectHighlightedSlot < 0) {
            for (int s = 0; s < 3; ++s) {
                if (mPassFileSelectLeftBrackets[static_cast<size_t>(s)] > bestCount) {
                    bestCount = mPassFileSelectLeftBrackets[static_cast<size_t>(s)];
                    observedFileSelectHighlightedSlot = s;
                }
            }
        }
    }
    mMapBottomNoticeThisFrame = false;
    ClearLowerElements();
    {
        std::lock_guard guard(mPlacedMutex);
        if (mScene != placedScene && mScene != CtrSingleScreenScene::Unknown) {
            // mPlaced holds elements laid out under the previous scene; drop
            // stale-scene placements atomically with the new scene so readers
            // never pair FileSelect's file_back with FileInfo before FileInfo's
            // own elements are composed.
            mLastPlaced.clear();
        } else {
            mLastPlaced = std::move(mPlaced);
        }
        mLastPlacedScene = mScene;
        mLastPlacedHudScale = HudScale();
        mPublishedUpperCurtain = publishedUpperCurtain;
        mPublishedUpperCurtainActive.store(publishedUpperCurtain.Active, std::memory_order_relaxed);
        mPublishedUpperIris = mPrevUpperIris;
        mPublishedFileSelectHighlightedSlot.store(observedFileSelectHighlightedSlot, std::memory_order_release);
        mPublishedScene.store(mScene, std::memory_order_release);
    }
    mPlaced.clear();
}

bool CtrSingleScreenComposer::UpperCurtainCovers(float presentedX) const {
    std::lock_guard guard(mPlacedMutex);
    return mPublishedUpperCurtain.Active && presentedX >= mPublishedUpperCurtain.Left &&
           presentedX <= mPublishedUpperCurtain.Right;
}

bool CtrSingleScreenComposer::UpperIrisCoversUnlocked(float presentedX, float presentedY) const noexcept {
    if (!(mPublishedUpperIris.RadiusX > 0.0F) || !(mPublishedUpperIris.RadiusY > 0.0F)) {
        return false;
    }
    const float dx = (presentedX - mPublishedUpperIris.CenterX) / mPublishedUpperIris.RadiusX;
    const float dy = (presentedY - mPublishedUpperIris.CenterY) / mPublishedUpperIris.RadiusY;
    return dx * dx + dy * dy > 1.0F;
}

bool CtrSingleScreenComposer::UpperIrisCovers(float presentedX, float presentedY) const {
    std::lock_guard guard(mPlacedMutex);
    return UpperIrisCoversUnlocked(presentedX, presentedY);
}

bool CtrSingleScreenComposer::UpperIrisCoversButtonHint(const CtrButtonHint& hint, float hudScale,
                                                        float scopeReserveSlideY) const {
    std::lock_guard guard(mPlacedMutex);
    if (UpperIrisCoversUnlocked(hint.Center.X, hint.Center.Y)) {
        return true;
    }
    if (hint.Kind == CtrButtonHintKind::DpadUp &&
        mPublishedScene.load(std::memory_order_acquire) == CtrSingleScreenScene::Course) {
        if (auto placement = PlaceCtrReserveItem(CtrSingleScreenScene::Course, hudScale);
            placement.has_value() && !placement->Hidden) {
            placement->TargetY += scopeReserveSlideY;
            const auto ring =
                CtrLowerToUpper(CtrSingleScreenViewportFor(*placement), CtrCourseReserveItemTouchPoint());
            const float wide = std::max(mWideFactor, 1.0F);
            const float shift =
                (wide - 1.0F) * kCtrUpperScreenWidth * 0.5F * (1.0F + placement->WideSide);
            if (UpperIrisCoversUnlocked(ring.X + shift, ring.Y)) {
                return true;
            }
        }
    }
    return false;
}

std::vector<CtrSingleScreenComposer::PlacedElement> CtrSingleScreenComposer::LastPlacedElements() const {
    std::lock_guard guard(mPlacedMutex);
    return mLastPlaced;
}

std::optional<std::pair<uint16_t, uint16_t>> CtrSingleScreenComposer::MapTouch(float upperX,
                                                                              float upperY) const {
    if (HideHud()) {
        const CtrSingleScreenScene published = Scene();
        if (published == CtrSingleScreenScene::Course || published == CtrSingleScreenScene::Map) {
            return std::nullopt;
        }
    }
    std::lock_guard guard(mPlacedMutex);
    // The smallest element under the point: a button wins over the panel
    // behind it.
    const PlacedElement* best = nullptr;
    float bestArea = 0.0F;
    for (const auto& placed : mLastPlaced) {
        const auto upper = CtrLowerToUpper(placed.Viewport, placed.Bounds);
        if (!upper.Contains(CtrScreenPoint{upperX - placed.PresentedShift, upperY})) continue;
        const float area = upper.Width() * upper.Height();
        if (best == nullptr || area < bestArea) {
            best = &placed;
            bestArea = area;
        }
    }
    if (best == nullptr) {
        // No drawn piece under the point: the scene's rules, so the whole
        // placed region of a control works, not only its drawn pixels (a
        // world tab on the map is mostly its bar, which is hidden, and empty
        // space above its name). The smallest region under the point wins.
        // Only where the lower screen is a set of controls laid out over the
        // picture (the map, a level); a menu, dialog or window keeps its
        // drawn buttons only, so a touch never reaches what it covers.
        if (mLastPlacedScene != CtrSingleScreenScene::Map && mLastPlacedScene != CtrSingleScreenScene::Course) {
            return std::nullopt;
        }
        const CtrSingleScreenRegionRule* bestRule = nullptr;
        CtrSingleScreenViewport bestViewport{};
        float bestShift = 0.0F;
        const bool courseTimerHidden = mCourseTimerHidden.load(std::memory_order_relaxed);
        for (const auto& rule : CtrSingleScreenLayoutFor(mLastPlacedScene).Regions) {
            const auto placement =
                ScaleCtrSingleScreenRegionPlacement(mLastPlacedScene, rule, courseTimerHidden, mLastPlacedHudScale);
            if (placement.Hidden || placement.WideStretch) continue;
            const auto viewport = CtrSingleScreenViewportFor(placement);
            const float shift = mWideFactor > 1.0F
                                    ? placement.WideSide * (mWideFactor - 1.0F) * kCtrUpperScreenWidth * 0.5F
                                    : 0.0F;
            const auto upper = CtrLowerToUpper(viewport, rule.Region);
            if (!upper.Contains(CtrScreenPoint{upperX - shift, upperY})) continue;
            const float area = upper.Width() * upper.Height();
            if (bestRule == nullptr || area < bestArea) {
                bestRule = &rule;
                bestViewport = viewport;
                bestShift = shift;
                bestArea = area;
            }
        }
        if (bestRule == nullptr) return std::nullopt;
        const auto lower = CtrUpperToLower(bestViewport, CtrScreenPoint{upperX - bestShift, upperY});
        return std::pair<uint16_t, uint16_t>{
            static_cast<uint16_t>(std::clamp(lower.X, 0.0F, kCtrLowerScreenWidth - 1.0F)),
            static_cast<uint16_t>(std::clamp(lower.Y, 0.0F, kCtrLowerScreenHeight - 1.0F))};
    }
    const auto lower =
        CtrUpperToLower(best->Viewport, CtrScreenPoint{upperX - best->PresentedShift, upperY});
    return std::pair<uint16_t, uint16_t>{
        static_cast<uint16_t>(std::clamp(lower.X, 0.0F, kCtrLowerScreenWidth - 1.0F)),
        static_cast<uint16_t>(std::clamp(lower.Y, 0.0F, kCtrLowerScreenHeight - 1.0F))};
}

} // namespace Sm3dlNativeGame
