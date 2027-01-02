#pragma once

// Single-screen presentation for a title that draws two screens.
//
// A 3DS title renders its upper screen, then its lower screen, as separate
// passes of the same PICA command stream. This filter sits between the PICA
// frontend and the submission queue and turns the lower pass into an overlay
// of the upper image: the lower screen's background is dropped, each remaining
// 2D element is moved onto the upper image by rewriting its viewport, and the
// lower screen's display transfer is replaced by one more transfer of the
// (now composed) upper target. Elements keep their own textures, blending and
// shaders and are rasterized at the renderer's internal resolution, so they
// look like part of the upper screen rather than a scaled inset.
//
// The second pass of a stereo pair (the right eye) is dropped as well: it
// renders the same picture when 3D is off and nothing presents it.
//
// How a frame is followed:
//  - a display transfer 400 lines high ends an upper pass, one 320 lines high
//    ends the lower pass and the frame;
//  - nothing is changed until one whole frame has been seen. From then on the
//    number of upper passes of the last frame predicts the next one: with two,
//    the second is the right eye;
//  - the colour clear in front of a pass predicted to be the right eye or the
//    lower pass is held back in the queue. The first draw into the composed
//    target (or the pass's transfer) shows what the pass really is: for a
//    lower pass or the right eye the clear is discarded and the upper image
//    stays; for anything else the clear is put back and the stream goes
//    through as the title sent it;
//  - an upper pass where the lower one was expected is either the next frame
//    (the lower pass was skipped) or one more upper pass of this frame. Its
//    draws look the same; its transfer tells them apart: the next frame's
//    writes to a framebuffer that earlier frames wrote their first upper
//    transfer to;
//  - when lower passes stop arriving the prediction is dropped until a whole
//    frame has been seen again.
//
// Nothing here depends on a title's addresses. What is title-specific is the
// layout: which lower-screen region goes where (ctr_single_screen_layout.h).

#include "ctr_single_screen_layout.h"
#include "ctr_ui_draw_dumper.h"
#include "sm3dl_native_pica_frontend.h"
#include "sm3dl_native_pica_submission.h"

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace Sm3dlNativeGame {

// The first of the four float-uniform rows of the matrix that makes a vertex
// program's clip position (DP4 against uniform rows, or projection times view
// computed in the program), and the component of each row that multiplies
// the position's x, y, z and w (ctr_single_screen.cpp). Exposed for tests.
struct CtrProjectionRows {
    bool Found = false;
    uint8_t FirstRow = 0;
    std::array<uint8_t, 4> Selector{0, 1, 2, 3};
};
[[nodiscard]] CtrProjectionRows FindCtrProjectionRows(std::span<const uint32_t> program,
                                                      std::span<const uint32_t> swizzles, uint32_t positionRegister);

inline constexpr float kStarMedalPulseDurationMs = 280.0F;
inline constexpr float kStarMedalPulseAttackMs = 75.0F;

// Sub-pixel scale curve for a repeat collectible-medal HUD pulse: fast 75 ms
// pop-up to 1.42x peak followed by a smooth 205 ms ease-out settle over 280 ms,
// clamping to 1.0 outside (0, 280) and on NaN/Inf even under -ffast-math.
[[nodiscard]] inline float ComputeStarMedalPulseScale(float elapsedMs) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(elapsedMs);
    if ((bits & 0x7F800000U) == 0x7F800000U) {
        return 1.0F;
    }
    if (elapsedMs <= 0.0F || elapsedMs >= kStarMedalPulseDurationMs) {
        return 1.0F;
    }
    constexpr float kPi = 3.14159265358979323846F;
    constexpr float kPeakGain = 0.30F;
    if (elapsedMs <= kStarMedalPulseAttackMs) {
        const float u = elapsedMs / kStarMedalPulseAttackMs;
        return 1.0F + kPeakGain * std::sin(kPi * 0.5F * u);
    }
    const float u = (elapsedMs - kStarMedalPulseAttackMs) /
                    (kStarMedalPulseDurationMs - kStarMedalPulseAttackMs);
    return 1.0F + kPeakGain * 0.5F * (1.0F + std::cos(kPi * u));
}

struct CtrStarMedalSlotRect {
    float ClipLeft = 0.0F;
    float ClipRight = 0.0F;
    float CenterX = 0.0F;
    float CenterY = 21.5F;
};

struct CtrStarMedalSlots {
    std::array<CtrStarMedalSlotRect, 3> Slots{};
    uint8_t Count = 0U;
};

// Computes horizontal slot clips and scale centers in 320x240 lower-screen
// pixels from the measured width of the medal counter draw (1, 2, or 3 slots).
[[nodiscard]] constexpr CtrStarMedalSlots ComputeCtrStarMedalSlots(float boundsWidth) noexcept {
    constexpr float kCenterY = 21.5F;
    CtrStarMedalSlots out{};
    if (boundsWidth >= 74.0F) {
        out.Count = 3U;
        out.Slots[0] = {105.0F, 145.0F, 130.0F, kCenterY};
        out.Slots[1] = {145.0F, 175.0F, 160.0F, kCenterY};
        out.Slots[2] = {175.0F, 213.0F, 190.0F, kCenterY};
    } else if (boundsWidth > 38.0F) {
        out.Count = 2U;
        out.Slots[0] = {105.0F, 160.0F, 145.0F, kCenterY};
        out.Slots[1] = {160.0F, 213.0F, 175.0F, kCenterY};
    } else {
        out.Count = 1U;
        out.Slots[0] = {105.0F, 213.0F, 160.0F, kCenterY};
    }
    return out;
}

// Computes Star Medal slots using the union of all star_medals draws seen in
// the Course lower pass plus CounterCollectCoinD.bclyt horizontal symmetry
// bounds (3 medals: 130/160/190, 2 medals: 145/175, 1 medal: 160), so split
// filled/empty draws never collapse to a wrong 1-slot layout.
[[nodiscard]] constexpr CtrStarMedalSlots ComputeCtrStarMedalSlotsForBounds(
    float unionLeft, float unionRight, float drawLeft, float drawRight) noexcept {
    float effLeft = drawLeft;
    float effRight = drawRight;
    if (unionLeft < unionRight) {
        if (unionLeft < effLeft) effLeft = unionLeft;
        if (unionRight > effRight) effRight = unionRight;
    }
    float effWidth = effRight - effLeft;
    if (effLeft < 124.0F || effRight > 196.0F) {
        if (effWidth < 88.0F) effWidth = 88.0F;
    } else if (effLeft < 139.0F || effRight > 181.0F) {
        if (effWidth < 58.0F) effWidth = 58.0F;
    }
    return ComputeCtrStarMedalSlots(effWidth);
}

struct CtrHudViewportLinear {
    bool Active = false;
    bool Hideable = false;
    float MaxScale = kCtrHudMaxScale;
    float RefHalfWidth = 0.0F;
    float RefHalfHeight = 0.0F;
    float RefCornerX = 0.0F;
    float RefCornerY = 0.0F;
    float SlopeHalfWidth = 0.0F;
    float SlopeHalfHeight = 0.0F;
    float SlopeCornerX = 0.0F;
    float SlopeCornerY = 0.0F;

    [[nodiscard]] Sm3dlPicaViewportState Evaluate(
        const Sm3dlPicaViewportState& base, float hudScale) const noexcept {
        Sm3dlPicaViewportState out = base;
        if (!Active) {
            return out;
        }
        const float clamped = ClampCtrHudScale(hudScale);
        const float eff = clamped < MaxScale ? clamped : MaxScale;
        const float delta = eff - 1.0F;
        out.HalfWidth = RefHalfWidth + SlopeHalfWidth * delta;
        out.HalfHeight = RefHalfHeight + SlopeHalfHeight * delta;
        out.CornerX = static_cast<int16_t>(std::lround(RefCornerX + SlopeCornerX * delta));
        out.CornerY = static_cast<int16_t>(std::lround(RefCornerY + SlopeCornerY * delta));
        return out;
    }
};

struct CtrHudViewportTag {
    uint64_t Epoch = 0;
    uint64_t DrawOrdinal = 0;
    Sm3dlPicaViewportState ExpectedViewport{};
    CtrHudViewportLinear Linear{};
};

struct CtrSingleScreenStats {
    uint64_t Frames = 0;
    uint64_t ComposedFrames = 0;
    uint64_t RelocatedDraws = 0;
    uint64_t HiddenDraws = 0;
    uint64_t UnknownBoundsDraws = 0;
    uint64_t DroppedRightEyeDraws = 0;
    // A pass predicted to be the lower one was something else (its clear was
    // put back).
    uint64_t MissedLowerPasses = 0;
    // Upper transfers of a composed frame kept out of the queue (only the
    // composed transfer presents), those submitted after all because the
    // frame turned out not to be composed, and those that could not be.
    uint64_t WithheldUpperTransfers = 0;
    uint64_t ReleasedUpperTransfers = 0;
    uint64_t LostUpperImages = 0;
    // Times the prediction was dropped because lower passes stopped.
    uint64_t Resets = 0;
    // 2D draws of the upper pass moved by a scene's rule (the PAUSE title),
    // and those a rule hides (the "3D" hint icons).
    uint64_t MovedUpperDraws = 0;
    uint64_t HiddenUpperDraws = 0;
    // Frames whose lower-screen pieces were not drawn because the upper
    // screen showed the cutscene bars.
    uint64_t CutsceneBarFrames = 0;
    // Raw GSP TextureCopy commands out of the composed target withheld until
    // relocated lower draws finish so captured-frame wipes include them.
    uint64_t WithheldRawCopies = 0;
    CtrSingleScreenScene Scene = CtrSingleScreenScene::Unknown;
};

class CtrSingleScreenComposer final : public Sm3dlPicaPacketSink {
  public:
    // A lower-pass draw of the last composed frame that was moved onto the
    // upper screen.
    using PlacedElement = CtrSingleScreenPlacedElement;

    CtrSingleScreenComposer(Sm3dlNativePicaSubmissionQueue& queue,
                            const Sm3dlPicaPhysicalMemoryView& memory);

    void SetDropRightEye(bool enabled) noexcept { mDropRightEye = enabled; }
    void SetDebug(bool enabled) noexcept { mDebug = enabled; }
    // With the debug report: it lists the upper screen's 2D layer in every
    // scene (to write a rule from), not only where a scene has a rule.
    void SetDebugUpperLayer(bool enabled) noexcept { mMeasureEveryUpperLayoutDraw = enabled; }
    // Widescreen: the presented width over the native 400 pixels (16:9 over
    // 5:3 = 16/15; 1 = off). The renderer widens the upper target by the same
    // factor. Perspective draws of the upper pass are then stretched over
    // the widened target with their projection widened to match, and 2D
    // draws keep their size, anchored by PlaceCtrWidescreenElement.
    void SetWidescreenFactor(float factor) noexcept { mWideFactor = factor > 1.0F ? factor : 1.0F; }
    [[nodiscard]] float WidescreenFactor() const noexcept { return mWideFactor; }
    // Optional in-course 3D camera zoom scale (1.0 = normal, <1.0 = wider FOV,
    // >1.0 = closer) and vertical frustum pitch shift (0.0 = neutral).
    // Safe to update from the host frame thread.
    void SetCourseCameraZoom(float zoom) noexcept {
        mCourseCameraZoom.store(std::clamp(zoom, 0.5F, 1.5F), std::memory_order_relaxed);
    }
    [[nodiscard]] float CourseCameraZoom() const noexcept {
        return mCourseCameraZoom.load(std::memory_order_relaxed);
    }
    void SetCourseCameraPitch(float pitch) noexcept {
        mCourseCameraPitch.store(std::clamp(pitch, -0.35F, 0.35F), std::memory_order_relaxed);
    }
    [[nodiscard]] float CourseCameraPitch() const noexcept {
        return mCourseCameraPitch.load(std::memory_order_relaxed);
    }
    void SetCourseTimerHidden(bool hidden) noexcept {
        mCourseTimerHidden.store(hidden, std::memory_order_relaxed);
    }
    // Course HUD elements hidden one by one (kCtrHudElement* bits) while the
    // elements are still recorded, so scene classification and the reserve
    // item shortcut keep working.
    void SetHiddenHudElementsMask(uint32_t mask) noexcept {
        mHiddenHudElementsMask.store(mask & kCtrHudElementAllMask, std::memory_order_relaxed);
    }
    [[nodiscard]] uint32_t HiddenHudElementsMask() const noexcept {
        return mHiddenHudElementsMask.load(std::memory_order_relaxed);
    }
    // The mask when the lower scene is Course, 0 otherwise (pause, windows,
    // dialogs and the map keep every element).
    [[nodiscard]] uint32_t CourseHiddenHudElementsMask() const noexcept {
        return mScene == CtrSingleScreenScene::Course ? HiddenHudElementsMask() : 0U;
    }
    void SetHudScale(float scale) noexcept {
        mHudScale.store(ClampCtrHudScale(scale), std::memory_order_relaxed);
    }
    [[nodiscard]] float HudScale() const noexcept {
        return mHudScale.load(std::memory_order_relaxed);
    }
    void SetHideHud(bool hidden) noexcept {
        mHideHud.store(hidden, std::memory_order_relaxed);
    }
    [[nodiscard]] bool HideHud() const noexcept {
        return mHideHud.load(std::memory_order_relaxed);
    }
    // Optional horizontal shift (in 3DS upper-screen pixels, >= 0) applied only
    // to the value glyphs ('x' + digits) of the Course Lives counter so the
    // primary character icon stays pinned on the left while leaving room for a
    // second badge alongside it.
    void SetLivesSecondaryIconShift(float shiftPx) noexcept {
        mLivesSecondaryIconShift.store(std::clamp(shiftPx, 0.0F, 64.0F),
                                       std::memory_order_relaxed);
    }
    [[nodiscard]] float LivesSecondaryIconShift() const noexcept {
        return mLivesSecondaryIconShift.load(std::memory_order_relaxed);
    }
    struct LivesPrimaryIconSlot {
        bool Valid = false;
        float RightFrac = 0.0F;
        float CenterYFrac = 0.0F;
        float HeightFrac = 0.0F;
    };
    [[nodiscard]] LivesPrimaryIconSlot PublishedLivesPrimaryIconSlot() const noexcept {
        return {
            mPublishedLivesIconValid.load(std::memory_order_relaxed),
            mPublishedLivesIconRightFrac.load(std::memory_order_relaxed),
            mPublishedLivesIconCenterYFrac.load(std::memory_order_relaxed),
            mPublishedLivesIconHeightFrac.load(std::memory_order_relaxed),
        };
    }
    // Suppresses FileSelect's native animated cursor brackets on Layer >= 2
    // while docked controller navigation owns focus on a file details button.
    void SetSuppressFileSelectCursor(bool suppress) noexcept {
        mSuppressFileSelectCursor.store(suppress, std::memory_order_relaxed);
    }
    [[nodiscard]] bool SuppressFileSelectCursor() const noexcept {
        return mSuppressFileSelectCursor.load(std::memory_order_relaxed);
    }
    // SM3DL's real native FileSelect highlighted slot (0..2, or -1 outside
    // FileSelect / when no cursor brackets were seen), recorded BEFORE hiding
    // the native bracket so CtrDockedTouchNav stays closed-loop synced.
    [[nodiscard]] int FileSelectHighlightedSlot() const noexcept {
        return mPublishedFileSelectHighlightedSlot.load(std::memory_order_acquire);
    }
    // Resets transient scene, fade, placed-element, pause-scrim,
    // result-transition, map-tab, and held-fill state for savestate restores
    // while preserving configuration settings.
    void Reset();
    // Like Reset(), but preserves stereo/composition calibration and active
    // Course/Map scene across in-session savestate loads so the very first
    // rendered frame after Load does not flash unrelocated 3DS HUD.
    void ResetForStateLoad();
    // Uses this scene's layout whatever the lower screen shows (layout
    // experiments; the world map has no signature of its own yet).
    void SetForcedScene(std::optional<CtrSingleScreenScene> scene) noexcept { mForcedScene = scene; }
    // Read on the thread that submits packets.
    [[nodiscard]] const CtrSingleScreenStats& Stats() const noexcept { return mStats; }
    // Draws measured from sample vertices because they lie far outside the
    // view (NdcBounds::FarOutside), and upper draws whose flat rows were not
    // tracked for that reason.
    [[nodiscard]] uint64_t FarSampledDraws() const noexcept { return mMeasureFarSampled; }
    [[nodiscard]] uint64_t FarFlatSkipped() const noexcept { return mFlatFarSkipped; }

    // Maps a point of the presented upper screen (400x240) back to the lower
    // screen through the placements of the last composed frame; nullopt when
    // no relocated element is under the point. Safe to call from another
    // thread than the one that submits packets.
    [[nodiscard]] std::optional<std::pair<uint16_t, uint16_t>> MapTouch(float upperX, float upperY) const;
    // The world map's selected world tab (0-7), -1 when not on the map or
    // not known.
    [[nodiscard]] int SelectedWorldTab() const noexcept { return mSelectedWorldTab.load(std::memory_order_relaxed); }
    // Bitmask (bits 0-7) of unlocked world tabs seen on the map's tab bar
    // (0 when not on the map or while the tab bar is still sliding in).
    [[nodiscard]] uint8_t UnlockedWorldTabMask() const noexcept {
        return mUnlockedWorldTabMask.load(std::memory_order_relaxed);
    }
    // The world chosen with L and R before its tab is tapped
    // (CtrMapWorldPreviewTab, -1: none): the map's arrow and the selected
    // tab's light square are drawn at that tab.
    void SetMapTabPreview(int tab) noexcept { mMapTabPreview.store(tab, std::memory_order_relaxed); }
    // Title demo parallax: off (steady 2D) by default. When opted in via
    // config/title_parallax ("stick" or "sway"), the window raises the 3D
    // slider while on the title screen so the composer can sample stereo rows.
    [[nodiscard]] bool TitleParallaxActive() const noexcept {
        return TitleParallaxEnabled() && Scene() == CtrSingleScreenScene::Title;
    }
    [[nodiscard]] bool TitleParallaxEnabled() const noexcept {
        return mTitleParallaxMode != CtrTitleParallaxMode::Off && mTitleParallax > 0.0F;
    }
    [[nodiscard]] CtrTitleParallaxMode TitleParallaxMode() const noexcept { return mTitleParallaxMode; }
    // Feeds normalized right-stick horizontal tilt [-1, 1] for RightStick
    // parallax peek on the title screen (thread-safe; smoothed per frame).
    void SetTitleParallaxStickX(float normalizedX) noexcept;
    // Computes the latched per-frame stereo blend weight (0.5 = centered between
    // the eyes) for the given monotonic clock time in seconds.
    [[nodiscard]] float ComputeTitleParallaxWeight(double seconds) const noexcept;
    // Test / runtime hook to override parallax mode without touching config files.
    void SetTitleParallaxConfig(CtrTitleParallaxConfig cfg) noexcept;
    void SetUpperPanelScaleConfig(CtrUpperPanelScaleConfig cfg) noexcept {
        mUpperPanelScale = {
            std::clamp(cfg.TitleLogo, 0.5F, 1.0F),
            std::clamp(cfg.Banner, 0.5F, 1.0F),
            std::clamp(cfg.IntroCounter, 0.5F, 1.0F),
        };
    }
    [[nodiscard]] CtrUpperPanelScaleConfig UpperPanelScaleConfig() const noexcept {
        return mUpperPanelScale;
    }
    // The map's lower screen showed the Mario/Luigi button in the last frame.
    [[nodiscard]] bool CharacterButtonShown() const noexcept { return mCharacterButtonShown.load(std::memory_order_relaxed); }
    // The last frame had a cutscene's black bars (the map's pieces are hidden).
    [[nodiscard]] bool CutsceneBarsShown() const noexcept { return mLastCutsceneBars.load(std::memory_order_relaxed); }
    // The last frame had a fullscreen telescope or cannon scope overlay (Course HUD and hints are hidden).
    [[nodiscard]] bool ScopeOverlayShown() const noexcept { return mLastScopeOverlay.load(std::memory_order_relaxed); }
    // Smooth binocular/scope HUD hide animation progress (0 = fully visible, 1 = tucked off-screen).
    [[nodiscard]] static constexpr float ScopeHudSlideEaseFor(float progress) noexcept {
        const float t = progress < 0.0F ? 0.0F : (progress > 1.0F ? 1.0F : progress);
        return t * t * (3.0F - 2.0F * t);
    }
    [[nodiscard]] float ScopeHudHideProgress() const noexcept {
        return mPublishedScopeHudProgress.load(std::memory_order_relaxed);
    }
    [[nodiscard]] float UpperFadeAlpha() const noexcept {
        return mPublishedUpperFadeAlpha.load(std::memory_order_relaxed);
    }
    [[nodiscard]] float ScopeHudSlideEase() const noexcept {
        return ScopeHudSlideEaseFor(ScopeHudHideProgress());
    }
    [[nodiscard]] float ScopeHudReserveSlideOffsetY() const noexcept {
        return kScopeReserveSlideY * ScopeHudSlideEase();
    }
    // Live HUD-size preview tags for draws forwarded to mQueue (thread-safe).
    [[nodiscard]] uint64_t HudTagEpoch() const noexcept {
        return mHudTagEpoch.load(std::memory_order_acquire);
    }
    void TakeHudViewportTags(std::deque<CtrHudViewportTag>& out);
    // The lower screen's fade layer covered more than half of it in the last
    // frame (its pieces are faded out; the button hints wait too).
    [[nodiscard]] bool LowerScreenFadedOut() const noexcept { return mLastLowerFadedOut.load(std::memory_order_relaxed); }
    // The button hints belong to the placed pieces: how strongly the last
    // frame drew them (1 minus the lower screen's fade layer, also during the
    // world map's fade at a world change), and whether it drew any (the first
    // frame of a scene places none yet; the hints wait with them).
    [[nodiscard]] float HintStrength() const noexcept { return mHintStrength.load(std::memory_order_relaxed); }
    [[nodiscard]] bool PiecesPlaced() const noexcept { return mLastPiecesPlaced.load(std::memory_order_relaxed); }
    // The last frame was the world map's fade at a world change: the hints
    // of the map stay, at HintStrength.
    [[nodiscard]] bool MapFadeActive() const noexcept { return mMapFadeHints.load(std::memory_order_relaxed); }
    // True when an active fullscreen upper wipe curtain was present in the last frame.
    [[nodiscard]] bool UpperCurtainActive() const noexcept {
        return mPublishedUpperCurtainActive.load(std::memory_order_relaxed);
    }
    // True when an active fullscreen upper wipe curtain covers presented X.
    [[nodiscard]] bool UpperCurtainCovers(float presentedX) const;
    // True when an active upper-screen iris wipe covers presented (X, Y).
    [[nodiscard]] bool UpperIrisCovers(float presentedX, float presentedY) const;
    // True when an active upper-screen iris wipe covers a button hint (or, for
    // Course's DpadUp reserve-item badge, covers its companion reserve ring).
    [[nodiscard]] bool UpperIrisCoversButtonHint(const CtrButtonHint& hint, float hudScale = 1.0F,
                                                 float scopeReserveSlideY = 0.0F) const;
    // The world map shows one world at rest: no world change's fade, and the
    // new map's pieces have come in. The L/R world shortcut taps a tab only
    // then (one world per press; the game takes a new tap while it still
    // changes world).
    [[nodiscard]] bool MapSettled() const noexcept { return mMapSettled.load(std::memory_order_relaxed); }
    [[nodiscard]] uint64_t FadeMemoHits() const noexcept { return mFadeMemoHits; }
    [[nodiscard]] uint64_t FadeMemoMisses() const noexcept { return mFadeMemoMisses; }
    [[nodiscard]] std::vector<PlacedElement> LastPlacedElements() const;
    // The scene whose layout is in use. Safe to call from another thread.
    [[nodiscard]] CtrSingleScreenScene Scene() const noexcept { return mPublishedScene.load(std::memory_order_acquire); }
    bool ConfigureUiDrawDump(std::string_view spec, const std::string& outputPath) {
        return mUiDrawDumper.Configure(spec, outputPath);
    }

    bool ShouldDropDrawEarly(const std::array<uint32_t, 0x300>& registers) noexcept override;
    bool SubmitHardwareRegisterWrite(const Sm3dlPicaHardwareRegisterWrite& write,
                                     std::string* error = nullptr) override;
    bool SubmitDrawPacket(const Sm3dlPicaDrawPacket& packet, std::string* error = nullptr) override;
    bool SubmitDrawPacketSource(const Sm3dlPicaDrawPacketSource& source,
                                std::string* error = nullptr) override;
    bool SubmitLazyDrawPacketSource(const Sm3dlPicaLazyDrawSource& lazy,
                                    std::string* error = nullptr) override;
    bool QueuesInterruptsAfterGpuWork() const noexcept override {
        return mQueue.QueuesInterruptsAfterGpuWork();
    }
    bool SubmitInterruptAfterGpuWork(Sm3dlPicaInterruptId interrupt,
                                     std::string* error = nullptr) override;
    bool SubmitDisplayTransfer(const Sm3dlPicaDisplayTransfer& transfer, bool* deferredToGpu,
                               std::string* error = nullptr,
                               bool* cpuCopySuppressed = nullptr) override;
    bool SubmitMemoryFill(const Sm3dlPicaMemoryFillCommand& command, bool* deferredToGpu,
                          std::string* error = nullptr) override;
    void BeginCommandListBatch() override {
        mMeasureCertProbe.BeginBatch();
        mQueue.BeginCommandListBatch();
    }
    void EndCommandListBatch() override { mQueue.EndCommandListBatch(); }
    void SetNextRawCopyPreObserved(bool preObserved) noexcept override {
        mQueue.SetNextRawCopyPreObserved(preObserved);
    }

  private:
    friend struct CtrSingleScreenMeasureTestHook;
    enum class DrawPass : uint8_t { Upper, Lower, Other };
    // What the colour clear held in the queue was held for.
    enum class HeldFill : uint8_t { None, RightEye, Lower };
    enum class DrawAction : uint8_t { Forward, Drop, Compose, ComposeUpperSized };

    // Borrowed slices of a draw packet or draw packet source needed to decode
    // and measure vertex bounds without constructing an 11 KiB Sm3dlPicaDrawPacket.
    struct DrawView {
        const std::array<uint32_t, 0x300>& Registers;
        const Sm3dlPicaShaderState& VertexShader;
        const std::array<std::array<float, 4>, 96>& FloatUniforms;
        const std::array<std::array<float, 4>, 16>& DefaultAttributes;
        bool Indexed = false;
        const Sm3dlPicaRegisterFile* PagedRegisters = nullptr;
    };

    [[nodiscard]] static DrawPass ClassifyPass(const std::array<uint32_t, 0x300>& registers) noexcept;
    [[nodiscard]] bool TargetsComposedBuffer(const std::array<uint32_t, 0x300>& registers) const noexcept;
    [[nodiscard]] bool LowerPassComesNext() const noexcept;
    [[nodiscard]] bool RightEyePassActive() const noexcept;
    [[nodiscard]] DrawAction ReceiveDraw(const std::array<uint32_t, 0x300>& registers, DrawPass pass);
    template <typename SubmitFn>
    bool SubmitDrawView(const DrawView& view, SubmitFn&& submit, std::string* error);
    template <typename SubmitFn>
    bool HandleLowerDraw(const DrawView& draw, bool compose, SubmitFn&& submit, std::string* error);
    // A draw with the upper screen's viewport inside the composed lower pass:
    // the 3D model of the stored item, which the game draws with a viewport of
    // the whole target and clips to the item box of the lower screen. It is
    // placed with the item box (the scene's reserve_item rule) or hidden.
    template <typename SubmitFn>
    bool HandleUpperSizedLowerDraw(const DrawView& draw, SubmitFn&& submit, std::string* error);
    // Widescreen placement of an upper-pass draw, set on the queue for the
    // draw submitted next.
    // Upper-pass draws are looked at one by one: for widescreen, or because
    // the scene moves 2D pieces of the upper screen (the PAUSE title).
    [[nodiscard]] bool PlacesUpperDraws(const std::array<uint32_t, 0x300>& registers) const noexcept {
        return mWideFactor > 1.0F || mMeasureEveryUpperLayoutDraw || FlatRowsActive() || TitleParallaxActive() ||
               mCourseCameraZoom.load(std::memory_order_relaxed) != 1.0F ||
               mCourseCameraPitch.load(std::memory_order_relaxed) != 0.0F ||
               (!mPauseScrimSubmittedThisFrame && mLastPauseScrimAlpha > 0.01F) ||
               UpperRuleMayApply(registers);
    }
    // The scene has a rule that can apply to a draw with this first texture.
    [[nodiscard]] bool UpperRuleMayApply(const std::array<uint32_t, 0x300>& registers) const noexcept {
        if (!mPauseScrimSubmittedThisFrame && mLastPauseScrimAlpha > 0.01F &&
            (mScene == CtrSingleScreenScene::Window || mPauseScrimHoldFrames > 0U)) {
            return true;
        }
        if (mUpperScene == CtrSingleScreenScene::Course &&
            (mScopeOverlayThisFrame || mLastScopeOverlay.load(std::memory_order_relaxed) ||
             mScopeHudHideProgress > 0.001F)) {
            return true;
        }
        if (mUpperModalWindowActive) {
            return true;
        }
        constexpr uint16_t kTexture0DimensionsRegister = 0x082U;
        constexpr uint16_t kVertexCountRegister = 0x228U;
        const uint32_t dimensions = registers[kTexture0DimensionsRegister];
        const uint16_t texW = static_cast<uint16_t>((dimensions >> 16U) & 0x7FFU);
        const uint16_t texH = static_cast<uint16_t>(dimensions & 0x7FFU);
        if (((texW == 16U && texH == 16U) || (texW == 8U && texH == 8U)) &&
            registers[kVertexCountRegister] == 24U) {
            return true;
        }
        if (registers[kVertexCountRegister] <= 12U &&
            ((texW == 32U && texH == 32U) ||
             ((mUpperScene == CtrSingleScreenScene::Title ||
               mUpperScene == CtrSingleScreenScene::Unknown ||
               mUpperScene == CtrSingleScreenScene::Window ||
               mUpperScene == CtrSingleScreenScene::Dialog) &&
              texW <= 32U && texH <= 32U))) {
            return true;
        }
        if (mUpperScene == CtrSingleScreenScene::Unknown && mMapFadeArmed &&
            texW == 32U && texH == 32U) {
            return true;
        }
        if (mUpperScene == CtrSingleScreenScene::Unknown && mResultTransitionFromCourse) {
            return (texW == 32U && texH == 256U) ||
                   (mUpperPanelScale.IntroCounter < 0.999F && mUpperCurtain.Active);
        }
        if (mUpperPanelScale.TitleLogo < 0.999F &&
            (mUpperScene == CtrSingleScreenScene::Title ||
             (mUpperScene == CtrSingleScreenScene::Unknown &&
              !mUpperPhotoFrameSeenThisFrame && !mPrevUpperPhotoFrameActive &&
              !mUpperBookWipeSeenThisFrame &&
              IsCtrTitleLogoTextureSize(texW, texH)))) {
            return true;
        }
        if (mUpperPanelScale.IntroCounter < 0.999F &&
            (mUpperCurtain.Active ||
             (mUpperScene == CtrSingleScreenScene::Unknown &&
              ((texW == 32U && texH == 32U) || (texW == 32U && texH == 256U))))) {
            return true;
        }
        if (mUpperScene == CtrSingleScreenScene::Unknown && mMapUpperHudTransition) {
            return true;
        }
        return CtrSingleScreenUpperRuleMayApply(mUpperScene, texW, texH);
    }
    // Set by PlaceUpperDraw: the draw is not submitted (a hidden piece).
    bool mDropUpperDraw = false;
    // This frame's upper pass drew the cutscene frame's top bar.
    bool mCutsceneBarsThisFrame = false;
    // Previous frame's raw upper cutscene-bar flag (independent of lower scene
    // hide rules) and smooth zoom restore factor [0, 1] when leaving a cutscene.
    bool mLastUpperCutsceneBars = false;
    float mCutsceneCameraZoomBlend = 1.0F;
    static constexpr float kCutsceneCameraZoomRestoreStep = 0.125F;
    // This frame's upper pass drew a fullscreen telescope / cannon scope mask.
    bool mScopeOverlayThisFrame = false;
    // Smooth binocular / cannon scope Course HUD tuck-away transition:
    // enters over ~5 guest frames (+0.22/frame), holds tucked for 6 guest
    // frames (~200 ms at 30 Hz) after the scope overlay disappears so native
    // Timer & Coins start sliding in first, then slides back over ~8 frames.
    static constexpr uint8_t kScopeExitHoldFrames = 3U;
    static constexpr float kScopeHudEnterStep = 0.22F;
    static constexpr float kScopeHudExitStep = 0.18F;
    static constexpr float kScopeTopRow1SlideY = 38.0F;
    static constexpr float kScopeTopRow2SlideY = 58.0F;
    static constexpr float kScopeReserveSlideY = 56.0F;
    float mScopeHudHideProgress = 0.0F;
    uint8_t mScopeExitHoldFrames = 0U;
    [[nodiscard]] float EffectiveScopeHudHideProgress() const noexcept;
    [[nodiscard]] float UpperScopeHudHideProgress() const noexcept;
    // Live left-edge anchor (lower pixels) for right-aligned Lives glyphs so
    // 1/2/3/4-digit lives stay flush-left in the top-left HUD stack.
    float mCourseLivesMinLeftThisFrame = kCtrLowerScreenWidth;
    float mCourseLivesAnchorX = 220.0F;
    // Live horizontal span (lower pixels) across split filled/empty Course
    // Star Medal draws so each draw resolves the true 1/2/3-medal slot layout.
    float mCourseStarMedalsMinLeftThisFrame = kCtrLowerScreenWidth;
    float mCourseStarMedalsMaxRightThisFrame = 0.0F;
    float mCourseStarMedalsMinLeft = kCtrLowerScreenWidth;
    float mCourseStarMedalsMaxRight = 0.0F;
    // Live horizontal edge anchors (upper pixels) for World Map HUD counters so
    // W1-1 aligns flush-left with the course track, and Lives + Total Star
    // Medals share one right-docked left rail (Mario directly above Star, x above x).
    float mMapWorldLabelMinLeftThisFrame = kCtrUpperScreenWidth;
    float mMapWorldLabelAnchorX = 11.0F;
    float mMapLivesMinLeftThisFrame = kCtrUpperScreenWidth;
    float mMapLivesMaxRightThisFrame = 0.0F;
    float mMapLivesMinLeft = 340.0F;
    float mMapLivesMaxRight = 394.6F;
    float mMapMedalTotalMinLeftThisFrame = kCtrUpperScreenWidth;
    float mMapMedalTotalMaxRightThisFrame = 0.0F;
    float mMapMedalTotalMinLeft = 179.8F;
    float mMapMedalTotalMaxRight = 222.2F;
    float mMapMedalTotalMinTopThisFrame = kCtrUpperScreenHeight;
    float mMapMedalTotalMaxBottomThisFrame = 0.0F;
    float mMapMedalTotalMinTop = 220.6F;
    float mMapMedalTotalMaxBottom = 240.2F;
    // True when a MessageFont notice ("Saving..." / "Save complete") is drawn
    // in the World Map bottom strip on this frame; suppresses map_tabs so they
    // never collide with the notice text.
    bool mMapBottomNoticeThisFrame = false;
    // World Map HUD readiness gates: hold map_track / appear ramp until the
    // world tabs (W1..W8) are visible on the lower screen and (once upper Map
    // HUD has been seen) upper Map HUD has appeared on this frame too.
    bool mMapTabsVisibleLastFrame = false;
    bool mMapUpperHudSeenThisFrame = false;
    bool mMapUpperHudEverSeen = false;
    // Aggregate vertical centre of FileSelect / FileInfo COPY/DELETE header
    // banner pieces so text, shadow, and plate stay pixel-locked above File A.
    float mFileModeBannerMinTopThisFrame = kCtrUpperScreenHeight;
    float mFileModeBannerMaxBottomThisFrame = 0.0F;
    float mFileModeBannerCenterY = 36.0F;
    bool mFileModeBannerCenterYValid = false;
    // Cached Pause / MapPause Layer-2 backdrop (PicBG) replayed in the upper
    // pass right before the first upper 2D layout draw so the dark scrim dims
    // only the frozen 3D world while keeping 2D HUD, PAUSE, and buttons bright.
    std::optional<Sm3dlPicaDrawPacket> mCachedPauseScrimPacket;
    Sm3dlPicaDecodedDrawState mCachedPauseScrimState{};
    float mLastPauseScrimAlpha = 0.0F;
    float mPauseScrimAlphaThisFrame = 0.0F;
    uint8_t mPauseScrimHoldFrames = 0U;
    CtrSingleScreenScene mPauseScrimOrigin = CtrSingleScreenScene::Unknown;
    bool mPauseScrimSubmittedThisFrame = false;
    bool mUpperRawCopySeenThisFrame = false;
    void EmitPauseScrimBeforeUpper2d(const Sm3dlPicaDecodedDrawState& upperState);
    void RefineUpperPlacement(const Sm3dlPicaDecodedDrawState& state, const CtrLowerScreenRect& upper,
                              bool hideUpperHud, float hudScale, bool stretched,
                              CtrUpperScreenPlacement& placement, bool recordStats = true) noexcept;
    // The upper screen's closing or opening circle (a death, a level's start,
    // the Mario/Luigi switch): one 2D draw of 24 vertices with square bounds
    // far larger than the screen, black with a round hole in its middle. The
    // lower screen fades with a layer of its own at the same time, so its
    // placed pieces stood over the black part (the item ring as a grey disc:
    // the owner's video of 2026-12-01 23:39:31). While the circle is drawn, a
    // placed piece whose middle lies outside the hole is left out
    // (config/lower_iris, desktop SM3DL_LOWER_IRIS; on unless it starts
    // with 0). Presented upper pixels; radius 0 = none in this frame.
    struct UpperIris {
        float CenterX = 0.0F;
        float CenterY = 0.0F;
        float RadiusX = 0.0F;
        float RadiusY = 0.0F;
    };
    UpperIris mUpperIris;
    UpperIris mPrevUpperIris;
    UpperIris mPublishedUpperIris;
    bool mUpperPhotoFrameSeenThisFrame = false;
    bool mPrevUpperPhotoFrameActive = false;
    bool mUpperPhotoIrisRolledOnUpperTransfer = false;
    bool mUpperBookWipeSeenThisFrame = false;
    bool mUpper2dLayoutSeenThisFrame = false;
    bool mUpperModalWindowActive = false;
    CtrLowerScreenRect mUpperModalWindowBounds{};
    [[nodiscard]] bool OutsideUpperIris(float presentedX, float presentedY) const noexcept;
    [[nodiscard]] bool UpperIrisCoversUnlocked(float presentedX, float presentedY) const noexcept;
    void NoteUpperIris(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state, const CtrLowerScreenRect& upper);
    // Horizontal span of an active fullscreen WipeCurtain (yellow level-card /
    // course-clear zigzag curtain, 800x240 with a 32x32 texture) in presented
    // upper pixels. While active, Course lower-screen HUD pieces covered by
    // the curtain stay hidden so they cannot peek onto the yellow level card.
    struct UpperCurtain {
        bool Active = false;
        float Left = 0.0F;
        float Right = 0.0F;
        float RawCenterX = kCtrUpperScreenWidth * 0.5F;
    };
    UpperCurtain mUpperCurtain;
    UpperCurtain mPublishedUpperCurtain;
    CtrUpperPanelScaleConfig mUpperPanelScale{};
    bool mTitleCenteredLogoThisFrame = false;
    bool mTitleLogoBlendLatchedThisFrame = false;
    float mTitleLogoBlendThisFrame = 0.0F;
    std::vector<std::array<float, 2>> mUpperIrisPoints;
    void NoteUpperCurtain(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state,
                          const CtrLowerScreenRect& upper);
    void NoteUpperFade(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state,
                       const CtrLowerScreenRect& upper);
    [[nodiscard]] bool CoveredByUpperCurtain(float presentedX) const noexcept;
    // A frame copy was seen in a file select (or its dialog) frame: the fade
    // after a file is chosen (config/fade_capture). Cleared in any other scene.
    bool mFileSelectFade = false;
    // Set when mUpperScene leaves Course for Unknown (COURSE CLEAR! -> yellow
    // wipe and tally glide) and cleared once any non-Unknown scene resumes.
    bool mResultTransitionFromCourse = false;
    // Set when mUpperScene leaves Map/MapPause for Unknown (world-change white
    // wipe where the first reveal frame draws top-corner Map HUD before the
    // lower screen draws the Map panel) and cleared once any non-Unknown scene resumes.
    bool mMapUpperHudTransition = false;
    bool mMeasureEveryUpperLayoutDraw = false;  // SetDebugUpperLayer
    // config/interp_flat: draws of the 2D layer carry row facts to the queue
    // (Sm3dlPicaDecodedDrawState::FlatRows) for the in-between sampler.
    bool mFlatRows = false;
    // mFlatRows, flipped by the comparison cycle's and the settings menu's
    // bit kFlat.
    [[nodiscard]] bool FlatRowsActive() const noexcept;
    // Set by PlaceUpperDraw: a draw of the upper screen's 2D layer.
    bool mUpperFlatCandidate = false;
    void NoteFlatRows(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state);
    // Title demo parallax (config/title_parallax: off by default; "stick" for
    // player-controlled right-stick peek; "sway" for gentle 0.35x sway).
    // When enabled on the title screen, the window raises the 3D slider so the
    // game renders both eyes; the first 3D draw of each pass supplies the stereo
    // camera delta (right minus left). The blend weight is latched ONCE per
    // frame (preventing intra-frame draw shear) and applied to left-eye 3D draws.
    using CameraRows = std::array<std::array<float, 4>, 7>;
    CtrTitleParallaxMode mTitleParallaxMode = CtrTitleParallaxMode::Off;
    float mTitleParallax = 0.0F;
    std::atomic<float> mTitleParallaxStickTarget{0.0F};
    float mTitleParallaxStickSmoothed = 0.0F;
    float mTitleParallaxFrameWeight = 0.5F;
    bool mTitleParallaxFrameWeightLatched = false;
    std::optional<CameraRows> mLeftCamera;
    std::optional<CameraRows> mRightCamera;
    std::optional<CameraRows> mStereoOffset;
    void CaptureStereoCamera(const std::array<std::array<float, 4>, 96>& floats,
                             const std::array<uint32_t, 0x300>& registers);
#if !defined(__SWITCH__)
    void DumpParticleRows(const DrawView& draw);
#endif
    // The facts depend on the path through the program and the rows read
    // through address registers, which only the vertex inputs, the integer
    // and boolean uniforms and the Discrete rows decide: a draw with the same
    // program, inputs and Discrete row values has the same facts.
    struct FlatRowsMemo {
        uint64_t ProgramIdentity = 0;
        uint64_t SwizzleIdentity = 0;
        uint64_t InputHash = 0;
        uint64_t ColorMask = 0;
        uint64_t IgnoredOutputMask = 0;
        uint32_t EntryPoint = 0;
        uint32_t VertexCount = 0;
        uint32_t OutputMask = 0;
        std::array<std::array<uint8_t, 4>, 4> IntegerUniforms{};
        std::array<bool, 16> BooleanUniforms{};
        std::vector<std::array<float, 4>> DiscreteValues;
        Sm3dlPicaFlatRowFacts Facts;
        bool PreserveC7 = false;
    };
    template <size_t Capacity>
    struct MemoBucketIndex {
        static_assert(Capacity >= 1U && Capacity < 0xFFFFU && (Capacity & (Capacity - 1U)) == 0U);
        static constexpr uint16_t kEmpty = 0xFFFFU;
        std::array<uint16_t, Capacity> Head;
        std::array<uint16_t, Capacity> Prev;
        std::array<uint16_t, Capacity> Next;
        std::array<uint16_t, Capacity> Bucket;

        MemoBucketIndex() noexcept {
            Head.fill(kEmpty);
            Prev.fill(kEmpty);
            Next.fill(kEmpty);
            Bucket.fill(kEmpty);
        }

        static constexpr uint16_t BucketOf(uint64_t key) noexcept {
            return static_cast<uint16_t>((key ^ (key >> 16U) ^ (key >> 32U)) & (Capacity - 1U));
        }

        void Unlink(uint16_t slot) noexcept {
            const uint16_t oldBucket = Bucket[slot];
            if (oldBucket != kEmpty) {
                const uint16_t p = Prev[slot];
                const uint16_t n = Next[slot];
                if (p != kEmpty) {
                    Next[p] = n;
                } else {
                    Head[oldBucket] = n;
                }
                if (n != kEmpty) {
                    Prev[n] = p;
                }
                Prev[slot] = kEmpty;
                Next[slot] = kEmpty;
                Bucket[slot] = kEmpty;
            }
        }

        void Relink(uint16_t slot, uint64_t newKey) noexcept {
            Unlink(slot);
            const uint16_t b = BucketOf(newKey);
            const uint16_t oldHead = Head[b];
            Prev[slot] = kEmpty;
            Next[slot] = oldHead;
            if (oldHead != kEmpty) {
                Prev[oldHead] = slot;
            }
            Head[b] = slot;
            Bucket[slot] = b;
        }
    };

    static constexpr size_t kFlatRowsMemoEntries = 256U;
    std::vector<FlatRowsMemo> mFlatRowsMemo;
    std::array<uint64_t, kFlatRowsMemoEntries> mFlatRowsMemoHashes{};
    MemoBucketIndex<kFlatRowsMemoEntries> mFlatRowsMemoIndex;
    size_t mFlatRowsMemoNext = 0;
    std::vector<std::array<std::array<float, 4>, 16>> mFlatGathered;
    uint64_t mFlatRowsMemoHits = 0;
    uint64_t mFlatRowsMemoMisses = 0;
    void SetUpperViewport(const Sm3dlPicaViewportState& original, const CtrSingleScreenViewport& moved,
                          const CtrHudViewportLinear* hudLinear = nullptr);
    void StageHudViewportTag(const Sm3dlPicaViewportState& expectedViewport,
                             const CtrHudViewportLinear& linear) noexcept;
    template <typename RawSubmitFn>
    bool ForwardDrawToQueue(RawSubmitFn&& rawSubmit, std::string* error);
    bool MoveUpperLayoutDraw(const DrawView& draw, bool wide, bool isLayoutRow);
    void PlaceUpperDraw(const DrawView& draw);
    struct NdcBounds {
        // Clip x / w and y / w of the vertices: y is the presented horizontal
        // axis, x the vertical one.
        float MinX = 0.0F, MaxX = 0.0F, MinY = 0.0F, MaxY = 0.0F;
        bool Known = false;
        // Some vertex had w different from 1 (a perspective draw).
        bool Perspective = false;
        // Some vertex was measured (Known: every one was).
        bool Any = false;
        // Wholly more than kFarOutsideView beyond one side of the view: the
        // game parks layout panes there (the title's first step draws about
        // 400 such draws once). Known is true; a draw of more than 64
        // vertices may have been measured from sample vertices only.
        bool FarOutside = false;
    };
    struct CompactActiveInputsView {
        const std::array<float, 4>* Data = nullptr;
        const uint8_t* ActiveRegs = nullptr;
        const uint8_t* RegToSlot = nullptr;
        uint32_t VertexCount = 0;
        uint16_t ActiveRegMask = 0;
        uint8_t ActiveRegCount = 0;
    };
    // cornersOnly: gives up (Known false) at the first vertex that is not on
    // the left or right side of the view.
    // allowFarProbe: allows the strided far-outside sample shortcut (upper
    // screen layout panes; disabled for lower-screen Measure() misses where
    // draws are never parked far outside).
    [[nodiscard]] NdcBounds MeasureNdc(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state,
                                       bool cornersOnly = false, bool allowFarProbe = true) const;
    // The float uniform components the draw's alpha output is proportional
    // to: per component (x, y, z, w), bit n for row n.
    using UniformComponents = std::array<std::array<uint64_t, 2>, 4>;
    [[nodiscard]] std::optional<UniformComponents> AlphaColorComponents(
        const DrawView& draw, const Sm3dlPicaDecodedDrawState& state) const;
    // The colour output (semantics R, G, B, A) of the draw's first vertex.
    [[nodiscard]] std::optional<std::array<float, 4>> MeasureVertexColor(
        const DrawView& draw, const Sm3dlPicaDecodedDrawState& state) const;
    [[nodiscard]] NdcBounds MeasureNdcUncached(
        const DrawView& draw, const Sm3dlPicaDecodedDrawState& state, bool cornersOnly,
        std::array<uint64_t, 2>* uniformReads = nullptr,
        std::vector<std::array<float, 2>>* points = nullptr,
        bool farProbeOnly = false,
        const CompactActiveInputsView* compactInputs = nullptr,
        bool allowFarProbe = true,
        bool* farSampledOut = nullptr) const;
    [[nodiscard]] bool SamplesRawCopy(const Sm3dlPicaDecodedDrawState& state) const noexcept;
    [[nodiscard]] bool SamplesWithheldRawCopy(const std::array<uint32_t, 0x300>& registers) const noexcept;
    bool FlushWithheldRawCopies(std::string* error = nullptr);
    [[nodiscard]] CtrLowerScreenElement Measure(const DrawView& draw,
                                                const Sm3dlPicaDecodedDrawState& state) const;
    [[nodiscard]] bool IsKnownLeftEyeOutput(uint32_t guestAddress) const noexcept;
    void StartFrameAfterMissedLowerPass();
    void ResetPrediction();
    void ReleaseWithheldUpperTransfer();
    void DropWithheldUpperTransfer();
    void FinishFrame(const Sm3dlPicaDisplayTransfer& lowerTransfer);

    Sm3dlNativePicaSubmissionQueue& mQueue;
    const Sm3dlPicaPhysicalMemoryView& mMemory;
    bool mDropRightEye = true;
    bool mDebug = false;
    float mWideFactor = 1.0F;
    std::atomic<float> mCourseCameraZoom{1.0F};
    std::atomic<float> mCourseCameraPitch{0.0F};
    std::atomic<bool> mCourseTimerHidden{false};
    std::atomic<uint32_t> mHiddenHudElementsMask{0U};
    std::atomic<float> mHudScale{1.0F};
    std::atomic<bool> mHideHud{false};
    std::atomic<bool> mSuppressFileSelectCursor{false};
    // The uniform rows of the matrix that produces the clip position, per
    // vertex program seen (FindProjectionRows), keyed by a fingerprint of
    // the program.
    struct ProjectionRows {
        uint64_t Fingerprint = 0;
        bool Found = false;
        uint8_t FirstRow = 0;
        // Component of the w row that multiplies each of x, y, z, w of the
        // position the matrix is applied to.
        std::array<uint8_t, 4> Selector{0, 1, 2, 3};
    };
    std::vector<ProjectionRows> mProjectionRows;
    // The projection row of clip y (the presented horizontal axis) of a lower
    // draw's vertex program, for the frame copy of config/fade_capture; false
    // when the program's projection was not found.
    bool FindLowerProjectionFirstRow(const DrawView& draw, uint8_t& firstRow) const;
    bool FindLowerClipYRow(const DrawView& draw, uint8_t& row) const;
    void PollStarMedalPulseEvents(std::chrono::steady_clock::time_point now) noexcept;
    uint64_t mLastStarMedalEvent = 0U;
    std::array<std::chrono::steady_clock::time_point, 3> mStarMedalPulseStart{};
    std::array<bool, 3> mStarMedalPulseActive{};
    std::chrono::steady_clock::time_point mStarMedalPassNow{};
    bool mStarMedalPolledThisPass = false;
    // Texture memory the title filled with raw copies of a rendered target
    // (screen wipes sample it): start address and byte count.
    std::array<std::pair<uint32_t, uint32_t>, 8> mRawCopyOutputs{};
    size_t mRawCopyOutputNext = 0;
    // Debug report: the 2D draws of the upper pass placed this frame.
    struct UpperPlaced {
        float Left = 0.0F, Right = 0.0F, Top = 0.0F, Bottom = 0.0F;
        bool Moved = false;  // by a scene's upper-screen rule
        bool Known = false;
        CtrWidescreenPlacement Placement;
        uint32_t VertexCount = 0;
        uint16_t Tex0Width = 0;
        uint16_t Tex0Height = 0;
        uint32_t Tex0Addr = 0;
    };
    std::vector<UpperPlaced> mUpperPlaced;
    // Recent measured draws (MeasureNdc): what the result depends on, and
    // the result. Used on the thread that submits packets only.
    static constexpr size_t kMeasureMemoEntries = 256U;
    static constexpr size_t kMaxMeasureVersionLoaders = 4U;
    struct MeasureVersionLoader {
        uint64_t Layout64 = 0;
        uint64_t WriteGen = 0;
        uint32_t PhysicalAddress = 0;
        uint32_t SpanStart = 0;
        uint32_t SpanBytes = 0;
        uint32_t Reserved = 0;
    };
    struct MeasureMemo {
        uint64_t Key = 0;
        // Bit 0: hit at least once since insert; bits 1..63: last used frame.
        uint64_t FrameState = 0;
        // Zero-gather version-hit metadata (active when VersionValid is true).
        uint64_t VersionMeta0 = 0;
        uint64_t VersionMeta1 = 0;
        uint64_t ProgramIdentity = 0;
        uint64_t SwizzleIdentity = 0;
        uint64_t AttrFmtRegs = 0;
        uint64_t InputMapRegs = 0;
        std::array<float, 4> FirstReadUniform{};
        // Bit n: the program read float uniform n (excluding FirstReadRow).
        std::array<uint64_t, 2> FloatUniformReads{};
        std::array<std::array<uint8_t, 4>, 4> IntegerUniforms{};
        std::array<bool, 16> BooleanUniforms{};
        uint64_t VersionIndexGen = 0;
        uint64_t LastVerifiedGlobalCert = 0;
        uint32_t VersionIndexOrOffset = 0;
        uint32_t VersionIndexBytes = 0;
        uint32_t ReadUniformOffset = 0;
        uint16_t ReadUniformCount = 0;
        uint16_t ReadUniformCapacity = 0;
        uint8_t FirstReadRow = 0xFFU;
        uint8_t VersionLoaderCount = 0;
        bool VersionValid = false;
        bool CornersOnly = false;
        uint16_t DefaultAttrMask = 0;
        uint8_t DefaultAttrCount = 0;
        uint8_t DefaultAttrCapacity = 0;
        uint32_t DefaultAttrOffset = 0;
        NdcBounds Bounds;
        std::array<MeasureVersionLoader, kMaxMeasureVersionLoaders> VersionLoaders{};
        // Attached NoteFlatRows facts for dynamic MOVA sprites: reused without
        // re-gathering vertices when MeasureNdc takes a zero-gather hit.
        bool FlatValid = false;
        bool FlatPreserveC7 = false;
        uint8_t FlatPositionRegister = 0;
        uint8_t FlatPositionComponents = 0;
        uint8_t FlatDiscreteCount = 0;
        uint8_t FlatDiscreteCapacity = 0;
        uint16_t FlatOutputMask = 0;
        uint32_t FlatDiscreteOffset = 0;
        uint64_t FlatColorMask = 0;
        uint64_t FlatIgnoredOutputMask = 0;
        Sm3dlPicaFlatRowFacts FlatFacts;
        // Content fallback metadata and pool slice (cold on version hits).
        uint16_t ActiveRegMask = 0;
        uint16_t VertexCount = 0;
        uint32_t EntryPoint = 0;
        uint32_t PosPacked = 0;
        uint32_t ProgramWordCount = 0;
        uint32_t SwizzleWordCount = 0;
        uint32_t ActiveInputOffset = 0;
        uint16_t ActiveInputCount = 0;
        uint16_t ActiveInputCapacity = 0;
        std::vector<uint32_t> Program;
        std::vector<uint32_t> Swizzles;
    };
    mutable std::vector<MeasureMemo> mMeasureMemo;
    mutable std::array<uint64_t, kMeasureMemoEntries> mMeasureMemoKeys{};
    mutable MemoBucketIndex<kMeasureMemoEntries> mMeasureMemoIndex;
    mutable std::array<uint64_t, kMeasureMemoEntries> mMeasureVersionKeys{};
    mutable MemoBucketIndex<kMeasureMemoEntries> mMeasureVersionIndex;
    static constexpr size_t kMeasureProgMaskSets = 64U;
    struct MeasureProgReadMaskEntry {
        bool Valid = false;
        uint64_t ProgramIdentity = 0U;
        uint64_t SwizzleIdentity = 0U;
        uint32_t EntryPoint = 0U;
        uint32_t PosPacked = 0U;
        uint16_t BoolMask = 0U;
        std::array<uint64_t, 2> ReadMask{};
    };
    struct MeasureProgReadMaskSet {
        std::array<MeasureProgReadMaskEntry, 2> Ways{};
        uint8_t NextWay = 0U;
    };
    mutable std::array<MeasureProgReadMaskSet, kMeasureProgMaskSets> mMeasureProgReadMasks{};
    mutable size_t mMeasureMemoNext = 0;
    mutable std::vector<std::array<float, 4>> mMeasureReadUniformPool;
    mutable std::vector<std::array<float, 4>> mMeasureActiveInputPool;
    mutable std::vector<std::array<float, 4>> mMeasureDefaultAttrPool;
    mutable std::vector<std::array<float, 4>> mMeasureFlatDiscretePool;
    mutable std::vector<std::array<float, 4>> mMeasurePoolScratch;
    mutable size_t mReadUniformCompactLimit = 8192U;
    mutable size_t mActiveInputCompactLimit = 16384U;
    mutable size_t mDefaultAttrCompactLimit = 2048U;
    mutable size_t mFlatDiscreteCompactLimit = 2048U;
    mutable std::vector<std::array<float, 4>> mMeasureActiveInputs;
    mutable std::vector<std::array<float, 4>> mFlatActiveInputs;
    mutable const Sm3dlPicaDecodedDrawState* mMeasureGatheredState = nullptr;
    mutable uint32_t mMeasureGatheredVertexCount = 0;
    mutable uint16_t mMeasureGatheredActiveMask = 0;
    mutable uint8_t mMeasureGatheredActiveCount = 0;
    mutable std::array<uint8_t, 16> mMeasureGatheredActiveRegs{};
    mutable std::array<uint8_t, 16> mMeasureGatheredRegToSlot{};
    mutable bool mMeasureGatheredValid = false;
    mutable uint16_t mLastMeasureHitSlot = MemoBucketIndex<kMeasureMemoEntries>::kEmpty;
    mutable const Sm3dlPicaDecodedDrawState* mLastMeasureHitState = nullptr;
    mutable uint64_t mMeasureMemoHits = 0;
    mutable uint64_t mMeasureVersionHits = 0;
    mutable uint64_t mMeasureMemoMisses = 0;
    mutable AdaptiveGlobalCertProbe mMeasureCertProbe;
    // Corner-only measurements (perspective draws of at most 12 vertices in
    // a widened picture): calls, and those that went past the memo.
    mutable uint64_t mMeasureCornerCalls = 0;
    mutable uint64_t mMeasureCornerDirect = 0;
    mutable uint64_t mMeasureLargeDraws = 0;
    mutable uint64_t mMeasureFarSampled = 0;
    uint64_t mFlatFarSkipped = 0;
    // Vertex programs evaluated on the CPU, by place (debug report).
    mutable std::array<uint64_t, 6> mEvaluations{};
    // Memo of AlphaColorComponents behind off-by-default config/fade_memo
    // (desktop SM3DL_FADE_MEMO=1), keyed by program, output semantics,
    // deduplicated vertex inputs and every float uniform row read.
    struct FadeMemo {
        uint64_t Key = 0;
        std::vector<uint32_t> Program;
        std::vector<uint32_t> Swizzles;
        std::array<std::array<float, 4>, 96> FloatUniforms{};
        std::array<uint64_t, 2> FloatUniformReads{};
        std::array<std::array<uint8_t, 4>, 4> IntegerUniforms{};
        std::array<bool, 16> BooleanUniforms{};
        uint32_t EntryPoint = 0;
        uint32_t OutputMask = 0;
        std::array<uint32_t, 7> OutputMap{};
        std::vector<std::array<std::array<float, 4>, 16>> Inputs;
        std::optional<UniformComponents> Found;
    };
    mutable std::vector<FadeMemo> mFadeMemo;
    mutable size_t mFadeMemoNext = 0;
    mutable uint64_t mFadeMemoHits = 0;
    mutable uint64_t mFadeMemoMisses = 0;
    uint64_t mWidePerspectiveDraws = 0;
    uint64_t mWideViewFillingQuads = 0;
    uint64_t mWideUnknownProgramDraws = 0;
    std::optional<CtrSingleScreenScene> mForcedScene;

    // Upper transfers seen since the last lower transfer, and how many a frame
    // had last time (0 = not learned yet: the stream passes through untouched).
    uint32_t mUpperTransfers = 0;
    uint32_t mUpperTransfersPerFrame = 0;
    std::optional<Sm3dlPicaDisplayTransfer> mFirstUpperTransfer;
    // Physical address of the colour buffer the first upper transfer read:
    // the target the frame is composed in.
    std::optional<uint32_t> mComposedTarget;
    HeldFill mHeldFill = HeldFill::None;
    bool mComposingLowerPass = false;
    // Viewport corner of the lower pass's own draws (the reference for
    // placing an upper-sized draw of that pass with the same transform).
    int16_t mLowerViewportCornerX = 0;
    int16_t mLowerViewportCornerY = 0;
    // The pass being received was expected to be the lower one and is not.
    bool mLowerPassMispredicted = false;
    // Draws of the pass being received were dropped as the right eye.
    bool mDroppedDrawsThisPass = false;
    // The frame's first upper transfer while it is withheld (see
    // SubmitDisplayTransfer), and whether the last finished frame was composed.
    std::optional<Sm3dlPicaDisplayTransfer> mWithheldLeftEye;
    // Raw GSP TextureCopy commands out of *mComposedTarget withheld until
    // relocated lower draws finish so screen wipes capture the composed picture.
    std::vector<Sm3dlPicaDisplayTransfer> mWithheldRawCopies;
    // A colour clear of the composed target that the queue runs on the GPU
    // arrived after the latest upper transfer (so a lower pass can be laid
    // over the upper image); whether the last finished frame's lower pass was
    // composed or could have been; and whether the frame being received has
    // shown it will not be composed (its withheld transfer was released).
    bool mClearSinceUpperTransfer = false;
    bool mLastLowerPassComposable = false;
    bool mFrameWillNotCompose = false;
    uint32_t mConsecutiveMissedLowerPasses = 0;
    // Output addresses of the first upper transfer of the last finished
    // frames (a title swaps between two framebuffers per screen).
    std::array<uint32_t, 4> mLeftEyeOutputs{};
    size_t mLeftEyeOutputCount = 0;
    size_t mNextLeftEyeOutput = 0;

    // Elements of the lower pass being received. The scene is classified from
    // the previous frame's elements: one frame late, but every draw of a frame
    // then sees the same decision.
    std::vector<CtrLowerScreenElement> mElements;
    // The lower screen's fade layer (IsCtrLowerScreenFadeLayer, drawn after the
    // pieces): the alpha measured in this frame, and last frame's, which the
    // pieces take, with the scene it was measured in.
    float mLowerFadeMeasured = 0.0F;
    float mLowerFadeApplied = 0.0F;
    CtrSingleScreenScene mLowerFadeScene = CtrSingleScreenScene::Unknown;
    // The layer's place in the pass (index in mElements): pieces after it
    // are not faded when a dimming layer sits under a menu, unless the fade
    // layer sat after all non-backdrop pieces of the pass (or is FileSelect's
    // white fade-in layer, which is drawn before the back button and cursor
    // corner brackets).
    size_t mLowerFadeMeasuredIndex = 0;
    size_t mLowerFadeAppliedIndex = 0;
    bool mLowerFadeMeasuredAtEnd = false;
    bool mLowerFadeAppliedAtEnd = false;
    bool mLowerFadeMeasuredWhite = false;
    bool mLowerFadeAppliedWhite = false;
    // Full-screen upper-screen white fade (e.g. WipeFadeWhite when exiting a
    // cloud bonus room) so relocated lower-screen HUD and overlays fade with it.
    float mUpperWhiteFadeMeasured = 0.0F;
    float mUpperWhiteFadeApplied = 0.0F;
    // Some piece (not a backdrop) came before in this frame, placed or not.
    bool mPieceThisFrame = false;
    // What the lower pass has drawn so far in this frame (HandleLowerDraw).
    uint32_t mPassBackdrops = 0;
    bool mPassDimOverlay = false;
    bool mPassWindowPiece = false;
    bool mPassFrameCapture = false;
    std::array<uint8_t, 3> mPassFileSelectRightBrackets{};
    std::array<uint8_t, 3> mPassFileSelectLeftBrackets{};
    void ClearLowerElements() noexcept;
    [[nodiscard]] float LowerFadeFor(const CtrLowerScreenElement& element, bool frameCapture) const noexcept;
    std::vector<PlacedElement> mPlaced;
    CtrSingleScreenScene mScene = CtrSingleScreenScene::Unknown;
    // The scene whose rules place the upper screen's own pieces: mScene, or
    // under a message window or a notice the scene before it.
    CtrSingleScreenScene mUpperScene = CtrSingleScreenScene::Unknown;
    std::atomic<CtrSingleScreenScene> mPublishedScene{CtrSingleScreenScene::Unknown};
    CtrSingleScreenStats mStats;

    mutable std::mutex mPlacedMutex;
    std::vector<PlacedElement> mLastPlaced;
    // The selected world tab on the map (0-7; -1 elsewhere), for the L/R
    // shortcut of the input layer: the 40-pixel coloured base under the
    // selected world's name. Read from the input thread.
    std::atomic<int> mSelectedWorldTab{-1};
    std::atomic<int> mPublishedFileSelectHighlightedSlot{-1};
    std::atomic<uint8_t> mUnlockedWorldTabMask{0U};
    std::atomic<int> mMapTabPreview{-1};
    std::atomic<bool> mCharacterButtonShown{false};
    std::atomic<bool> mLastCutsceneBars{false};
    std::atomic<bool> mLastScopeOverlay{false};
    std::atomic<float> mPublishedScopeHudProgress{0.0F};
    std::atomic<float> mPublishedUpperFadeAlpha{0.0F};
    std::atomic<uint64_t> mHudTagEpoch{1U};
    uint64_t mSubmittedDrawOrdinal = 0U;
    std::optional<CtrHudViewportTag> mStagedHudViewportTag;
    mutable std::mutex mHudTagMutex;
    std::deque<CtrHudViewportTag> mPendingHudTags;
    std::atomic<bool> mLastLowerFadedOut{false};
    std::atomic<float> mHintStrength{1.0F};
    std::atomic<bool> mLastPiecesPlaced{false};
    std::atomic<bool> mMapFadeHints{false};
    std::atomic<bool> mPublishedUpperCurtainActive{false};
    std::atomic<bool> mMapSettled{false};
    std::atomic<float> mLivesSecondaryIconShift{0.0F};
    LivesPrimaryIconSlot mLivesIconThisFrame{};
    std::atomic<bool> mPublishedLivesIconValid{false};
    std::atomic<float> mPublishedLivesIconRightFrac{0.0F};
    std::atomic<float> mPublishedLivesIconCenterYFrac{0.0F};
    std::atomic<float> mPublishedLivesIconHeightFrac{0.0F};
    // World map, world change (config/map_fade, on; desktop SM3DL_MAP_FADE):
    // the lower screen then draws a copy of the last picture and over it a
    // white layer whose alpha rises to 1 in 20 game steps, while the upper
    // screen fades to white. The map's placed pieces are in that copy, so
    // they vanished at once (the owner's fifth console run). Pieces of the
    // copy are drawn where the map's pieces were (mMapFadePatches: rectangles
    // of the presented picture in upper-screen pixels, on the widened picture
    // from its left edge), each with the white layer over it. A level entry
    // starts with the same copy and then draws the wipe curtain: the patches
    // end with the first frame that drew anything else after the copy.
    std::vector<CtrLowerScreenRect> mMapFadePatches;
    bool mMapFadeArmed = false;      // the last frame was the map, or such a fade
    bool mMapFadeThisFrame = false;  // this frame's lower pass began with the copy
    bool mMapFadeOtherPiece = false; // and then drew something else than the layer
    bool mMapCurtainWipeThisFrame = false; // level-entry curtain wipe over the copy
    bool mMapFadePatchesUncoveredThisFrame = false; // at least one patch remained uncovered
    float mMapFadeAlpha = 0.0F;      // the layer's alpha in this frame
    uint64_t mMapFadeIdentityEpoch = 0U;
    // World map reveal wipe: on the first frames of a newly loaded world, the
    // lower screen draws its pieces and then the 8x64 vertical white gradient
    // layer over them while the upper screen uncovers from the top. Hold the
    // relocated map pieces while that wipe layer is present so they do not
    // appear over the still-white portion of the screen.
    bool mMapRevealLayerMeasured = false;
    bool mMapRevealLayerApplied = false;
    // Map frames in a row before this one (0 in the first): the pieces of a
    // map that has just appeared come in over kMapAppearFrames game steps.
    static constexpr uint32_t kMapAppearFrames = 10U;
    uint32_t mMapFrames = 0;
    template <typename SubmitFn>
    bool DrawMapFadePatches(const DrawView& draw, const Sm3dlPicaDecodedDrawState& state,
                            const CtrSingleScreenPlacement& placement, bool copy, SubmitFn&& submit,
                            std::string* error);
    // The scene and HUD scale of the last composed frame (MapTouch's fallback to its rules).
    CtrSingleScreenScene mLastPlacedScene = CtrSingleScreenScene::Unknown;
    float mLastPlacedHudScale = 1.0F;
    // Scratch flat buffers used only when SubmitDrawPacket (or a source
    // without flat pointers) is called from tests or diagnostic mode.
    std::array<uint32_t, 0x300> mScratchRegisters{};
    std::array<std::array<float, 4>, 96> mScratchFloatUniforms{};
    // Reusable decoded draw state for the draw currently being processed so
    // composer passes never zero-construct a fresh Sm3dlPicaDecodedDrawState
    // per draw and never decode the same draw more than once.
    Sm3dlPicaDecodedDrawState mScratchDecodedState{};
    std::array<uint64_t, 8> mScratchDecodedPageIds{};
    bool mScratchDecodedCacheValid = false;
    bool mScratchDecodedValid = false;
    bool EnsureScratchDecoded(const DrawView& draw);
    struct LastProjectionLookup {
        uint64_t ProgramIdentity = 0;
        uint64_t SwizzleIdentity = 0;
        size_t ProgramWordCount = 0;
        size_t SwizzleWordCount = 0;
        uint32_t EntryPoint = 0;
        uint32_t PositionRegister = 0xFFU;
        ProjectionRows Rows{};
        bool Valid = false;
    };
    LastProjectionLookup mLastProjectionLookup{};
    static constexpr size_t kStaticFlatFactsSlots = 32U;
    struct StaticFlatFactsEntry {
        // Bit 63: Valid; bit 62: IsStatic; bits 0..12: ProgramWordCount;
        // bits 13..25: SwizzleWordCount; bits 26..37: EntryPoint;
        // bits 38..53: OutputMask; bits 54..57: PositionRegister;
        // bits 58..61: PositionComponents.
        uint64_t Meta = 0U;
        uint64_t ProgramIdentity = 0U;
        uint64_t SwizzleIdentity = 0U;
        uint64_t ColorMask = 0U;
        uint64_t IgnoredOutputMask = 0U;
        uint64_t BoolLo = 0U;
        uint64_t BoolHi = 0U;
        Sm3dlPicaFlatRowFacts Facts;
        bool PreserveC7 = false;
    };
    std::array<StaticFlatFactsEntry, kStaticFlatFactsSlots> mStaticFlatFactsCache{};
    UiDrawDumper mUiDrawDumper{};
};

} // namespace Sm3dlNativeGame
