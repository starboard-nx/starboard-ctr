#pragma once

// Reusable title-agnostic cutscene skip controller, provider contract, and
// Switch overlay pill layout for starboard-ctr.
//
// Individual game repositories register only a tiny status query + trigger
// callback in TitleHooks::CutsceneSkip; all edge/hold gating, input
// consumption, smooth fade-in/out animation, Settings/modal suppression,
// localized Switch pill chrome, and bottom-right FPS clearance are shared here.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace StarboardCtr {

enum class CutsceneSkipTriggerMode : uint8_t {
    PressPlus = 0U,
    HoldPlus = 1U,
};

[[nodiscard]] constexpr uint32_t PackCutsceneSkipRgba32(
    uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255U) noexcept {
    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8U) |
           (static_cast<uint32_t>(b) << 16U) |
           (static_cast<uint32_t>(a) << 24U);
}

// Optional built-in accent color presets (packed RGBA8888, alpha 255). Leaving
// AccentRgba32 == 0U falls back cleanly to TitleHooks::MenuTheme.SelectRim.
inline constexpr uint32_t kCutsceneSkipAccentGold =
    PackCutsceneSkipRgba32(236U, 198U, 72U, 255U);
inline constexpr uint32_t kCutsceneSkipAccentWarmGold =
    PackCutsceneSkipRgba32(250U, 204U, 64U, 255U);
inline constexpr uint32_t kCutsceneSkipAccentCrimson =
    PackCutsceneSkipRgba32(232U, 58U, 58U, 255U);
inline constexpr uint32_t kCutsceneSkipAccentAmber =
    PackCutsceneSkipRgba32(242U, 162U, 48U, 255U);

[[nodiscard]] constexpr uint32_t ResolveCutsceneSkipAccentRgba32(
    uint32_t statusAccentRgba32,
    uint32_t providerAccentRgba32,
    uint32_t themeSelectRim) noexcept {
    if (statusAccentRgba32 != 0U) {
        return statusAccentRgba32;
    }
    if (providerAccentRgba32 != 0U) {
        return providerAccentRgba32;
    }
    if (themeSelectRim != 0U) {
        return themeSelectRim;
    }
    return PackCutsceneSkipRgba32(72U, 206U, 240U, 255U);
}

struct CutsceneSkipStatus {
    // True while the title is inside a skippable cutscene (or transitioning out
    // of one). When Active and ConsumePlusWhileActive are true, physical + is
    // cleanly swallowed from guest HID so it never leaks into Pause/Start.
    bool Active = false;
    // True while the title is ready to accept a skip request.
    bool Waiting = false;
    CutsceneSkipTriggerMode Mode = CutsceneSkipTriggerMode::HoldPlus;
    // Continuous hold duration in seconds required in HoldPlus mode.
    float HoldDurationSec = 0.55F;
    // Optional per-cutscene packed RGBA8888 accent color override (0 = use
    // CutsceneSkipProvider::AccentRgba32 or TitleHooks::MenuTheme.SelectRim).
    uint32_t AccentRgba32 = 0U;
};

struct CutsceneSkipProvider {
    void* UserData = nullptr;
    // Queried once per host frame during active runtime (never while Settings
    // menu, Mii Picker, host modal, or preparation screen is open).
    CutsceneSkipStatus (*QueryStatus)(void* userData) = nullptr;
    // Invoked on a clean + rising edge (PressPlus) or when the + hold reaches
    // 100% (HoldPlus). Returns true when the title accepted the skip request.
    bool (*TriggerSkip)(void* userData) = nullptr;
    // When true, cleanly swallows + from guest HID while Active (and keeps +
    // latched until physically released so finishing a skip never opens Pause).
    bool ConsumePlusWhileActive = true;
    // When true, the Hold-(+)-to-skip pill stays completely hidden during
    // cutscenes until the player presses/holds +, then reveals immediately
    // while holding or showing "Skipping..." and fades out cleanly on release.
    bool HiddenUntilPressed = false;
    // Optional per-game packed RGBA8888 accent color (PackCutsceneSkipRgba32 /
    // PackRgba32, e.g. kCutsceneSkipAccentGold). 0 falls back cleanly to
    // TitleHooks::MenuTheme.SelectRim.
    uint32_t AccentRgba32 = 0U;

    [[nodiscard]] constexpr bool Enabled() const noexcept {
        return QueryStatus != nullptr && TriggerSkip != nullptr;
    }
};

struct CutsceneSkipFrameInput {
    // Monotonic host clock in seconds.
    double Seconds = 0.0;
    // True when Settings menu, Mii Picker, host modal, native overlay modal,
    // or loading/preparation screen owns the screen. QueryStatus is NOT called.
    bool Suppressed = false;
    // Current physical/host + button state.
    bool PlusHeld = false;
    // Optional rising-edge handheld touch tap inside the skip pill (PressPlus).
    bool PointerTapped = false;
};

struct CutsceneSkipFrameState {
    bool Active = false;
    bool Waiting = false;
    bool Visible = false;
    bool Skipping = false;
    bool PlusHeld = false;
    bool ConsumePlus = false;
    bool TriggeredThisFrame = false;
    bool TriggerAcceptedThisFrame = false;
    CutsceneSkipTriggerMode Mode = CutsceneSkipTriggerMode::HoldPlus;
    float Alpha = 0.0F;
    float HoldProgress = 0.0F;
    // Packed RGBA8888 accent color resolved for this frame (0 = use theme).
    uint32_t AccentRgba32 = 0U;
};

[[nodiscard]] constexpr bool ShouldConsumeCutsceneSkipPlus(
    const CutsceneSkipFrameState& state) noexcept {
    return state.ConsumePlus;
}

constexpr void ApplyCutsceneSkipInputMask(
    uint32_t& guestHidButtons, uint32_t startMask,
    const CutsceneSkipFrameState& state) noexcept {
    if (ShouldConsumeCutsceneSkipPlus(state)) {
        guestHidButtons &= ~startMask;
    }
}

[[nodiscard]] constexpr const char* CutsceneSkipLabelKey(
    const CutsceneSkipFrameState& state) noexcept {
    if (state.Skipping) {
        return "Skipping...";
    }
    return state.Mode == CutsceneSkipTriggerMode::PressPlus ? "Skip" : "Hold to skip";
}

struct CutsceneSkipPillLayout {
    float X = 0.0F;
    float Y = 0.0F;
    float W = 0.0F;
    float H = 0.0F;
    float Rounding = 0.0F;
    float BadgeCenterX = 0.0F;
    float BadgeCenterY = 0.0F;
    float BadgeSize = 0.0F;
    float RingRadius = 0.0F;
    float TextX = 0.0F;
    float TextMaxW = 0.0F;
    float FontSize = 0.0F;
    float Scale = 1.0F;

    [[nodiscard]] constexpr bool Valid() const noexcept { return W > 0.0F && H > 0.0F; }

    [[nodiscard]] constexpr bool ContainsPoint(float px, float py) const noexcept {
        return Valid() && px >= X && py >= Y && px < X + W && py < Y + H;
    }
};

// Computes exact bottom-right Switch pill geometry for both 720p handheld and
// 1080p docked displays, clearing safe margins and any bottom-right FPS pill.
[[nodiscard]] inline CutsceneSkipPillLayout ComputeCutsceneSkipPillLayout(
    float windowWidth, float windowHeight, float measuredTextWidth, float alpha,
    bool fpsBottomRight, float fpsPillHeight = 0.0F, float fpsMarginY = 0.0F,
    float fpsGap = 0.0F) noexcept {
    CutsceneSkipPillLayout out{};
    if (windowWidth <= 0.0F || windowHeight <= 0.0F) {
        return out;
    }
    const float s = windowHeight / 720.0F;
    const float clampedAlpha = std::clamp(alpha, 0.0F, 1.0F);
    const float ease = 1.0F - (1.0F - clampedAlpha) * (1.0F - clampedAlpha) * (1.0F - clampedAlpha);
    const float pillH = std::clamp(std::round(44.0F * s), 34.0F, 76.0F);
    const float badgeSize = std::round(24.0F * s);
    const float ringRadius = badgeSize * 0.56F;
    const float fontSize = std::max(14.0F, std::round(19.0F * s));
    const float padLeft = std::round(16.0F * s);
    const float padRight = std::round(18.0F * s);
    const float gap = std::round(11.0F * s);
    const float badgeSlotW = std::round(ringRadius * 2.0F);
    const float minW = std::round(138.0F * s);
    const float maxW = std::max(minW, std::round(windowWidth * 0.38F));
    const float safeTextW = std::max(0.0F, measuredTextWidth);
    const float rawW = std::round(padLeft + badgeSlotW + gap + safeTextW + padRight);
    const float pillW = std::clamp(rawW, minW, maxW);
    const float marginX = std::round(windowWidth * 0.032F);
    const float baseMarginY = std::round(windowHeight * 0.036F);
    float bottomMargin = baseMarginY;
    if (fpsBottomRight) {
        const float effFpsH = fpsPillHeight > 0.0F ? fpsPillHeight : std::round(26.0F * s);
        const float effFpsMargin = fpsMarginY > 0.0F ? fpsMarginY : std::round(windowHeight * 0.010F);
        const float effFpsGap = fpsGap > 0.0F ? fpsGap : std::round(windowHeight * 0.008F);
        bottomMargin = std::max(bottomMargin, std::round(effFpsMargin + effFpsH + effFpsGap * 2.0F));
    }
    const float slideY = (1.0F - ease) * std::round(6.0F * s);

    out.Scale = s;
    out.W = pillW;
    out.H = pillH;
    out.Rounding = pillH * 0.5F;
    out.X = std::max(marginX, std::round(windowWidth - marginX - pillW));
    out.Y = std::max(baseMarginY, std::round(windowHeight - bottomMargin - pillH + slideY));
    out.BadgeSize = badgeSize;
    out.RingRadius = ringRadius;
    out.BadgeCenterX = std::round(out.X + padLeft + ringRadius);
    out.BadgeCenterY = std::round(out.Y + pillH * 0.5F);
    out.TextX = std::round(out.X + padLeft + badgeSlotW + gap);
    out.TextMaxW = std::max(40.0F * s, (out.X + pillW - padRight) - out.TextX);
    out.FontSize = fontSize;
    return out;
}

class CutsceneSkipController {
  public:
    static constexpr float kDefaultHoldDurationSec = 0.55F;
    static constexpr float kMinHoldDurationSec = 0.15F;
    static constexpr float kMaxHoldDurationSec = 5.0F;
    static constexpr float kMaxStepDeltaSec = 0.10F;
    static constexpr float kFadeInDelaySec = 0.035F;
    static constexpr float kFadeInDurationSec = 0.22F;
    static constexpr float kHiddenRevealFadeInDurationSec = 0.12F;
    static constexpr float kFadeOutDurationSec = 0.18F;
    static constexpr float kSkippingFeedbackDurationSec = 0.85F;
    static constexpr float kVisibleAlphaEpsilon = 0.005F;

    void Reset() noexcept {
        mHasTime = false;
        mLastSeconds = 0.0;
        mPrevPlusHeld = false;
        mWasReady = false;
        mRequirePlusRelease = false;
        mSwallowPlusUntilRelease = false;
        mSkippingActive = false;
        mSkippingFeedbackSec = 0.0F;
        mVisibleHoldSec = 0.0F;
        mHoldElapsedSec = 0.0F;
        mAlpha = 0.0F;
        mLastDisplayedMode = CutsceneSkipTriggerMode::HoldPlus;
        mLastDisplayedSkipping = false;
        mLastDisplayedAccentRgba32 = 0U;
        mLastState = {};
    }

    [[nodiscard]] const CutsceneSkipFrameState& LastState() const noexcept {
        return mLastState;
    }

    [[nodiscard]] CutsceneSkipFrameState Step(const CutsceneSkipProvider& provider,
                                              const CutsceneSkipFrameInput& input) noexcept {
        if (!provider.Enabled()) {
            Reset();
            return mLastState;
        }

        float dt = 0.0F;
        if (mHasTime) {
            const double rawDt = input.Seconds - mLastSeconds;
            if (rawDt > 0.0) {
                dt = std::min(static_cast<float>(rawDt), kMaxStepDeltaSec);
            }
        }
        mLastSeconds = input.Seconds;
        mHasTime = true;

        if (input.Suppressed) {
            // Do NOT query the title while Settings, Mii Picker, host modal, or
            // loading/preparation screen is active; drop visual state immediately
            // and require a fresh + release if + is held while closing the modal.
            mWasReady = false;
            mRequirePlusRelease = input.PlusHeld;
            mSwallowPlusUntilRelease = false;
            mSkippingActive = false;
            mSkippingFeedbackSec = 0.0F;
            mVisibleHoldSec = 0.0F;
            mHoldElapsedSec = 0.0F;
            mAlpha = 0.0F;
            mPrevPlusHeld = input.PlusHeld;
            mLastState = {};
            mLastState.PlusHeld = input.PlusHeld;
            return mLastState;
        }

        const CutsceneSkipStatus status = provider.QueryStatus(provider.UserData);
        const float holdDuration = std::clamp(
            (status.HoldDurationSec > 0.0F && std::isfinite(status.HoldDurationSec))
                ? status.HoldDurationSec
                : kDefaultHoldDurationSec,
            kMinHoldDurationSec, kMaxHoldDurationSec);

        CutsceneSkipFrameState out{};
        out.Active = status.Active;
        out.Waiting = status.Active && status.Waiting;
        out.PlusHeld = input.PlusHeld;
        out.Mode = status.Mode;

        // Input consumption with release latch so finishing a cutscene skip
        // never leaks a still-held + button into the game's Pause menu.
        if (provider.ConsumePlusWhileActive) {
            if (status.Active) {
                if (input.PlusHeld) {
                    mSwallowPlusUntilRelease = true;
                }
                out.ConsumePlus = true;
            } else {
                if (!input.PlusHeld) {
                    mSwallowPlusUntilRelease = false;
                }
                out.ConsumePlus = mSwallowPlusUntilRelease;
            }
        } else {
            mSwallowPlusUntilRelease = false;
            out.ConsumePlus = false;
        }

        // Advance active skipping feedback timer and reset when cutscene ends.
        if (!status.Active) {
            mSkippingActive = false;
            mSkippingFeedbackSec = 0.0F;
            mHoldElapsedSec = 0.0F;
        } else if (mSkippingActive) {
            mSkippingFeedbackSec = std::max(0.0F, mSkippingFeedbackSec - dt);
            if (mSkippingFeedbackSec <= 0.0F) {
                mSkippingActive = false;
            }
        }

        const bool readyNow = status.Active && status.Waiting;
        if (!readyNow) {
            mHoldElapsedSec = 0.0F;
            if (!input.PlusHeld) {
                mRequirePlusRelease = false;
            }
        } else {
            // Entering a ready cutscene while + is already held must NOT trigger
            // or accumulate hold progress until the player releases + first.
            if (!mWasReady && input.PlusHeld) {
                mRequirePlusRelease = true;
            }
            if (!input.PlusHeld) {
                mRequirePlusRelease = false;
            }

            if (status.Mode == CutsceneSkipTriggerMode::PressPlus) {
                mHoldElapsedSec = 0.0F;
                const bool freshPlusPress = input.PlusHeld && !mPrevPlusHeld && !mRequirePlusRelease;
                const bool tapped = input.PointerTapped && !mSkippingActive;
                if (freshPlusPress || tapped) {
                    const bool accepted = provider.TriggerSkip(provider.UserData);
                    out.TriggeredThisFrame = true;
                    out.TriggerAcceptedThisFrame = accepted;
                    if (input.PlusHeld) {
                        mRequirePlusRelease = true;
                        if (provider.ConsumePlusWhileActive) {
                            mSwallowPlusUntilRelease = true;
                            out.ConsumePlus = true;
                        }
                    }
                    if (accepted) {
                        mSkippingActive = true;
                        mSkippingFeedbackSec = kSkippingFeedbackDurationSec;
                    }
                }
            } else {
                // HoldPlus: accumulate smoothly while freshly held, cancel cleanly
                // on early release, fire once at 100%, and re-arm on release.
                if (input.PlusHeld && !mRequirePlusRelease) {
                    if (mSkippingActive) {
                        // Player released and started a fresh hold while still waiting.
                        mSkippingActive = false;
                        mSkippingFeedbackSec = 0.0F;
                    }
                    mHoldElapsedSec = std::min(holdDuration, mHoldElapsedSec + dt);
                    out.HoldProgress = std::clamp(mHoldElapsedSec / holdDuration, 0.0F, 1.0F);
                    if (mHoldElapsedSec >= holdDuration) {
                        const bool accepted = provider.TriggerSkip(provider.UserData);
                        out.HoldProgress = 1.0F;
                        out.TriggeredThisFrame = true;
                        out.TriggerAcceptedThisFrame = accepted;
                        mRequirePlusRelease = true;
                        mHoldElapsedSec = 0.0F;
                        if (provider.ConsumePlusWhileActive) {
                            mSwallowPlusUntilRelease = true;
                            out.ConsumePlus = true;
                        }
                        if (accepted) {
                            mSkippingActive = true;
                            mSkippingFeedbackSec = kSkippingFeedbackDurationSec;
                        }
                    }
                } else {
                    mHoldElapsedSec = 0.0F;
                    out.HoldProgress = 0.0F;
                }
            }
        }

        const uint32_t frameAccentRgba32 =
            status.AccentRgba32 != 0U ? status.AccentRgba32 : provider.AccentRgba32;
        out.AccentRgba32 = frameAccentRgba32;

        // Smooth debounced fade-in / fade-out so 1-frame scene cuts never pop.
        // When HiddenUntilPressed is enabled, stay invisible while idle and
        // reveal immediately as soon as the player presses/holds + (or while
        // showing post-trigger "Skipping..." feedback).
        const bool userEngaged =
            readyNow && ((input.PlusHeld && !mRequirePlusRelease) ||
                         out.HoldProgress > 0.0F || out.TriggeredThisFrame);
        const bool wantVisible =
            (provider.HiddenUntilPressed ? userEngaged : readyNow) ||
            (status.Active && mSkippingActive);
        if (wantVisible) {
            mLastDisplayedMode = status.Mode;
            mLastDisplayedSkipping = mSkippingActive;
            mLastDisplayedAccentRgba32 = frameAccentRgba32;
            mVisibleHoldSec += dt;
            if (provider.HiddenUntilPressed) {
                const float stepDt = dt > 0.0F ? dt : (1.0F / 60.0F);
                mAlpha = std::min(1.0F, mAlpha + stepDt / kHiddenRevealFadeInDurationSec);
            } else if (mVisibleHoldSec >= kFadeInDelaySec) {
                const float rampDt = std::min(dt, mVisibleHoldSec - kFadeInDelaySec);
                mAlpha = std::min(1.0F, mAlpha + rampDt / kFadeInDurationSec);
            }
        } else {
            mVisibleHoldSec = 0.0F;
            mAlpha = std::max(0.0F, mAlpha - dt / kFadeOutDurationSec);
        }

        out.Alpha = mAlpha;
        out.Visible = mAlpha > kVisibleAlphaEpsilon;
        out.Skipping = wantVisible ? mSkippingActive : mLastDisplayedSkipping;
        if (!wantVisible && out.Visible) {
            out.Mode = mLastDisplayedMode;
            out.AccentRgba32 = mLastDisplayedAccentRgba32;
        }

        mWasReady = readyNow;
        mPrevPlusHeld = input.PlusHeld;
        mLastState = out;
        return out;
    }

  private:
    bool mHasTime = false;
    double mLastSeconds = 0.0;
    bool mPrevPlusHeld = false;
    bool mWasReady = false;
    bool mRequirePlusRelease = false;
    bool mSwallowPlusUntilRelease = false;
    bool mSkippingActive = false;
    float mSkippingFeedbackSec = 0.0F;
    float mVisibleHoldSec = 0.0F;
    float mHoldElapsedSec = 0.0F;
    float mAlpha = 0.0F;
    CutsceneSkipTriggerMode mLastDisplayedMode = CutsceneSkipTriggerMode::HoldPlus;
    bool mLastDisplayedSkipping = false;
    uint32_t mLastDisplayedAccentRgba32 = 0U;
    CutsceneSkipFrameState mLastState{};
};

} // namespace StarboardCtr
