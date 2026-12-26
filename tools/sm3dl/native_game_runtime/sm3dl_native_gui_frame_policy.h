#pragma once

// Pure Switch GUI-frame late-wakeup policy (sm3dl_native_a32_window_frame.cpp).
//
// On Switch, gameplay frames with no visible pre-frame overlays skip
// gui->StartDraw() (and optionally replay cached static button hints via
// Fast::ReplayDeferredGui()). If a title-native overlay, styled modal/corner
// chrome, quick-tap prompt, cutscene-skip prompt, or status notification
// transitions from hidden -> visible during the guest frame (e.g. inside
// UpdateTitleCheats() while the FPS counter is off), the host activates the
// GUI frame lazily before DrawTitleOverlay() / PresentVisualFrame() /
// drawSettingsOverlay() so the overlay renders on Frame N with zero lag while
// preserving 1-to-1 StartDraw()/EndDraw() pairing and zero overhead on quiet
// frames.

namespace Sm3dlNativeGame {

struct SwitchGuiFrameState {
    bool GuiFrameActive = false;
    bool ReuseDeferredButtonHints = false;
    bool LateActivated = false;
};

struct SwitchGuiLateWakeupDecision {
    bool ActivateNow = false;
    bool ResetDeferredReplay = false;
    bool InvalidateStaticHintCache = false;
};

[[nodiscard]] constexpr SwitchGuiLateWakeupDecision PlanSwitchGuiLateWakeup(
    SwitchGuiFrameState& state, bool needOverlayNow) noexcept {
    SwitchGuiLateWakeupDecision decision{};
    if (!needOverlayNow || state.GuiFrameActive) {
        return decision;
    }
    decision.ActivateNow = true;
    decision.ResetDeferredReplay = state.ReuseDeferredButtonHints;
    decision.InvalidateStaticHintCache = true;
    state.GuiFrameActive = true;
    state.ReuseDeferredButtonHints = false;
    state.LateActivated = true;
    return decision;
}

[[nodiscard]] constexpr bool ShouldCacheSwitchStaticButtonHints(
    bool staticHintsCandidate, bool lateActivated, bool postHintsTransition,
    bool drawTransitionCurtain, bool postButtonHintsVisible,
    bool buttonHintsAnimating) noexcept {
    return staticHintsCandidate && !lateActivated && !postHintsTransition &&
           !drawTransitionCurtain && postButtonHintsVisible &&
           !buttonHintsAnimating;
}

} // namespace Sm3dlNativeGame
