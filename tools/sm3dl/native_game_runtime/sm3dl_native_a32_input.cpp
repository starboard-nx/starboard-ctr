#include "sm3dl_native_a32_input.h"

#include "sm3dl/renderer/ui_presentation_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

namespace Sm3dlNativeGame {
namespace {

constexpr const char* kInputTimelineSchema =
    "sm3dl.native_game.input_timeline.v1";
constexpr double kCirclePadMaximum = 154.0;

struct NativeControlActionRoute {
    bool IsDigital = true;
    ThreeDsRecomp::Input::DigitalControl Digital =
        ThreeDsRecomp::Input::DigitalControl::A;
    NativeA32TopScreenPage Page = NativeA32TopScreenPage::None;
};

using ThreeDsRecomp::Input::DigitalControl;
constexpr std::array<NativeControlActionRoute, kNativeControlActionCount>
    kNativeControlActionRoutes{{
        {true, DigitalControl::CirclePadUp},
        {true, DigitalControl::CirclePadDown},
        {true, DigitalControl::CirclePadLeft},
        {true, DigitalControl::CirclePadRight},
        {true, DigitalControl::A},
        {true, DigitalControl::B},
        {true, DigitalControl::X},
        {true, DigitalControl::Y},
        {true, DigitalControl::L},
        {true, DigitalControl::R},
        {true, DigitalControl::Zl},
        {true, DigitalControl::Zr},
        {true, DigitalControl::Select},
        {true, DigitalControl::Start},
        {true, DigitalControl::DpadUp},
        {true, DigitalControl::DpadDown},
        {true, DigitalControl::DpadLeft},
        {true, DigitalControl::DpadRight},
        {false, DigitalControl::A, NativeA32TopScreenPage::Gear},
        {false, DigitalControl::A, NativeA32TopScreenPage::Map},
        {false, DigitalControl::A, NativeA32TopScreenPage::Items},
        {true, DigitalControl::CStickUp},
        {true, DigitalControl::CStickDown},
        {true, DigitalControl::CStickLeft},
        {true, DigitalControl::CStickRight},
    }};

static_assert(kNativeControlActionRoutes.size() ==
              kNativeControlActionCount);

uint32_t ReadFrame(const nlohmann::json& segment, const char* key) {
    if (!segment.contains(key) || !segment.at(key).is_number_unsigned()) {
        throw std::runtime_error(
            std::string("native input timeline segment requires unsigned ") +
            key);
    }
    const uint64_t value = segment.at(key).get<uint64_t>();
    if (value > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string("native input timeline ") + key +
                                 " exceeds u32 range");
    }
    return static_cast<uint32_t>(value);
}

int16_t ReadCircleAxis(const nlohmann::json& segment, const char* key) {
    if (!segment.contains(key)) {
        return 0;
    }
    if (!segment.at(key).is_number()) {
        throw std::runtime_error(std::string("native input timeline ") + key +
                                 " must be numeric");
    }
    const double value = segment.at(key).get<double>();
    if (!std::isfinite(value) || value < -1.0 || value > 1.0) {
        throw std::runtime_error(std::string("native input timeline ") + key +
                                 " must be in [-1, 1]");
    }
    return static_cast<int16_t>(std::lround(value * kCirclePadMaximum));
}

constexpr std::array<std::pair<std::string_view, NativeA32HidButton>, 16>
    kTimelineButtons{{
            {"a", NativeA32HidButton::A},
            {"b", NativeA32HidButton::B},
            {"select", NativeA32HidButton::Select},
            {"start", NativeA32HidButton::Start},
            {"right", NativeA32HidButton::DpadRight},
            {"left", NativeA32HidButton::DpadLeft},
            {"up", NativeA32HidButton::DpadUp},
            {"down", NativeA32HidButton::DpadDown},
            {"r", NativeA32HidButton::R},
            {"l", NativeA32HidButton::L},
            {"x", NativeA32HidButton::X},
            {"y", NativeA32HidButton::Y},
            {"debug", NativeA32HidButton::Debug},
            {"gpio14", NativeA32HidButton::Gpio14},
            {"zl", NativeA32HidButton::Zl},
            {"zr", NativeA32HidButton::Zr},
        }};

uint32_t ButtonMask(std::string_view name) {
    for (const auto& [candidate, button] : kTimelineButtons) {
        if (candidate == name) {
            return NativeA32HidButtonMask(button);
        }
    }
    throw std::runtime_error("native input timeline has unknown button: " +
                             std::string(name));
}

uint32_t ReadButtons(const nlohmann::json& segment) {
    if (!segment.contains("buttons")) {
        return 0;
    }
    const auto& buttons = segment.at("buttons");
    if (!buttons.is_array()) {
        throw std::runtime_error(
            "native input timeline buttons must be an array");
    }
    uint32_t mask = 0;
    for (const auto& button : buttons) {
        if (!button.is_string()) {
            throw std::runtime_error(
                "native input timeline button names must be strings");
        }
        mask |= ButtonMask(button.get<std::string>());
    }
    return mask;
}

bool ReadOptionalBool(const nlohmann::json& segment, const char* key) {
    if (!segment.contains(key)) {
        return false;
    }
    if (!segment.at(key).is_boolean()) {
        throw std::runtime_error(std::string("native input timeline ") + key +
                                 " must be boolean");
    }
    return segment.at(key).get<bool>();
}

bool ReadMotionVector(const nlohmann::json& segment, const char* key,
                      std::array<float, 3>& output) {
    if (!segment.contains(key)) return false;
    const auto& values = segment.at(key);
    if (!values.is_array() || values.size() != output.size())
        throw std::runtime_error(std::string("native input timeline requires a 3-axis ") + key);
    for (size_t axis = 0; axis < output.size(); ++axis) {
        if (!values[axis].is_number())
            throw std::runtime_error(std::string("native input timeline requires numeric ") + key);
        const auto value = values[axis].get<float>();
        if (!std::isfinite(value))
            throw std::runtime_error(std::string("native input timeline requires finite ") + key);
        output[axis] = value;
    }
    return true;
}

void ReadTouch(const nlohmann::json& segment, NativeA32HidState& state) {
    if (!segment.contains("touch")) {
        return;
    }
    const auto& touch = segment.at("touch");
    if (!touch.is_object() || !touch.contains("pressed") ||
        !touch.at("pressed").is_boolean()) {
        throw std::runtime_error(
            "native input timeline touch requires boolean pressed");
    }
    state.TouchPressed = touch.at("pressed").get<bool>();
    if (!state.TouchPressed) {
        return;
    }
    if (!touch.contains("x") || !touch.at("x").is_number_unsigned() ||
        !touch.contains("y") || !touch.at("y").is_number_unsigned()) {
        throw std::runtime_error(
            "native input timeline pressed touch requires unsigned x/y");
    }
    const uint64_t x = touch.at("x").get<uint64_t>();
    const uint64_t y = touch.at("y").get<uint64_t>();
    if (x >= 320U || y >= 240U) {
        throw std::runtime_error(
            "native input timeline touch is outside the 320x240 lower screen");
    }
    state.TouchX = static_cast<uint16_t>(x);
    state.TouchY = static_cast<uint16_t>(y);
}

bool ActionHeld(const NativeControlHostInputState& host,
                NativeControlAction action) noexcept {
    return host.Actions[static_cast<size_t>(action)];
}

ThreeDsRecomp::Input::DigitalState BuildThreeDsDigitalState(
    const NativeControlHostInputState& host) noexcept {
    ThreeDsRecomp::Input::DigitalState state;
    for (std::size_t index = 0; index < kNativeControlActionCount; ++index) {
        const auto action = static_cast<NativeControlAction>(index);
        DigitalControl control;
        if (MapNativeControlActionToThreeDsControl(action, &control)) {
            state.SetHeld(control, ActionHeld(host, action));
        }
    }
    return state;
}

ThreeDsRecomp::Input::MappingConfig BuildThreeDsMappingConfig(
    const NativeControlConfig& config) noexcept {
    return {
        config.MovementStick,
        config.MovementStickDeadZonePercent,
        config.LookStickDeadZonePercent,
        config.NativeAimSource,
        config.FreeCameraSource,
        config.MouseAimDegreesPerPixel,
        config.MouseFreeCameraUnitsPerPixel,
        config.RightStickAimMaximumDegreesPerSecond,
        config.ControllerGyroscopeSensitivity,
        config.ControllerAccelerometerSensitivity,
        config.NativeAimInvertX,
        config.NativeAimInvertY,
        config.GyroscopeBiasDegreesPerSecond,
        config.AccelerometerNeutral,
    };
}

ThreeDsRecomp::Input::AimTransform BuildThreeDsAimTransform(
    const NativeAimProfileTransform& transform) noexcept {
    return {
        transform.RightStickScale,
        transform.RightStickSmoothingCoefficient,
        transform.RightStickInvertX,
        transform.RightStickInvertY,
    };
}

} // namespace

bool MapNativeControlActionToThreeDsControl(
    NativeControlAction action, DigitalControl* control) noexcept {
    const auto index = static_cast<std::size_t>(action);
    if (control == nullptr || index >= kNativeControlActionRoutes.size() ||
        !kNativeControlActionRoutes[index].IsDigital) {
        return false;
    }
    *control = kNativeControlActionRoutes[index].Digital;
    return true;
}

NativeA32TopScreenPage ResolveNativeControlPageShortcut(
    const NativeControlHostInputState& host) noexcept {
    for (std::size_t index = 0; index < kNativeControlActionRoutes.size();
         ++index) {
        const auto& route = kNativeControlActionRoutes[index];
        if (!route.IsDigital && route.Page != NativeA32TopScreenPage::None &&
            host.Actions[index]) {
            return route.Page;
        }
    }
    return NativeA32TopScreenPage::None;
}

void ApplyNativeControlShortcutTouch(
    const NativeControlHostInputState& host,
    NativeA32InputFrame& frame) noexcept {
    const auto touch = MapTopScreenPageShortcutToNativeTouch(
        ResolveNativeControlPageShortcut(host));
    if (!touch.Pressed) {
        return;
    }
    frame.Hid.TouchX = touch.X;
    frame.Hid.TouchY = touch.Y;
    frame.Hid.TouchPressed = true;
}

bool ResolveNativeGameplayMouseOwnership(
    bool nativeFrontendTouchEnabled, bool hostGuiVisible,
    bool mouseEnabled, bool sourceUsesMouse) noexcept {
    return ThreeDsRecomp::Input::ResolveGameplayPointerOwnership(
        nativeFrontendTouchEnabled, hostGuiVisible, mouseEnabled,
        sourceUsesMouse);
}

const char* NativeA32InputTimelineFrameOriginName(
    NativeA32InputTimelineFrameOrigin origin) noexcept {
    switch (origin) {
    case NativeA32InputTimelineFrameOrigin::Guest:
        return "guest";
    case NativeA32InputTimelineFrameOrigin::Run:
        return "run";
    }
    return "guest";
}

void ObserveNativeA32PolledButton(
    bool physicalHeld, NativeA32PolledButtonLatch& state) noexcept {
    if (physicalHeld && !state.PhysicalHeld) {
        state.PendingPressed = true;
        ++state.ObservedPresses;
    }
    state.PhysicalHeld = physicalHeld;
}

bool ResolveNativeA32PolledButton(
    bool physicalHeld, NativeA32PolledButtonLatch& state) noexcept {
    if (!state.PendingPressed) {
        return physicalHeld;
    }
    if (!physicalHeld) {
        ++state.RecoveredShortPresses;
    }
    state.PendingPressed = false;
    return true;
}

NativeA32InputFrame MapNativeControlInput(
    const NativeControlConfig& config,
    const NativeControlHostInputState& host,
    const NativeAimProfileTransform& aimTransform,
    NativeRightStickProfileState* rightStickState,
    bool advanceRightStickState,
    ThreeDsRecomp::Input::VirtualMotionState* virtualMotion) noexcept {
    NativeA32InputFrame frame;
    static_cast<ThreeDsRecomp::Input::InputFrame&>(frame) =
        ThreeDsRecomp::Input::ResolveInput(
            BuildThreeDsMappingConfig(config), host,
            BuildThreeDsDigitalState(host),
            BuildThreeDsAimTransform(aimTransform), rightStickState,
            advanceRightStickState, virtualMotion);
    return frame;
}

void ApplyNativeRightStickAimInvert(
    const NativeControlConfig& config,
    bool invertAimX,
    bool invertAimY,
    NativeControlHostInputState& host,
    NativeAimProfileTransform& aimTransform) noexcept {
    if (!invertAimX && !invertAimY) {
        return;
    }
    if (config.MovementStick == NativeAnalogStick::Right) {
        aimTransform.RightStickInvertX =
            aimTransform.RightStickInvertX != invertAimX;
        aimTransform.RightStickInvertY =
            aimTransform.RightStickInvertY != invertAimY;
        return;
    }
    const auto negateAxis = [](int16_t value) noexcept {
        return static_cast<int16_t>(
            std::clamp(-static_cast<int32_t>(value), -32767, 32767));
    };
    if (invertAimX) {
        host.RightStickX = negateAxis(host.RightStickX);
    }
    if (invertAimY) {
        host.RightStickY = negateAxis(host.RightStickY);
    }
}

void ApplyNativeScopeCirclePadAimInvert(
    bool scopeAimActive,
    bool invertAimX,
    bool invertAimY,
    NativeA32InputFrame& frame) noexcept {
    if (!scopeAimActive || (!invertAimX && !invertAimY)) {
        return;
    }
    const auto negateCircle = [](int16_t value) noexcept {
        return static_cast<int16_t>(
            std::clamp(-static_cast<int32_t>(value), -32767, 32767));
    };
    if (invertAimX) {
        frame.Hid.CirclePadX = negateCircle(frame.Hid.CirclePadX);
    }
    if (invertAimY) {
        frame.Hid.CirclePadY = negateCircle(frame.Hid.CirclePadY);
    }
}

NativeA32TouchMapping MapHostPointerToNativeA32Touch(
    int32_t pointerX, int32_t pointerY, uint32_t hostWidth,
    uint32_t hostHeight, bool pointerPressed,
    NativeA32TouchPresentation presentation,
    float pipHeightFraction,
    float pipCropLeft, float pipCropTop,
    float pipCropRight, float pipCropBottom,
    const Sm3dl::Renderer::UiOverlayLayoutSpec* overlayLayout,
    float upperLogicalWidth, float upperLogicalHeight) noexcept {
    const float presentationWidth =
        presentation == NativeA32TouchPresentation::TopScreen400x240
            ? static_cast<float>(NativeA32TopScreenWidth)
            : static_cast<float>(NativeA32TouchWidth);
    const float presentationHeight =
        presentation == NativeA32TouchPresentation::TopScreen400x240
            ? static_cast<float>(NativeA32TopScreenHeight)
            : static_cast<float>(NativeA32TouchHeight);
    const auto logical = [&]() noexcept {
        if (presentation == NativeA32TouchPresentation::LowerScreenCenteredOverlay) {
            if (overlayLayout != nullptr) {
                const bool validUpper =
                    upperLogicalWidth > 0.0F && upperLogicalHeight > 0.0F;
                const float upW =
                    validUpper ? upperLogicalWidth : static_cast<float>(hostWidth);
                const float upH =
                    validUpper ? upperLogicalHeight : static_cast<float>(hostHeight);
                return Sm3dl::Renderer::MapUiOverlayLayoutPoint(
                    hostWidth, hostHeight, presentationWidth, presentationHeight,
                    upW, upH, static_cast<float>(pointerX),
                    static_cast<float>(pointerY), *overlayLayout);
            }
            return Sm3dl::Renderer::MapUiCenteredOverlayPoint(
                hostWidth, hostHeight, presentationWidth, presentationHeight,
                static_cast<float>(pointerX), static_cast<float>(pointerY));
        }
        if (presentation == NativeA32TouchPresentation::LowerScreenPictureInPicture ||
            presentation == NativeA32TouchPresentation::LowerScreenPictureInPictureTopRight) {
            return Sm3dl::Renderer::MapUiPictureInPicturePoint(
                hostWidth, hostHeight, presentationWidth, presentationHeight,
                static_cast<float>(pointerX), static_cast<float>(pointerY),
                presentation == NativeA32TouchPresentation::LowerScreenPictureInPictureTopRight,
                pipHeightFraction, pipCropLeft, pipCropTop, pipCropRight, pipCropBottom);
        }
        return Sm3dl::Renderer::MapUiPresentationPoint(
            hostWidth, hostHeight, presentationWidth, presentationHeight,
            static_cast<float>(pointerX), static_cast<float>(pointerY));
    }();
    return ThreeDsRecomp::Input::MapPresentationPointToTouch(
        logical.X, logical.Y, presentationWidth, presentationHeight,
        logical.Inside, pointerPressed);
}

namespace {
float gSingleScreenPresentedWidth = static_cast<float>(NativeA32TopScreenWidth);
} // namespace

void SetNativeA32SingleScreenPresentedWidth(float presentedWidth) noexcept {
    gSingleScreenPresentedWidth =
        std::max(presentedWidth, static_cast<float>(NativeA32TopScreenWidth));
}

float NativeA32SingleScreenPresentedWidth() noexcept {
    return gSingleScreenPresentedWidth;
}

NativeA32TouchMapping MapHostPointerToSingleScreenTouch(
    int32_t pointerX, int32_t pointerY, uint32_t hostWidth,
    uint32_t hostHeight, bool pointerPressed,
    const NativeA32SingleScreenTouchMapper& mapper) {
    NativeA32TouchMapping mapped;
    if (!mapper) {
        return mapped;
    }
    const float presentedWidth = gSingleScreenPresentedWidth;
    const auto upper = Sm3dl::Renderer::MapUiPresentationPoint(
        hostWidth, hostHeight, presentedWidth,
        static_cast<float>(NativeA32TopScreenHeight),
        static_cast<float>(pointerX), static_cast<float>(pointerY));
    if (!upper.Inside) {
        return mapped;
    }
    // The 400 native pixels are the middle of a wider picture.
    const float margin =
        (presentedWidth - static_cast<float>(NativeA32TopScreenWidth)) * 0.5F;
    const auto lower = mapper(upper.X - margin, upper.Y);
    if (!lower.has_value() || lower->first >= NativeA32TouchWidth ||
        lower->second >= NativeA32TouchHeight) {
        return mapped;
    }
    mapped.X = lower->first;
    mapped.Y = lower->second;
    mapped.Inside = true;
    mapped.Pressed = pointerPressed;
    return mapped;
}

bool ApplyCtrTitleTouchShortcut(NativeA32InputFrame& frame,
                                const CtrTitleTouchShortcut& shortcut,
                                bool allowed, bool guestRefreshWillConsume,
                                CtrTouchShortcutState& state) noexcept {
    if (shortcut.ButtonMask == 0U) {
        return false;
    }
    const bool held = (frame.Hid.Buttons & shortcut.ButtonMask) != 0U;
    if (held && !state.ButtonHeld && allowed) {
        state.RemainingRefreshes = shortcut.HoldRefreshes;
    }
    state.ButtonHeld = held;
    if (allowed && shortcut.ConsumeButton) {
        frame.Hid.Buttons &= ~shortcut.ButtonMask;
    }
    if (state.RemainingRefreshes == 0U) {
        return false;
    }
    if (guestRefreshWillConsume) {
        --state.RemainingRefreshes;
    }
    if (frame.Hid.TouchPressed) {
        // A real touch is on the screen; the tap is spent, not stacked.
        return false;
    }
    frame.Hid.TouchX = shortcut.TouchX;
    frame.Hid.TouchY = shortcut.TouchY;
    frame.Hid.TouchPressed = true;
    return true;
}

bool ApplyCtrMapWorldShortcut(NativeA32InputFrame& frame, int selectedTab, bool allowed,
                              bool guestRefreshWillConsume, CtrMapWorldShortcutState& state, bool ready,
                              uint8_t unlockedTabMask) noexcept {
    constexpr int kTabCount = 8;
    constexpr int kTabWidth = 40;
    constexpr uint16_t kTabTouchY = 24U;
    const uint32_t leftMask = NativeA32HidButtonMask(NativeA32HidButton::L);
    const uint32_t rightMask = NativeA32HidButtonMask(NativeA32HidButton::R);
    const bool left = (frame.Hid.Buttons & leftMask) != 0U;
    const bool right = (frame.Hid.Buttons & rightMask) != 0U;
    const bool tabKnown = selectedTab >= 0 && selectedTab < kTabCount;
    const uint8_t effectiveMask =
        tabKnown ? static_cast<uint8_t>(unlockedTabMask | static_cast<uint8_t>(1U << selectedTab)) : 0U;
    if (!allowed) {
        // Off the map: a choice in progress is dropped.
        state.Pending = -1;
        state.Tapped = -1;
    } else if (tabKnown) {
        if (state.Pending >= 0 &&
            (state.Pending >= kTabCount || (effectiveMask & static_cast<uint8_t>(1U << state.Pending)) == 0U)) {
            state.Pending = -1;
        }
        // A press moves the choice one unlocked world, from the world already
        // chosen or tapped, else from the selected one. Presses made while the
        // map still changes world count too.
        const bool leftPress = left && !state.LeftHeld;
        const bool rightPress = right && !state.RightHeld;
        if (leftPress != rightPress) {
            const int from = state.Pending >= 0 ? state.Pending : state.Tapped >= 0 ? state.Tapped : selectedTab;
            const int step = rightPress ? 1 : -1;
            int next = from;
            for (int candidate = from + step; candidate >= 0 && candidate < kTabCount; candidate += step) {
                if ((effectiveMask & static_cast<uint8_t>(1U << candidate)) != 0U) {
                    next = candidate;
                    break;
                }
            }
            if (next != from || state.Pending >= 0) {
                state.Pending = static_cast<int8_t>(next);
                state.IdleRefreshes = 0U;
            }
        }
    }
    if (allowed && guestRefreshWillConsume && state.Pending >= 0 && state.IdleRefreshes < 0xFFFFU) {
        ++state.IdleRefreshes;
    }
    // Half a second without a press, and the map at rest: the chosen world's
    // tab is tapped once (nothing when it is the selected world).
    if (allowed && ready && tabKnown && state.Pending >= 0 && state.RemainingRefreshes == 0U &&
        state.IdleRefreshes >= kCtrMapWorldSettleRefreshes) {
        if (state.Pending != selectedTab) {
            state.RemainingRefreshes = kCtrMapWorldTapRefreshes;
            state.TouchX = static_cast<uint16_t>(state.Pending * kTabWidth + kTabWidth / 2);
            state.TouchY = kTabTouchY;
            state.Tapped = state.Pending;
            state.TappedRefreshes = 0U;
        }
        state.Pending = -1;
    }
    if (state.Tapped >= 0) {
        if (selectedTab == state.Tapped) {
            state.Tapped = -1;
        } else if (guestRefreshWillConsume && ++state.TappedRefreshes > kCtrMapWorldPreviewRefreshes) {
            state.Tapped = -1;
        }
    }
    state.LeftHeld = left;
    state.RightHeld = right;
    if (allowed) frame.Hid.Buttons &= ~(leftMask | rightMask);
    if (state.RemainingRefreshes == 0U) return false;
    if (guestRefreshWillConsume) --state.RemainingRefreshes;
    if (frame.Hid.TouchPressed) return false;
    frame.Hid.TouchX = state.TouchX;
    frame.Hid.TouchY = state.TouchY;
    frame.Hid.TouchPressed = true;
    return true;
}

NativeA32TouchMapping MapTopScreenPageShortcutToNativeTouch(
    NativeA32TopScreenPage page) noexcept {
    NativeA32TouchMapping mapped;
    switch (page) {
    case NativeA32TopScreenPage::Gear:
        mapped.X = 96U;
        break;
    case NativeA32TopScreenPage::Map:
        mapped.X = 160U;
        break;
    case NativeA32TopScreenPage::Items:
        mapped.X = 224U;
        break;
    case NativeA32TopScreenPage::None:
        return mapped;
    }
    mapped.Y = 221U;
    mapped.Inside = true;
    mapped.Pressed = true;
    return mapped;
}

void MarkTopScreenStartOpenGestureConsumed(
    TopScreenStartRoutingState& state) noexcept {
    state.OpenGestureHeld = true;
    state.CloseGestureHeld = false;
}

void MarkTopScreenStartCloseGestureConsumed(
    TopScreenStartRoutingState& state) noexcept {
    state.OpenGestureHeld = false;
    state.CloseGestureHeld = true;
}

void ObserveTopScreenStartRoutingPage(bool itemsActive, bool gearActive,
                                      bool mapActive,
                                      TopScreenStartRoutingState& state) noexcept {
    if (itemsActive)
        state.LastPage = NativeA32TopScreenPage::Items;
    else if (gearActive)
        state.LastPage = NativeA32TopScreenPage::Gear;
    else if (mapActive)
        state.LastPage = NativeA32TopScreenPage::Map;
}

void ReleaseTopScreenStartRoutingLatch(
    bool physicalStartHeld, TopScreenStartRoutingState& state) noexcept {
    if (!physicalStartHeld) {
        state.StartHeld = false;
        state.OpenGestureHeld = false;
        state.CloseGestureHeld = false;
    }
}

bool ResolveNativeA32TouchInputEnabled(
    bool topScreenProfile, bool nativeTouchPresentationActive,
    bool nativeFrontendPresentationActive,
    bool nativePausePageActive) noexcept {
    if (!topScreenProfile) {
        return nativeTouchPresentationActive;
    }
    return nativeFrontendPresentationActive || nativePausePageActive;
}

bool ApplyTopScreenVersionChoiceReveal(
    NativeA32InputFrame& frame, bool awaitingReveal, bool prompting,
    TopScreenVersionChoiceRevealState& state) noexcept {
    const uint32_t gestureButtons =
        NativeA32HidButtonMask(NativeA32HidButton::Start) |
        NativeA32HidButtonMask(NativeA32HidButton::A);
    const bool gesture = (frame.Hid.Buttons & gestureButtons) != 0U ||
                         frame.Hid.TouchPressed;
    const auto withhold = [&frame] {
        frame.Hid.Buttons = 0U;
        frame.Hid.CirclePadX = 0;
        frame.Hid.CirclePadY = 0;
        frame.Hid.TouchPressed = false;
    };
    if (state.GestureHeld) {
        if (gesture) {
            withhold();
            return false;
        }
        state.GestureHeld = false;
    }
    if (prompting && !awaitingReveal) {
        if (!gesture) {
            return false;
        }
        state.GestureHeld = true;
        return true;
    }
    if (!awaitingReveal) {
        return false;
    }
    withhold();
    if (!gesture) {
        return false;
    }
    state.GestureHeld = true;
    return true;
}

void ApplyTopScreenStartRouting(NativeA32InputFrame& frame,
                                bool topScreenProfile,
                                bool routeGameplayStartToLastPage,
                                bool nativePauseOpen,
                                bool guestRefreshWillConsume,
                                TopScreenStartRoutingState& state) noexcept {
    if (!guestRefreshWillConsume) {
        return;
    }
    state.OpenRequested = false;
    const uint32_t start = NativeA32HidButtonMask(NativeA32HidButton::Start);
    const bool startHeld = (frame.Hid.Buttons & start) != 0U;
    const bool startPressed = startHeld && !state.StartHeld;
    state.StartHeld = startHeld;
    if (!topScreenProfile) {
        state.OpenGestureHeld = false;
        state.CloseGestureHeld = false;
        return;
    }
    if (state.CloseGestureHeld || state.OpenGestureHeld) {
        if (startHeld) {
            frame.Hid.Buttons &= ~start;
            return;
        }
        state.CloseGestureHeld = false;
        state.OpenGestureHeld = false;
    }
    if (nativePauseOpen || !routeGameplayStartToLastPage || !startPressed) {
        return;
    }

    frame.Hid.Buttons &= ~start;
    state.OpenRequested = true;
    MarkTopScreenStartOpenGestureConsumed(state);
}

void NativeA32InputDiagnostics::Observe(const NativeA32InputFrame& frame) {
    ++SampledFrameCount;
    ScriptedFrameCount += frame.Scripted ? 1U : 0U;
    ActiveSegmentFrameCount += frame.ScriptSegmentIndex >= 0 ? 1U : 0U;
    ButtonFrameCount += frame.Hid.Buttons != 0U ? 1U : 0U;
    CirclePadFrameCount +=
        frame.Hid.CirclePadX != 0 || frame.Hid.CirclePadY != 0 ? 1U : 0U;
    TouchFrameCount += frame.Hid.TouchPressed ? 1U : 0U;
    LastFrame = frame;
}

NativeA32InputTimeline NativeA32InputTimeline::LoadFile(
    const std::filesystem::path& path) {
    NativeA32InputTimeline timeline;
    if (path.empty()) {
        return timeline;
    }
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open native input timeline: " +
                                 path.string());
    }
    nlohmann::json root;
    input >> root;
    if (!root.is_object() ||
        root.value("schema", std::string{}) != kInputTimelineSchema) {
        throw std::runtime_error(
            "unsupported native input timeline schema: " + path.string());
    }
    if (!root.contains("segments") || !root.at("segments").is_array() ||
        root.at("segments").empty()) {
        throw std::runtime_error(
            "native input timeline requires at least one segment: " +
            path.string());
    }
    const auto frameOrigin = root.value("frame_origin", std::string{"guest"});
    if (frameOrigin == "guest") {
        timeline.mFrameOrigin = NativeA32InputTimelineFrameOrigin::Guest;
    } else if (frameOrigin == "run") {
        timeline.mFrameOrigin = NativeA32InputTimelineFrameOrigin::Run;
    } else {
        throw std::runtime_error(
            "native input timeline frame_origin must be guest or run: " +
            path.string());
    }

    uint32_t previousEnd = 0;
    bool first = true;
    for (const auto& source : root.at("segments")) {
        if (!source.is_object()) {
            throw std::runtime_error(
                "native input timeline segment must be an object");
        }
        Segment segment;
        segment.StartFrame = ReadFrame(source, "start_frame");
        segment.EndFrameExclusive =
            ReadFrame(source, "end_frame_exclusive");
        if (segment.EndFrameExclusive <= segment.StartFrame) {
            throw std::runtime_error(
                "native input timeline segment has an empty or reversed frame range");
        }
        if (!first && segment.StartFrame < previousEnd) {
            throw std::runtime_error(
                "native input timeline segments must be sorted and non-overlapping");
        }
        segment.Hid.Buttons = ReadButtons(source);
        segment.Hid.CirclePadX = ReadCircleAxis(source, "circle_x");
        segment.Hid.CirclePadY = ReadCircleAxis(source, "circle_y");
        ThreeDsRecomp::Input::SetButtonHeld(
            segment, ThreeDsRecomp::Input::Button::Zr,
            ThreeDsRecomp::Input::IsButtonHeld(segment, ThreeDsRecomp::Input::Button::Zr) ||
            ReadOptionalBool(source, "topscreen_zr"));
        ThreeDsRecomp::Input::SetButtonHeld(
            segment, ThreeDsRecomp::Input::Button::Zl,
            ThreeDsRecomp::Input::IsButtonHeld(segment, ThreeDsRecomp::Input::Button::Zl) ||
            ReadOptionalBool(source, "topscreen_zl"));
        segment.CStick.X = ReadCircleAxis(source, "right_x");
        segment.CStick.Y = ReadCircleAxis(source, "right_y");
        ReadTouch(source, segment.Hid);
        segment.Hid.GyroscopeValid = ReadMotionVector(source, "gyroscope_dps", segment.Hid.GyroscopeDegreesPerSecond);
        segment.Hid.AccelerometerValid = ReadMotionVector(source, "accelerometer_g", segment.Hid.Accelerometer);
        if (source.contains("p2") && source.at("p2").is_object()) {
            const auto& p2 = source.at("p2");
            segment.HasCoopPort1 = true;
            segment.CoopPort1.Joined = ReadOptionalBool(p2, "joined");
            segment.CoopPort1.Connected =
                p2.contains("connected") ? ReadOptionalBool(p2, "connected")
                                         : segment.CoopPort1.Joined;
            segment.CoopPort1.Buttons = ReadButtons(p2);
            segment.CoopPort1.CirclePadX = ReadCircleAxis(p2, "circle_x");
            segment.CoopPort1.CirclePadY = ReadCircleAxis(p2, "circle_y");
            segment.CoopPort1.CStickX = ReadCircleAxis(p2, "right_x");
            segment.CoopPort1.CStickY = ReadCircleAxis(p2, "right_y");
            timeline.mHasCoopPort1 = true;
        }
        timeline.mSegments.push_back(segment);
        previousEnd = segment.EndFrameExclusive;
        first = false;
    }
    timeline.mSourcePath = std::filesystem::absolute(path).lexically_normal();
    return timeline;
}

bool NativeA32InputTimeline::Enabled() const {
    return !mSourcePath.empty();
}

bool NativeA32InputTimeline::HasCoopPort1() const {
    return mHasCoopPort1;
}

size_t NativeA32InputTimeline::SegmentCount() const {
    return mSegments.size();
}

const std::filesystem::path& NativeA32InputTimeline::SourcePath() const {
    return mSourcePath;
}

NativeA32InputTimelineFrameOrigin NativeA32InputTimeline::FrameOrigin() const {
    return mFrameOrigin;
}

uint32_t NativeA32InputTimeline::EndFrame() const {
    return mSegments.empty() ? 0U : mSegments.back().EndFrameExclusive;
}

void NativeA32InputRecorder::Observe(uint32_t frame,
                                     const ThreeDsRecomp::Input::InputFrame& input) {
    Segment sample;
    sample.Start = frame;
    sample.End = frame + 1U;
    sample.Buttons = input.Hid.Buttons;
    // The timeline stores axes in [-1, 1] of the circle pad's range.
    const auto axis = [](int32_t value) {
        return static_cast<int16_t>(std::clamp<int32_t>(
            value, -static_cast<int32_t>(kCirclePadMaximum), static_cast<int32_t>(kCirclePadMaximum)));
    };
    sample.CircleX = axis(input.Hid.CirclePadX);
    sample.CircleY = axis(input.Hid.CirclePadY);
    sample.RightX = axis(input.CStick.X);
    sample.RightY = axis(input.CStick.Y);
    if (!mSegments.empty()) {
        auto& last = mSegments.back();
        if (last.End == frame && last.Buttons == sample.Buttons && last.CircleX == sample.CircleX &&
            last.CircleY == sample.CircleY && last.RightX == sample.RightX && last.RightY == sample.RightY) {
            last.End = sample.End;
            return;
        }
    }
    mSegments.push_back(sample);
}

std::string NativeA32InputRecorder::ToJson() const {
    nlohmann::json segments = nlohmann::json::array();
    for (const auto& segment : mSegments) {
        nlohmann::json buttons = nlohmann::json::array();
        for (const auto& [name, button] : kTimelineButtons)
            if ((segment.Buttons & NativeA32HidButtonMask(button)) != 0U) buttons.push_back(name);
        nlohmann::json entry = {{"start_frame", segment.Start},
                                {"end_frame_exclusive", segment.End}};
        if (!buttons.empty()) entry["buttons"] = std::move(buttons);
        const auto put = [&](const char* key, int16_t value) {
            if (value != 0) entry[key] = static_cast<double>(value) / kCirclePadMaximum;
        };
        put("circle_x", segment.CircleX);
        put("circle_y", segment.CircleY);
        put("right_x", segment.RightX);
        put("right_y", segment.RightY);
        segments.push_back(std::move(entry));
    }
    return nlohmann::json{{"schema", kInputTimelineSchema},
                          {"frame_origin", "guest"},
                          {"segments", std::move(segments)}}
        .dump(1);
}

NativeA32InputFrame NativeA32InputTimeline::Sample(uint32_t guestFrame,
                                                   uint32_t runFrame) const {
    NativeA32InputFrame result;
    result.Scripted = Enabled();
    const uint32_t frame =
        mFrameOrigin == NativeA32InputTimelineFrameOrigin::Run ? runFrame
                                                               : guestFrame;
    for (size_t index = 0; index < mSegments.size(); ++index) {
        const auto& segment = mSegments[index];
        if (frame < segment.StartFrame) {
            break;
        }
        if (frame >= segment.EndFrameExclusive) {
            continue;
        }
        static_cast<ThreeDsRecomp::Input::InputFrame&>(result) =
            static_cast<const ThreeDsRecomp::Input::InputFrame&>(segment);
        result.ScriptSegmentIndex = static_cast<int32_t>(index);
        break;
    }
    return result;
}

NativeA32CoopTimelineSample NativeA32InputTimeline::SampleCoopPort1(
    uint32_t guestFrame, uint32_t runFrame) const {
    NativeA32CoopTimelineSample result{};
    if (!mHasCoopPort1) {
        return result;
    }
    const uint32_t frame =
        mFrameOrigin == NativeA32InputTimelineFrameOrigin::Run ? runFrame
                                                               : guestFrame;
    for (const auto& segment : mSegments) {
        if (frame < segment.StartFrame) {
            break;
        }
        if (frame >= segment.EndFrameExclusive) {
            continue;
        }
        if (segment.HasCoopPort1) {
            result = segment.CoopPort1;
        }
        break;
    }
    return result;
}

} // namespace Sm3dlNativeGame
