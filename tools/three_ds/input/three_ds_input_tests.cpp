#include "three_ds_input.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void Require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

class TestHostButtonSource final
    : public ThreeDsRecomp::Input::HostButtonSource {
  public:
    ThreeDsRecomp::Input::KeyboardKey Keyboard =
        ThreeDsRecomp::Input::KeyboardKey::None;
    ThreeDsRecomp::Input::MouseButton Mouse =
        ThreeDsRecomp::Input::MouseButton::None;
    ThreeDsRecomp::Input::GamepadButton Gamepad =
        ThreeDsRecomp::Input::GamepadButton::None;

    bool IsKeyboardKeyHeld(
        ThreeDsRecomp::Input::KeyboardKey key) const noexcept override {
        return key == Keyboard;
    }

    bool IsMouseButtonHeld(
        ThreeDsRecomp::Input::MouseButton button) const noexcept override {
        return button == Mouse;
    }

    bool IsGamepadButtonHeld(
        ThreeDsRecomp::Input::GamepadButton button) const noexcept override {
        return button == Gamepad;
    }
};

void TestVirtualMotion() {
    using namespace ThreeDsRecomp::Input;
    constexpr double pi = 3.14159265358979323846;
    MappingConfig config;
    config.NativeMotionSource = MotionSource::Mouse;
    config.MouseMotionDegreesPerPixel = 0.25F;
    VirtualMotionState state;
    PhysicalInputState input;
    input.MouseDeltaY = 160;
    input.SamplePeriodSeconds = 1.0 / 60.0;
    const auto tilted = ResolveInput(config, input, {}, {}, nullptr, true, &state);
    Require(std::abs(state.PitchRadians - 40.0 * pi / 180.0) < 1e-6,
            "mouse displacement did not integrate into device tilt");
    Require(tilted.Hid.Accelerometer[2] > 0.64F && tilted.Hid.Accelerometer[1] > -0.77F,
            "virtual pitch still supplies neutral gravity to native sensor fusion");
    input.MouseDeltaY = 0;
    for (int i = 0; i < 600; ++i) {
        const auto stopped = ResolveInput(config, input, {}, {}, nullptr, true, &state);
        Require(stopped.Hid.GyroscopeDegreesPerSecond == std::array<float, 3>{} &&
                    stopped.Hid.Accelerometer == tilted.Hid.Accelerometer,
                "stationary mouse recentered gravity or generated a reverse rotation");
    }
    input.MouseDeltaX = -4;
    const auto yaw = ResolveInput(config, input, {}, {}, nullptr, true, &state);
    Require(std::abs(yaw.Hid.GyroscopeDegreesPerSecond[1] - 60.0F * std::cos(state.PitchRadians)) < 1e-4 &&
                std::abs(yaw.Hid.GyroscopeDegreesPerSecond[2] + 60.0F * std::sin(state.PitchRadians)) < 1e-4 &&
                yaw.Hid.Accelerometer == tilted.Hid.Accelerometer,
            "horizontal mouse motion rolls the device instead of yawing about gravity");
    VirtualMotionState neutral;
    const auto horizontal = ResolveInput(config, input, {}, {}, nullptr, true, &neutral);
    Require(std::abs(horizontal.Hid.GyroscopeDegreesPerSecond[1] - 60.0F) < 1e-4F &&
                horizontal.Hid.GyroscopeDegreesPerSecond[2] == 0.0F,
            "neutral horizontal mouse motion uses the roll axis");
    input.MouseDeltaX = 0;
    input.MouseDeltaY = 20;
    const auto beforePresentation = state.PitchRadians;
    (void)ResolveInput(config, input, {}, {}, nullptr, false, &state);
    Require(state.PitchRadians == beforePresentation, "interpolated presentation advanced virtual motion");
    for (const int hz : {30, 60, 90, 120}) {
        VirtualMotionState cadence;
        input.MouseDeltaY = 360 / hz;
        input.SamplePeriodSeconds = 1.0 / hz;
        for (int i = 0; i < hz; ++i)
            (void)ResolveInput(config, input, {}, {}, nullptr, true, &cadence);
        Require(std::abs(cadence.PitchRadians - pi / 2.0) < 1e-6,
                "mouse sensitivity changes with polling cadence");
    }
    VirtualMotionState restored;
    restored.RestoreGravity(tilted.Hid.Accelerometer);
    Require(std::abs(restored.PitchRadians - state.PitchRadians) < 1e-6,
            "restoring sensor gravity lost virtual tilt");
    restored.RestoreGravity({0.0F, 0.0F, 0.0F});
    Require(restored.PitchRadians == 0.0, "missing savestate gravity inverted the virtual device");
    input = {};
    input.MouseDeltaX = 4;
    input.MouseDeltaY = -4;
    const auto upRight = ResolveInput(config, input, {});
    Require(upRight.Hid.GyroscopeDegreesPerSecond[0] < 0.0F &&
                upRight.Hid.GyroscopeDegreesPerSecond[1] < 0.0F,
            "mouse up/right has opposite signs to native analog aim");
    config.NativeMotionInvertX = true;
    config.NativeMotionInvertY = true;
    const auto inverted = ResolveInput(config, input, {});
    Require(inverted.Hid.GyroscopeDegreesPerSecond[0] > 0.0F &&
                inverted.Hid.GyroscopeDegreesPerSecond[1] > 0.0F,
            "virtual mouse inversion was not applied once per axis");
    config.NativeMotionInvertX = false;
    config.NativeMotionInvertY = false;
    input = {};
    config.NativeMotionSource = MotionSource::Automatic;
    const auto idle = ResolveInput(config, input, {}, {}, nullptr, true, &state);
    Require(idle.Hid.Accelerometer == tilted.Hid.Accelerometer,
            "automatic source dropped virtual gravity as soon as mouse stopped");
    config.NativeMotionSource = MotionSource::ControllerMotion;
    input.ControllerMotion.GyroscopeValid = true;
    input.ControllerMotion.AccelerometerValid = true;
    input.ControllerMotion.GyroscopeDegreesPerSecond = {10, 20, 30};
    input.ControllerMotion.Accelerometer = {0.1F, -0.9F, 0.2F};
    const auto physical = ResolveInput(config, input, {}, {}, nullptr, true, &state);
    Require(physical.Hid.GyroscopeDegreesPerSecond == input.ControllerMotion.GyroscopeDegreesPerSecond &&
                physical.Hid.Accelerometer == input.ControllerMotion.Accelerometer,
            "virtual motion changed physical controller sensors");
}

bool NearVector(const std::array<float, 3>& a, const std::array<float, 3>& b, float tolerance = 1e-5F) {
    for (int i = 0; i < 3; ++i) if (std::abs(a[i] - b[i]) > tolerance) return false;
    return true;
}

void TestAutomaticMotionComposition() {
    using namespace ThreeDsRecomp::Input;
    MappingConfig config;
    config.NativeMotionSource = MotionSource::Automatic;
    config.CStickSource = MotionSource::Automatic;
    VirtualMotionState state;
    PhysicalInputState input;
    input.ControllerMotion.GyroscopeValid = input.ControllerMotion.AccelerometerValid = true;
    input.ControllerMotion.Accelerometer = {0, -1, 0};
    input.ControllerMotion.GyroscopeDegreesPerSecond = {12, 0, 0};
    input.RightStickY = 20000;
    const auto mixed = ResolveInput(config, input, {}, {}, nullptr, true, &state);
    auto justStickInput = input;
    justStickInput.ControllerMotion.GyroscopeDegreesPerSecond = {};
    VirtualMotionState justStickState;
    const auto justStick = ResolveInput(config, justStickInput, {}, {}, nullptr, true, &justStickState);
    Require(std::abs(mixed.Hid.GyroscopeDegreesPerSecond[0] - justStick.Hid.GyroscopeDegreesPerSecond[0] - 12) < 1e-4F,
            "stick swallowed gyro instead of composing rates");
    input.RightStickY = 0;
    input.ControllerMotion.GyroscopeDegreesPerSecond = {};
    for (int i = 0; i < 300; ++i) {
        const auto idle = ResolveInput(config, input, {}, {}, nullptr, true, &state);
        Require(NearVector(idle.Hid.Accelerometer, mixed.Hid.Accelerometer) &&
                idle.Hid.GyroscopeDegreesPerSecond == std::array<float, 3>{},
                "stick release reverted to unrelated physical gravity");
    }
    input.MouseDeltaY = 7;
    ResolveInput(config, input, {}, {}, nullptr, true, &state);
    input.MouseDeltaY = 0;
    const auto mouseGravity = state.Composition.LastGravity;
    for (int i = 0; i < 300; ++i) {
        input.ControllerMotion.GyroscopeDegreesPerSecond = {3, -8, 2};
        input.ControllerMotion.Accelerometer = {0.4F, -0.8F, 0.3F};
        const auto idle = ResolveInput(config, input, {}, {}, nullptr, true, &state);
        Require(state.AutomaticOwner == VirtualMotionState::Owner::Mouse &&
                NearVector(idle.Hid.Accelerometer, mouseGravity) &&
                idle.Hid.GyroscopeDegreesPerSecond == std::array<float, 3>{},
                "idle mouse lost ownership to sensors");
    }
    input.ControllerMotion.Accelerometer = {0.6F, -0.8F, 0};
    input.ControllerMotion.GyroscopeDegreesPerSecond = {};
    input.ControllerButtons = 1;
    const auto handoff = ResolveInput(config, input, {}, {}, nullptr, true, &state);
    Require(state.AutomaticOwner == VirtualMotionState::Owner::Controller &&
            NearVector(handoff.Hid.Accelerometer, mouseGravity), "device handoff snapped gravity");
    input.MouseDeltaX = 4;
    ResolveInput(config, input, {}, {}, nullptr, true, &state);
    input.MouseDeltaX = 0;
    ResolveInput(config, input, {}, {}, nullptr, true, &state);
    Require(state.AutomaticOwner == VirtualMotionState::Owner::Mouse, "held button repeatedly reclaimed aim");
    input.ControllerButtons = 0;
    input.RightStickX = 100;
    ResolveInput(config, input, {}, {}, nullptr, true, &state);
    Require(state.AutomaticOwner == VirtualMotionState::Owner::Mouse, "stick deadzone noise reclaimed aim");
    input.ControllerPressed = 1;
    ResolveInput(config, input, {}, {}, nullptr, true, &state);
    Require(state.AutomaticOwner == VirtualMotionState::Owner::Controller,
            "buffered short controller tap did not reclaim aim");
    input.ControllerPressed = 0;
    input.MouseDeltaX = 2;
    ResolveInput(config, input, {}, {}, nullptr, true, &state);
    input.MouseDeltaX = 0;
    input.RightStickX = 20000;
    const auto before = state.Composition;
    ResolveInput(config, input, {}, {}, nullptr, false, &state);
    Require(state.Composition.SensorToVirtual == before.SensorToVirtual &&
            state.AutomaticOwner == VirtualMotionState::Owner::Mouse,
            "presentation-only frame advanced motion state");
    ResolveInput(config, input, {}, {}, nullptr, true, &state);
    Require(state.AutomaticOwner == VirtualMotionState::Owner::Controller, "stick did not reclaim aim");
    input.RightStickX = 0;
    const auto beforeDetach = state.Composition.LastGravity;
    state.ResetController();
    input.ControllerMotion = {};
    const auto detached = ResolveInput(config, input, {}, {}, nullptr, true, &state);
    Require(NearVector(detached.Hid.Accelerometer, beforeDetach), "disconnect snapped aim");

    for (const int hz : {30, 60, 90, 120}) {
        MotionCompositionState composition;
        ComposedMotion sample;
        for (int i = 0; i < hz; ++i)
            sample = composition.Sample({0,-1,0}, true, {}, 60, 0, 1.0/hz, true, true);
        Require(NearVector(sample.Gravity, {0,-0.5F,0.8660254F}), "composition changed speed with cadence");
        const auto rotated = composition.Sample({0,-1,0}, true, {0,60,0}, 0,0,1.0/hz,true,true);
        Require(NearVector(rotated.AngularVelocity, {0,30,-51.961524F}, 1e-4F),
                "physical gyro not transformed with gravity after virtual pitch");
        VirtualMotionState paced;
        PhysicalInputState pad;
        pad.RightStickY = -32767;
        pad.ControllerMotion.AccelerometerValid = pad.ControllerMotion.GyroscopeValid = true;
        double pending = 0;
        for (int i = 0; i < hz; ++i) {
            const bool consume = (i + 1) % (hz / 30) == 0;
            pad.SamplePeriodSeconds = ConsumeInputPeriod(1.0 / hz, consume, pending);
            ResolveInput(config, pad, {}, {}, nullptr, consume, &paced);
        }
        Require(NearVector(paced.Composition.LastGravity, {0,1,0}) && pending == 0,
                "controller integration depends on interpolated presentation frequency");
        MotionCompositionState diagonal;
        for (int i = 0; i < hz; ++i)
            sample = diagonal.Sample({0,-1,0}, true, {}, 60, 100, 1.0/hz, true, true);
        Require(NearVector(sample.Gravity, {0,-0.5F,0.8660254F}),
                "simultaneous yaw corrupted pitch gravity or introduced cadence dependence");
    }
    MotionCompositionState rolled;
    for (int i = 0; i < 120; ++i)
        Require(NearVector(rolled.Sample({0.6F,-0.8F,0}, true, {}, 0,120,1.0/60,true,true).Gravity,
                           {0.6F,-0.8F,0}), "world yaw tilts a rolled controller");
    MotionCompositionState upsideDown;
    upsideDown.RestoreGravity({0,1,0});
    Require(NearVector(upsideDown.Sample({0,-1,0}, true, {}, 0,0,1.0/60,true,true).Gravity, {0,1,0}),
            "opposite gravity handoff is singular");

    // Virtual yaw must never twist physical controller pitch into roll.
    MotionCompositionState yawed;
    for (int i = 0; i < 60; ++i) {
        (void)yawed.Sample({0, -1, 0}, true, {}, 0, 90, 1.0 / 60.0, true, true);
    }
    const auto pitchAfterYaw = yawed.Sample({0, -1, 0}, true, {45, 0, 0}, 0, 0, 1.0 / 60.0, true, true);
    Require(NearVector(pitchAfterYaw.AngularVelocity, {45, 0, 0}, 1e-4F) &&
            NearVector(pitchAfterYaw.Gravity, {0, -1, 0}, 1e-4F),
            "virtual yaw twisted physical controller pitch into roll");

    // SwitchSixAxisBiasFilter adapts out resting gyro bias without eating real motion.
    SwitchSixAxisBiasFilter biasFilter;
    MotionObservation resting;
    resting.AccelerometerValid = true;
    resting.GyroscopeValid = true;
    resting.Accelerometer = {0.0F, -1.0F, 0.0F};
    for (int i = 0; i < 60; ++i) {
        resting.GyroscopeDegreesPerSecond = {1.5F, -0.8F, 0.4F};
        biasFilter.Filter(resting, true);
    }
    Require(NearVector(resting.GyroscopeDegreesPerSecond, {0.0F, 0.0F, 0.0F}, 1e-4F),
            "stationary bias filter did not suppress steady Switch gyro drift");
    MotionObservation moving;
    moving.AccelerometerValid = true;
    moving.GyroscopeValid = true;
    moving.Accelerometer = {0.0F, -1.0F, 0.0F};
    moving.GyroscopeDegreesPerSecond = {61.5F, -0.8F, 0.4F};
    biasFilter.Filter(moving, true);
    Require(std::abs(moving.GyroscopeDegreesPerSecond[0] - 60.0F) < 0.25F &&
            std::abs(moving.GyroscopeDegreesPerSecond[1]) < 0.25F &&
            std::abs(moving.GyroscopeDegreesPerSecond[2]) < 0.25F,
            "bias filter distorted active physical controller rotation");

    // Handheld micro-tremor (< 1.6 deg/s around bias) is suppressed to zero so aiming holds steady.
    SwitchSixAxisBiasFilter steadyFilter;
    MotionObservation tremor;
    tremor.AccelerometerValid = true;
    tremor.GyroscopeValid = true;
    tremor.Accelerometer = {0.0F, -1.0F, 0.0F};
    tremor.GyroscopeDegreesPerSecond = {1.2F, -0.7F, 0.3F};
    steadyFilter.Filter(tremor, true);
    Require(NearVector(tremor.GyroscopeDegreesPerSecond, {0.0F, 0.0F, 0.0F}, 1e-4F),
            "handheld micro-tremor must be suppressed to zero for steady aiming");

    // Slow intentional aim (8 deg/s) is damped rather than jumping raw on the first sample.
    MotionObservation slowAim;
    slowAim.AccelerometerValid = true;
    slowAim.GyroscopeValid = true;
    slowAim.Accelerometer = {0.0F, -1.0F, 0.0F};
    slowAim.GyroscopeDegreesPerSecond = {8.0F, 0.0F, 0.0F};
    steadyFilter.Filter(slowAim, true);
    Require(slowAim.GyroscopeDegreesPerSecond[0] > 1.0F && slowAim.GyroscopeDegreesPerSecond[0] < 4.5F,
            "slow handheld aim should be low-pass smoothed to avoid wobble");
}

} // namespace

int main() try {
    TestAutomaticMotionComposition();
    {
        using namespace ThreeDsRecomp::Input;
        const auto motion = ConvertSdlMotion({9.80665F, 9.80665F, -9.80665F}, true,
                                             {1, 2, 3}, true);
        Require(motion.Accelerometer == std::array<float, 3>{1, -1, -1} &&
                std::abs(motion.GyroscopeDegreesPerSecond[0] + 57.29578F) < 0.001F &&
                std::abs(motion.GyroscopeDegreesPerSecond[1] - 114.59156F) < 0.001F &&
                std::abs(motion.GyroscopeDegreesPerSecond[2] + 171.88734F) < 0.001F,
                "SDL sensors must match Azahar native 3DS coordinates/units");
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const auto invalid = ConvertSdlMotion({nan, 0, 0}, true, {0, 0, 0}, false);
        Require(!invalid.AccelerometerValid && !invalid.GyroscopeValid, "invalid sensor accepted");
        {
            // Switch six-axis conversion: flat table (0, 0, -1) -> 3DS neutral (0, -1, 0),
            // upright (0, -1, 0) -> (0, 0, -1), and exact equivalence with SDL2->Horizon->3DS.
            const auto flat = ConvertSwitchSixAxisMotion({0.0F, 0.0F, -1.0F}, {0.25F, -0.5F, 0.125F}, true, 15000U);
            Require(flat.AccelerometerValid && flat.GyroscopeValid &&
                    flat.Accelerometer == std::array<float, 3>{0.0F, -1.0F, 0.0F} &&
                    std::abs(flat.GyroscopeDegreesPerSecond[0] + 90.0F) < 0.001F &&
                    std::abs(flat.GyroscopeDegreesPerSecond[1] - 45.0F) < 0.001F &&
                    std::abs(flat.GyroscopeDegreesPerSecond[2] + 180.0F) < 0.001F &&
                    flat.AccelerometerTimestampMicroseconds == 15000U &&
                    flat.GyroscopeTimestampMicroseconds == 15000U,
                    "Switch six-axis flat pose or angular velocity conversion mismatch");
            const auto upright = ConvertSwitchSixAxisMotion({0.0F, -1.0F, 0.0F}, {0.0F, 0.0F, 0.0F}, true, 20000U);
            Require(upright.AccelerometerValid && upright.GyroscopeValid &&
                    upright.Accelerometer == std::array<float, 3>{0.0F, 0.0F, -1.0F} &&
                    upright.GyroscopeDegreesPerSecond == std::array<float, 3>{0.0F, 0.0F, 0.0F},
                    "Switch six-axis upright resting pose mismatch");
            // Handheld upright mode: upright Switch resting (0, -1, 0) maps to 3DS neutral (0, -1, 0);
            // horizontal yaw around Switch +Y maps to 3DS Y (horizontal aim), while steering-wheel
            // roll around Switch +Z maps to 3DS Z (not horizontal aim).
            const auto hhYaw = ConvertSwitchSixAxisMotion(
                {0.0F, -1.0F, 0.0F}, {0.25F, 0.5F, 0.125F}, true, 22000U, true);
            Require(hhYaw.AccelerometerValid && hhYaw.GyroscopeValid &&
                    hhYaw.Accelerometer == std::array<float, 3>{0.0F, -1.0F, 0.0F} &&
                    std::abs(hhYaw.GyroscopeDegreesPerSecond[0] + 90.0F) < 0.001F &&
                    std::abs(hhYaw.GyroscopeDegreesPerSecond[1] - 180.0F) < 0.001F &&
                    std::abs(hhYaw.GyroscopeDegreesPerSecond[2] + 45.0F) < 0.001F,
                    "Switch handheld upright mode must map Switch Y yaw -> 3DS Y and Switch Z roll -> -3DS Z");
            // Handheld upright pitched +30 deg up (top edge tilted toward face: gravity = (0, -cos30, +sin30))
            // must match synthetic 3DS pitch-up gravity (0, -cos30, -sin30).
            const auto hhPitchUp = ConvertSwitchSixAxisMotion(
                {0.0F, -0.8660254F, 0.5F}, {0.1F, 0.0F, 0.0F}, true, 23000U, true);
            Require(NearVector(hhPitchUp.Accelerometer, {0.0F, -0.8660254F, -0.5F}, 1.0e-4F) &&
                    hhPitchUp.GyroscopeDegreesPerSecond[0] < -35.0F,
                    "Switch handheld upright pitch-up gravity/gyro sign mismatch");
            {
                const std::array<SwitchSixAxisRawSample, 2> hhFifo{{
                    {202U, 5'000'000U, {0.0F, -1.0F, 0.0F}, {0.0F, 0.25F, 0.0F}, true},
                    {201U, 5'000'000U, {0.0F, -1.0F, 0.0F}, {0.0F, 0.25F, 0.0F}, true},
                }};
                std::uint64_t hhLast = 200U;
                const auto hhAgg = AggregateSwitchSixAxisSamples(hhFifo, hhLast, true, true);
                Require(hhLast == 202U && hhAgg.GyroscopeValid &&
                        std::abs(hhAgg.GyroscopeDegreesPerSecond[1] - 90.0F) < 0.01F &&
                        std::abs(hhAgg.GyroscopeDegreesPerSecond[2]) < 0.01F,
                        "AggregateSwitchSixAxisSamples must forward handheldUpright yaw mapping");
            }
            // Gravity-aligned Player Space (Pro Controller & handheld at any posture):
            //  - 45-deg Pro Controller couch grip: turning left/right around world-vertical
            //    (0, +0.707, +0.707) maps 100% to 3DS Y yaw with zero roll bleed, while
            //    steering-wheel roll (0, +0.707, -0.707) maps 100% to 3DS Z roll with zero yaw!
            //  - Lying back in handheld (accel z > 0) clamps cleanly to upright +Y yaw (no inversion).
            {
                constexpr float invSqrt2 = 0.70710678F;
                const auto proYaw45 = ConvertSwitchSixAxisMotion(
                    {0.0F, -invSqrt2, -invSqrt2},
                    {0.0F, 0.25F * invSqrt2, 0.25F * invSqrt2},
                    true, 24000U, false, /*gravityAligned=*/true);
                Require(proYaw45.GyroscopeValid &&
                        std::abs(proYaw45.GyroscopeDegreesPerSecond[0]) < 0.01F &&
                        std::abs(proYaw45.GyroscopeDegreesPerSecond[1] - 90.0F) < 0.05F &&
                        std::abs(proYaw45.GyroscopeDegreesPerSecond[2]) < 0.05F,
                        "gravity-aligned 45-deg Pro Controller yaw must stay purely on 3DS Y");

                const auto proRoll45 = ConvertSwitchSixAxisMotion(
                    {0.0F, -invSqrt2, -invSqrt2},
                    {0.0F, 0.25F * invSqrt2, -0.25F * invSqrt2},
                    true, 24100U, false, /*gravityAligned=*/true);
                Require(proRoll45.GyroscopeValid &&
                        std::abs(proRoll45.GyroscopeDegreesPerSecond[1]) < 0.05F &&
                        std::abs(proRoll45.GyroscopeDegreesPerSecond[2] - 90.0F) < 0.05F,
                        "gravity-aligned 45-deg Pro Controller steering-wheel roll must not bleed into 3DS Y yaw");

                const auto lyingBack = ConvertSwitchSixAxisMotion(
                    {0.0F, -0.5F, 0.8660254F},
                    {0.0F, 0.25F, 0.0F},
                    true, 24200U, true, /*gravityAligned=*/true);
                Require(lyingBack.GyroscopeValid &&
                        std::abs(lyingBack.GyroscopeDegreesPerSecond[1] - 90.0F) < 0.05F,
                        "gravity-aligned lying-back handheld must clamp to upright +Y without inverting");
            }
            // Round-trip check against SDL2 -> Horizon -> 3DS (matches ConvertSdlMotion).
            constexpr float g = 9.80665F;
            constexpr float twoPi = 6.2831853071795864769F;
            const std::array<float, 3> sdlAccel{0.3F * g, 0.8F * g, -0.5F * g};
            const std::array<float, 3> sdlGyro{1.2F, -0.7F, 2.1F};
            const auto fromSdl = ConvertSdlMotion(sdlAccel, true, sdlGyro, true);
            const auto fromSwitch = ConvertSwitchSixAxisMotion(
                {-sdlAccel[0] / g, sdlAccel[2] / g, -sdlAccel[1] / g},
                {sdlGyro[0] / twoPi, -sdlGyro[2] / twoPi, sdlGyro[1] / twoPi},
                true, 25000U);
            Require(fromSwitch.AccelerometerValid && fromSwitch.GyroscopeValid &&
                    NearVector(fromSwitch.Accelerometer, fromSdl.Accelerometer, 1.0e-4F) &&
                    NearVector(fromSwitch.GyroscopeDegreesPerSecond, fromSdl.GyroscopeDegreesPerSecond, 1.0e-3F),
                    "Switch six-axis conversion must match SDL2 -> Horizon -> 3DS round-trip");
            // Disconnected, all-zero (non-IMU / emulator without motion), and NaN inputs stay invalid.
            const auto disconnected = ConvertSwitchSixAxisMotion({0.0F, 0.0F, -1.0F}, {0.1F, 0.0F, 0.0F}, false);
            const auto zeroed = ConvertSwitchSixAxisMotion({0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F}, true);
            const auto nonFinite = ConvertSwitchSixAxisMotion({nan, 0.0F, -1.0F}, {0.0F, nan, 0.0F}, true);
            Require(!disconnected.AccelerometerValid && !disconnected.GyroscopeValid &&
                    !zeroed.AccelerometerValid && !zeroed.GyroscopeValid &&
                    !nonFinite.AccelerometerValid && !nonFinite.GyroscopeValid,
                    "Switch six-axis must reject disconnected, zeroed, and non-finite samples");

            // Multi-sample 200 Hz aggregation (newest-first LIFO): averages all new connected
            // samples weighted by delta_time, and only advances lastSamplingNumber when consumed.
            const std::array<SwitchSixAxisRawSample, 4> fifo{{
                {104U, 5'000'000U, {0.0F, 0.0F, -1.0F}, {0.30F, 0.0F, 0.10F}, true},
                {103U, 5'000'000U, {0.0F, 0.0F, -1.0F}, {0.10F, 0.0F, 0.30F}, true},
                {102U, 5'000'000U, {0.0F, 0.0F, -1.0F}, {9.00F, 0.0F, 0.00F}, false}, // disconnected
                {101U, 5'000'000U, {0.0F, 0.0F, -1.0F}, {5.00F, 0.0F, 5.00F}, true},  // already consumed
            }};
            std::uint64_t lastSample = 101U;
            // Non-consuming 60 Hz poll must peek without advancing lastSample.
            const auto peeked = AggregateSwitchSixAxisSamples(fifo, lastSample, false);
            Require(lastSample == 101U && peeked.GyroscopeValid &&
                    std::abs(peeked.GyroscopeDegreesPerSecond[0] + 72.0F) < 0.01F &&
                    std::abs(peeked.GyroscopeDegreesPerSecond[1] - 72.0F) < 0.01F,
                    "non-consuming 200 Hz aggregation must average new samples without advancing");
            // Consuming 30 Hz guest poll integrates all new samples and advances lastSample to 104.
            const auto consumed = AggregateSwitchSixAxisSamples(fifo, lastSample, true);
            Require(lastSample == 104U && consumed.GyroscopeValid &&
                    std::abs(consumed.GyroscopeDegreesPerSecond[0] + 72.0F) < 0.01F &&
                    std::abs(consumed.GyroscopeDegreesPerSecond[1] - 72.0F) < 0.01F &&
                    consumed.GyroscopeTimestampMicroseconds == 104ULL * 5000ULL,
                    "consuming 200 Hz aggregation must average new samples and advance cursor");
            // Subsequent poll with no new sampling_number falls back cleanly to latest connected.
            const auto fallback = AggregateSwitchSixAxisSamples(fifo, lastSample, true);
            Require(lastSample == 104U && fallback.GyroscopeValid &&
                    std::abs(fallback.GyroscopeDegreesPerSecond[0] + 108.0F) < 0.01F,
                    "fallback when no new sample arrived must use newest connected sample");
        }
        MappingConfig gyroConfig;
        gyroConfig.CStickSource = MotionSource::ControllerGyroscope;
        gyroConfig.NativeMotionSource = MotionSource::ControllerMotion;
        PhysicalInputState gyroInput;
        gyroInput.ControllerMotion.GyroscopeValid = true;
        gyroInput.ControllerMotion.GyroscopeDegreesPerSecond = {0, -30, 0};
        const auto yaw = ResolveInput(gyroConfig, gyroInput, {});
        Require(yaw.CStick.X == 0 && yaw.CStick.Y == 0, "motion leaked into camera");
        gyroConfig.NativeMotionInvertX = true;
        Require(ResolveInput(gyroConfig, gyroInput, {}).Hid.GyroscopeDegreesPerSecond[1] == 30,
                "native motion horizontal inversion omitted yaw");
        gyroInput.ControllerMotion.GyroscopeDegreesPerSecond = {0, 0, 30};
        Require(ResolveInput(gyroConfig, gyroInput, {}).CStick.X == 0, "roll steers camera yaw");
        gyroInput.ControllerMotion.AccelerometerValid = true;
        gyroInput.ControllerMotion.Accelerometer = {0.5F, -0.8F, 0.4F};
        for (const auto source : {MotionSource::Automatic, MotionSource::ControllerGyroscope,
                MotionSource::ControllerAccelerometer, MotionSource::ControllerMotion}) {
            gyroConfig.CStickSource = source;
            const auto still = ResolveInput(gyroConfig, gyroInput, {});
            Require(still.CStick.X == 0 && still.CStick.Y == 0 && still.Hid.GyroscopeValid &&
                    still.Hid.AccelerometerValid, "camera isolation disabled aim or leaked sensors");
            gyroInput.RightStickX = 16000;
            Require(ResolveInput(gyroConfig, gyroInput, {}).CStick.X > 0,
                    "legacy motion camera did not fall back to stick");
            gyroInput.RightStickX = 0;
        }
        const auto edge = MapNormalizedTouch({1, 1, true});
        const auto center = MapNormalizedTouch({0.5F, 0.5F, true});
        Require(edge.X == 319 && edge.Y == 239 && edge.Pressed &&
                center.X == 160 && center.Y == 120 &&
                !MapNormalizedTouch({nan, 0, true}).Pressed &&
                !MapNormalizedTouch({-0.1F, 0, true}).Pressed &&
                !MapNormalizedTouch({0.5F, 0.5F, false}).Pressed,
                "normalized touch bounds/release");
        MotionCalibrationAccumulator calibration;
        MotionObservation sample;
        sample.GyroscopeValid = sample.AccelerometerValid = true;
        sample.GyroscopeDegreesPerSecond = {1, -2, 3};
        sample.Accelerometer = {0, -1, 0};
        sample.GyroscopeTimestampMicroseconds = sample.AccelerometerTimestampMicroseconds = 1;
        for (int i = 0; i < 120; ++i) Require(!calibration.Observe(sample), "duplicate sensor completed calibration");
        Require(calibration.SamplesCollected() == 1, "duplicate sensor counted repeatedly");
        sample.GyroscopeDegreesPerSecond = {100, 0, 0};
        Require(!calibration.Observe(sample) && calibration.WaitingForStillness() &&
                calibration.SamplesCollected() == 0, "moving controller accepted for calibration");
        sample.GyroscopeDegreesPerSecond = {1, -2, 3};
        for (unsigned i = 1; i <= MotionCalibrationAccumulator::SamplesRequired; ++i) {
            sample.GyroscopeTimestampMicroseconds = sample.AccelerometerTimestampMicroseconds = i + 1;
            Require(calibration.Observe(sample) == (i == MotionCalibrationAccumulator::SamplesRequired),
                    "fresh calibration completion mismatch");
        }
        Require(calibration.Mean().GyroscopeDegreesPerSecond == sample.GyroscopeDegreesPerSecond,
                "calibration bias incorrect");
        calibration.Reset();
        sample.GyroscopeValid = false;
        sample.AccelerometerTimestampMicroseconds = 0;
        for (unsigned i = 1; i <= MotionCalibrationAccumulator::SamplesRequired; ++i)
            Require(calibration.Observe(sample) == (i == MotionCalibrationAccumulator::SamplesRequired),
                    "accelerometer-only timestamp-less calibration");
    }
    {
        using namespace ThreeDsRecomp::Input;
        const std::array<DeviceDescriptor, 3> devices{{
            {7, "pad", "Same model", false, false, "AA:01"},
            {3, "pad", "Same model", false, false, "AA:02"},
            {1, "virtual", "Steam Input", false, false, ""},
        }};
        Require(SelectControllerDevice(devices, "", "") == 1,
                "automatic selection must be independent of enumeration order");
        Require(SelectControllerDevice(devices, "", "", 7) == 7,
                "automatic selection switched an attached active device");
        Require(SelectControllerDevice(devices, "pad", "") == 3 &&
                SelectControllerDevice(devices, "pad", "", 7) == 7,
                "legacy GUID preference is not deterministic and sticky");
        Require(SelectControllerDevice(devices, "pad", "aa-01", 3) == 7,
                "serial preference ignored or not normalized");
        Require(SelectControllerDevice(devices, "pad", "missing", 7) == -1 &&
                SelectControllerDevice(devices, "missing", "", 7) == -1,
                "explicit missing preference silently routes another controller");
        Require(SelectControllerDevice({}, "", "", 7) == -1 &&
                SelectControllerDevice(devices, "", "", 99) == 1,
                "disconnect did not clear selection or choose automatic replacement");
        auto reconnected = devices;
        reconnected[0].InstanceId = 50;
        Require(SelectControllerDevice(reconnected, "pad", "aa01", 7) == 50,
                "reconnect persisted an obsolete session ID");
    }
    using namespace ThreeDsRecomp::Input;
    TestVirtualMotion();

    HostBindingCapture capture;
    TestHostButtonSource raw;
    capture.Begin(BindingDevice::Keyboard);
    raw.Keyboard = KeyboardKey::Enter;
    capture.Observe(raw, false);
    Require(capture.Snapshot().Phase == BindingCapturePhase::Release, "opening key was assigned");
    raw.Keyboard = KeyboardKey::None;
    capture.Observe(raw, false);
    Require(capture.Snapshot().Phase == BindingCapturePhase::Listening, "capture did not arm after release");
    raw.Mouse = MouseButton::Left;
    capture.Observe(raw, false);
    Require(capture.Active(), "wrong device completed keyboard capture");
    raw.Keyboard = KeyboardKey::RightShift;
    capture.Observe(raw, false);
    Require(capture.Snapshot().Phase == BindingCapturePhase::Complete &&
            capture.Snapshot().Binding.KeyboardPrimary == KeyboardKey::RightShift, "keyboard capture failed");
    raw.Keyboard = KeyboardKey::W;
    capture.Observe(raw, false);
    Require(capture.Snapshot().Binding.KeyboardPrimary == KeyboardKey::RightShift, "completed capture was overwritten");
    capture.Begin(BindingDevice::Mouse);
    capture.Observe(raw, false);
    Require(capture.Snapshot().Phase == BindingCapturePhase::Release, "Listen click was assigned to mouse");
    raw.Mouse = MouseButton::None;
    capture.Observe(raw, false);
    raw.Mouse = MouseButton::Forward;
    capture.Observe(raw, false);
    Require(capture.Snapshot().Binding.Mouse == MouseButton::Forward, "mouse side-button capture failed");
    capture.Begin(BindingDevice::Gamepad);
    raw.Gamepad = GamepadButton::RightTrigger;
    capture.Observe(raw, false);
    Require(capture.Snapshot().Phase == BindingCapturePhase::Release, "held trigger was assigned");
    raw.Gamepad = GamepadButton::None;
    capture.Observe(raw, false);
    raw.Gamepad = GamepadButton::LeftTrigger;
    capture.Observe(raw, false);
    Require(capture.Snapshot().Binding.Gamepad == GamepadButton::LeftTrigger, "controller trigger capture failed");
    capture.Begin(BindingDevice::Keyboard);
    capture.Observe(raw, true);
    Require(capture.Snapshot().Phase == BindingCapturePhase::Cancelled && !capture.Active(), "Escape did not cancel capture");

    const auto old3ds = CapabilitiesFor(HardwareProfile::Old3ds);
    const auto circlePadPro =
        CapabilitiesFor(HardwareProfile::Old3dsCirclePadPro);
    const auto new3ds = CapabilitiesFor(HardwareProfile::New3ds);
    Require(!old3ds.CStick &&
                (old3ds.ButtonMask & kExtraHidButtonMask) == 0U &&
                circlePadPro.CStick && new3ds.CStick &&
                (new3ds.ButtonMask & kExtraHidButtonMask) ==
                    kExtraHidButtonMask,
            "3DS hardware-profile capabilities are inconsistent");
    HardwareProfile parsedHardware{};
    Require(ParseHardwareProfile(HardwareProfileName(
                                     HardwareProfile::New3ds),
                                 &parsedHardware) &&
                parsedHardware == HardwareProfile::New3ds,
            "hardware-profile names are not reusable round trips");

    std::size_t old3dsSupported = 0;
    std::size_t extendedSupported = 0;
    MappingConfig digitalMapping;
    digitalMapping.CirclePadSource = AnalogStick::Disabled;
    digitalMapping.CStickSource = MotionSource::DigitalLook;
    digitalMapping.NativeMotionSource = MotionSource::Disabled;
    for (std::size_t index = 0; index < kDigitalControlCount; ++index) {
        const auto control = static_cast<DigitalControl>(index);
        const auto route = NativeRouteFor(control);
        Require(route.Channel != NativeChannelKind::None,
                "an abstract digital control has no native 3DS route");
        DigitalControl parsedControl{};
        Require(ParseDigitalControl(DigitalControlName(control),
                                    &parsedControl) &&
                    parsedControl == control,
                "a native digital-control name does not round trip");
        old3dsSupported += IsDigitalControlSupported(
                              HardwareProfile::Old3ds, control)
                              ? 1U
                              : 0U;
        extendedSupported += IsDigitalControlSupported(
                                  HardwareProfile::New3ds, control)
                                  ? 1U
                                  : 0U;

        DigitalState singleControl;
        singleControl.SetHeld(control);
        const auto frame = ResolveInput(
            digitalMapping, {}, singleControl);
        const auto expectedAxis = static_cast<std::int16_t>(
            static_cast<std::int32_t>(route.AxisDirection) *
            static_cast<std::int32_t>(kNativeStickMaximum));
        switch (route.Channel) {
        case NativeChannelKind::StandardHidButton:
        case NativeChannelKind::ExtraHidButton:
            Require(IsButtonHeld(frame, route.ButtonValue),
                    "a digital button did not reach its native HID bit");
            break;
        case NativeChannelKind::CirclePadX:
            Require(frame.Hid.CirclePadX == expectedAxis,
                    "a digital control did not reach native Circle Pad X");
            break;
        case NativeChannelKind::CirclePadY:
            Require(frame.Hid.CirclePadY == expectedAxis,
                    "a digital control did not reach native Circle Pad Y");
            break;
        case NativeChannelKind::CStickX:
            Require(frame.CStick.X == expectedAxis,
                    "a digital control did not reach native C-Stick X");
            break;
        case NativeChannelKind::CStickY:
            Require(frame.CStick.Y == expectedAxis,
                    "a digital control did not reach native C-Stick Y");
            break;
        case NativeChannelKind::None:
            Require(false, "unreachable unmapped native channel");
            break;
        }
    }
    Require(old3dsSupported == 16U &&
                extendedSupported == kDigitalControlCount,
            "hardware variants expose an inconsistent native control set");

    ControlProfile parsedProfile{};
    KeyboardKey parsedKey{};
    MouseButton parsedMouse{};
    GamepadButton parsedGamepad{};
    AnalogStick parsedStick{};
    MotionSource parsedMotion{};
    Require(ParseControlProfile("keyboard_mouse", &parsedProfile) &&
                parsedProfile == ControlProfile::KeyboardMouse &&
                ParseKeyboardKey("arrow_up", &parsedKey) &&
                parsedKey == KeyboardKey::ArrowUp &&
                ParseMouseButton("forward", &parsedMouse) &&
                parsedMouse == MouseButton::Forward &&
                ParseGamepadButton("right_trigger", &parsedGamepad) &&
                parsedGamepad == GamepadButton::RightTrigger &&
                ParseAnalogStick("right", &parsedStick) &&
                parsedStick == AnalogStick::Right &&
                ParseMotionSource("controller_motion", &parsedMotion) &&
                parsedMotion == MotionSource::ControllerMotion,
            "cross-title host binding names do not round trip");

    TestHostButtonSource hostButtons;
    hostButtons.Keyboard = KeyboardKey::W;
    hostButtons.Mouse = MouseButton::Left;
    hostButtons.Gamepad = GamepadButton::A;
    const HostBinding multiDeviceBinding{
        KeyboardKey::W, KeyboardKey::ArrowUp,
        MouseButton::Left, GamepadButton::A};
    Require(IsHostBindingHeld(multiDeviceBinding, {}, hostButtons) &&
                !IsHostBindingHeld(
                    multiDeviceBinding,
                    {.Keyboard = false, .Mouse = false, .Gamepad = false},
                    hostButtons) &&
                IsHostBindingHeld(
                    multiDeviceBinding,
                    {.Keyboard = false, .Mouse = true, .Gamepad = false},
                    hostButtons),
            "host bindings bypass device enablement or duplicate resolution");

    std::array<HostBinding, 5> swapBindings{};
    swapBindings[0] = multiDeviceBinding;
    swapBindings[0].Gamepad = GamepadButton::LeftShoulder;
    swapBindings[1].Gamepad = GamepadButton::LeftTrigger;
    swapBindings[2].Gamepad = GamepadButton::LeftShoulder;
    swapBindings[3].Gamepad = GamepadButton::RightTrigger;
    const auto originalBindings = swapBindings;
    SwapGamepadSources(swapBindings, GamepadButton::LeftShoulder,
                       GamepadButton::LeftTrigger);
    Require(swapBindings[0].Gamepad == GamepadButton::LeftTrigger &&
                swapBindings[1].Gamepad == GamepadButton::LeftShoulder &&
                swapBindings[2].Gamepad == GamepadButton::LeftTrigger &&
                swapBindings[3] == originalBindings[3] &&
                swapBindings[4] == originalBindings[4] &&
                swapBindings[0].KeyboardPrimary == originalBindings[0].KeyboardPrimary &&
                swapBindings[0].Mouse == originalBindings[0].Mouse,
            "source swap lost a custom binding or changed another device");
    SwapGamepadSources(swapBindings, GamepadButton::LeftShoulder,
                       GamepadButton::LeftTrigger);
    SwapGamepadSources(swapBindings, GamepadButton::None, GamepadButton::A);
    SwapGamepadSources(swapBindings, GamepadButton::A, GamepadButton::None);
    SwapGamepadSources(swapBindings, GamepadButton::A, GamepadButton::A);
    Require(swapBindings == originalBindings,
            "source swap is not reversible or assigned unbound actions");

    DigitalState digital;
    digital.SetHeld(DigitalControl::CirclePadUp);
    digital.SetHeld(DigitalControl::A);
    digital.SetHeld(DigitalControl::Zl);
    digital.SetHeld(DigitalControl::CStickLeft);
    MappingConfig mapping;
    mapping.CirclePadSource = AnalogStick::Disabled;
    mapping.CStickSource = MotionSource::DigitalLook;
    mapping.NativeMotionSource = MotionSource::DigitalLook;
    const auto native = ResolveInput(mapping, {}, digital);
    Require(native.Hid.CirclePadY == kNativeStickMaximum &&
                IsButtonHeld(native, Button::A) &&
                IsButtonHeld(native, Button::Zl) &&
                native.CStick.X == -kNativeStickMaximum &&
                native.CStick.Kind == AxisInputKind::Absolute &&
                native.Hid.GyroscopeValid,
            "digital controls did not resolve exclusively to native 3DS channels");
    const auto standardProjection = ProjectStandardHid(native);
    const auto unsupportedExtra = ProjectExtraHid(
        native, HardwareProfile::Old3ds);
    const auto extendedProjection = ProjectExtraHid(
        native, HardwareProfile::New3ds);
    Require((standardProjection.Buttons & ButtonMask(Button::A)) != 0U &&
                (standardProjection.Buttons & kExtraHidButtonMask) == 0U &&
                unsupportedExtra.Buttons == 0U &&
                unsupportedExtra.CStickX == 0 &&
                extendedProjection.Buttons == ButtonMask(Button::Zl) &&
                extendedProjection.CStickX == -kNativeStickMaximum,
            "standard and Extra HID projections duplicate or lose channels");

    PhysicalInputState mouse;
    mouse.MouseDeltaX = 5;
    mouse.MouseDeltaY = -2;
    mapping.CStickSource = MotionSource::Mouse;
    mapping.MouseCStickUnitsPerPixel = 4.0F;
    const auto mouseFrame = ResolveInput(mapping, mouse, {});
    Require(mouseFrame.CStick.X == 20 && mouseFrame.CStick.Y == 8 &&
                mouseFrame.CStick.Kind == AxisInputKind::Relative,
            "mouse did not map to the canonical C-Stick channel");

    AxisInputAccumulator accumulator;
    accumulator.Observe(mouseFrame.CStick);
    accumulator.Observe({4, -3, AxisInputKind::Relative});
    const auto accumulated = accumulator.Consume();
    Require(accumulated.X == 24 && accumulated.Y == 5 &&
                accumulator.Peek().X == 0 &&
                accumulator.RelativeSamplesObserved() == 2U &&
                accumulator.RelativeSamplesConsumed() == 1U,
            "relative canonical C-Stick samples were not retained");

    Require(ResolveGameplayPointerOwnership(false, false, true, true) &&
                !ResolveGameplayPointerOwnership(true, false, true, true) &&
                !ResolveGameplayPointerOwnership(false, true, true, true),
            "pointer ownership ignored native touch or host GUI ownership");

    const auto touch = MapPresentationPointToTouch(
        200.0F, 120.0F, 400.0F, 240.0F, true, true);
    const auto outsideTouch = MapPresentationPointToTouch(
        0.0F, 0.0F, 400.0F, 240.0F, false, true);
    Require(touch.Inside && touch.Pressed && touch.X == 160U &&
                touch.Y == 120U && !outsideTouch.Inside &&
                !outsideTouch.Pressed,
            "presentation pointer did not resolve to native 3DS touch");

    Require(ConvertHostAxisToNative(7000, 25) == 0 &&
                ConvertHostAxisToNative(-7000, 25) == 0 &&
                ConvertHostAxisToNative(32767, 25) ==
                    kNativeStickMaximum &&
                ConvertHostAxisToNative(-32768, 25) ==
                    -kNativeStickMaximum,
            "host analog conversion does not preserve the native range");

    {
        const auto idle = ConvertHostStickToNativeRadial(2000, -1500, 10);
        const auto cardinalPos = ConvertHostStickToNativeRadial(32767, 0, 10);
        const auto cardinalNeg = ConvertHostStickToNativeRadial(-32768, 0, 10);
        const auto diagonal = ConvertHostStickToNativeRadial(23170, 23170, 10);
        const double diagRadius = std::hypot(
            static_cast<double>(diagonal[0]), static_cast<double>(diagonal[1]));
        const auto offCardinal = ConvertHostStickToNativeRadial(32000, 5000, 10);
        Require(idle == std::array<std::int16_t, 2>{0, 0} &&
                    cardinalPos == std::array<std::int16_t, 2>{kNativeStickMaximum, 0} &&
                    cardinalNeg == std::array<std::int16_t, 2>{-kNativeStickMaximum, 0} &&
                    diagonal[0] == 109 && diagonal[1] == 109 &&
                    diagRadius >= 153.5 && diagRadius <= 155.0 &&
                    offCardinal[0] > 145 && offCardinal[1] >= 22,
                "radial Circle Pad conversion clipped diagonals or snapped off-cardinal steering");
    }

    return 0;
} catch (const std::exception& error) {
    std::cerr << "three_ds_recomp_input_tests: " << error.what() << '\n';
    return 1;
}
