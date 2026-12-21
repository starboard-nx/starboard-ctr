#pragma once

#include "sm3dl_native_control_config.h"

#include <imgui.h>

#include <cstdint>
#include <optional>

namespace Sm3dlNativeGame::SettingsMenuRuntime {

enum class ControllerDiagramStyle : uint8_t {
    SwitchPro = 0,
    SwitchHandheld = 1,
    SwitchJoyCon = 2,
    Nintendo3ds = 3,
};

struct ControllerDiagramFonts {
    ImFont* Text = nullptr;
    ImFont* Body = nullptr;
    ImFont* BodySmall = nullptr;
    bool BoldGameBodyFont = false;
    float BodySmallCutoffPixels = 22.0F;
};

ControllerDiagramStyle DetectConnectedSwitchControllerStyle() noexcept;
const char* ControllerDiagramStyleLabel(ControllerDiagramStyle style) noexcept;

// Draws a resolution-independent controller silhouette (auto-detected Switch
// Pro Controller / Handheld / Dual Joy-Con, or Nintendo 3DS) with glowing
// accent highlights for the selected action and live green highlights for
// physically pressed buttons.
void DrawControllerDiagram(ImDrawList* list,
                           const ControllerDiagramFonts& fonts,
                           ImVec2 areaMin,
                           ImVec2 areaMax,
                           ControllerDiagramStyle style,
                           NativeGamepadButton boundHighlight,
                           std::optional<NativeControlAction> selected3dsAction,
                           uint64_t liveButtonMask,
                           uint64_t liveActionMask,
                           ImU32 boundCol,
                           ImU32 liveCol,
                           bool capturingPulse);

} // namespace Sm3dlNativeGame::SettingsMenuRuntime
