#pragma once

// Lightweight runtime toggle declarations shared between the settings menu and
// subsystem implementations so UI TUs do not pull in full PICA, savestate, or
// CTR host headers just to flip live runtime settings.

#include <string>

namespace Sm3dlNativeGame {

// Savestate async worker coordination (defined in sm3dl_native_a32_savestate.cpp).
bool JoinPendingAsyncSavestate(std::string* error = nullptr) noexcept;
void ClearHotSavestateCache() noexcept;

// PICA runtime switches (defined in sm3dl_native_pica_vulkan_bridge.cpp,
// sm3dl_native_pica_presentation_scheduler.cpp, sm3dl_native_pica_visual_frame.cpp).
void SetPicaDistanceFogEnabled(bool enabled) noexcept;
[[nodiscard]] int Sm3dlPicaConfiguredDepthPrepassMenuValue();
void SetSm3dlPicaDepthPrepassMenuValue(int value);
int Sm3dlPicaVisualConfiguredWeakPairPolicy();
void SetSm3dlPicaVisualWeakPairPolicy(int policy) noexcept;

} // namespace Sm3dlNativeGame
