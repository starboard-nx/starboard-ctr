#pragma once

// Lightweight runtime toggle declarations shared between the settings menu and
// subsystem implementations so UI TUs do not pull in full PICA, savestate, or
// CTR host headers just to flip live runtime settings.

#include <filesystem>
#include <string>

namespace Sm3dlNativeGame {

// Savestate async worker coordination (defined in sm3dl_native_a32_savestate.cpp
// and sm3dl_native_a32_savestate_load.cpp).
bool JoinPendingAsyncSavestate(std::string* error = nullptr) noexcept;
void ClearHotSavestateCache() noexcept;
[[nodiscard]] bool HasHotSavestateCache(const std::filesystem::path& path) noexcept;

// PICA runtime switches (defined in sm3dl_native_pica_vulkan_bridge.cpp,
// sm3dl_native_pica_presentation_scheduler.cpp, sm3dl_native_pica_visual_frame.cpp).
void SetPicaDistanceFogStrengthPercent(uint32_t percent) noexcept;
[[nodiscard]] uint32_t PicaDistanceFogStrengthPercent() noexcept;
void SetPicaDistanceFogEnabled(bool enabled) noexcept;
[[nodiscard]] int Sm3dlPicaConfiguredDepthPrepassMenuValue();
void SetSm3dlPicaDepthPrepassMenuValue(int value);
int Sm3dlPicaVisualConfiguredWeakPairPolicy();
void SetSm3dlPicaVisualWeakPairPolicy(int policy) noexcept;

} // namespace Sm3dlNativeGame
