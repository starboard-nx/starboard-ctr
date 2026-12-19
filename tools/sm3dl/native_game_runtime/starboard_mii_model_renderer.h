#pragma once

// Runtime 3D Nintendo Switch Mii renderer using the console's own built-in
// `MiiModel` SystemData archive (`0x0100000000000802`: `ShapeMid.dat` +
// `NXTextureMidSRGB.dat`). Zero Nintendo assets are bundled with Starboard;
// if the archive is unavailable (e.g. desktop host without Switch firmware),
// rendering returns false so callers fall back cleanly.

#include "starboard_mii_bridge.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace StarboardCtr {

// Losslessly maps a 92/96-byte 3DS CFSD block into Switch's 88-byte CharInfo
// layout (mapping 3DS Ver3 colour indices into Switch's 100-colour palette).
[[nodiscard]] SwitchCharInfoRaw ConvertCtrMiiToSwitchCharInfo(
    std::span<const uint8_t> cfsdBytes) noexcept;

// Tegra X1 block-linear and RFC 1950/1951 inflate helpers exposed for host unit tests.
[[nodiscard]] uint32_t TegraBlockHeightMip0(uint32_t heightBlocks) noexcept;
[[nodiscard]] bool TegraDeswizzleBlockLinear(uint32_t widthUnits,
                                             uint32_t heightUnits,
                                             uint32_t bytesPerUnit,
                                             std::span<const uint8_t> src,
                                             std::vector<uint8_t>& outLinear);
[[nodiscard]] bool InflateZlibOrDeflateBytes(std::span<const uint8_t> src,
                                             size_t maxOutBytes,
                                             std::vector<uint8_t>& out);

namespace MiiModelRenderer {

// Returns true if the console's `MiiModel` archive (or test override directory)
// is mounted and valid. Lazy-initialised on first call.
[[nodiscard]] bool IsAvailable();

// Renders a 3D Switch Mii head-and-shoulders portrait into `outRgba8`
// (`size * size * 4` bytes, top-to-bottom RGBA8, transparent background A=0).
// Returns false if the `MiiModel` archive is not available or rendering fails.
[[nodiscard]] bool RenderPortraitRgba8(const SwitchCharInfoRaw& info,
                                       uint32_t size,
                                       std::vector<uint8_t>& outRgba8);

// Test helper: point the loader at an explicit directory containing `ShapeMid.dat`
// and `NXTextureMidSRGB.dat` (or clear override when empty).
void SetArchiveDirectoryForTesting(const std::filesystem::path& dir);

} // namespace MiiModelRenderer

} // namespace StarboardCtr
