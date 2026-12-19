#pragma once

// Decoder for the layout images (FLIM container) a handheld title keeps in
// its layout archives: icons, frames and other interface art. Decoded at run
// time from the user's own game data; nothing is shipped with the runtime.

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace Sm3dlNativeGame {

struct CtrLayoutImage {
    uint32_t Width = 0U;
    uint32_t Height = 0U;
    std::vector<uint8_t> Rgba8; // Width * Height * 4, rows top to bottom
};

// Null when the data is not a layout image, is truncated, or uses a pixel
// format this decoder does not know. Images larger than 1024 x 1024 are
// refused.
[[nodiscard]] std::optional<CtrLayoutImage> DecodeCtrLayoutImage(std::span<const uint8_t> flim);

} // namespace Sm3dlNativeGame
