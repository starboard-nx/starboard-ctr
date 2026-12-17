#pragma once

#include <cstdint>

namespace Sm3dl::Renderer {

struct TextureColorTransformHooks {
    uint64_t (*Revision)() noexcept = nullptr;
    bool (*MatchesTexture)(uint64_t nativeHash, uint64_t legacyHash) noexcept = nullptr;
    void (*TransformRgba8)(uint64_t nativeHash, uint64_t legacyHash, uint32_t width, uint32_t height,
                           uint8_t* rgba8) noexcept = nullptr;
    // Set true only if MatchesTexture requires the legacy detiled hash even when
    // no legacy texture pack is active (avoids extra detiling work otherwise).
    bool NeedsLegacyHash = false;

    [[nodiscard]] constexpr bool Active() const noexcept {
        return Revision != nullptr && MatchesTexture != nullptr && TransformRgba8 != nullptr;
    }
};

void SetTextureColorTransformHooks(TextureColorTransformHooks hooks) noexcept;
[[nodiscard]] const TextureColorTransformHooks& GetTextureColorTransformHooks() noexcept;

} // namespace Sm3dl::Renderer
