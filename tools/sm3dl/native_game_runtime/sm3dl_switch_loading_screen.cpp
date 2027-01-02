#include "sm3dl_switch_loading_screen.h"
#if defined(__SWITCH__)
#include "fast/backends/gfx_deko3d.h"
#endif
#include "starboard_cjk_font_policy.h"
#include "starboard_title_identity.h"
#include "starboard_ui_i18n.h"
#if defined(__SWITCH__)
#include <cerrno>
#include <dirent.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <unordered_set>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#define STBTT_STATIC
#define STB_TRUETYPE_IMPLEMENTATION
#include <imstb_truetype.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace Sm3dlNativeGame {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Built-in 8x8 ASCII bitmap font (codepoints 0x20..0x7E, MSB on the left).
// Used when neither the console shared font nor config/menu_font.ttf is present.
constexpr std::array<std::array<uint8_t, 8>, 95> kFont8x8 = {{
    // 0x20 ' ' .. 0x2F '/'
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, // ' '
    {0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00}, // '!'
    {0x6C, 0x6C, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00}, // '"'
    {0x36, 0x7F, 0x36, 0x36, 0x7F, 0x36, 0x00, 0x00}, // '#'
    {0x18, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x18, 0x00}, // '$'
    {0x62, 0x64, 0x08, 0x10, 0x26, 0x46, 0x00, 0x00}, // '%'
    {0x38, 0x4C, 0x38, 0x76, 0xCC, 0xCC, 0x76, 0x00}, // '&'
    {0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00}, // '\''
    {0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00}, // '('
    {0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00}, // ')'
    {0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00}, // '*'
    {0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00}, // '+'
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30}, // ','
    {0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00}, // '-'
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00}, // '.'
    {0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x00}, // '/'
    // 0x30 '0' .. 0x3F '?'
    {0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x3C, 0x00}, // '0'
    {0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00}, // '1'
    {0x3C, 0x66, 0x06, 0x1C, 0x30, 0x60, 0x7E, 0x00}, // '2'
    {0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00}, // '3'
    {0x0C, 0x1C, 0x3C, 0x6C, 0x7E, 0x0C, 0x0C, 0x00}, // '4'
    {0x7E, 0x60, 0x7C, 0x06, 0x06, 0x66, 0x3C, 0x00}, // '5'
    {0x3C, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x3C, 0x00}, // '6'
    {0x7E, 0x06, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00}, // '7'
    {0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x3C, 0x00}, // '8'
    {0x3C, 0x66, 0x66, 0x3E, 0x06, 0x0C, 0x38, 0x00}, // '9'
    {0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x00}, // ':'
    {0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x30}, // ';'
    {0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x00}, // '<'
    {0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00}, // '='
    {0x30, 0x18, 0x0C, 0x06, 0x0C, 0x18, 0x30, 0x00}, // '>'
    {0x3C, 0x66, 0x06, 0x1C, 0x18, 0x00, 0x18, 0x00}, // '?'
    // 0x40 '@' .. 0x5A 'Z'
    {0x3C, 0x66, 0x6E, 0x6A, 0x6E, 0x60, 0x3C, 0x00}, // '@'
    {0x18, 0x3C, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x00}, // 'A'
    {0x7C, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x7C, 0x00}, // 'B'
    {0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00}, // 'C'
    {0x78, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0x78, 0x00}, // 'D'
    {0x7E, 0x60, 0x60, 0x78, 0x60, 0x60, 0x7E, 0x00}, // 'E'
    {0x7E, 0x60, 0x60, 0x78, 0x60, 0x60, 0x60, 0x00}, // 'F'
    {0x3C, 0x66, 0x60, 0x6E, 0x66, 0x66, 0x3E, 0x00}, // 'G'
    {0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00}, // 'H'
    {0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00}, // 'I'
    {0x1E, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00}, // 'J'
    {0x66, 0x6C, 0x78, 0x70, 0x78, 0x6C, 0x66, 0x00}, // 'K'
    {0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00}, // 'L'
    {0xC6, 0xEE, 0xFE, 0xD6, 0xC6, 0xC6, 0xC6, 0x00}, // 'M'
    {0x66, 0x76, 0x7E, 0x7E, 0x6E, 0x66, 0x66, 0x00}, // 'N'
    {0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00}, // 'O'
    {0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00}, // 'P'
    {0x3C, 0x66, 0x66, 0x66, 0x6A, 0x6C, 0x36, 0x00}, // 'Q'
    {0x7C, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x00}, // 'R'
    {0x3C, 0x66, 0x60, 0x3C, 0x06, 0x66, 0x3C, 0x00}, // 'S'
    {0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00}, // 'T'
    {0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00}, // 'U'
    {0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00}, // 'V'
    {0xC6, 0xC6, 0xC6, 0xD6, 0xFE, 0xEE, 0xC6, 0x00}, // 'W'
    {0x66, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x66, 0x00}, // 'X'
    {0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x00}, // 'Y'
    {0x7E, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x7E, 0x00}, // 'Z'
    // 0x5B '[' .. 0x60 '`'
    {0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00}, // '['
    {0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x00}, // '\\'
    {0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00}, // ']'
    {0x18, 0x3C, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00}, // '^'
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00}, // '_'
    {0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00}, // '`'
    // 0x61 'a' .. 0x7A 'z'
    {0x00, 0x00, 0x3C, 0x06, 0x3E, 0x66, 0x3E, 0x00}, // 'a'
    {0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x00}, // 'b'
    {0x00, 0x00, 0x3C, 0x66, 0x60, 0x66, 0x3C, 0x00}, // 'c'
    {0x06, 0x06, 0x3E, 0x66, 0x66, 0x66, 0x3E, 0x00}, // 'd'
    {0x00, 0x00, 0x3C, 0x66, 0x7E, 0x60, 0x3C, 0x00}, // 'e'
    {0x1C, 0x30, 0x7C, 0x30, 0x30, 0x30, 0x30, 0x00}, // 'f'
    {0x00, 0x00, 0x3E, 0x66, 0x66, 0x3E, 0x06, 0x3C}, // 'g'
    {0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x00}, // 'h'
    {0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00}, // 'i'
    {0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0x0C, 0x6C, 0x38}, // 'j'
    {0x60, 0x60, 0x66, 0x6C, 0x78, 0x6C, 0x66, 0x00}, // 'k'
    {0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00}, // 'l'
    {0x00, 0x00, 0xEC, 0xFE, 0xD6, 0xC6, 0xC6, 0x00}, // 'm'
    {0x00, 0x00, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x00}, // 'n'
    {0x00, 0x00, 0x3C, 0x66, 0x66, 0x66, 0x3C, 0x00}, // 'o'
    {0x00, 0x00, 0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60}, // 'p'
    {0x00, 0x00, 0x3E, 0x66, 0x66, 0x3E, 0x06, 0x06}, // 'q'
    {0x00, 0x00, 0x7C, 0x66, 0x60, 0x60, 0x60, 0x00}, // 'r'
    {0x00, 0x00, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x00}, // 's'
    {0x30, 0x30, 0x7C, 0x30, 0x30, 0x36, 0x1C, 0x00}, // 't'
    {0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x3E, 0x00}, // 'u'
    {0x00, 0x00, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00}, // 'v'
    {0x00, 0x00, 0xC6, 0xC6, 0xD6, 0xFE, 0x6C, 0x00}, // 'w'
    {0x00, 0x00, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x00}, // 'x'
    {0x00, 0x00, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x3C}, // 'y'
    {0x00, 0x00, 0x7E, 0x0C, 0x18, 0x30, 0x7E, 0x00}, // 'z'
    // 0x7B '{' .. 0x7E '~'
    {0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00}, // '{'
    {0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00}, // '|'
    {0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00}, // '}'
    {0x76, 0xDC, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, // '~'
}};

constexpr std::array<LoadingStageInfo, 25> kLoadingStages = {{
    {"startup", "Starting up", 0.04F},
    {"loading_title_plugin", "Loading game code", 0.06F},
    {"preparing_shaders", "Preparing shaders", 0.07F},
    {"reading_game_files", "Reading the game files", 0.08F},
    {"manifest_loaded", "Loading the game image", 0.18F},
    {"process_image_mounted", "Initialising host services", 0.28F},
    {"host_create_context", "Initialising host services", 0.32F},
    {"host_base_services", "Loading host resources", 0.38F},
    {"host_resources", "Setting up controls", 0.44F},
    {"host_control_deck", "Initialising support services", 0.48F},
    {"host_support_services", "Starting the renderer", 0.52F},
    {"host_window", "Starting the renderer", 0.56F},
    {"host_gamepads", "Setting up controllers", 0.60F},
    {"host_audio", "Setting up audio", 0.63F},
    {"host_context_initialized", "Initialising display and menus", 0.66F},
    {"opengl_renderer_initialized", "Initialising display and menus", 0.70F},
    {"ui_runtime_initialized", "Setting up guest runtime", 0.73F},
    {"guest_callbacks_initialized", "Setting up audio", 0.76F},
    {"audio_runtime_initialized", "Starting the game", 0.78F},
    {"initial_savestate_loading", "Loading saved state", 0.82F},
    {"initial_guest_dispatch", "Starting the game", 0.80F},
    {"initial_guest_wait", "Waiting for the first frame", 0.88F},
    {"runtime_loop", "Preparing the renderer", 0.90F},
    {"runtime_running", "Preparing first frames", 0.95F},
    {"preparation_done", "Ready", 1.00F},
}};

inline uint32_t PackRgba8888(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255U) noexcept {
    return static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8U) |
           (static_cast<uint32_t>(b) << 16U) | (static_cast<uint32_t>(a) << 24U);
}

inline void BlendPixel(uint8_t* dst, uint8_t r, uint8_t g, uint8_t b, uint8_t alpha) noexcept {
    if (alpha == 0U) return;
    if (alpha == 255U) {
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        dst[3] = 255U;
        return;
    }
    const uint32_t a = alpha;
    const uint32_t inv = 255U - a;
    dst[0] = static_cast<uint8_t>((static_cast<uint32_t>(r) * a + static_cast<uint32_t>(dst[0]) * inv + 127U) / 255U);
    dst[1] = static_cast<uint8_t>((static_cast<uint32_t>(g) * a + static_cast<uint32_t>(dst[1]) * inv + 127U) / 255U);
    dst[2] = static_cast<uint8_t>((static_cast<uint32_t>(b) * a + static_cast<uint32_t>(dst[2]) * inv + 127U) / 255U);
    dst[3] = 255U;
}

void FillBackground(uint8_t* pixels, uint32_t width, uint32_t height, uint32_t strideBytes) noexcept {
    const uint32_t bg = PackRgba8888(kLoadingBgR8, kLoadingBgG8, kLoadingBgB8, 255U);
    for (uint32_t y = 0U; y < height; ++y) {
        auto* row = reinterpret_cast<uint32_t*>(pixels + static_cast<size_t>(y) * strideBytes);
        std::fill_n(row, width, bg);
    }
}

void FillRoundedRect(uint8_t* pixels, uint32_t width, uint32_t height, uint32_t strideBytes,
                     float x0, float y0, float x1, float y1, float radius,
                     uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    if (x1 <= x0 || y1 <= y0 || a == 0U) return;
    const float halfW = (x1 - x0) * 0.5F;
    const float halfH = (y1 - y0) * 0.5F;
    const float rad = std::clamp(radius, 0.0F, std::min(halfW, halfH));
    const float cx = (x0 + x1) * 0.5F;
    const float cy = (y0 + y1) * 0.5F;
    const float innerW = halfW - rad;
    const float innerH = halfH - rad;

    const int minX = std::max(0, static_cast<int>(std::floor(x0 - 1.0F)));
    const int maxX = std::min(static_cast<int>(width) - 1, static_cast<int>(std::ceil(x1 + 1.0F)));
    const int minY = std::max(0, static_cast<int>(std::floor(y0 - 1.0F)));
    const int maxY = std::min(static_cast<int>(height) - 1, static_cast<int>(std::ceil(y1 + 1.0F)));

    for (int y = minY; y <= maxY; ++y) {
        uint8_t* row = pixels + static_cast<size_t>(y) * strideBytes;
        const float py = static_cast<float>(y) + 0.5F;
        const float qy = std::fabs(py - cy) - innerH;
        const float dy = std::max(0.0F, qy);
        for (int x = minX; x <= maxX; ++x) {
            const float px = static_cast<float>(x) + 0.5F;
            const float qx = std::fabs(px - cx) - innerW;
            const float dx = std::max(0.0F, qx);
            const float dist = std::sqrt(dx * dx + dy * dy) + std::min(std::max(qx, qy), 0.0F) - rad;
            const float cov = std::clamp(0.5F - dist, 0.0F, 1.0F);
            if (cov <= 0.0F) continue;
            const auto effAlpha = static_cast<uint8_t>(std::lround(cov * static_cast<float>(a)));
            BlendPixel(row + static_cast<size_t>(x) * 4U, r, g, b, effAlpha);
        }
    }
}

void DrawCircle(uint8_t* pixels, uint32_t width, uint32_t height, uint32_t strideBytes,
                float cx, float cy, float radius,
                uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    if (radius <= 0.0F || a == 0U) return;
    const int minX = std::max(0, static_cast<int>(std::floor(cx - radius - 1.0F)));
    const int maxX = std::min(static_cast<int>(width) - 1, static_cast<int>(std::ceil(cx + radius + 1.0F)));
    const int minY = std::max(0, static_cast<int>(std::floor(cy - radius - 1.0F)));
    const int maxY = std::min(static_cast<int>(height) - 1, static_cast<int>(std::ceil(cy + radius + 1.0F)));

    for (int y = minY; y <= maxY; ++y) {
        uint8_t* row = pixels + static_cast<size_t>(y) * strideBytes;
        const float dy = static_cast<float>(y) + 0.5F - cy;
        for (int x = minX; x <= maxX; ++x) {
            const float dx = static_cast<float>(x) + 0.5F - cx;
            const float dist = std::sqrt(dx * dx + dy * dy) - radius;
            const float cov = std::clamp(0.5F - dist, 0.0F, 1.0F);
            if (cov <= 0.0F) continue;
            const auto effAlpha = static_cast<uint8_t>(std::lround(cov * static_cast<float>(a)));
            BlendPixel(row + static_cast<size_t>(x) * 4U, r, g, b, effAlpha);
        }
    }
}

void DrawBitmapTextCentered(uint8_t* pixels, uint32_t width, uint32_t height, uint32_t strideBytes,
                            std::string_view text, float centerX, float topY, int pixelScale,
                            uint8_t r, uint8_t g, uint8_t b) noexcept {
    if (text.empty() || pixelScale <= 0) return;
    const int advance = 9 * pixelScale;
    const int totalWidth = static_cast<int>(text.size()) * advance - pixelScale;
    int cursorX = static_cast<int>(std::lround(centerX - static_cast<float>(totalWidth) * 0.5F));
    const int originY = static_cast<int>(std::lround(topY));

    for (char ch : text) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        const size_t idx = (uch >= 0x20U && uch <= 0x7EU) ? static_cast<size_t>(uch - 0x20U) : 0U;
        const auto& glyph = kFont8x8[idx];
        for (int gy = 0; gy < 8; ++gy) {
            const uint8_t bits = glyph[static_cast<size_t>(gy)];
            if (bits == 0U) continue;
            for (int gx = 0; gx < 8; ++gx) {
                if ((bits & static_cast<uint8_t>(0x80U >> gx)) == 0U) continue;
                const int px0 = cursorX + gx * pixelScale;
                const int py0 = originY + gy * pixelScale;
                for (int sy = 0; sy < pixelScale; ++sy) {
                    const int py = py0 + sy;
                    if (py < 0 || py >= static_cast<int>(height)) continue;
                    uint8_t* row = pixels + static_cast<size_t>(py) * strideBytes;
                    for (int sx = 0; sx < pixelScale; ++sx) {
                        const int px = px0 + sx;
                        if (px < 0 || px >= static_cast<int>(width)) continue;
                        BlendPixel(row + static_cast<size_t>(px) * 4U, r, g, b, 255U);
                    }
                }
            }
        }
        cursorX += advance;
    }
}

struct CachedGlyph {
    int Width = 0;
    int Height = 0;
    int OffsetX = 0;
    int OffsetY = 0;
    float Advance = 0.0F;
    std::vector<uint8_t> Alpha;
};

struct CachedFontSize {
    int PixelHeight = 0;
    float Scale = 0.0F;
    float Ascent = 0.0F;
    float Descent = 0.0F;
    std::array<CachedGlyph, 95> Ascii{};
    std::unordered_map<int, CachedGlyph> Extra;
};

int DecodeUtf8Next(std::string_view text, size_t& pos) noexcept {
    if (pos >= text.size()) return 0;
    const unsigned char b0 = static_cast<unsigned char>(text[pos++]);
    if (b0 < 0x80U) return static_cast<int>(b0);
    if ((b0 & 0xE0U) == 0xC0U && pos < text.size()) {
        const unsigned char b1 = static_cast<unsigned char>(text[pos++]);
        return ((static_cast<int>(b0 & 0x1FU)) << 6) | static_cast<int>(b1 & 0x3FU);
    }
    if ((b0 & 0xF0U) == 0xE0U && pos + 1U < text.size()) {
        const unsigned char b1 = static_cast<unsigned char>(text[pos++]);
        const unsigned char b2 = static_cast<unsigned char>(text[pos++]);
        return ((static_cast<int>(b0 & 0x0FU)) << 12) |
               ((static_cast<int>(b1 & 0x3FU)) << 6) |
               static_cast<int>(b2 & 0x3FU);
    }
    if ((b0 & 0xF8U) == 0xF0U && pos + 2U < text.size()) {
        const unsigned char b1 = static_cast<unsigned char>(text[pos++]);
        const unsigned char b2 = static_cast<unsigned char>(text[pos++]);
        const unsigned char b3 = static_cast<unsigned char>(text[pos++]);
        return ((static_cast<int>(b0 & 0x07U)) << 18) |
               ((static_cast<int>(b1 & 0x3FU)) << 12) |
               ((static_cast<int>(b2 & 0x3FU)) << 6) |
               static_cast<int>(b3 & 0x3FU);
    }
    return ' ';
}

#if defined(__SWITCH__)
std::string DetectEarlySwitchUiLanguage() {
    const auto& titleId = StarboardCtr::GetTitleIdentity();
    if (std::FILE* f = std::fopen(titleId.SwitchConfigPath("language").c_str(), "rb")) {
        char buf[16]{};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1U, f);
        std::fclose(f);
        std::string code(buf, n);
        while (!code.empty() && (code.back() == '\r' || code.back() == '\n' || code.back() == ' ' || code.back() == '\t')) {
            code.pop_back();
        }
        if (!code.empty() && code != "auto") {
            return code;
        }
    }
    if (R_SUCCEEDED(setInitialize())) {
        u64 langCode = 0;
        const Result getRc = setGetSystemLanguage(&langCode);
        if (R_SUCCEEDED(getRc)) {
            char buf[9]{};
            for (size_t i = 0U; i < 8U; ++i) {
                buf[i] = static_cast<char>((langCode >> (i * 8U)) & 0xFFU);
                if (buf[i] == '\0') break;
            }
            const std::string_view sv(buf);
            if (sv == "ja") { setExit(); return "ja"; }
            if (sv == "de" || sv.rfind("de-", 0U) == 0U) { setExit(); return "de"; }
            if (sv == "fr" || sv.rfind("fr-", 0U) == 0U) { setExit(); return "fr"; }
            if (sv == "es" || sv.rfind("es-", 0U) == 0U) { setExit(); return "es"; }
            if (sv == "it" || sv.rfind("it-", 0U) == 0U) { setExit(); return "it"; }
            if (sv == "nl" || sv.rfind("nl-", 0U) == 0U) { setExit(); return "nl"; }
            if (sv == "pt" || sv.rfind("pt-", 0U) == 0U) { setExit(); return "pt"; }
            if (sv == "ru" || sv.rfind("ru-", 0U) == 0U) { setExit(); return "ru"; }
            if (sv == "ko" || sv.rfind("ko-", 0U) == 0U) { setExit(); return "ko"; }
            if (sv == "zh-CN" || sv == "zh-Hans") { setExit(); return "zh-Hans"; }
            if (sv == "zh-TW" || sv == "zh-Hant" || sv == "zh-HK") { setExit(); return "zh-Hant"; }
            if (sv == "en" || sv.rfind("en-", 0U) == 0U) { setExit(); return "en"; }
        }
        SetLanguage sysLang = SetLanguage_ENUS;
        const bool ok = R_SUCCEEDED(getRc) &&
                        R_SUCCEEDED(setMakeLanguage(langCode, &sysLang));
        setExit();
        if (ok) {
            switch (sysLang) {
            case SetLanguage_JA: return "ja";
            case SetLanguage_DE: return "de";
            case SetLanguage_FR:
            case SetLanguage_FRCA: return "fr";
            case SetLanguage_ES:
            case SetLanguage_ES419: return "es";
            case SetLanguage_IT: return "it";
            case SetLanguage_NL: return "nl";
            case SetLanguage_PT:
            case SetLanguage_PTBR: return "pt";
            case SetLanguage_RU: return "ru";
            case SetLanguage_KO: return "ko";
            case SetLanguage_ZHCN:
            case SetLanguage_ZHHANS: return "zh-Hans";
            case SetLanguage_ZHTW:
            case SetLanguage_ZHHANT: return "zh-Hant";
            default: break;
            }
        }
    }
    return "en";
}
#endif

} // namespace

struct LoadingScreenSoftwareRenderer::Impl {
    std::vector<uint8_t> TtfData;
    stbtt_fontinfo FontInfo{};
    bool HasTtf = false;
    std::vector<uint8_t> FallbackTtfData;
    stbtt_fontinfo FallbackFontInfo{};
    bool HasFallbackTtf = false;
    std::vector<uint8_t> SecondaryFallbackTtfData;
    stbtt_fontinfo SecondaryFallbackFontInfo{};
    bool HasSecondaryFallbackTtf = false;
    std::string UiLang = "en";
    std::unordered_map<int, CachedFontSize> SizeCache;
    uint64_t FontGeneration = 0U;
    struct BufferCacheEntry {
        const uint8_t* Pixels = nullptr;
        uint64_t StaticKey = 0U;
        bool Valid = false;
    };
    std::array<BufferCacheEntry, 4> BufferCache{};
    size_t NextCacheEvict = 0U;

    void ClearBufferCache() noexcept {
        for (auto& entry : BufferCache) {
            entry = {};
        }
        NextCacheEvict = 0U;
    }

    static bool ValidateLoadedFontForSlot(const stbtt_fontinfo& info, BodyFontSlot slot) noexcept {
        if (info.numGlyphs <= 1) {
            return false;
        }
        const auto probes = ScriptProbeCodepoints(slot);
        if (probes.empty()) {
            return true;
        }
        for (const uint32_t cp : probes) {
            if (stbtt_FindGlyphIndex(&info, static_cast<int>(cp)) != 0) {
                return true;
            }
        }
        return false;
    }

    bool LoadFallbackSlot(const uint8_t* raw, size_t size,
                          std::vector<uint8_t>& dstData, stbtt_fontinfo& dstInfo,
                          bool& dstReady, BodyFontSlot slot) {
        if (raw == nullptr || size < 12U) {
            return false;
        }
        std::vector<uint8_t> copy(raw, raw + size);
        const int offset = stbtt_GetFontOffsetForIndex(copy.data(), 0);
        if (offset < 0) {
            return false;
        }
        stbtt_fontinfo probe{};
        if (!stbtt_InitFont(&probe, copy.data(), offset) ||
            !ValidateLoadedFontForSlot(probe, slot)) {
            return false;
        }
        dstData = std::move(copy);
        if (!stbtt_InitFont(&dstInfo, dstData.data(), offset)) {
            dstData.clear();
            dstReady = false;
            return false;
        }
        dstReady = true;
        SizeCache.clear();
        ++FontGeneration;
        ClearBufferCache();
        return true;
    }

    CachedGlyph BakeGlyphFrom(const stbtt_fontinfo& info, int cp, float scale) const {
        CachedGlyph glyph;
        int adv = 0, lsb = 0;
        stbtt_GetCodepointHMetrics(&info, cp, &adv, &lsb);
        glyph.Advance = static_cast<float>(adv) * scale;
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        stbtt_GetCodepointBitmapBox(&info, cp, scale, scale, &x0, &y0, &x1, &y1);
        glyph.OffsetX = x0;
        glyph.OffsetY = y0;
        glyph.Width = std::max(0, x1 - x0);
        glyph.Height = std::max(0, y1 - y0);
        if (glyph.Width > 0 && glyph.Height > 0) {
            glyph.Alpha.assign(static_cast<size_t>(glyph.Width) * static_cast<size_t>(glyph.Height), 0U);
            stbtt_MakeCodepointBitmap(&info, glyph.Alpha.data(), glyph.Width, glyph.Height,
                                      glyph.Width, scale, scale, cp);
        }
        return glyph;
    }

    CachedGlyph BakeGlyph(int cp, float scale) const {
        return BakeGlyphFrom(FontInfo, cp, scale);
    }

    CachedFontSize* GetOrBuildSize(int pixelHeight) {
        if (!HasTtf || pixelHeight <= 0) return nullptr;
        if (const auto it = SizeCache.find(pixelHeight); it != SizeCache.end()) {
            return &it->second;
        }
        CachedFontSize baked;
        baked.PixelHeight = pixelHeight;
        baked.Scale = stbtt_ScaleForPixelHeight(&FontInfo, static_cast<float>(pixelHeight));
        int ascent = 0, descent = 0, lineGap = 0;
        stbtt_GetFontVMetrics(&FontInfo, &ascent, &descent, &lineGap);
        baked.Ascent = static_cast<float>(ascent) * baked.Scale;
        baked.Descent = static_cast<float>(descent) * baked.Scale;

        for (int cp = 0x20; cp <= 0x7E; ++cp) {
            baked.Ascii[static_cast<size_t>(cp - 0x20)] = BakeGlyph(cp, baked.Scale);
        }
        auto [inserted, _] = SizeCache.emplace(pixelHeight, std::move(baked));
        return &inserted->second;
    }

    const CachedGlyph& GetGlyph(CachedFontSize& font, int cp) {
        if (cp >= 0x20 && cp <= 0x7E) {
            return font.Ascii[static_cast<size_t>(cp - 0x20)];
        }
        if (const auto it = font.Extra.find(cp); it != font.Extra.end()) {
            return it->second;
        }
        const auto tryFont = [&](const stbtt_fontinfo& info, bool ready, bool isPrimary)
            -> const CachedGlyph* {
            if (!ready || stbtt_FindGlyphIndex(&info, cp) == 0) {
                return nullptr;
            }
            const float scale = isPrimary
                                    ? font.Scale
                                    : stbtt_ScaleForPixelHeight(
                                          &info, static_cast<float>(font.PixelHeight));
            auto [inserted, _] = font.Extra.emplace(cp, BakeGlyphFrom(info, cp, scale));
            return &inserted->second;
        };
        // For Chinese/Korean UI, query the native regional CJK font before
        // FontStandard so shared ideographs render with authentic regional forms.
        if (cp >= 0x80 && ResolveLoadingScreenPreferCjkFirst(UiLang)) {
            if (const CachedGlyph* g = tryFont(FallbackFontInfo, HasFallbackTtf, false)) {
                return *g;
            }
            if (const CachedGlyph* g = tryFont(SecondaryFallbackFontInfo, HasSecondaryFallbackTtf, false)) {
                return *g;
            }
            if (const CachedGlyph* g = tryFont(FontInfo, HasTtf, true)) {
                return *g;
            }
        } else {
            if (const CachedGlyph* g = tryFont(FontInfo, HasTtf, true)) {
                return *g;
            }
            if (const CachedGlyph* g = tryFont(FallbackFontInfo, HasFallbackTtf, false)) {
                return *g;
            }
            if (const CachedGlyph* g = tryFont(SecondaryFallbackFontInfo, HasSecondaryFallbackTtf, false)) {
                return *g;
            }
        }
        auto [inserted, _] = font.Extra.emplace(cp, BakeGlyph(' ', font.Scale));
        return inserted->second;
    }

    bool DrawTtfTextCentered(uint8_t* pixels, uint32_t width, uint32_t height, uint32_t strideBytes,
                             std::string_view text, float centerX, float topY, int pixelHeight,
                             uint8_t r, uint8_t g, uint8_t b) {
        if (text.empty()) return true;
        CachedFontSize* font = GetOrBuildSize(pixelHeight);
        if (font == nullptr) return false;

        std::vector<int> codepoints;
        codepoints.reserve(text.size());
        size_t pos = 0U;
        while (pos < text.size()) {
            const int cp = DecodeUtf8Next(text, pos);
            codepoints.push_back(cp >= 0x20 ? cp : ' ');
        }

        float totalWidth = 0.0F;
        int prevCp = 0;
        for (const int cp : codepoints) {
            if (prevCp != 0) {
                totalWidth += static_cast<float>(stbtt_GetCodepointKernAdvance(&FontInfo, prevCp, cp)) * font->Scale;
            }
            totalWidth += GetGlyph(*font, cp).Advance;
            prevCp = cp;
        }

        float cursorX = centerX - totalWidth * 0.5F;
        const float baselineY = topY + font->Ascent;
        prevCp = 0;
        for (const int cp : codepoints) {
            if (prevCp != 0) {
                cursorX += static_cast<float>(stbtt_GetCodepointKernAdvance(&FontInfo, prevCp, cp)) * font->Scale;
            }
            const CachedGlyph& glyph = GetGlyph(*font, cp);
            const int gx0 = static_cast<int>(std::lround(cursorX)) + glyph.OffsetX;
            const int gy0 = static_cast<int>(std::lround(baselineY)) + glyph.OffsetY;
            for (int gy = 0; gy < glyph.Height; ++gy) {
                const int py = gy0 + gy;
                if (py < 0 || py >= static_cast<int>(height)) continue;
                uint8_t* row = pixels + static_cast<size_t>(py) * strideBytes;
                const uint8_t* srcRow = glyph.Alpha.data() + static_cast<size_t>(gy) * static_cast<size_t>(glyph.Width);
                for (int gx = 0; gx < glyph.Width; ++gx) {
                    const uint8_t cov = srcRow[gx];
                    if (cov == 0U) continue;
                    const int px = gx0 + gx;
                    if (px < 0 || px >= static_cast<int>(width)) continue;
                    BlendPixel(row + static_cast<size_t>(px) * 4U, r, g, b, cov);
                }
            }
            cursorX += glyph.Advance;
            prevCp = cp;
        }
        return true;
    }
};

LoadingStageInfo DescribeLoadingStage(std::string_view stageKey) noexcept {
    for (const auto& stage : kLoadingStages) {
        if (stageKey == stage.Key) {
            return stage;
        }
    }
    return {"unknown", "Loading", 0.04F};
}

LoadingSpinnerBounds ComputeLoadingSpinnerBounds(uint32_t width, uint32_t height) noexcept {
    LoadingSpinnerBounds bounds{};
    if (width == 0U || height == 0U) {
        return bounds;
    }
    const float scale = std::max(1.0F, static_cast<float>(height) / 720.0F);
    const float centerX = static_cast<float>(width) - 56.0F * scale;
    const float centerY = static_cast<float>(height) - 56.0F * scale;
    const float ringRadius = 18.0F * scale;
    const float maxDotRadius = 3.4F * scale * (0.84F + 0.34F);
    const float pad = ringRadius + maxDotRadius + 2.0F;
    const int minX = std::clamp(static_cast<int>(std::floor(centerX - pad)), 0, static_cast<int>(width));
    const int maxX = std::clamp(static_cast<int>(std::ceil(centerX + pad)), 0, static_cast<int>(width));
    const int minY = std::clamp(static_cast<int>(std::floor(centerY - pad)), 0, static_cast<int>(height));
    const int maxY = std::clamp(static_cast<int>(std::ceil(centerY + pad)), 0, static_cast<int>(height));
    bounds.MinX = static_cast<uint32_t>(minX);
    bounds.MinY = static_cast<uint32_t>(minY);
    bounds.MaxX = static_cast<uint32_t>(std::max(minX, maxX));
    bounds.MaxY = static_cast<uint32_t>(std::max(minY, maxY));
    return bounds;
}

void ComputeLoadingSpinnerDots(uint32_t width, uint32_t height, double elapsedSeconds,
                               LoadingSpinnerDot outDots[kLoadingSpinnerDotCount]) noexcept {
    const float scale = std::max(1.0F, static_cast<float>(height) / 720.0F);
    const float centerX = static_cast<float>(width) - 56.0F * scale;
    const float centerY = static_cast<float>(height) - 56.0F * scale;
    const float ringRadius = 18.0F * scale;
    const float baseDotRadius = 3.4F * scale;

    double wrapped = std::fmod(elapsedSeconds, 1.0);
    if (wrapped < 0.0) wrapped += 1.0;
    const float headPos = static_cast<float>(wrapped) * static_cast<float>(kLoadingSpinnerDotCount);

    for (uint32_t i = 0U; i < kLoadingSpinnerDotCount; ++i) {
        const double angle = (static_cast<double>(i) / static_cast<double>(kLoadingSpinnerDotCount)) * (2.0 * kPi) -
                             (kPi * 0.5);
        float behind = headPos - static_cast<float>(i);
        while (behind < 0.0F) behind += static_cast<float>(kLoadingSpinnerDotCount);
        while (behind >= static_cast<float>(kLoadingSpinnerDotCount)) {
            behind -= static_cast<float>(kLoadingSpinnerDotCount);
        }
        // Leading dot (behind ~ 0) is brightest and slightly larger; trailing dots fade smoothly.
        const float tailT = behind / static_cast<float>(kLoadingSpinnerDotCount);
        const float intensity = std::pow(1.0F - tailT, 1.7F);
        const float alphaF = 0.18F + 0.82F * intensity;
        const float radiusScale = 0.84F + 0.34F * intensity;

        // Blend from subtle cool grey at tail to accent blue-white at the head.
        const float rF = 160.0F + (114.0F - 160.0F) * (1.0F - intensity) + 46.0F * intensity;
        const float gF = 178.0F + (212.0F - 178.0F) * intensity;
        const float bF = 205.0F + (255.0F - 205.0F) * intensity;

        outDots[i].CenterX = centerX + static_cast<float>(std::cos(angle)) * ringRadius;
        outDots[i].CenterY = centerY + static_cast<float>(std::sin(angle)) * ringRadius;
        outDots[i].Radius = baseDotRadius * radiusScale;
        outDots[i].R = static_cast<uint8_t>(std::clamp(std::lround(rF), 0L, 255L));
        outDots[i].G = static_cast<uint8_t>(std::clamp(std::lround(gF), 0L, 255L));
        outDots[i].B = static_cast<uint8_t>(std::clamp(std::lround(bF), 0L, 255L));
        outDots[i].A = static_cast<uint8_t>(std::clamp(std::lround(alphaF * 255.0F), 0L, 255L));
    }
}

LoadingScreenSoftwareRenderer::LoadingScreenSoftwareRenderer()
    : mImpl(new Impl()) {}

LoadingScreenSoftwareRenderer::~LoadingScreenSoftwareRenderer() {
    delete mImpl;
    mImpl = nullptr;
}

bool LoadingScreenSoftwareRenderer::LoadTtfFromMemory(std::vector<uint8_t> ttfBytes,
                                                      std::string sourceLabel) {
    if (ttfBytes.size() < 12U) {
        return false;
    }
    stbtt_fontinfo info{};
    const int offset = stbtt_GetFontOffsetForIndex(ttfBytes.data(), 0);
    if (offset < 0 || !stbtt_InitFont(&info, ttfBytes.data(), offset)) {
        return false;
    }
    mImpl->TtfData = std::move(ttfBytes);
    mImpl->FontInfo = info;
    // Re-point stbtt_fontinfo::data to the moved vector buffer.
    stbtt_InitFont(&mImpl->FontInfo, mImpl->TtfData.data(), offset);
    mImpl->HasTtf = true;
    mImpl->SizeCache.clear();
    ++mImpl->FontGeneration;
    mImpl->ClearBufferCache();
    mFontSource = std::move(sourceLabel);
    return true;
}

bool LoadingScreenSoftwareRenderer::LoadTtfFromFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                               std::istreambuf_iterator<char>());
    if (bytes.empty()) return false;
    return LoadTtfFromMemory(std::move(bytes), path);
}

void LoadingScreenSoftwareRenderer::LoadPlatformFont() {
#if defined(__SWITCH__)
    // Mirror sm3dl_native_settings_menu_runtime.cpp: config/menu_system_font
    // starting with '0' skips pl:u (needed on Ryujinx without console firmware).
    bool systemFontWanted = true;
    const auto& titleId = StarboardCtr::GetTitleIdentity();
    if (SwitchBootConfigFilePresent("menu_system_font")) {
        if (std::FILE* file = std::fopen(titleId.SwitchConfigPath("menu_system_font").c_str(), "rb")) {
            systemFontWanted = std::fgetc(file) != '0';
            std::fclose(file);
        }
    }
    const std::string earlyLang = DetectEarlySwitchUiLanguage();
    // Prefer an explicit user/emulator TTF on the SD card before pl:u so
    // custom fonts work and firmware-less emulators never fault on FontStandard.
    if (systemFontWanted && SwitchBootConfigFilePresent("menu_font.ttf")) {
        LoadTtfFromFile(titleId.SwitchConfigPath("menu_font.ttf"));
    }
    const bool haveCustomMenuFont = mImpl->HasTtf;
    const auto customCoversSlot = [&](BodyFontSlot slot) noexcept {
        return haveCustomMenuFont && Impl::ValidateLoadedFontForSlot(mImpl->FontInfo, slot);
    };
    const bool needCjkFallback =
        (earlyLang == "ja" && !customCoversSlot(BodyFontSlot::SystemStandard)) ||
        (earlyLang == "ko" && !customCoversSlot(BodyFontSlot::Korean)) ||
        (earlyLang == "zh-Hans" && !customCoversSlot(BodyFontSlot::ZhHans)) ||
        (earlyLang == "zh-Hant" && !customCoversSlot(BodyFontSlot::ZhHant));
    if (systemFontWanted && (!haveCustomMenuFont || needCjkFallback)) {
        std::lock_guard<std::mutex> plLock(SwitchSharedFontServiceMutex());
        if (R_SUCCEEDED(plInitialize(PlServiceType_User))) {
            if (!haveCustomMenuFont) {
                PlFontData font{};
                if (R_SUCCEEDED(plGetSharedFontByType(&font, PlSharedFontType_Standard)) &&
                    font.address != nullptr && font.size != 0U) {
                    const auto* raw = static_cast<const uint8_t*>(font.address);
                    std::vector<uint8_t> copy(raw, raw + font.size);
                    LoadTtfFromMemory(std::move(copy), "system");
                }
            }
            const auto fetchFallback = [&](PlSharedFontType type, BodyFontSlot slot,
                                           bool secondary) -> bool {
                PlFontData cjkFont{};
                if (!R_SUCCEEDED(plGetSharedFontByType(&cjkFont, type)) ||
                    cjkFont.address == nullptr || cjkFont.size < 12U) {
                    return false;
                }
                const auto* raw = static_cast<const uint8_t*>(cjkFont.address);
                return secondary
                           ? mImpl->LoadFallbackSlot(raw, cjkFont.size,
                                                     mImpl->SecondaryFallbackTtfData,
                                                     mImpl->SecondaryFallbackFontInfo,
                                                     mImpl->HasSecondaryFallbackTtf, slot)
                           : mImpl->LoadFallbackSlot(raw, cjkFont.size,
                                                     mImpl->FallbackTtfData,
                                                     mImpl->FallbackFontInfo,
                                                     mImpl->HasFallbackTtf, slot);
            };
            if (earlyLang == "ja" && haveCustomMenuFont) {
                (void)fetchFallback(PlSharedFontType_Standard, BodyFontSlot::SystemStandard, false);
            } else if (earlyLang == "ko") {
                (void)fetchFallback(PlSharedFontType_KO, BodyFontSlot::Korean, false);
            } else if (earlyLang == "zh-Hans") {
                (void)fetchFallback(PlSharedFontType_ChineseSimplified, BodyFontSlot::ZhHans, false);
                (void)fetchFallback(PlSharedFontType_ExtChineseSimplified, BodyFontSlot::ZhHansExt, true);
            } else if (earlyLang == "zh-Hant") {
                if (!fetchFallback(PlSharedFontType_ChineseTraditional, BodyFontSlot::ZhHant, false)) {
                    (void)fetchFallback(PlSharedFontType_ChineseSimplified, BodyFontSlot::ZhHans, false);
                }
                (void)fetchFallback(PlSharedFontType_ExtChineseSimplified, BodyFontSlot::ZhHansExt, true);
            }
            plExit();
        }
    }
    if (mImpl->HasTtf) {
        mImpl->UiLang = earlyLang;
        ++mImpl->FontGeneration;
        mImpl->ClearBufferCache();
    }
#endif
}

bool LoadingScreenSoftwareRenderer::UsingTtfFont() const noexcept {
    return mImpl != nullptr && mImpl->HasTtf;
}

void LoadingScreenSoftwareRenderer::ReleaseFontResources() noexcept {
    if (mImpl == nullptr) {
        return;
    }
    std::vector<uint8_t>().swap(mImpl->TtfData);
    std::vector<uint8_t>().swap(mImpl->FallbackTtfData);
    std::vector<uint8_t>().swap(mImpl->SecondaryFallbackTtfData);
    mImpl->SizeCache.clear();
    mImpl->HasTtf = false;
    mImpl->HasFallbackTtf = false;
    mImpl->HasSecondaryFallbackTtf = false;
    ++mImpl->FontGeneration;
    mImpl->ClearBufferCache();
}

void LoadingScreenSoftwareRenderer::InvalidateIncrementalCache() noexcept {
    if (mImpl != nullptr) {
        mImpl->ClearBufferCache();
    }
}

bool LoadingScreenSoftwareRenderer::RenderRgba8888Incremental(uint8_t* pixels, uint32_t width,
                                                              uint32_t height,
                                                              uint32_t strideBytes,
                                                              const LoadingScreenSnapshot& snapshot) {
    if (pixels == nullptr || width == 0U || height == 0U || strideBytes < width * 4U) {
        return false;
    }
    if (mImpl == nullptr || width < 320U || height < 180U) {
        RenderRgba8888(pixels, width, height, strideBytes, snapshot);
        return false;
    }

    uint64_t staticKey = 14695981039346656037ULL;
    const auto mix = [&staticKey](uint64_t v) noexcept {
        staticKey ^= v;
        staticKey *= 1099511628211ULL;
    };
    const auto mixStr = [&mix](std::string_view sv) noexcept {
        mix(sv.size());
        for (char c : sv) {
            mix(static_cast<uint8_t>(c));
        }
    };
    mix(width);
    mix(height);
    mix(strideBytes);
    mix(mImpl->FontGeneration);
    mixStr(mImpl->UiLang);
    mixStr(snapshot.Label.empty() ? std::string_view("Starting up")
                                  : std::string_view(snapshot.Label));
    mixStr(snapshot.Detail);
    uint32_t fracBits = 0U;
    const float clampedFrac = std::clamp(snapshot.Fraction, 0.0F, 1.0F);
    std::memcpy(&fracBits, &clampedFrac, sizeof(fracBits));
    mix(fracBits);

    for (const auto& entry : mImpl->BufferCache) {
        if (entry.Valid && entry.Pixels == pixels && entry.StaticKey == staticKey) {
            const LoadingSpinnerBounds bounds = ComputeLoadingSpinnerBounds(width, height);
            const uint32_t bg = PackRgba8888(kLoadingBgR8, kLoadingBgG8, kLoadingBgB8, 255U);
            const uint32_t spanW = bounds.MaxX - bounds.MinX;
            for (uint32_t y = bounds.MinY; y < bounds.MaxY; ++y) {
                auto* row = reinterpret_cast<uint32_t*>(
                    pixels + static_cast<size_t>(y) * strideBytes + static_cast<size_t>(bounds.MinX) * 4U);
                std::fill_n(row, spanW, bg);
            }
            LoadingSpinnerDot dots[kLoadingSpinnerDotCount];
            ComputeLoadingSpinnerDots(width, height, snapshot.ElapsedSeconds, dots);
            for (uint32_t i = 0U; i < kLoadingSpinnerDotCount; ++i) {
                DrawCircle(pixels, width, height, strideBytes, dots[i].CenterX, dots[i].CenterY,
                           dots[i].Radius, dots[i].R, dots[i].G, dots[i].B, dots[i].A);
            }
            return true;
        }
    }

    RenderRgba8888(pixels, width, height, strideBytes, snapshot);
    for (auto& entry : mImpl->BufferCache) {
        if (entry.Valid && entry.Pixels == pixels) {
            entry.StaticKey = staticKey;
            return false;
        }
    }
    for (auto& entry : mImpl->BufferCache) {
        if (!entry.Valid) {
            entry = {pixels, staticKey, true};
            return false;
        }
    }
    const size_t evictIdx = mImpl->NextCacheEvict % mImpl->BufferCache.size();
    mImpl->NextCacheEvict = (evictIdx + 1U) % mImpl->BufferCache.size();
    mImpl->BufferCache[evictIdx] = {pixels, staticKey, true};
    return false;
}

void LoadingScreenSoftwareRenderer::RenderRgba8888(uint8_t* pixels, uint32_t width, uint32_t height,
                                                   uint32_t strideBytes,
                                                   const LoadingScreenSnapshot& snapshot) {
    if (pixels == nullptr || width == 0U || height == 0U || strideBytes < width * 4U) {
        return;
    }

    FillBackground(pixels, width, height, strideBytes);

    const float scale = std::max(1.0F, static_cast<float>(height) / 720.0F);
    const float centerX = static_cast<float>(width) * 0.5F;
    const float centerY = static_cast<float>(height) * 0.5F;

    const std::string_view rawLabel = snapshot.Label.empty() ? std::string_view("Starting up")
                                                             : std::string_view(snapshot.Label);
    const std::string_view rawDetail = snapshot.Detail;
    const std::string translatedLabel = (mImpl->HasTtf && !mImpl->UiLang.empty() && mImpl->UiLang != "en")
                                            ? std::string(TranslateUiView(rawLabel, mImpl->UiLang))
                                            : std::string(rawLabel);
    const std::string translatedDetail = (mImpl->HasTtf && !mImpl->UiLang.empty() && mImpl->UiLang != "en" && !rawDetail.empty())
                                             ? TranslateUiDynamic(rawDetail, mImpl->UiLang)
                                             : std::string(rawDetail);
    const std::string_view label = translatedLabel;
    const std::string_view detail = translatedDetail;

    const int titlePx = static_cast<int>(std::lround(32.0F * scale));
    const int detailPx = static_cast<int>(std::lround(20.0F * scale));
    const float titleTopY = centerY - 56.0F * scale;
    const float detailTopY = centerY - 14.0F * scale;

    // Subtle Starboard tricolor horizon accent above the stage title
    // (Port Red / Sail White / Starboard Cyan, matching sm3dl-switch-setup).
    const float accentW = 96.0F * scale;
    const float accentH = 4.0F * scale;
    const float accentY0 = titleTopY - 22.0F * scale;
    const float accentY1 = accentY0 + accentH;
    const float accentX0 = centerX - accentW * 0.5F;
    const float segW = accentW / 3.0F;
    FillRoundedRect(pixels, width, height, strideBytes, accentX0, accentY0, accentX0 + segW,
                    accentY1, accentH * 0.5F, 255U, 59U, 78U, 245U);
    FillRoundedRect(pixels, width, height, strideBytes, accentX0 + segW - 1.0F, accentY0,
                    accentX0 + segW * 2.0F + 1.0F, accentY1, 0.0F, 248U, 250U, 252U, 255U);
    FillRoundedRect(pixels, width, height, strideBytes, accentX0 + segW * 2.0F, accentY0,
                    accentX0 + accentW, accentY1, accentH * 0.5F, 0U, 195U, 227U, 245U);

    if (mImpl->HasTtf) {
        mImpl->DrawTtfTextCentered(pixels, width, height, strideBytes, label, centerX, titleTopY,
                                   titlePx, kLoadingTitleR8, kLoadingTitleG8, kLoadingTitleB8);
        if (!detail.empty()) {
            mImpl->DrawTtfTextCentered(pixels, width, height, strideBytes, detail, centerX, detailTopY,
                                       detailPx, kLoadingDetailR8, kLoadingDetailG8, kLoadingDetailB8);
        }
    } else {
        const int titleScale = std::max(2, static_cast<int>(std::lround(3.0F * scale)));
        const int detailScale = std::max(1, static_cast<int>(std::lround(2.0F * scale)));
        DrawBitmapTextCentered(pixels, width, height, strideBytes, label, centerX, titleTopY,
                               titleScale, kLoadingTitleR8, kLoadingTitleG8, kLoadingTitleB8);
        if (!detail.empty()) {
            DrawBitmapTextCentered(pixels, width, height, strideBytes, detail, centerX, detailTopY,
                                   detailScale, kLoadingDetailR8, kLoadingDetailG8, kLoadingDetailB8);
        }
    }

    // Progress bar (rounded pill track + border + smooth accent fill).
    const float barWidth = std::min(static_cast<float>(width) * 0.44F, 560.0F * scale);
    const float barHeight = 8.0F * scale;
    const float barX0 = centerX - barWidth * 0.5F;
    const float barY0 = centerY + 28.0F * scale;
    const float barX1 = barX0 + barWidth;
    const float barY1 = barY0 + barHeight;
    const float barRadius = barHeight * 0.5F;

    FillRoundedRect(pixels, width, height, strideBytes, barX0 - 1.0F, barY0 - 1.0F, barX1 + 1.0F,
                    barY1 + 1.0F, barRadius + 1.0F, kLoadingTrackBorderR8, kLoadingTrackBorderG8,
                    kLoadingTrackBorderB8, 255U);
    FillRoundedRect(pixels, width, height, strideBytes, barX0, barY0, barX1, barY1, barRadius,
                    kLoadingTrackR8, kLoadingTrackG8, kLoadingTrackB8, 255U);

    const float clampedFraction = std::clamp(snapshot.Fraction, 0.0F, 1.0F);
    const float fillWidth = barWidth * clampedFraction;
    if (fillWidth >= 2.0F) {
        FillRoundedRect(pixels, width, height, strideBytes, barX0, barY0, barX0 + fillWidth, barY1,
                        barRadius, kLoadingFillR8, kLoadingFillG8, kLoadingFillB8, 255U);
        const float tipWidth = std::min(fillWidth, 14.0F * scale);
        FillRoundedRect(pixels, width, height, strideBytes, barX0 + fillWidth - tipWidth, barY0,
                        barX0 + fillWidth, barY1, barRadius, kLoadingFillTipR8, kLoadingFillTipG8,
                        kLoadingFillTipB8, 160U);
    }

    // Bottom-right original rotating 8-dot ring icon.
    LoadingSpinnerDot dots[kLoadingSpinnerDotCount];
    ComputeLoadingSpinnerDots(width, height, snapshot.ElapsedSeconds, dots);
    for (uint32_t i = 0U; i < kLoadingSpinnerDotCount; ++i) {
        DrawCircle(pixels, width, height, strideBytes, dots[i].CenterX, dots[i].CenterY,
                   dots[i].Radius, dots[i].R, dots[i].G, dots[i].B, dots[i].A);
    }
}

std::vector<std::string> WrapNoticeText(std::string_view text, size_t maxCharsPerLine,
                                        size_t maxLines) {
    std::vector<std::string> lines;
    if (maxCharsPerLine == 0U || maxLines == 0U) {
        return lines;
    }
    bool truncated = false;
    auto pushLine = [&](std::string line) {
        if (lines.size() < maxLines) {
            lines.push_back(std::move(line));
        } else {
            truncated = true;
        }
    };

    size_t pos = 0U;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        const std::string_view para =
            (nl == std::string_view::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
        if (para.empty()) {
            if (!lines.empty() && !lines.back().empty()) {
                pushLine("");
            }
        } else {
            std::string current;
            size_t i = 0U;
            while (i < para.size()) {
                while (i < para.size() && (para[i] == ' ' || para[i] == '\r' || para[i] == '\t')) {
                    ++i;
                }
                if (i >= para.size()) {
                    break;
                }
                size_t end = i;
                while (end < para.size() && para[end] != ' ' && para[end] != '\r' &&
                       para[end] != '\t') {
                    ++end;
                }
                std::string_view word = para.substr(i, end - i);
                i = end;
                while (!word.empty()) {
                    if (current.empty()) {
                        if (word.size() <= maxCharsPerLine) {
                            current.assign(word.begin(), word.end());
                            word = {};
                        } else {
                            pushLine(std::string(word.substr(0U, maxCharsPerLine)));
                            word.remove_prefix(maxCharsPerLine);
                        }
                    } else if (current.size() + 1U + word.size() <= maxCharsPerLine) {
                        current.push_back(' ');
                        current.append(word.begin(), word.end());
                        word = {};
                    } else {
                        pushLine(std::move(current));
                        current.clear();
                    }
                }
            }
            if (!current.empty()) {
                pushLine(std::move(current));
            }
        }
        if (nl == std::string_view::npos) {
            break;
        }
        pos = nl + 1U;
    }

    while (!lines.empty() && lines.back().empty()) {
        lines.pop_back();
    }
    if (truncated && !lines.empty()) {
        std::string& last = lines.back();
        if (last.size() + 3U > maxCharsPerLine) {
            const size_t keep = (maxCharsPerLine > 3U) ? (maxCharsPerLine - 3U) : 0U;
            last.resize(keep);
        }
        last.append("...");
    }
    return lines;
}

void LoadingScreenSoftwareRenderer::RenderNoticeRgba8888(uint8_t* pixels, uint32_t width,
                                                         uint32_t height, uint32_t strideBytes,
                                                         std::string_view title,
                                                         std::string_view body,
                                                         std::string_view footer) {
    if (pixels == nullptr || width == 0U || height == 0U || strideBytes < width * 4U) {
        return;
    }

    FillBackground(pixels, width, height, strideBytes);

    const float scale = std::max(1.0F, static_cast<float>(height) / 720.0F);
    const float centerX = static_cast<float>(width) * 0.5F;
    const float centerY = static_cast<float>(height) * 0.5F;

    // Centered subtle card with warm amber accent stripe along the top edge.
    const float cardW = std::min(static_cast<float>(width) * 0.80F, 920.0F * scale);
    const float cardH = std::min(static_cast<float>(height) * 0.68F, 440.0F * scale);
    const float cardX0 = centerX - cardW * 0.5F;
    const float cardY0 = centerY - cardH * 0.5F;
    const float cardX1 = cardX0 + cardW;
    const float cardY1 = cardY0 + cardH;
    const float cardRadius = 14.0F * scale;

    FillRoundedRect(pixels, width, height, strideBytes, cardX0 - 1.0F, cardY0 - 1.0F,
                    cardX1 + 1.0F, cardY1 + 1.0F, cardRadius + 1.0F,
                    kLoadingTrackBorderR8, kLoadingTrackBorderG8, kLoadingTrackBorderB8, 255U);
    FillRoundedRect(pixels, width, height, strideBytes, cardX0, cardY0, cardX1, cardY1,
                    cardRadius, 22U, 28U, 40U, 255U);
    FillRoundedRect(pixels, width, height, strideBytes, cardX0 + 28.0F * scale,
                    cardY0 + 18.0F * scale, cardX1 - 28.0F * scale, cardY0 + 23.0F * scale,
                    2.5F * scale, 235U, 165U, 68U, 255U);

    const std::string_view effectiveTitle =
        title.empty() ? std::string_view("Notice") : title;
    const size_t wrapWidth = mImpl->HasTtf ? 56U : 44U;
    const std::vector<std::string> bodyLines = WrapNoticeText(body, wrapWidth, 7U);

    const float titleY = cardY0 + 52.0F * scale;
    const float bodyStartY = cardY0 + 122.0F * scale;
    const float lineStep = (mImpl->HasTtf ? 32.0F : 28.0F) * scale;
    const float footerY = cardY1 - 54.0F * scale;

    if (mImpl->HasTtf) {
        const int titlePx = static_cast<int>(std::lround(32.0F * scale));
        const int bodyPx = static_cast<int>(std::lround(21.0F * scale));
        const int footerPx = static_cast<int>(std::lround(20.0F * scale));
        mImpl->DrawTtfTextCentered(pixels, width, height, strideBytes, effectiveTitle, centerX,
                                   titleY, titlePx, kLoadingTitleR8, kLoadingTitleG8,
                                   kLoadingTitleB8);
        for (size_t i = 0U; i < bodyLines.size(); ++i) {
            if (!bodyLines[i].empty()) {
                mImpl->DrawTtfTextCentered(pixels, width, height, strideBytes, bodyLines[i],
                                           centerX, bodyStartY + static_cast<float>(i) * lineStep,
                                           bodyPx, kLoadingDetailR8, kLoadingDetailG8,
                                           kLoadingDetailB8);
            }
        }
        if (!footer.empty()) {
            mImpl->DrawTtfTextCentered(pixels, width, height, strideBytes, footer, centerX,
                                       footerY, footerPx, kLoadingFillTipR8, kLoadingFillTipG8,
                                       kLoadingFillTipB8);
        }
    } else {
        const int titleScale = std::max(2, static_cast<int>(std::lround(3.0F * scale)));
        const int bodyScale = std::max(1, static_cast<int>(std::lround(2.0F * scale)));
        DrawBitmapTextCentered(pixels, width, height, strideBytes, effectiveTitle, centerX, titleY,
                               titleScale, kLoadingTitleR8, kLoadingTitleG8, kLoadingTitleB8);
        for (size_t i = 0U; i < bodyLines.size(); ++i) {
            if (!bodyLines[i].empty()) {
                DrawBitmapTextCentered(pixels, width, height, strideBytes, bodyLines[i], centerX,
                                       bodyStartY + static_cast<float>(i) * lineStep, bodyScale,
                                       kLoadingDetailR8, kLoadingDetailG8, kLoadingDetailB8);
            }
        }
        if (!footer.empty()) {
            DrawBitmapTextCentered(pixels, width, height, strideBytes, footer, centerX, footerY,
                                   bodyScale, kLoadingFillTipR8, kLoadingFillTipG8,
                                   kLoadingFillTipB8);
        }
    }
}

bool IsSwitchAppletMode() noexcept {
#if defined(__SWITCH__)
    const AppletType type = appletGetAppletType();
    return type == AppletType_LibraryApplet ||
           type == AppletType_SystemApplet ||
           type == AppletType_OverlayApplet;
#else
    return false;
#endif
}

bool ShowSwitchStartupNotice(std::string_view title, std::string_view body,
                             std::string_view footer, bool waitForDismiss) {
#if defined(__SWITCH__)
    StopSwitchLoadingScreenFramebuffer();

    LoadingScreenSoftwareRenderer renderer;
    renderer.LoadPlatformFont();

    constexpr uint32_t kWidth = 1280U;
    constexpr uint32_t kHeight = 720U;
    NWindow* const win = nwindowGetDefault();
    nwindowSetDimensions(win, kWidth, kHeight);
    nwindowSetCrop(win, 0, 0, 0, 0);
    Framebuffer fb{};
    Result rc = framebufferCreate(&fb, win, kWidth, kHeight,
                                  PIXEL_FORMAT_RGBA_8888, 2U);
    if (R_FAILED(rc)) {
        std::fprintf(stderr, "SM3DL_NOTICE framebufferCreate failed rc=0x%x\n",
                     static_cast<unsigned>(rc));
        return false;
    }
    rc = framebufferMakeLinear(&fb);
    if (R_FAILED(rc)) {
        std::fprintf(stderr, "SM3DL_NOTICE framebufferMakeLinear failed rc=0x%x\n",
                     static_cast<unsigned>(rc));
        framebufferClose(&fb);
        return false;
    }

    auto presentOnce = [&]() {
        u32 stride = 0U;
        if (void* raw = framebufferBegin(&fb, &stride)) {
            renderer.RenderNoticeRgba8888(static_cast<uint8_t*>(raw), kWidth, kHeight, stride,
                                          title, body, footer);
            framebufferEnd(&fb);
        }
    };

    presentOnce();

    if (waitForDismiss) {
        padConfigureInput(1, HidNpadStyleSet_NpadStandard);
        PadState pad{};
        padInitializeDefault(&pad);
        const auto start = std::chrono::steady_clock::now();
        while (appletMainLoop()) {
            padUpdate(&pad);
            const u64 down = padGetButtonsDown(&pad);
            const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now() - start)
                                       .count();
            if (elapsedMs >= 250 &&
                (down & (HidNpadButton_Plus | HidNpadButton_B | HidNpadButton_A)) != 0ULL) {
                break;
            }
            presentOnce();
            std::this_thread::sleep_for(std::chrono::milliseconds(33));
        }
    }

    framebufferClose(&fb);
    return true;
#else
    (void)title;
    (void)body;
    (void)footer;
    (void)waitForDismiss;
    return false;
#endif
}

uint64_t LoadingScreenSoftwareRenderer::HashRgba8888(const uint8_t* pixels, uint32_t width,
                                                     uint32_t height,
                                                     uint32_t strideBytes) noexcept {
    if (pixels == nullptr || width == 0U || height == 0U || strideBytes < width * 4U) {
        return 0U;
    }
    uint64_t hash = 14695981039346656037ULL;
    const size_t rowBytes = static_cast<size_t>(width) * 4U;
    for (uint32_t y = 0U; y < height; ++y) {
        const uint8_t* row = pixels + static_cast<size_t>(y) * strideBytes;
        for (size_t x = 0U; x < rowBytes; ++x) {
            hash ^= row[x];
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

SwitchLoadingScreen& SwitchLoadingScreen::Instance() noexcept {
    static SwitchLoadingScreen instance;
    return instance;
}

SwitchLoadingScreen::~SwitchLoadingScreen() {
    StopAndClose();
}

bool SwitchLoadingScreen::Start() {
#if defined(__SWITCH__)
    {
        std::scoped_lock lock(mMutex);
        if (mFramebufferInitialized) {
            return true;
        }
        mStartTime = Clock::now();
        mStopRequested = false;
        mStageKey = "startup";
        mLabel = "Starting up";
        mDetail.clear();
        mFraction = 0.04F;
    }

    mFramesPresented.store(0U, std::memory_order_release);
    mLastFrameHash.store(0U, std::memory_order_release);
    mDistinctFrameHashes.store(0U, std::memory_order_release);

    constexpr uint32_t kWidth = 1280U;
    constexpr uint32_t kHeight = 720U;
    bool usingEarlyDeko3d = false;
    if (Fast::Deko3d::EarlyBootStart(kWidth, kHeight)) {
        usingEarlyDeko3d = true;
    } else {
        NWindow* const win = nwindowGetDefault();
        nwindowSetDimensions(win, kWidth, kHeight);
        nwindowSetCrop(win, 0, 0, 0, 0);
        Result rc = framebufferCreate(&mFramebuffer, win, kWidth, kHeight,
                                      PIXEL_FORMAT_RGBA_8888, 2U);
        if (R_FAILED(rc)) {
            std::fprintf(stderr, "SM3DL_LOADING_SCREEN framebufferCreate failed rc=0x%x\n",
                         static_cast<unsigned>(rc));
            return false;
        }
        rc = framebufferMakeLinear(&mFramebuffer);
        if (R_FAILED(rc)) {
            std::fprintf(stderr, "SM3DL_LOADING_SCREEN framebufferMakeLinear failed rc=0x%x\n",
                         static_cast<unsigned>(rc));
            framebufferClose(&mFramebuffer);
            return false;
        }
    }

    {
        std::scoped_lock lock(mMutex);
        mUsingEarlyDeko3d = usingEarlyDeko3d;
        mFramebufferInitialized = true;
    }
    mFramebufferActive.store(true, std::memory_order_release);

    // Load the platform font and paint the first loading frame on the
    // dedicated background thread so main() starts plugin/asset I/O
    // immediately without waiting on pl:u IPC, TTF baking, or VSync.
    mRenderThread = std::thread([this] { RenderThreadMain(); });
    return true;
#else
    std::scoped_lock lock(mMutex);
    mStartTime = Clock::now();
    mStageKey = "startup";
    mLabel = "Starting up";
    mDetail.clear();
    mFraction = 0.04F;
    return false;
#endif
}

#if defined(__SWITCH__)
void SwitchLoadingScreen::RenderThreadMain() {
    // Run above shader precompile workers (0x2D) so the 60 Hz loading spinner
    // and progress bar never freeze while all 3 cores compile shaders.
    (void)svcSetThreadPriority(CUR_THREAD_HANDLE, 0x2C);
    constexpr uint32_t kWidth = 1280U;
    constexpr uint32_t kHeight = 720U;
    mRenderer.LoadPlatformFont();
    {
        std::scoped_lock lock(mMutex);
        mFontSource = mRenderer.FontSource();
    }
    // Animate smoothly at 60 Hz using incremental dirty-rect spinner repaints
    // (~10 KiB/frame instead of 3.7 MiB/frame, keeping CPU/RAM bandwidth free
    // for boot I/O and shader precompilation) and wake immediately on stop.
    constexpr auto kFramePeriod = std::chrono::microseconds(16667);
    uint64_t previousStateHash = mLastFrameHash.load(std::memory_order_acquire);
    bool firstFrame = true;
    auto nextFrameAt = Clock::now();

    for (;;) {
        LoadingScreenSnapshot snap;
        {
            std::unique_lock lock(mMutex);
            if (!firstFrame) {
                mWakeCv.wait_until(lock, nextFrameAt, [this] { return mStopRequested; });
            }
            if (mStopRequested) {
                break;
            }
            firstFrame = false;
            snap.StageKey = mStageKey;
            snap.Label = mLabel;
            snap.Detail = mDetail;
            snap.Fraction = mFraction;
            snap.ElapsedSeconds = std::chrono::duration<double>(Clock::now() - mStartTime).count();
            snap.FramebufferActive = true;
        }
        const auto frameStart = Clock::now();

        u32 stride = 0U;
        uint8_t* pixels = nullptr;
        if (mUsingEarlyDeko3d) {
            pixels = Fast::Deko3d::EarlyBootBeginFrame(&stride);
            if (pixels == nullptr) {
                nextFrameAt = Clock::now() + kFramePeriod;
                continue;
            }
            (void)mRenderer.RenderRgba8888Incremental(pixels, kWidth, kHeight, stride, snap);
            Fast::Deko3d::EarlyBootEndFrame();
        } else {
            void* raw = framebufferBegin(&mFramebuffer, &stride);
            if (raw == nullptr) {
                nextFrameAt = Clock::now() + kFramePeriod;
                continue;
            }
            pixels = static_cast<uint8_t*>(raw);
            (void)mRenderer.RenderRgba8888Incremental(pixels, kWidth, kHeight, stride, snap);
            framebufferEnd(&mFramebuffer);
        }

        const auto afterPresent = Clock::now();
        nextFrameAt = std::max(afterPresent, frameStart + kFramePeriod);

        uint64_t stateHash = 14695981039346656037ULL;
        auto mix = [&stateHash](uint64_t v) {
            stateHash ^= v;
            stateHash *= 1099511628211ULL;
        };
        mix(static_cast<uint64_t>(std::lround(snap.ElapsedSeconds * 60.0)));
        mix(static_cast<uint64_t>(std::lround(snap.Fraction * 1000.0F)));
        mix(snap.StageKey.size());
        mix(snap.Detail.size());
        for (char c : snap.Detail) mix(static_cast<uint8_t>(c));

        mFramesPresented.fetch_add(1U, std::memory_order_acq_rel);
        mLastFrameHash.store(stateHash, std::memory_order_release);
        if (stateHash != previousStateHash) {
            previousStateHash = stateHash;
            mDistinctFrameHashes.fetch_add(1U, std::memory_order_acq_rel);
        }
    }
}
#endif

#if defined(__SWITCH__)
namespace {

// Wait for one fresh hardware display VSync edge via an independent vi:u
// session (without touching libnx's default window session) so
// framebufferClose() -> nwindowReleaseBuffers() runs immediately after VSync
// with a full ~16 ms VBlank interval for Deko3D's swapchain creation and
// frame 1 present to complete before the next scanout latch.
void WaitForSingleDisplayVsyncBeforeHandoff() noexcept {
    Service viRoot{};
    if (R_FAILED(smGetService(&viRoot, "vi:u"))) {
        return;
    }
    Service viAppDisplay{};
    const u32 policy = 0U; // ViServiceType_Application
    Result rc = serviceDispatchIn(&viRoot, 0, policy,
                                  .out_num_objects = 1,
                                  .out_objects = &viAppDisplay);
    if (R_FAILED(rc)) {
        serviceClose(&viRoot);
        return;
    }
    struct {
        char Name[0x40];
    } displayName{};
    std::snprintf(displayName.Name, sizeof(displayName.Name), "Default");
    uint64_t displayId = 0U;
    rc = serviceDispatchInOut(&viAppDisplay, 1010, displayName, displayId);
    if (R_SUCCEEDED(rc)) {
        Handle evtHandle = INVALID_HANDLE;
        rc = serviceDispatchIn(&viAppDisplay, 5202, displayId,
                               .out_handle_attrs = {SfOutHandleAttr_HipcCopy},
                               .out_handles = &evtHandle);
        if (R_SUCCEEDED(rc)) {
            Event vsync{};
            eventLoadRemote(&vsync, evtHandle, false);
            // Clear any previously latched VSync pulse so we synchronize to
            // the start of a fresh 16.67 ms refresh period (25 ms cap so an
            // emulator without VSync signals never stalls). Wait 2 ms past the
            // VSync edge so nvflinger's VSync composition callback finishes
            // latching the final CPU loading frame before framebufferClose()
            // disconnects the BufferQueue, leaving ~14.5 ms before the next
            // VSync for Deko3D's already-rendered Frame 1 present.
            eventClear(&vsync);
            if (R_SUCCEEDED(eventWait(&vsync, 25'000'000ULL))) {
                svcSleepThread(2'000'000LL);
            }
            eventClose(&vsync);
        }
        (void)serviceDispatchIn(&viAppDisplay, 1020, displayId);
    }
    serviceClose(&viAppDisplay);
    serviceClose(&viRoot);
}

} // namespace
#endif

void SwitchLoadingScreen::StopAndClose() noexcept {
#if defined(__SWITCH__)
    bool shouldClose = false;
    bool usingEarlyDeko3d = false;
    {
        std::scoped_lock lock(mMutex);
        if (!mFramebufferInitialized) {
            return;
        }
        mStopRequested = true;
        shouldClose = true;
        usingEarlyDeko3d = mUsingEarlyDeko3d;
    }
    mWakeCv.notify_all();
    if (mRenderThread.joinable()) {
        mRenderThread.join();
    }
    if (shouldClose) {
        // Free CPU font memory and log stats while the last loading frame
        // is still scanning out cleanly on nwindowGetDefault().
        const std::string fontSource = FontSource();
        mRenderer.ReleaseFontResources();
        std::fprintf(stderr, "SM3DL_LOADING_SCREEN closed frames=%llu distinct=%llu font=%s early_deko3d=%d\n",
                     static_cast<unsigned long long>(mFramesPresented.load(std::memory_order_acquire)),
                     static_cast<unsigned long long>(mDistinctFrameHashes.load(std::memory_order_acquire)),
                     fontSource.c_str(), usingEarlyDeko3d ? 1 : 0);
        if (usingEarlyDeko3d) {
            // Stop only the early staging/queue presenter (leaving the adopted
            // Deko3D device + swapchain untouched -> zero bqDisconnect / zero
            // 1-frame black flash). If Device::Create() never adopted it (error
            // or startup notice path), EarlyBootStop tears down the swapchain
            // cleanly so nwindowGetDefault() is free again.
            Fast::Deko3d::EarlyBootStop(/*destroyIfUnadopted=*/true);
        } else {
            // Legacy CPU framebuffer fallback (OpenGL or present_thread mode):
            // synchronize framebufferClose() right after a hardware VSync edge.
            WaitForSingleDisplayVsyncBeforeHandoff();
            framebufferClose(&mFramebuffer);
        }
        {
            std::scoped_lock lock(mMutex);
            mFramebufferInitialized = false;
            mUsingEarlyDeko3d = false;
        }
        mFramebufferActive.store(false, std::memory_order_release);
    }
#else
    std::scoped_lock lock(mMutex);
    mStopRequested = true;
    mFramebufferActive.store(false, std::memory_order_release);
#endif
}

void SwitchLoadingScreen::SetStage(std::string_view stageKey, std::string_view detail) {
    const LoadingStageInfo info = DescribeLoadingStage(stageKey);
    {
        std::scoped_lock lock(mMutex);
        mStageKey.assign(stageKey.begin(), stageKey.end());
        mLabel = info.Label;
        mDetail.assign(detail.begin(), detail.end());
        if (info.Fraction > mFraction) {
            mFraction = info.Fraction;
        }
        ++mStateGeneration;
    }
    mWakeCv.notify_all();
}

void SwitchLoadingScreen::SetProgress(float fraction, std::string_view detail) {
    const float clamped = std::clamp(fraction, 0.0F, 1.0F);
    {
        std::scoped_lock lock(mMutex);
        if (clamped > mFraction) {
            mFraction = clamped;
        }
        if (!detail.empty()) {
            mDetail.assign(detail.begin(), detail.end());
        }
        ++mStateGeneration;
    }
    mWakeCv.notify_all();
}

void SwitchLoadingScreen::ResetForTest() {
    StopAndClose();
    std::scoped_lock lock(mMutex);
    mStartTime = Clock::now();
    mStageKey = "startup";
    mLabel = "Starting up";
    mDetail.clear();
    mFraction = 0.04F;
    mStateGeneration = 0U;
    mStopRequested = false;
    mFramesPresented.store(0U, std::memory_order_release);
    mLastFrameHash.store(0U, std::memory_order_release);
    mDistinctFrameHashes.store(0U, std::memory_order_release);
}

LoadingScreenSnapshot SwitchLoadingScreen::Snapshot() const {
    std::scoped_lock lock(mMutex);
    LoadingScreenSnapshot snap;
    snap.StageKey = mStageKey;
    snap.Label = mLabel;
    snap.Detail = mDetail;
    snap.Fraction = mFraction;
    snap.ElapsedSeconds = std::chrono::duration<double>(Clock::now() - mStartTime).count();
    snap.FramebufferActive = mFramebufferActive.load(std::memory_order_acquire);
    return snap;
}

bool SwitchLoadingScreen::FramebufferActive() const noexcept {
    return mFramebufferActive.load(std::memory_order_acquire);
}

std::string SwitchLoadingScreen::FontSource() const {
    std::scoped_lock lock(mMutex);
    return mFontSource;
}

void StopSwitchLoadingScreenFramebuffer() noexcept {
    SwitchLoadingScreen::Instance().StopAndClose();
}

namespace {

#if defined(__SWITCH__)
// Static initialization right after nx-hbloader maps the NRO.
const uint64_t gBootTimelineStartTick = armGetSystemTick();
#else
const std::chrono::steady_clock::time_point gBootTimelineStartTime =
    std::chrono::steady_clock::now();
#endif

struct BootTimelineStore {
    std::mutex Mutex;
    std::string Timeline;
};

BootTimelineStore& GetBootTimelineStore() noexcept {
    static BootTimelineStore store;
    return store;
}

#if defined(__SWITCH__)
struct SwitchAppVersionCache {
    std::mutex Mutex;
    bool Loaded = false;
    std::string RawVersion;
};

SwitchAppVersionCache& GetSwitchAppVersionCache() noexcept {
    static SwitchAppVersionCache cache;
    return cache;
}

struct SharedSwitchConfigDirIndex {
    std::mutex Mutex;
    std::unordered_set<std::string> Entries;
    bool Populated = false;
    bool Valid = false;
};

SharedSwitchConfigDirIndex& GetSharedSwitchConfigDirIndex() noexcept {
    static SharedSwitchConfigDirIndex index;
    return index;
}

SharedSwitchConfigDirIndex& GetSharedSwitchRootDirIndex() noexcept {
    static SharedSwitchConfigDirIndex index;
    return index;
}
#endif

} // namespace

uint64_t RecordBootTimelineStage(std::string_view stage) {
    if (stage.empty()) {
        return 0U;
    }
    std::string key;
    key.reserve(stage.size() + 2U);
    key.push_back(' ');
    key.append(stage.data(), stage.size());
    key.push_back(':');

    auto& store = GetBootTimelineStore();
    bool added = false;
    uint64_t milliseconds = 0U;
    {
        std::lock_guard<std::mutex> lock(store.Mutex);
        if (store.Timeline.find(key) == std::string::npos) {
#if defined(__SWITCH__)
            milliseconds = armTicksToNs(armGetSystemTick() - gBootTimelineStartTick) / 1000000U;
#else
            milliseconds = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - gBootTimelineStartTime)
                    .count());
#endif
            store.Timeline += key;
            store.Timeline += std::to_string(milliseconds);
            added = true;
        }
    }
#if defined(__SWITCH__)
    if (added) {
        std::fprintf(stderr, "SM3DL_BOOT stage=%.*s ms=%llu\n",
                     static_cast<int>(stage.size()), stage.data(),
                     static_cast<unsigned long long>(milliseconds));
    }
#else
    (void)added;
#endif
    return milliseconds;
}

std::string SnapshotBootTimeline() {
    auto& store = GetBootTimelineStore();
    std::lock_guard<std::mutex> lock(store.Mutex);
    return store.Timeline;
}

void ResetBootTimelineForTest() {
    auto& store = GetBootTimelineStore();
    std::lock_guard<std::mutex> lock(store.Mutex);
    store.Timeline.clear();
}

#if defined(__SWITCH__)
std::string ReadCachedSwitchAppVersion(std::string_view fallbackVersion) {
    auto& cache = GetSwitchAppVersionCache();
    std::lock_guard<std::mutex> lock(cache.Mutex);
    if (!cache.Loaded) {
        cache.Loaded = true;
        const auto& titleId = StarboardCtr::GetTitleIdentity();
        std::ifstream file(titleId.SwitchPath("version.txt"));
        std::string line;
        std::getline(file, line);
        while (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        cache.RawVersion = std::move(line);
    }
    return !cache.RawVersion.empty() ? cache.RawVersion : std::string(fallbackVersion);
}

bool SwitchBootConfigFilePresent(std::string_view name) {
    if (name.empty()) {
        return false;
    }
    auto& index = GetSharedSwitchConfigDirIndex();
    std::lock_guard<std::mutex> lock(index.Mutex);
    if (!index.Populated) {
        index.Populated = true;
        index.Valid = false;
        const std::string dir = StarboardCtr::GetTitleIdentity().SwitchConfigDirNoSlash();
        if (DIR* d = ::opendir(dir.c_str())) {
            while (const dirent* ent = ::readdir(d)) {
                const char* raw = ent->d_name;
                if (raw == nullptr || (raw[0] == '.' && (raw[1] == '\0' || (raw[1] == '.' && raw[2] == '\0')))) {
                    continue;
                }
                index.Entries.emplace(raw);
            }
            ::closedir(d);
            index.Valid = true;
        } else if (errno == ENOENT) {
            index.Valid = true;
        }
    }
    return !index.Valid || index.Entries.contains(std::string(name));
}

void NoteSwitchBootConfigFileChange(std::string_view path, bool exists) {
    auto& index = GetSharedSwitchConfigDirIndex();
    std::lock_guard<std::mutex> lock(index.Mutex);
    if (!index.Populated || !index.Valid) {
        return;
    }
    const std::string name = std::filesystem::path(path).filename().string();
    if (exists) {
        index.Entries.insert(name);
    } else {
        index.Entries.erase(name);
    }
}

void InvalidateSwitchBootConfigDirIndex() {
    auto& index = GetSharedSwitchConfigDirIndex();
    std::lock_guard<std::mutex> lock(index.Mutex);
    index.Populated = false;
    index.Valid = false;
    index.Entries.clear();
}

void SeedSwitchBootRootEntries(std::unordered_set<std::string> entries, bool valid) {
    auto& index = GetSharedSwitchRootDirIndex();
    std::lock_guard<std::mutex> lock(index.Mutex);
    index.Entries = std::move(entries);
    index.Populated = true;
    index.Valid = valid;
}

bool SwitchBootRootEntryPresent(std::string_view name) {
    if (name.empty()) {
        return false;
    }
    auto& index = GetSharedSwitchRootDirIndex();
    std::lock_guard<std::mutex> lock(index.Mutex);
    if (!index.Populated) {
        index.Populated = true;
        index.Valid = false;
        const std::string dir(StarboardCtr::GetTitleIdentity().SwitchRootDir);
        if (DIR* d = ::opendir(dir.c_str())) {
            while (const dirent* ent = ::readdir(d)) {
                const char* raw = ent->d_name;
                if (raw == nullptr || (raw[0] == '.' && (raw[1] == '\0' || (raw[1] == '.' && raw[2] == '\0')))) {
                    continue;
                }
                index.Entries.emplace(raw);
            }
            ::closedir(d);
            index.Valid = true;
        } else if (errno == ENOENT) {
            index.Valid = true;
        }
    }
    return !index.Valid || index.Entries.contains(std::string(name));
}

std::mutex& SwitchSharedFontServiceMutex() noexcept {
    static std::mutex serviceMutex;
    return serviceMutex;
}
#endif

} // namespace Sm3dlNativeGame
