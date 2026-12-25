// Settings menu runtime: in-game HUD overlays (button hints, touch focus
// highlight, menu shortcut pill, and ImGuiTitleOverlayCanvas) extracted from
// sm3dl_native_settings_menu_runtime.cpp for fast isolated compilation.
#include "sm3dl_native_settings_menu_runtime.h"
#include "sm3dl_native_settings_menu_overlay_internal.h"

#include "ctr_single_screen.h"
#include "starboard_title_hooks.h"
#include "starboard_ui_i18n.h"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace Sm3dlNativeGame::SettingsMenuRuntime {
namespace {

using namespace SettingsMenu;

struct OverlayLocalState {
    uint32_t HintHeld = 0U;
    std::array<std::optional<std::chrono::steady_clock::time_point>, 4> HintReleased{};
    std::array<StarboardCtr::TitleOverlayScreenRegion, StarboardCtr::TitleOverlayCanvas::kMaxScreenRegions>
        TitleOverlayRegions{};
    size_t TitleOverlayRegionCount = 0U;
    float TitleOverlayVisualAlpha = 1.0F;
    Detail::ShortcutHintOverlayMetrics ShortcutHint{};
    StarboardCtr::CutsceneSkipPillLayout CutsceneSkipPill{};
};

[[nodiscard]] bool FontHasAllUtf8Glyphs(ImFont* font, std::string_view text) noexcept {
    if (font == nullptr || text.empty()) return true;
    const auto* p = reinterpret_cast<const unsigned char*>(text.data());
    const auto* end = p + text.size();
    while (p < end) {
        uint32_t cp = 0U;
        if (*p < 0x80U) {
            cp = *p++;
        } else if ((*p & 0xE0U) == 0xC0U && p + 1 < end) {
            cp = ((static_cast<uint32_t>(p[0]) & 0x1FU) << 6U) |
                 (static_cast<uint32_t>(p[1]) & 0x3FU);
            p += 2;
        } else if ((*p & 0xF0U) == 0xE0U && p + 2 < end) {
            cp = ((static_cast<uint32_t>(p[0]) & 0x0FU) << 12U) |
                 ((static_cast<uint32_t>(p[1]) & 0x3FU) << 6U) |
                 (static_cast<uint32_t>(p[2]) & 0x3FU);
            p += 3;
        } else if ((*p & 0xF8U) == 0xF0U && p + 3 < end) {
            cp = ((static_cast<uint32_t>(p[0]) & 0x07U) << 18U) |
                 ((static_cast<uint32_t>(p[1]) & 0x3FU) << 12U) |
                 ((static_cast<uint32_t>(p[2]) & 0x3FU) << 6U) |
                 (static_cast<uint32_t>(p[3]) & 0x3FU);
            p += 4;
        } else {
            return false;
        }
        if (cp <= 0x20U) continue;
        if (cp > 0xFFFFU || font->FindGlyphNoFallback(static_cast<ImWchar>(cp)) == nullptr) {
            return false;
        }
    }
    return true;
}

OverlayLocalState& OverlayState() noexcept {
    static OverlayLocalState* s = new OverlayLocalState();
    return *s;
}

} // namespace

namespace Detail {
ShortcutHintOverlayMetrics& ShortcutHintOverlayMetricsRef() noexcept {
    return OverlayState().ShortcutHint;
}
} // namespace Detail

void NoteButtonHintButtons(uint32_t heldKinds) {
    const auto snap = Detail::SnapshotForOverlay(); auto& ov = OverlayState();
    const auto now = std::chrono::steady_clock::now();
    for (uint32_t kind = 0; kind < ov.HintReleased.size(); ++kind) {
        const uint32_t bit = 1U << kind;
        if ((ov.HintHeld & bit) != 0U && (heldKinds & bit) == 0U) ov.HintReleased[kind] = now;
    }
    ov.HintHeld = heldKinds;
}

namespace {
// 1 while the hint's button is held, then down to 0 over 0.2 s.
float HintPressLevel(const OverlayLocalState& ov, CtrButtonHintKind kind) {
    const auto index = static_cast<uint32_t>(kind);
    if (index >= ov.HintReleased.size()) return 0.0F;
    if ((ov.HintHeld & (1U << index)) != 0U) return 1.0F;
    if (!ov.HintReleased[index].has_value()) return 0.0F;
    const float since =
        std::chrono::duration<float>(std::chrono::steady_clock::now() - *ov.HintReleased[index]).count();
    return std::clamp(1.0F - since / 0.2F, 0.0F, 1.0F);
}
} // namespace

void DrawButtonHints(uint32_t width, uint32_t height, float presentedWidth, std::span<const CtrButtonHint> hints,
                     float strength) {
    const auto snap = Detail::SnapshotForOverlay(); auto& ov = OverlayState();
    if (!snap.Initialised || !snap.ButtonHints || hints.empty() || snap.MenuOpen || snap.MiiPickerOpen) return;
    strength = std::clamp(strength, 0.0F, 1.0F);
    if (strength <= 0.01F) return;
    const auto faded = [strength](int r, int g, int b, int a) {
        return IM_COL32(r, g, b, static_cast<int>(std::lround(static_cast<float>(a) * strength)));
    };
    // The picture fills the window's height (or its width, letterboxed).
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    const float aspect = std::max(presentedWidth, 1.0F) / 240.0F;
    const float pictureW = std::min(w, h * aspect);
    const float pictureH = pictureW / aspect;
    const float left = (w - pictureW) * 0.5F;
    const float top = (h - pictureH) * 0.5F;
    const float scale = pictureH / 240.0F;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    ImFont* font = snap.Fonts.Title != nullptr ? snap.Fonts.Title : ImGui::GetFont();
    const auto mix = [](int from, int to, float t) {
        return static_cast<int>(std::lround(static_cast<float>(from) + (static_cast<float>(to - from)) * t));
    };
    for (const auto& hint : hints) {
        // Pressed: a light face with a dark symbol, a little smaller, no drop
        // shadow (NoteButtonHintButtons).
        const float press = HintPressLevel(ov, hint.Kind);
        const ImU32 fill = faded(mix(44, 235, press), mix(44, 235, press), mix(48, 240, press), 230);
        const ImU32 edge = faded(255, 255, 255, 240);
        const ImU32 ink = faded(mix(255, 30, press), mix(255, 30, press), mix(255, 34, press), 255);
        const ImU32 shadow = faded(0, 0, 0, static_cast<int>(std::lround(90.0F * (1.0F - press))));
        const float cx = left + hint.Center.X * scale;
        const float cy = top + hint.Center.Y * scale;
        const float size = hint.Height * scale * (1.0F - 0.08F * press);
        const float line = std::max(1.0F, size * 0.09F);
        const ImVec2 drop(size * 0.06F, size * 0.08F);
        switch (hint.Kind) {
        case CtrButtonHintKind::L:
        case CtrButtonHintKind::R: {
            // A shoulder button: a rounded bar with its letter.
            const float halfW = size * 0.62F;
            const float halfH = size * 0.5F;
            const ImVec2 a(cx - halfW, cy - halfH);
            const ImVec2 b(cx + halfW, cy + halfH);
            list->AddRectFilled(ImVec2(a.x + drop.x, a.y + drop.y), ImVec2(b.x + drop.x, b.y + drop.y), shadow, halfH);
            list->AddRectFilled(a, b, fill, halfH);
            list->AddRect(a, b, edge, halfH, 0, line);
            const char* letter = hint.Kind == CtrButtonHintKind::L ? "L" : "R";
            const float fontSize = size * 0.78F;
            const ImVec2 extent = font->CalcTextSizeA(fontSize, FLT_MAX, 0.0F, letter);
            list->AddText(font, fontSize, ImVec2(cx - extent.x * 0.5F, cy - extent.y * 0.5F), ink, letter);
            break;
        }
        case CtrButtonHintKind::Minus: {
            const float radius = size * 0.5F;
            list->AddCircleFilled(ImVec2(cx + drop.x, cy + drop.y), radius, shadow);
            list->AddCircleFilled(ImVec2(cx, cy), radius, fill);
            list->AddCircle(ImVec2(cx, cy), radius, edge, 0, line);
            list->AddRectFilled(ImVec2(cx - radius * 0.5F, cy - radius * 0.11F),
                                ImVec2(cx + radius * 0.5F, cy + radius * 0.11F), ink, radius * 0.08F);
            break;
        }
        case CtrButtonHintKind::DpadUp: {
            // A crisp D-pad badge with its upper arm lit and a recessed center
            // dimple for immediate handheld readability.
            const float radius = size * 0.5F;
            const float badgeLine = std::max(1.25F, size * 0.095F);
            list->AddCircleFilled(ImVec2(cx + drop.x, cy + drop.y), radius, shadow);
            list->AddCircleFilled(ImVec2(cx, cy), radius, fill);
            list->AddCircle(ImVec2(cx, cy), radius, edge, 0, badgeLine);
            const float arm = radius * 0.26F;
            const float reach = radius * 0.74F;
            const float rounding = arm * 0.35F;
            const ImU32 dim = faded(mix(125, 135, press), mix(125, 135, press), mix(136, 145, press), 255);
            list->AddRectFilled(ImVec2(cx - reach, cy - arm), ImVec2(cx + reach, cy + arm), dim, rounding);
            list->AddRectFilled(ImVec2(cx - arm, cy - reach), ImVec2(cx + arm, cy + reach), dim, rounding);
            list->AddRectFilled(ImVec2(cx - arm, cy - reach), ImVec2(cx + arm, cy - arm * 0.20F), ink, rounding);
            list->AddCircleFilled(ImVec2(cx, cy), arm * 0.42F, fill);
            break;
        }
        }
    }
}

void DrawTouchFocusHighlight(uint32_t width,
                             uint32_t height,
                             float presentedWidth,
                             const CtrLowerScreenRect& upperBounds,
                             float strength,
                             bool insetBrackets) {
    if (IsOpen() || MiiPickerOpen() || width == 0U || height == 0U || !upperBounds.Valid()) return;
    strength = std::clamp(strength, 0.0F, 1.0F);
    if (strength <= 0.001F) return;

    // Share DrawButtonHints' exact letterbox projection (presentedWidth x 240 into width x height).
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    const float aspect = std::max(presentedWidth, 1.0F) / 240.0F;
    const float pictureW = std::min(w, h * aspect);
    const float pictureH = pictureW / aspect;
    const float left = (w - pictureW) * 0.5F;
    const float top = (h - pictureH) * 0.5F;
    const float scale = pictureH / 240.0F;

    const float x0 = left + upperBounds.Left * scale;
    const float y0 = top + upperBounds.Top * scale;
    const float x1 = left + upperBounds.Right * scale;
    const float y1 = top + upperBounds.Bottom * scale;
    if (x1 <= x0 || y1 <= y0) return;

    // Native SM3DL 4-corner maroon Cursor.bclyt L-brackets with 3 Hz radial breathing.
    static const auto sCursorStart = std::chrono::steady_clock::now();
    const float elapsed = std::chrono::duration<float>(
        std::chrono::steady_clock::now() - sCursorStart).count();
    constexpr float kTwoPi = 6.28318530718F;
    constexpr float kBreathPeriodSec = 0.33333334F;
    const float breathPhase = 0.5F - 0.5F * std::cos(elapsed * (kTwoPi / kBreathPeriodSec));
    const float breathOut = breathPhase * 0.67F * scale;

    const float baseOffset = insetBrackets ? (-2.0F * scale) : (1.5F * scale);
    const float expand = baseOffset + breathOut;
    const float bx0 = x0 - expand;
    const float by0 = y0 - expand;
    const float bx1 = x1 + expand;
    const float by1 = y1 + expand;
    if (bx1 <= bx0 || by1 <= by0) return;

    const float minRectDimUpper = std::min(upperBounds.Right - upperBounds.Left,
                                           upperBounds.Bottom - upperBounds.Top);
    const float armLen = std::min(4.0F, minRectDimUpper * 0.32F) * scale;
    const float thickness = std::max(2.0F, armLen * 0.39F);
    const float cornerRad = thickness * 0.35F;

    const int alpha = std::clamp(static_cast<int>(std::lround(255.0F * strength)), 0, 255);
    const int aShadow = std::clamp(static_cast<int>(std::lround(118.0F * strength)), 0, 255);
    const ImU32 fillCol = IM_COL32(102, 2, 0, alpha);
    const ImU32 shadowCol = IM_COL32(145, 38, 0, aShadow);
    const float shadowDx = 0.67F * scale;
    const float shadowDy = 0.67F * scale;

    ImDrawList* list = ImGui::GetForegroundDrawList();
    const auto drawFourBrackets = [&](float dx, float dy, ImU32 col) {
        const float l = bx0 + dx;
        const float t = by0 + dy;
        const float r = bx1 + dx;
        const float b = by1 + dy;
        // Top-left L-bracket
        list->AddRectFilled(ImVec2(l, t), ImVec2(l + armLen, t + thickness), col, cornerRad);
        list->AddRectFilled(ImVec2(l, t), ImVec2(l + thickness, t + armLen), col, cornerRad);
        // Top-right L-bracket
        list->AddRectFilled(ImVec2(r - armLen, t), ImVec2(r, t + thickness), col, cornerRad);
        list->AddRectFilled(ImVec2(r - thickness, t), ImVec2(r, t + armLen), col, cornerRad);
        // Bottom-left L-bracket
        list->AddRectFilled(ImVec2(l, b - thickness), ImVec2(l + armLen, b), col, cornerRad);
        list->AddRectFilled(ImVec2(l, b - armLen), ImVec2(l + thickness, b), col, cornerRad);
        // Bottom-right L-bracket
        list->AddRectFilled(ImVec2(r - armLen, b - thickness), ImVec2(r, b), col, cornerRad);
        list->AddRectFilled(ImVec2(r - thickness, b - armLen), ImVec2(r, b), col, cornerRad);
    };

    drawFourBrackets(shadowDx, shadowDy, shadowCol);
    drawFourBrackets(0.0F, 0.0F, fillCol);
}

void DrawMenuShortcutHint(uint32_t width, uint32_t height, float strength, bool topLeft) {
    const auto snap = Detail::SnapshotForOverlay(); auto& ov = OverlayState();
    if (!snap.Initialised || width == 0U || height == 0U || snap.MenuOpen || snap.MiiPickerOpen) {
        ov.ShortcutHint = {};
        return;
    }
    strength = std::clamp(strength, 0.0F, 1.0F);
    if (strength <= 0.01F) {
        ov.ShortcutHint = {};
        return;
    }

    const auto scaledAlpha = [strength](int baseAlpha) noexcept {
        return std::clamp(static_cast<int>(std::lround(static_cast<float>(baseAlpha) * strength)), 0, 255);
    };

    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    const auto hud = ComputeCornerHudPillMetrics(h);
    ImFont* font = Detail::ResolveBodyFont(snap.Fonts, hud.FontSize);
    if (font == nullptr) font = ImGui::GetFont();
    if (font == nullptr) {
        ov.ShortcutHint = {};
        return;
    }

    const ShortcutCombo combo = snap.ActiveShortcutCombo;
    const bool isStickClick = (combo == ShortcutCombo::L3R3);
    const std::string uiLang = ActiveUiLanguageCode();
    const char* settingsText = TranslateUiCStr("Settings", uiLang);
    // Avoid rendering "??" on CJK/Cyrillic builds when neither a game font nor
    // a Switch shared system font covers the translated word (e.g. headless emu).
    if (settingsText != nullptr) {
        bool allGlyphsPresent = true;
        const auto* p = reinterpret_cast<const unsigned char*>(settingsText);
        while (*p != 0U) {
            uint32_t cp = 0U;
            if (*p < 0x80U) {
                cp = *p++;
            } else if ((*p & 0xE0U) == 0xC0U && p[1] != 0U) {
                cp = ((static_cast<uint32_t>(p[0]) & 0x1FU) << 6U) |
                     (static_cast<uint32_t>(p[1]) & 0x3FU);
                p += 2;
            } else if ((*p & 0xF0U) == 0xE0U && p[1] != 0U && p[2] != 0U) {
                cp = ((static_cast<uint32_t>(p[0]) & 0x0FU) << 12U) |
                     ((static_cast<uint32_t>(p[1]) & 0x3FU) << 6U) |
                     (static_cast<uint32_t>(p[2]) & 0x3FU);
                p += 3;
            } else if ((*p & 0xF8U) == 0xF0U && p[1] != 0U && p[2] != 0U && p[3] != 0U) {
                cp = ((static_cast<uint32_t>(p[0]) & 0x07U) << 18U) |
                     ((static_cast<uint32_t>(p[1]) & 0x3FU) << 12U) |
                     ((static_cast<uint32_t>(p[2]) & 0x3FU) << 6U) |
                     (static_cast<uint32_t>(p[3]) & 0x3FU);
                p += 4;
            } else {
                allGlyphsPresent = false;
                break;
            }
            if (cp <= 0x20U) continue;
            if (cp > 0xFFFFU || font->FindGlyphNoFallback(static_cast<ImWchar>(cp)) == nullptr) {
                allGlyphsPresent = false;
                break;
            }
        }
        if (!allGlyphsPresent) {
            settingsText = "Settings";
        }
    }
    const ImVec2 settingsSz = font->CalcTextSizeA(hud.FontSize, FLT_MAX, 0.0F, settingsText);

    const float plusSz = std::max(12.0F, std::round(hud.FontSize * 0.82F));
    const ImVec2 plusTxtSz = font->CalcTextSizeA(plusSz, FLT_MAX, 0.0F, "+");
    const float elemGap = std::max(3.5F, std::round(hud.FontSize * 0.24F));
    const float chevH = std::max(6.0F, std::round(hud.FontSize * 0.44F));
    const float chevW = std::max(4.0F, std::round(chevH * 0.72F));
    const float chevGap = std::max(5.0F, std::round(hud.FontSize * 0.38F));

    // Geometry for either custom analog-stick-click vector icons (L3 + R3)
    // or clean Switch button caps (L + R + +, L + R + -, ZL + ZR + -).
    const float stickOuterR = std::max(10.5F, std::round(hud.FontSize * 0.64F));
    const float stickIconW = stickOuterR * 2.0F + 4.0F;
    const float capH = std::max(16.0F, std::round(hud.FontSize * 1.12F));
    const float capFontSz = std::max(10.0F, std::round(capH * 0.62F));
    const auto capWidthFor = [&](const char* lbl, bool circular) noexcept -> float {
        if (circular) return capH;
        const float tw = font->CalcTextSizeA(capFontSz, FLT_MAX, 0.0F, lbl).x;
        return std::round(std::max(capH * 1.32F, tw + capH * 0.54F));
    };

    struct ComboCapSpec {
        const char* Label = "";
        bool Circular = false;
        bool IsPlusSymbol = false;
    };
    std::array<ComboCapSpec, 3> capSpecs{};
    size_t capCount = 0U;
    if (combo == ShortcutCombo::LRPlus) {
        capSpecs[capCount++] = {"L", false, false};
        capSpecs[capCount++] = {"R", false, false};
        capSpecs[capCount++] = {"+", true, true};
    } else if (combo == ShortcutCombo::LRMinus) {
        capSpecs[capCount++] = {"L", false, false};
        capSpecs[capCount++] = {"R", false, false};
        capSpecs[capCount++] = {"-", true, false};
    } else if (combo == ShortcutCombo::ZlZrMinus) {
        capSpecs[capCount++] = {"ZL", false, false};
        capSpecs[capCount++] = {"ZR", false, false};
        capSpecs[capCount++] = {"-", true, false};
    }

    float comboW = 0.0F;
    if (isStickClick) {
        comboW = stickIconW + elemGap + plusTxtSz.x + elemGap + stickIconW;
    } else {
        for (size_t i = 0U; i < capCount; ++i) {
            comboW += capWidthFor(capSpecs[i].Label, capSpecs[i].Circular);
            if (i + 1U < capCount) {
                comboW += elemGap + plusTxtSz.x + elemGap;
            }
        }
    }

    const float pillH = isStickClick
                            ? std::max(hud.PillHeight, std::round(stickOuterR * 2.48F + hud.PadY * 1.6F))
                            : std::max(hud.PillHeight, std::round(capH + hud.PadY * 2.0F));
    const float pillW = std::round(hud.PadX * 2.0F + comboW + chevGap + chevW + chevGap + settingsSz.x);

    // Place cleanly in the corner; stack vertically above any FPS/GPU pills
    // occupying that corner and record the exact corner stack height and right
    // edge so update/status toasts always stack cleanly clear of this pill.
    float pMinX = hud.MarginX;
    float pMinY = std::round(h - hud.MarginY - pillH);
    bool placedBottomLeft = false;
    if (topLeft) {
        pMinX = hud.MarginX;
        pMinY = hud.MarginY;
    } else if (snap.FpsCounterPosition == 2) {
        pMinX = std::round(w - hud.MarginX - pillW);
        pMinY = std::round(h - hud.MarginY - hud.PillHeight - hud.Gap - pillH);
    } else {
        float blStack = 0.0F;
        if (snap.FpsCounterPosition == 1) blStack += hud.PillHeight + hud.Gap;
        if (snap.GpuTime) blStack += hud.PillHeight + hud.Gap;
        pMinX = hud.MarginX;
        pMinY = std::round(h - hud.MarginY - blStack - pillH);
        placedBottomLeft = true;
    }
    pMinX = std::clamp(pMinX, hud.MarginX, std::max(hud.MarginX, w - hud.MarginX - pillW));
    pMinY = std::max(hud.MarginY, pMinY);
    if (topLeft) {
        ov.ShortcutHint = {0.0F, 0.0F, pillH + hud.Gap};
    } else if (placedBottomLeft) {
        ov.ShortcutHint = {pillH + hud.Gap, pMinX + pillW, 0.0F};
    } else {
        ov.ShortcutHint = {};
    }

    const ImVec2 pMin(pMinX, pMinY);
    const ImVec2 pMax(pMin.x + pillW, pMin.y + pillH);
    const float radius = std::min(pillH * 0.42F, hud.PillHeight * 0.42F);
    const float midY = (pMin.y + pMax.y) * 0.5F;

    ImDrawList* list = ImGui::GetForegroundDrawList();
    list->AddRectFilled(pMin, pMax, IM_COL32(16, 22, 34, scaledAlpha(196)), radius);
    list->AddRect(pMin, pMax, IM_COL32(255, 255, 255, scaledAlpha(62)), radius, 0, 1.0F);

    const ImU32 shadowCol = IM_COL32(0, 0, 0, scaledAlpha(200));
    const ImU32 accentCol = IM_COL32(150, 208, 255, scaledAlpha(245));
    const ImU32 plusCol = IM_COL32(198, 212, 232, scaledAlpha(225));
    const ImU32 labelCol = IM_COL32(240, 246, 255, scaledAlpha(250));

    auto drawPlusSep = [&](float px) {
        const float py = std::round(midY - plusSz * 0.50F);
        list->AddText(font, plusSz, ImVec2(px + 1.0F, py + 1.0F), shadowCol, "+");
        list->AddText(font, plusSz, ImVec2(px, py), plusCol, "+");
    };

    auto drawStickClickIcon = [&](float leftX, const char* label) {
        const float cx = std::round(leftX + stickIconW * 0.5F);
        const float cy = std::round(midY + stickOuterR * 0.16F);
        const float capR = std::round(stickOuterR * 0.78F);

        // Downward press chevron + top press-in arc ticks signifying "click stick in".
        const float triH = std::max(3.5F, std::round(stickOuterR * 0.28F));
        const float triW = std::max(6.0F, std::round(triH * 1.75F));
        const float tipY = std::round(cy - stickOuterR - 0.5F);
        const float baseY = tipY - triH;
        list->AddTriangleFilled(ImVec2(cx + 0.5F, tipY + 1.0F),
                                ImVec2(cx - triW * 0.5F + 0.5F, baseY + 1.0F),
                                ImVec2(cx + triW * 0.5F + 0.5F, baseY + 1.0F),
                                IM_COL32(0, 0, 0, scaledAlpha(170)));
        list->AddTriangleFilled(ImVec2(cx, tipY),
                                ImVec2(cx - triW * 0.5F, baseY),
                                ImVec2(cx + triW * 0.5F, baseY),
                                accentCol);
        const float arcR = stickOuterR + 1.6F;
        const float arcStroke = std::max(1.1F, stickOuterR * 0.095F);
        const ImU32 arcCol = IM_COL32(150, 208, 255, scaledAlpha(165));
        list->PathClear();
        list->PathArcTo(ImVec2(cx, cy), arcR, -2.58F, -2.02F, 8);
        list->PathStroke(arcCol, 0, arcStroke);
        list->PathClear();
        list->PathArcTo(ImVec2(cx, cy), arcR, -1.12F, -0.56F, 8);
        list->PathStroke(arcCol, 0, arcStroke);

        // Circular analog stick base rim + subtle drop shadow.
        list->AddCircleFilled(ImVec2(cx, cy + 1.4F), stickOuterR, IM_COL32(0, 0, 0, scaledAlpha(115)), 24);
        list->AddCircleFilled(ImVec2(cx, cy), stickOuterR, IM_COL32(26, 33, 46, scaledAlpha(248)), 24);
        list->AddCircle(ImVec2(cx, cy), stickOuterR, IM_COL32(196, 212, 236, scaledAlpha(215)), 24,
                        std::max(1.2F, stickOuterR * 0.105F));

        // Raised inner stick cap dome + upper highlight bevel.
        list->AddCircleFilled(ImVec2(cx, cy), capR, IM_COL32(62, 74, 94, scaledAlpha(255)), 24);
        list->PathClear();
        list->PathArcTo(ImVec2(cx, cy), std::max(1.0F, capR - 0.8F), -2.55F, -0.59F, 12);
        list->PathStroke(IM_COL32(255, 255, 255, scaledAlpha(125)), 0, std::max(1.0F, stickOuterR * 0.085F));
        list->AddCircle(ImVec2(cx, cy), capR, IM_COL32(236, 244, 255, scaledAlpha(205)), 24,
                        std::max(1.0F, stickOuterR * 0.085F));

        // Crisp L3 / R3 text centered inside the stick cap.
        float lblSz = std::max(9.5F, std::round(capR * 1.24F));
        ImVec2 lSz = font->CalcTextSizeA(lblSz, FLT_MAX, 0.0F, label);
        const float maxLblW = capR * 1.66F;
        if (lSz.x > maxLblW && lSz.x > 0.0F) {
            lblSz = std::max(8.5F, lblSz * (maxLblW / lSz.x));
            lSz = font->CalcTextSizeA(lblSz, FLT_MAX, 0.0F, label);
        }
        const ImVec2 lPos(std::round(cx - lSz.x * 0.5F), std::round(cy - lblSz * 0.50F));
        list->AddText(font, lblSz, ImVec2(lPos.x + 0.8F, lPos.y + 0.8F), IM_COL32(0, 0, 0, scaledAlpha(200)), label);
        list->AddText(font, lblSz, lPos, IM_COL32(255, 255, 255, scaledAlpha(255)), label);
    };

    auto drawComboCap = [&](float leftX, const ComboCapSpec& spec) -> float {
        const float cw = capWidthFor(spec.Label, spec.Circular);
        const float cx = std::round(leftX + cw * 0.5F);
        const float cy = std::round(midY);
        const ImU32 fillCol = IM_COL32(52, 62, 80, scaledAlpha(245));
        const ImU32 rimCol = IM_COL32(226, 236, 250, scaledAlpha(220));
        const ImU32 inkCol = IM_COL32(255, 255, 255, scaledAlpha(255));
        const float stroke = std::max(1.1F, capH * 0.075F);
        if (spec.Circular) {
            const float r = capH * 0.48F;
            list->AddCircleFilled(ImVec2(cx, cy + 1.2F), r, IM_COL32(0, 0, 0, scaledAlpha(110)), 20);
            list->AddCircleFilled(ImVec2(cx, cy), r, fillCol, 20);
            list->AddCircle(ImVec2(cx, cy), r, rimCol, 20, stroke);
            const float arm = r * 0.46F;
            const float thick = std::max(1.6F, r * 0.22F);
            list->AddRectFilled(ImVec2(cx - arm, cy - thick * 0.5F),
                                ImVec2(cx + arm, cy + thick * 0.5F), inkCol, thick * 0.35F);
            if (spec.IsPlusSymbol) {
                list->AddRectFilled(ImVec2(cx - thick * 0.5F, cy - arm),
                                    ImVec2(cx + thick * 0.5F, cy + arm), inkCol, thick * 0.35F);
            }
        } else {
            const float halfH = capH * 0.46F;
            const ImVec2 bMin(std::round(leftX), std::round(cy - halfH));
            const ImVec2 bMax(std::round(leftX + cw), std::round(cy + halfH));
            const float bRad = halfH * 0.65F;
            list->AddRectFilled(ImVec2(bMin.x, bMin.y + 1.2F), ImVec2(bMax.x, bMax.y + 1.2F),
                                IM_COL32(0, 0, 0, scaledAlpha(110)), bRad);
            list->AddRectFilled(bMin, bMax, fillCol, bRad);
            list->AddRect(bMin, bMax, rimCol, bRad, 0, stroke);
            const ImVec2 tSz = font->CalcTextSizeA(capFontSz, FLT_MAX, 0.0F, spec.Label);
            const ImVec2 tPos(std::round(cx - tSz.x * 0.5F), std::round(cy - capFontSz * 0.50F));
            list->AddText(font, capFontSz, ImVec2(tPos.x + 0.8F, tPos.y + 0.8F), shadowCol, spec.Label);
            list->AddText(font, capFontSz, tPos, inkCol, spec.Label);
        }
        return cw;
    };

    float x = std::round(pMin.x + hud.PadX);
    if (isStickClick) {
        drawStickClickIcon(x, "L3");
        x += stickIconW + elemGap;
        drawPlusSep(x);
        x += plusTxtSz.x + elemGap;
        drawStickClickIcon(x, "R3");
        x += stickIconW + chevGap;
    } else {
        for (size_t i = 0U; i < capCount; ++i) {
            x += drawComboCap(x, capSpecs[i]);
            if (i + 1U < capCount) {
                x += elemGap;
                drawPlusSep(x);
                x += plusTxtSz.x + elemGap;
            }
        }
        x += chevGap;
    }

    const float cy = std::round(midY);
    list->AddTriangleFilled(ImVec2(x + chevW + 1.0F, cy + 1.0F),
                            ImVec2(x + 1.0F, cy - chevH * 0.5F + 1.0F),
                            ImVec2(x + 1.0F, cy + chevH * 0.5F + 1.0F),
                            IM_COL32(0, 0, 0, scaledAlpha(170)));
    list->AddTriangleFilled(ImVec2(x + chevW, cy),
                            ImVec2(x, cy - chevH * 0.5F),
                            ImVec2(x, cy + chevH * 0.5F),
                            accentCol);
    x += chevW + chevGap;

    const float sx = std::round(x);
    const float textY = std::round(midY - hud.FontSize * 0.50F);
    list->AddText(font, hud.FontSize, ImVec2(sx + 1.0F, textY + 1.0F), shadowCol, settingsText);
    list->AddText(font, hud.FontSize, ImVec2(sx, textY), labelCol, settingsText);
}


namespace {

// TitleOverlayCanvas over the host interface's background draw list: under
// the settings menu, toasts and hints, over the game picture.
class ImGuiTitleOverlayCanvas final : public StarboardCtr::TitleOverlayCanvas {
  public:
    ImGuiTitleOverlayCanvas(const Detail::OverlayRuntimeSnapshot& snap, OverlayLocalState& ov,
                            float width, float height)
        : mSnap(snap), mOv(ov), mList(ImGui::GetBackgroundDrawList()), mWidth(width), mHeight(height) {}

    [[nodiscard]] float Width() const noexcept override { return mWidth; }
    [[nodiscard]] float Height() const noexcept override { return mHeight; }

    void FillRect(const StarboardCtr::TitleOverlayRect& rect, uint32_t colour, float rounding) override {
        if (!rect.Valid()) return;
        mList->AddRectFilled(ImVec2(rect.X, rect.Y), ImVec2(rect.X + rect.W, rect.Y + rect.H), colour, rounding);
    }
    void FillRectCorners(const StarboardCtr::TitleOverlayRect& rect, uint32_t colour, float rounding,
                         uint32_t corners) override {
        if (!rect.Valid()) return;
        namespace Corner = StarboardCtr::TitleOverlayCorner;
        ImDrawFlags flags = ImDrawFlags_RoundCornersNone;
        if ((corners & Corner::All) != 0U) {
            flags = 0;
            if ((corners & Corner::TopLeft) != 0U) flags |= ImDrawFlags_RoundCornersTopLeft;
            if ((corners & Corner::TopRight) != 0U) flags |= ImDrawFlags_RoundCornersTopRight;
            if ((corners & Corner::BottomLeft) != 0U) flags |= ImDrawFlags_RoundCornersBottomLeft;
            if ((corners & Corner::BottomRight) != 0U) flags |= ImDrawFlags_RoundCornersBottomRight;
        }
        mList->AddRectFilled(ImVec2(rect.X, rect.Y), ImVec2(rect.X + rect.W, rect.Y + rect.H), colour, rounding,
                             flags);
    }
    void StrokeRect(const StarboardCtr::TitleOverlayRect& rect, uint32_t colour, float rounding,
                    float thickness) override {
        if (!rect.Valid()) return;
        mList->AddRect(ImVec2(rect.X, rect.Y), ImVec2(rect.X + rect.W, rect.Y + rect.H), colour, rounding, 0,
                       thickness);
    }
    void FillCircle(float cx, float cy, float radius, uint32_t colour) override {
        if (radius > 0.0F) mList->AddCircleFilled(ImVec2(cx, cy), radius, colour, 48);
    }
    void StrokeCircle(float cx, float cy, float radius, uint32_t colour, float thickness) override {
        if (radius > 0.0F) mList->AddCircle(ImVec2(cx, cy), radius, colour, 64, thickness);
    }
    void FillTriangle(float ax, float ay, float bx, float by, float cx, float cy, uint32_t colour) override {
        mList->AddTriangleFilled(ImVec2(ax, ay), ImVec2(bx, by), ImVec2(cx, cy), colour);
    }

    [[nodiscard]] StarboardCtr::TitleOverlaySize MeasureText(StarboardCtr::TitleOverlayFont font, float size,
                                                             std::string_view text) override {
        ImFont* used = Font(font, size, text);
        if (used == nullptr || text.empty()) return {0.0F, size};
        const ImVec2 measured = used->CalcTextSizeA(size, 1.0e9F, 0.0F, text.data(), text.data() + text.size());
        return {measured.x + (HeadingInBodyFont(font, text) ? HeadingShift(size) : 0.0F), measured.y};
    }
    void Text(StarboardCtr::TitleOverlayFont font, float size, float x, float y, uint32_t colour,
              std::string_view text, float wrapWidth) override {
        ImFont* used = Font(font, size, text);
        if (used == nullptr || text.empty()) return;
        mList->AddText(used, size, ImVec2(std::round(x), std::round(y)), colour, text.data(),
                       text.data() + text.size(), wrapWidth > 0.0F ? wrapWidth : 0.0F);
        if (HeadingInBodyFont(font, text)) {
            // The body face has one weight: a second pass makes the heading.
            mList->AddText(used, size, ImVec2(std::round(x) + HeadingShift(size), std::round(y)), colour,
                           text.data(), text.data() + text.size(), wrapWidth > 0.0F ? wrapWidth : 0.0F);
        }
    }

    void Image(uint32_t texture, const StarboardCtr::TitleOverlayRect& rect, float u0, float v0, float u1,
               float v1, uint32_t tint) override {
        if (texture == 0U || !rect.Valid()) return;
        mList->AddImage((ImTextureID)(uintptr_t)texture, ImVec2(rect.X, rect.Y),
                        ImVec2(rect.X + rect.W, rect.Y + rect.H), ImVec2(u0, v0), ImVec2(u1, v1), tint);
    }

    void ButtonGlyph(uint32_t button, float cx, float cy, float size, float alpha) override {
        namespace B = StarboardCtr::TitleOverlayButton;
        const ImU32 bg = Detail::ScaleOverlayAlpha(IM_COL32(255, 255, 255, 255), alpha);
        const ImU32 ink = Detail::ScaleOverlayAlpha(IM_COL32(36, 30, 24, 255), alpha);
        const ImVec2 centre(std::round(cx), std::round(cy));
        const char* round = button == B::A ? "A" : button == B::B ? "B" : button == B::X ? "X"
                            : button == B::Y ? "Y" : button == B::Plus ? "+" : button == B::Minus ? "-" : nullptr;
        if (round != nullptr) {
            Detail::DrawOverlayButtonBadge(mList, mSnap.Fonts, centre, size, round, bg, ink);
            return;
        }
        const char* cap = button == B::L ? "L" : button == B::R ? "R" : button == B::ZL ? "ZL"
                          : button == B::ZR ? "ZR" : button == B::L3 ? "L3" : button == B::R3 ? "R3" : nullptr;
        if (cap != nullptr) {
            Detail::DrawOverlayWideCapBadge(mList, mSnap.Fonts, centre, size, cap, bg, ink);
            return;
        }
        // Directions: a round badge with an arrow head.
        const float r = size * 0.46F;
        mList->AddCircleFilled(centre, r, bg, 28);
        mList->AddCircle(centre, r - std::max(1.5F, size * 0.075F) * 0.35F, ink, 28, std::max(1.5F, size * 0.075F));
        const float a = r * 0.5F;
        float dx = 0.0F;
        float dy = 0.0F;
        if (button == B::Up) dy = -1.0F;
        else if (button == B::Down) dy = 1.0F;
        else if (button == B::Left) dx = -1.0F;
        else if (button == B::Right) dx = 1.0F;
        else return;
        const ImVec2 tip(centre.x + dx * a, centre.y + dy * a);
        const ImVec2 left(centre.x - dx * a * 0.6F - dy * a, centre.y - dy * a * 0.6F - dx * a);
        const ImVec2 right(centre.x - dx * a * 0.6F + dy * a, centre.y - dy * a * 0.6F + dx * a);
        mList->AddTriangleFilled(tip, left, right, ink);
    }

    void ScreenRegion(const StarboardCtr::TitleOverlayScreenRegion& region) override {
        if (!region.Valid() || mOv.TitleOverlayRegionCount >= mOv.TitleOverlayRegions.size()) return;
        mOv.TitleOverlayRegions[mOv.TitleOverlayRegionCount++] = region;
    }

  private:
    [[nodiscard]] static bool HasAllOverlayFontGlyphs(ImFont* font, std::string_view text) noexcept {
        if (font == nullptr || text.empty()) return true;
        const auto* p = reinterpret_cast<const unsigned char*>(text.data());
        const auto* end = p + text.size();
        while (p < end) {
            uint32_t cp = 0U;
            if (*p < 0x80U) {
                cp = *p++;
            } else if ((*p & 0xE0U) == 0xC0U && p + 1 < end) {
                cp = ((static_cast<uint32_t>(p[0]) & 0x1FU) << 6U) | (static_cast<uint32_t>(p[1]) & 0x3FU);
                p += 2;
            } else if ((*p & 0xF0U) == 0xE0U && p + 2 < end) {
                cp = ((static_cast<uint32_t>(p[0]) & 0x0FU) << 12U) |
                     ((static_cast<uint32_t>(p[1]) & 0x3FU) << 6U) |
                     (static_cast<uint32_t>(p[2]) & 0x3FU);
                p += 3;
            } else if ((*p & 0xF8U) == 0xF0U && p + 3 < end) {
                cp = ((static_cast<uint32_t>(p[0]) & 0x07U) << 18U) |
                     ((static_cast<uint32_t>(p[1]) & 0x3FU) << 12U) |
                     ((static_cast<uint32_t>(p[2]) & 0x3FU) << 6U) |
                     (static_cast<uint32_t>(p[3]) & 0x3FU);
                p += 4;
            } else {
                return false;
            }
            if (cp <= 0x20U) continue;
            if (cp > 0xFFFFU || font->FindGlyphNoFallback(static_cast<ImWchar>(cp)) == nullptr) {
                return false;
            }
        }
        return true;
    }

    // Headings follow the menu theme, like the settings menu's own title:
    // the game's big bitmap letters only where the theme asks for them and the
    // game font actually carries every glyph, else the sharp body face drawn
    // as a heading.
    [[nodiscard]] bool HeadingInBodyFont(StarboardCtr::TitleOverlayFont font, std::string_view text) const {
        if (font != StarboardCtr::TitleOverlayFont::Title || mSnap.Fonts.Body == nullptr) return false;
        if (!StarboardCtr::GetTitleHooks().MenuTheme.UseGameOverlayTitleFont) return true;
        ImFont* titleFont = mSnap.Fonts.Title != nullptr ? mSnap.Fonts.Title : mSnap.Fonts.Text;
        return titleFont != nullptr && !HasAllOverlayFontGlyphs(titleFont, text);
    }
    [[nodiscard]] static float HeadingShift(float size) { return std::max(1.0F, std::round(size * 0.04F)); }

    [[nodiscard]] ImFont* Font(StarboardCtr::TitleOverlayFont font, float size, std::string_view text) const {
        const Detail::OverlayFonts& fonts = mSnap.Fonts;
        if (font == StarboardCtr::TitleOverlayFont::GameText) {
            if (fonts.Text != nullptr && (fonts.Body == nullptr || HasAllOverlayFontGlyphs(fonts.Text, text))) {
                return fonts.Text;
            }
        }
        if (font == StarboardCtr::TitleOverlayFont::Title && !HeadingInBodyFont(font, text)) {
            if (fonts.Title != nullptr && (fonts.Body == nullptr || HasAllOverlayFontGlyphs(fonts.Title, text))) {
                return fonts.Title;
            }
            if (fonts.Text != nullptr && (fonts.Body == nullptr || HasAllOverlayFontGlyphs(fonts.Text, text))) {
                return fonts.Text;
            }
        }
        ImFont* body = Detail::ResolveBodyFont(fonts, size);
        return body != nullptr ? body : ImGui::GetFont();
    }

    Detail::OverlayRuntimeSnapshot mSnap;
    OverlayLocalState& mOv;
    ImDrawList* mList;
    float mWidth;
    float mHeight;
};

} // namespace

void DrawTitleOverlay(uint32_t width, uint32_t height, double seconds, float visualAlpha) {
    const auto snap = Detail::SnapshotForOverlay(); auto& ov = OverlayState();
    ov.TitleOverlayRegionCount = 0U;
    ov.TitleOverlayVisualAlpha = std::clamp(visualAlpha, 0.0F, 1.0F);
    const auto& provider = StarboardCtr::GetTitleHooks().NativeOverlay;
    if (!provider.Enabled() || width == 0U || height == 0U) return;
    ImGuiTitleOverlayCanvas canvas(snap, ov, static_cast<float>(width), static_cast<float>(height));
    provider.Draw(canvas, seconds);
}

void ClearTitleOverlayScreenRegions() {
    OverlayState().TitleOverlayRegionCount = 0U;
}

std::span<const StarboardCtr::TitleOverlayScreenRegion> TitleOverlayScreenRegions() {
    const auto& ov = OverlayState();
    return {ov.TitleOverlayRegions.data(), ov.TitleOverlayRegionCount};
}

void DrawCutsceneSkipOverlay(uint32_t width, uint32_t height,
                             const StarboardCtr::CutsceneSkipFrameState& state,
                             double seconds) {
    const auto snap = Detail::SnapshotForOverlay();
    auto& ov = OverlayState();
    const float alpha = std::clamp(state.Alpha, 0.0F, 1.0F);
    if (!snap.Initialised || snap.MenuOpen || snap.MiiPickerOpen ||
        width == 0U || height == 0U || !state.Visible ||
        alpha <= StarboardCtr::CutsceneSkipController::kVisibleAlphaEpsilon) {
        ov.CutsceneSkipPill = {};
        return;
    }

    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    const float s = h / 720.0F;
    const auto hud = ComputeCornerHudPillMetrics(h);
    const float baseFontSz = std::max(14.0F, std::round(19.0F * s));
    ImFont* font = Detail::ResolveBodyFont(snap.Fonts, baseFontSz);
    if (font == nullptr) font = ImGui::GetFont();
    if (font == nullptr) {
        ov.CutsceneSkipPill = {};
        return;
    }

    const char* labelKey = StarboardCtr::CutsceneSkipLabelKey(state);
    const std::string uiLang = ActiveUiLanguageCode();
    const char* labelText = TranslateUiCStr(labelKey, uiLang);
    if (labelText == nullptr || labelText[0] == '\0' || !FontHasAllUtf8Glyphs(font, labelText)) {
        labelText = labelKey;
    }

    const ImVec2 baseTextSz = font->CalcTextSizeA(baseFontSz, FLT_MAX, 0.0F, labelText);
    const auto layout = StarboardCtr::ComputeCutsceneSkipPillLayout(
        w, h, baseTextSz.x, alpha, snap.FpsCounterPosition == 2,
        hud.PillHeight, hud.MarginY, hud.Gap);
    if (!layout.Valid()) {
        ov.CutsceneSkipPill = {};
        return;
    }
    ov.CutsceneSkipPill = layout;

    const auto scaledAlpha = [alpha](int baseAlpha) noexcept {
        return std::clamp(static_cast<int>(std::lround(static_cast<float>(baseAlpha) * alpha)), 0, 255);
    };

    // Resolve per-cutscene / per-game accent color (falling back cleanly to
    // active title MenuTheme.SelectRim), lifting very dark rims so borders and
    // circular hold progress arcs remain vivid on dark glass.
    const auto& titleHooks = StarboardCtr::GetTitleHooks();
    const uint32_t themeAccent = StarboardCtr::ResolveCutsceneSkipAccentRgba32(
        state.AccentRgba32, titleHooks.CutsceneSkip.AccentRgba32,
        titleHooks.MenuTheme.SelectRim);
    int accR = static_cast<int>(themeAccent & 0xFFU);
    int accG = static_cast<int>((themeAccent >> 8U) & 0xFFU);
    int accB = static_cast<int>((themeAccent >> 16U) & 0xFFU);
    const float accLuma = 0.299F * static_cast<float>(accR) +
                          0.587F * static_cast<float>(accG) +
                          0.114F * static_cast<float>(accB);
    if (accLuma < 110.0F) {
        accR = std::min(255, accR + (255 - accR) / 2);
        accG = std::min(255, accG + (255 - accG) / 2);
        accB = std::min(255, accB + (255 - accB) / 2);
    }

    const float holdFrac = state.Skipping ? 1.0F : std::clamp(state.HoldProgress, 0.0F, 1.0F);
    const bool isHoldMode = state.Mode == StarboardCtr::CutsceneSkipTriggerMode::HoldPlus;
    float borderPulse = 1.0F;
    if (!state.Skipping) {
        if (isHoldMode) {
            const float idlePulse = 0.48F + 0.20F * static_cast<float>(std::sin(seconds * 3.2));
            borderPulse = idlePulse + (1.0F - idlePulse) * holdFrac;
        } else {
            borderPulse = 0.64F + 0.36F * static_cast<float>(std::sin(seconds * 4.5));
        }
    }

    const ImVec2 pMin(layout.X, layout.Y);
    const ImVec2 pMax(layout.X + layout.W, layout.Y + layout.H);
    const float radius = layout.Rounding;

    ImDrawList* list = ImGui::GetForegroundDrawList();
    // 1. Soft elevation shadow.
    list->AddRectFilled(
        ImVec2(pMin.x + 2.0F * s, pMin.y + 3.0F * s),
        ImVec2(pMax.x + 2.0F * s, pMax.y + 3.0F * s),
        IM_COL32(4, 8, 14, scaledAlpha(164)), radius);

    // 2. Dark translucent native Switch pill body + subtle hold glow wash.
    list->AddRectFilled(pMin, pMax, IM_COL32(14, 20, 32, scaledAlpha(226)), radius);
    if (isHoldMode && holdFrac > 0.005F) {
        const int washAlpha = scaledAlpha(static_cast<int>(std::lround(34.0F * holdFrac)));
        list->AddRectFilled(pMin, pMax, IM_COL32(accR, accG, accB, washAlpha), radius);
    }

    // 3. Subtle pulsing accent rim.
    const float borderThickness =
        std::max(1.5F, ((isHoldMode ? (1.8F + 0.7F * holdFrac) : 2.1F) * s));
    const int rimAlpha = scaledAlpha(static_cast<int>(std::lround(238.0F * borderPulse)));
    list->AddRect(pMin, pMax, IM_COL32(accR, accG, accB, rimAlpha), radius, 0, borderThickness);

    // 4. HoldPlus progress ring track + clockwise animated arc around (+) badge.
    const ImVec2 badgeCentre(layout.BadgeCenterX, layout.BadgeCenterY);
    if (isHoldMode) {
        const float trackStroke = std::max(1.6F, 2.0F * s);
        list->AddCircle(badgeCentre, layout.RingRadius, IM_COL32(255, 255, 255, scaledAlpha(54)), 36,
                        trackStroke);
        if (holdFrac > 0.005F) {
            constexpr float kHalfPi = 1.57079632679F;
            constexpr float kTwoPi = 6.28318530718F;
            const float arcStroke = std::max(2.2F, 2.8F * s);
            const int segs = std::max(8, static_cast<int>(std::ceil(36.0F * holdFrac)));
            list->PathClear();
            list->PathArcTo(badgeCentre, layout.RingRadius, -kHalfPi, -kHalfPi + kTwoPi * holdFrac, segs);
            list->PathStroke(IM_COL32(accR, accG, accB, scaledAlpha(252)), 0, arcStroke);
        }
    }

    // 5. Crisp circular Switch (+) button badge with alpha-safe shadow.
    const float pressScale = state.PlusHeld ? 0.94F : 1.0F;
    const float badgeRadius = layout.BadgeSize * (isHoldMode ? 0.42F : 0.46F) * pressScale;
    const float badgeStroke = std::max(1.2F, layout.BadgeSize * 0.072F);
    list->AddCircleFilled(
        ImVec2(badgeCentre.x, badgeCentre.y + std::max(1.0F, 1.4F * s)),
        badgeRadius, IM_COL32(0, 0, 0, scaledAlpha(96)), 28);
    list->AddCircleFilled(badgeCentre, badgeRadius, IM_COL32(252, 254, 255, scaledAlpha(255)), 28);
    list->AddCircle(badgeCentre, badgeRadius - badgeStroke * 0.35F,
                    IM_COL32(34, 42, 56, scaledAlpha(248)), 28, badgeStroke);
    const float arm = badgeRadius * 0.48F;
    const float thick = std::max(1.6F, badgeRadius * 0.24F);
    const ImU32 plusInk = IM_COL32(26, 34, 48, scaledAlpha(255));
    list->AddRectFilled(
        ImVec2(badgeCentre.x - arm, badgeCentre.y - thick * 0.5F),
        ImVec2(badgeCentre.x + arm, badgeCentre.y + thick * 0.5F), plusInk, thick * 0.35F);
    list->AddRectFilled(
        ImVec2(badgeCentre.x - thick * 0.5F, badgeCentre.y - arm),
        ImVec2(badgeCentre.x + thick * 0.5F, badgeCentre.y + arm), plusInk, thick * 0.35F);

    // 6. Auto-fitted localized label with soft drop shadow.
    float drawFontSz = layout.FontSize;
    ImVec2 drawTextSz = baseTextSz;
    if (drawTextSz.x > layout.TextMaxW && drawTextSz.x > 0.0F) {
        drawFontSz = std::max(11.5F * s, layout.FontSize * (layout.TextMaxW / drawTextSz.x));
        drawTextSz = font->CalcTextSizeA(drawFontSz, FLT_MAX, 0.0F, labelText);
    }
    const ImVec2 textPos(std::round(layout.TextX),
                         std::round(layout.BadgeCenterY - drawTextSz.y * 0.52F));
    list->AddText(font, drawFontSz, ImVec2(textPos.x + 1.0F, textPos.y + 1.0F),
                  IM_COL32(0, 0, 0, scaledAlpha(190)), labelText);
    list->AddText(font, drawFontSz, textPos, IM_COL32(246, 250, 255, scaledAlpha(252)), labelText);
}

StarboardCtr::CutsceneSkipPillLayout LastCutsceneSkipPillLayout() noexcept {
    return OverlayState().CutsceneSkipPill;
}

ImFont* ResolveMenuBodyFont(float size) {
    return Detail::ResolveBodyFont(Detail::SnapshotForOverlay().Fonts, size);
}

void DrawMenuBodyText(ImDrawList* list, float size, float x, float y,
                      uint32_t colour, const char* text) {
    Detail::DrawOverlayBodyText(list, Detail::SnapshotForOverlay().Fonts, size, ImVec2(x, y), static_cast<ImU32>(colour), text);
}

bool ButtonHintsOn() {
    const auto snap = Detail::SnapshotForOverlay();
    return snap.Initialised && snap.ButtonHints;
}
bool ButtonHintsAnimating() {
    const auto snap = Detail::SnapshotForOverlay();
    const auto& ov = OverlayState();
    if (!snap.Initialised) return false;
    if (ov.HintHeld != 0U) return true;
    const auto now = std::chrono::steady_clock::now();
    for (const auto& released : ov.HintReleased) {
        if (released.has_value() &&
            std::chrono::duration<float>(now - *released).count() <= 0.25F) {
            return true;
        }
    }
    return false;
}

float TitleOverlayVisualAlphaValue() noexcept {
    return OverlayState().TitleOverlayVisualAlpha;
}

} // namespace Sm3dlNativeGame::SettingsMenuRuntime
