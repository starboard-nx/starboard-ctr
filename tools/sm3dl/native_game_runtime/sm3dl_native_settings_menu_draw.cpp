#include "sm3dl_native_settings_menu_state_internal.h"
#include "starboard_controller_diagram.h"
#include "starboard_ui_i18n.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame::SettingsMenuRuntime {
namespace {

using namespace SettingsMenu;
using namespace Detail;

std::string FormatTexturePackMetaLine(const Sm3dl::Renderer::AzaharDiscoveredTexturePack& entry,
                                      std::string_view uiLang) {
    std::string meta;
    if (!entry.Author.empty()) {
        meta += "by ";
        meta += entry.Author;
    }
    if (!entry.Version.empty()) {
        if (!meta.empty()) meta += "  ";
        const char first = entry.Version.front();
        if (first != 'v' && first != 'V') {
            meta.push_back('v');
        }
        meta += entry.Version;
    }
    if (entry.TextureCount > 0U) {
        if (!meta.empty()) meta += "  -  ";
        meta += std::to_string(entry.TextureCount);
        meta += (entry.TextureCount == 1U ? " texture" : " textures");
    }
    if (!entry.UseNewHash) {
        if (meta.empty()) {
            meta = TranslateUiCStr("Legacy hash", uiLang);
        } else {
            meta += " (Legacy)";
        }
    }
    if (meta.empty()) {
        meta = entry.Id;
    }
    return meta;
}

bool HasAllNativeTitleGlyphs(const GameFonts& fonts, std::string_view text) noexcept {
    if (fonts.Title == nullptr || fonts.TitleNativeGlyphs.empty() || text.empty()) return false;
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
            ++p;
            continue;
        }
        if (cp <= 0x20U) continue;
        if (!std::binary_search(fonts.TitleNativeGlyphs.begin(), fonts.TitleNativeGlyphs.end(), cp)) {
            return false;
        }
    }
    return true;
}

void ResolveSettingsTitleHeading(const GameFonts& fonts, bool wantGameTitleFont, std::string_view rawTitle,
                                 std::string& outTitle, ImFont*& outFont) {
    outTitle.assign(rawTitle);
    if (wantGameTitleFont && fonts.Title != nullptr) {
        if (HasAllNativeTitleGlyphs(fonts, rawTitle)) {
            outFont = fonts.Title;
            return;
        }
        // Uppercase-only game logo fonts (e.g. BCFNTs containing A-Z but only a
        // subset of lowercase letters) can still render the full heading cleanly
        // in uppercase instead of mixing in ProggyClean fallback letters.
        std::string upper(rawTitle);
        bool changed = false;
        for (char& ch : upper) {
            if (ch >= 'a' && ch <= 'z') {
                ch = static_cast<char>(ch - 'a' + 'A');
                changed = true;
            }
        }
        if (changed && HasAllNativeTitleGlyphs(fonts, upper)) {
            outTitle = std::move(upper);
            outFont = fonts.Title;
            return;
        }
    }
    outFont = fonts.Body != nullptr ? fonts.Body : (fonts.Text != nullptr ? fonts.Text : fonts.Title);
}

bool HasAllFontGlyphs(ImFont* font, std::string_view text) noexcept {
    if (font == nullptr || text.empty()) return false;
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

const char* TranslateButtonMapActionLabel(const char* rawLabel, std::string_view uiLang) noexcept {
    if (rawLabel == nullptr) return "";
    // Keep 3DS hardware button names "Select" / "Start" verbatim instead of
    // resolving "Select" to the localised menu footer verb ("Choose").
    const std::string_view view(rawLabel);
    if (view == "Select" || view == "Start") {
        return rawLabel;
    }
    return TranslateUiCStr(rawLabel, uiLang);
}

const char* NativeLanguageDisplayName(ImFont* font, std::string_view code, const char* fallback) noexcept {
    const char* endonym = nullptr;
    if (code == "en") endonym = "English";
    else if (code == "fr") endonym = "Fran\xC3\xA7""ais";
    else if (code == "de") endonym = "Deutsch";
    else if (code == "it") endonym = "Italiano";
    else if (code == "es") endonym = "Espa\xC3\xB1""ol";
    else if (code == "nl") endonym = "Nederlands";
    else if (code == "pt") endonym = "Portugu\xC3\xAA""s";
    else if (code == "ru") endonym = "\xD0\xA0\xD1\x83\xD1\x81\xD1\x81\xD0\xBA\xD0\xB8\xD0\xB9";
    else if (code == "ja") endonym = "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E";
    else if (code == "ko") endonym = "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4";
    else if (code == "zh-Hans") endonym = "\xE7\xAE\x80\xE4\xBD\x93\xE4\xB8\xAD\xE6\x96\x87";
    else if (code == "zh-Hant") endonym = "\xE7\xB9\x81\xE9\xAB\x94\xE4\xB8\xAD\xE6\x96\x87";
    if (endonym != nullptr && HasAllFontGlyphs(font, endonym)) {
        return endonym;
    }
    return fallback;
}

// --- Drawing ---------------------------------------------------------------

float TextWidth(ImFont* font, float size, const char* text) {
    ImFont* used = font != nullptr ? font : ImGui::GetFont();
    return used->CalcTextSizeA(size, 1.0e9F, 0.0F, text).x;
}

void DrawText(ImDrawList* list, ImFont* font, float size, ImVec2 position, ImU32 colour, const char* text) {
    const ImVec2 snapped(std::round(position.x), std::round(position.y));
    list->AddText(font != nullptr ? font : ImGui::GetFont(), size, snapped, colour, text);
}

// The message font's strokes are thin at the menu's sizes (the owner found
// them hard to read): drawn twice, the second copy shifted right by about
// a twentieth of the size, the strokes come out thicker.
void DrawBoldText(ImDrawList* list, ImFont* font, float size, ImVec2 position, ImU32 colour, const char* text) {
    const float shift = std::max(1.0F, std::round(size * 0.05F));
    DrawText(list, font, size, position, colour, text);
    DrawText(list, font, size, ImVec2(position.x + shift, position.y), colour, text);
}

// The rows' font: the system font when there is one (picking the 18 px face
// at handheld/caption sizes and 32 px above that), else the game's message
// font drawn twice (thicker strokes).
ImFont* BodyFont(const GameFonts& fonts, float size) {
    if (fonts.BodySmall != nullptr && size <= kBodyFontSmallCutoffPixels) {
        return fonts.BodySmall;
    }
    return fonts.Body != nullptr ? fonts.Body : fonts.Text;
}

void DrawBodyText(ImDrawList* list, const GameFonts& fonts, float size, ImVec2 position, ImU32 colour,
                  const char* text) {
    if (fonts.Body != nullptr) {
        DrawText(list, BodyFont(fonts, size), size, position, colour, text);
    } else if (StarboardCtr::GetTitleHooks().MenuTheme.BoldGameBodyFont) {
        DrawBoldText(list, fonts.Text, size, position, colour, text);
    } else {
        DrawText(list, fonts.Text, size, position, colour, text);
    }
}

ImU32 WithAlpha(ImU32 col, uint8_t alpha) {
    return (col & 0x00FFFFFFU) | (static_cast<ImU32>(alpha) << 24U);
}

ImU32 ScaleAlpha(ImU32 col, float factor) {
    const uint8_t a = static_cast<uint8_t>((col >> 24U) & 0xFFU);
    const int scaled = static_cast<int>(std::lround(static_cast<float>(a) * std::clamp(factor, 0.0F, 1.0F)));
    return WithAlpha(col, static_cast<uint8_t>(std::clamp(scaled, 0, 255)));
}

ImU32 LerpColour(ImU32 a, ImU32 b, float t) {
    t = std::clamp(t, 0.0F, 1.0F);
    auto mix = [t](uint8_t x, uint8_t y) -> uint8_t {
        return static_cast<uint8_t>(std::lround(static_cast<float>(x) + (static_cast<float>(y) - static_cast<float>(x)) * t));
    };
    return IM_COL32(mix(a & 0xFFU, b & 0xFFU),
                    mix((a >> 8U) & 0xFFU, (b >> 8U) & 0xFFU),
                    mix((a >> 16U) & 0xFFU, (b >> 16U) & 0xFFU),
                    mix((a >> 24U) & 0xFFU, (b >> 24U) & 0xFFU));
}

ImU32 ContrastTextOn(ImU32 bg) {
    const float r = static_cast<float>(bg & 0xFFU);
    const float g = static_cast<float>((bg >> 8U) & 0xFFU);
    const float b = static_cast<float>((bg >> 16U) & 0xFFU);
    const float luma = 0.299F * r + 0.587F * g + 0.114F * b;
    return luma > 152.0F ? IM_COL32(28, 24, 16, 255) : IM_COL32(255, 255, 255, 255);
}

void DrawButtonBadge(ImDrawList* list, const GameFonts& fonts, ImVec2 centre, float iconSize, const char* label,
                     ImU32 bg = IM_COL32(255, 255, 255, 255), ImU32 ink = IM_COL32(36, 30, 24, 255)) {
    const float r = iconSize * 0.46F;
    const float stroke = std::max(1.5F, iconSize * 0.075F);
    list->AddCircleFilled(ImVec2(centre.x, centre.y + std::max(1.0F, iconSize * 0.06F)), r, IM_COL32(0, 0, 0, 56), 28);
    list->AddCircleFilled(centre, r, bg, 28);
    list->AddCircle(centre, r - stroke * 0.35F, ink, 28, stroke);
    if (label != nullptr && (label[0] == '-' || label[0] == '+') && label[1] == '\0') {
        const float arm = r * 0.46F;
        const float thick = std::max(1.8F, r * 0.22F);
        list->AddRectFilled(ImVec2(centre.x - arm, centre.y - thick * 0.5F),
                            ImVec2(centre.x + arm, centre.y + thick * 0.5F), ink, thick * 0.35F);
        if (label[0] == '+') {
            list->AddRectFilled(ImVec2(centre.x - thick * 0.5F, centre.y - arm),
                                ImVec2(centre.x + thick * 0.5F, centre.y + arm), ink, thick * 0.35F);
        }
        return;
    }
    const float glyphSize = iconSize * 0.58F;
    const float glyphWidth = TextWidth(BodyFont(fonts, glyphSize), glyphSize, label);
    DrawBodyText(list, fonts, glyphSize,
                 ImVec2(std::round(centre.x - glyphWidth * 0.5F), std::round(centre.y - glyphSize * 0.51F)), ink,
                 label);
}

void DrawSliderStepBadge(ImDrawList* list, ImVec2 centre, float iconSize,
                         ImU32 bg = IM_COL32(255, 255, 255, 255), ImU32 ink = IM_COL32(36, 30, 24, 255)) {
    const float halfH = iconSize * 0.46F;
    const float halfW = iconSize * 0.69F;
    const float stroke = std::max(1.5F, iconSize * 0.075F);
    const ImVec2 bMin(std::round(centre.x - halfW), std::round(centre.y - halfH));
    const ImVec2 bMax(std::round(centre.x + halfW), std::round(centre.y + halfH));
    const float dropY = std::max(1.0F, iconSize * 0.06F);
    list->AddRectFilled(ImVec2(bMin.x, bMin.y + dropY), ImVec2(bMax.x, bMax.y + dropY), IM_COL32(0, 0, 0, 56), halfH);
    list->AddRectFilled(bMin, bMax, bg, halfH);
    list->AddRect(bMin, bMax, ink, halfH, 0, stroke);
    const float chevH = iconSize * 0.34F;
    const float chevW = chevH * 0.68F;
    const float chevOffset = iconSize * 0.14F;
    const float lx = centre.x - chevOffset;
    list->AddTriangleFilled(ImVec2(lx - chevW, centre.y),
                            ImVec2(lx, centre.y - chevH * 0.5F),
                            ImVec2(lx, centre.y + chevH * 0.5F), ink);
    const float rx = centre.x + chevOffset;
    list->AddTriangleFilled(ImVec2(rx + chevW, centre.y),
                            ImVec2(rx, centre.y - chevH * 0.5F),
                            ImVec2(rx, centre.y + chevH * 0.5F), ink);
}

void DrawVerticalStepBadge(ImDrawList* list, ImVec2 centre, float iconSize,
                           ImU32 bg = IM_COL32(255, 255, 255, 255), ImU32 ink = IM_COL32(36, 30, 24, 255)) {
    const float halfH = iconSize * 0.46F;
    const float halfW = iconSize * 0.56F;
    const float stroke = std::max(1.5F, iconSize * 0.075F);
    const ImVec2 bMin(std::round(centre.x - halfW), std::round(centre.y - halfH));
    const ImVec2 bMax(std::round(centre.x + halfW), std::round(centre.y + halfH));
    const float dropY = std::max(1.0F, iconSize * 0.06F);
    list->AddRectFilled(ImVec2(bMin.x, bMin.y + dropY), ImVec2(bMax.x, bMax.y + dropY), IM_COL32(0, 0, 0, 56), halfH);
    list->AddRectFilled(bMin, bMax, bg, halfH);
    list->AddRect(bMin, bMax, ink, halfH, 0, stroke);
    const float chevW = iconSize * 0.34F;
    const float chevH = chevW * 0.64F;
    const float chevOffset = iconSize * 0.06F;
    const float uy = centre.y - chevOffset;
    list->AddTriangleFilled(ImVec2(centre.x, uy - chevH),
                            ImVec2(centre.x - chevW * 0.5F, uy),
                            ImVec2(centre.x + chevW * 0.5F, uy), ink);
    const float dy = centre.y + chevOffset;
    list->AddTriangleFilled(ImVec2(centre.x, dy + chevH),
                            ImVec2(centre.x - chevW * 0.5F, dy),
                            ImVec2(centre.x + chevW * 0.5F, dy), ink);
}

float WideCapBadgeWidth(const GameFonts& fonts, float iconSize, const char* label) {
    const float glyphSize = iconSize * 0.54F;
    const float glyphWidth = TextWidth(BodyFont(fonts, glyphSize), glyphSize, label);
    return std::round(std::max(iconSize * 1.38F, glyphWidth + iconSize * 0.56F));
}

void DrawWideCapBadge(ImDrawList* list, const GameFonts& fonts, ImVec2 centre, float iconSize, const char* label,
                      ImU32 bg = IM_COL32(255, 255, 255, 255), ImU32 ink = IM_COL32(36, 30, 24, 255)) {
    const float halfH = iconSize * 0.46F;
    const float halfW = WideCapBadgeWidth(fonts, iconSize, label) * 0.5F;
    const float stroke = std::max(1.5F, iconSize * 0.075F);
    const ImVec2 bMin(std::round(centre.x - halfW), std::round(centre.y - halfH));
    const ImVec2 bMax(std::round(centre.x + halfW), std::round(centre.y + halfH));
    const float dropY = std::max(1.0F, iconSize * 0.06F);
    list->AddRectFilled(ImVec2(bMin.x, bMin.y + dropY), ImVec2(bMax.x, bMax.y + dropY), IM_COL32(0, 0, 0, 56), halfH);
    list->AddRectFilled(bMin, bMax, bg, halfH);
    list->AddRect(bMin, bMax, ink, halfH, 0, stroke);
    const float glyphSize = iconSize * 0.54F;
    const float glyphWidth = TextWidth(BodyFont(fonts, glyphSize), glyphSize, label);
    DrawBodyText(list, fonts, glyphSize,
                 ImVec2(std::round(centre.x - glyphWidth * 0.5F), std::round(centre.y - glyphSize * 0.51F)), ink,
                 label);
}

// Geometric vector category icons drawn crisply via ImDrawList (zero textures).
void DrawCategoryIcon(ImDrawList* list, const std::string& category, ImVec2 c, float size, ImU32 colour) {
    const float s = size * 0.5F;
    const float stroke = std::max(1.6F, std::round(size * 0.105F));
    // A title's own icon for the category, from its paths.
    if (const auto* style = StarboardCtr::FindTitleSettingCategoryStyle(StarboardCtr::GetTitleHooks().Settings,
                                                                        category);
        style != nullptr && !style->Icon.empty()) {
        for (const StarboardCtr::TitleIconPath& path : style->Icon) {
            list->PathClear();
            for (size_t i = 0U; i + 1U < path.Points.size(); i += 2U) {
                list->PathLineTo(ImVec2(c.x + path.Points[i] * s, c.y + path.Points[i + 1U] * s));
            }
            if (path.Filled) {
                list->PathFillConvex(colour);
            } else {
                list->PathStroke(colour, path.Closed ? ImDrawFlags_Closed : 0, stroke);
            }
        }
        return;
    }
    if (category == "Display") {
        // Widescreen monitor frame + stand.
        const ImVec2 scrMin(std::round(c.x - s * 0.94F), std::round(c.y - s * 0.72F));
        const ImVec2 scrMax(std::round(c.x + s * 0.94F), std::round(c.y + s * 0.34F));
        list->AddRect(scrMin, scrMax, colour, std::max(2.0F, size * 0.12F), 0, stroke);
        list->AddLine(ImVec2(std::round(c.x), scrMax.y), ImVec2(std::round(c.x), std::round(c.y + s * 0.72F)), colour,
                      stroke);
        list->AddLine(ImVec2(std::round(c.x - s * 0.46F), std::round(c.y + s * 0.74F)),
                      ImVec2(std::round(c.x + s * 0.46F), std::round(c.y + s * 0.74F)), colour, stroke);
        return;
    }
    if (category == "Appearance") {
        // Crisp artist palette contour with thumb notch and three colour-well dots.
        const float r = s * 0.88F;
        list->PathClear();
        list->PathArcTo(c, r, 1.18F, 6.08F, 22);
        list->PathLineTo(ImVec2(c.x + r * 0.62F, c.y + r * 0.04F));
        list->PathLineTo(ImVec2(c.x + r * 0.36F, c.y + r * 0.24F));
        list->PathLineTo(ImVec2(c.x + r * 0.34F, c.y + r * 0.56F));
        list->PathStroke(colour, ImDrawFlags_Closed, stroke);
        const float dotR = std::max(1.5F, s * 0.155F);
        list->AddCircleFilled(ImVec2(c.x + r * 0.20F, c.y - r * 0.44F), dotR, colour, 12);
        list->AddCircleFilled(ImVec2(c.x - r * 0.39F, c.y - r * 0.27F), dotR, colour, 12);
        list->AddCircleFilled(ImVec2(c.x - r * 0.34F, c.y + r * 0.34F), dotR, colour, 12);
        return;
    }
    if (category == "Controls") {
        // Compact gamepad capsule with D-pad on the left and two face dots on the right.
        const ImVec2 bMin(std::round(c.x - s * 0.96F), std::round(c.y - s * 0.56F));
        const ImVec2 bMax(std::round(c.x + s * 0.96F), std::round(c.y + s * 0.56F));
        list->AddRect(bMin, bMax, colour, (bMax.y - bMin.y) * 0.42F, 0, stroke);
        const float dx = std::round(c.x - s * 0.42F);
        const float dy = std::round(c.y);
        const float arm = std::max(2.5F, s * 0.28F);
        list->AddLine(ImVec2(dx - arm, dy), ImVec2(dx + arm, dy), colour, stroke);
        list->AddLine(ImVec2(dx, dy - arm), ImVec2(dx, dy + arm), colour, stroke);
        const float dotR = std::max(1.5F, s * 0.13F);
        list->AddCircleFilled(ImVec2(c.x + s * 0.28F, c.y + s * 0.14F), dotR, colour, 12);
        list->AddCircleFilled(ImVec2(c.x + s * 0.54F, c.y - s * 0.14F), dotR, colour, 12);
        return;
    }
    if (category == "Camera") {
        // Crisp camera body with top viewfinder bump and centered lens ring.
        const ImVec2 bodyMin(std::round(c.x - s * 0.90F), std::round(c.y - s * 0.44F));
        const ImVec2 bodyMax(std::round(c.x + s * 0.90F), std::round(c.y + s * 0.68F));
        list->AddRect(bodyMin, bodyMax, colour, std::max(2.0F, size * 0.12F), 0, stroke);
        const ImVec2 bumpPts[4] = {
            ImVec2(std::round(c.x - s * 0.42F), bodyMin.y),
            ImVec2(std::round(c.x - s * 0.26F), std::round(c.y - s * 0.74F)),
            ImVec2(std::round(c.x + s * 0.26F), std::round(c.y - s * 0.74F)),
            ImVec2(std::round(c.x + s * 0.42F), bodyMin.y),
        };
        list->AddPolyline(bumpPts, 4, colour, 0, stroke);
        const float lensY = (bodyMin.y + bodyMax.y) * 0.5F;
        list->AddCircle(ImVec2(std::round(c.x), std::round(lensY)), std::max(2.6F, s * 0.34F), colour, 18, stroke);
        list->AddCircleFilled(ImVec2(std::round(c.x + s * 0.56F), std::round(bodyMin.y + (bodyMax.y - bodyMin.y) * 0.28F)),
                              std::max(1.2F, s * 0.10F), colour, 10);
        return;
    }
    if (category == "Audio") {
        // Minimal speaker silhouette + two acoustic wave arcs.
        const float x0 = std::round(c.x - s * 0.84F);
        const float x1 = std::round(c.x - s * 0.42F);
        const float x2 = std::round(c.x + s * 0.04F);
        const float yInner = s * 0.30F;
        const float yOuter = s * 0.68F;
        const ImVec2 pts[6] = {
            ImVec2(x0, c.y - yInner), ImVec2(x1, c.y - yInner), ImVec2(x2, c.y - yOuter),
            ImVec2(x2, c.y + yOuter), ImVec2(x1, c.y + yInner), ImVec2(x0, c.y + yInner),
        };
        list->AddConvexPolyFilled(pts, 6, colour);
        const ImVec2 arcOrigin(c.x + s * 0.08F, c.y);
        list->PathClear();
        list->PathArcTo(arcOrigin, s * 0.42F, -0.72F, 0.72F, 12);
        list->PathStroke(colour, 0, stroke);
        list->PathClear();
        list->PathArcTo(arcOrigin, s * 0.78F, -0.78F, 0.78F, 14);
        list->PathStroke(colour, 0, stroke);
        return;
    }
    if (category == "Cheats") {
        // Crisp 4-point sparkle star + tiny secondary glint.
        const float r = s * 0.88F;
        const float inner = r * 0.26F;
        const ImVec2 cx(c.x - s * 0.06F, c.y + s * 0.04F);
        list->AddTriangleFilled(ImVec2(cx.x, cx.y - r), ImVec2(cx.x + inner, cx.y - inner),
                                ImVec2(cx.x - inner, cx.y - inner), colour);
        list->AddTriangleFilled(ImVec2(cx.x + r, cx.y), ImVec2(cx.x + inner, cx.y + inner),
                                ImVec2(cx.x + inner, cx.y - inner), colour);
        list->AddTriangleFilled(ImVec2(cx.x, cx.y + r), ImVec2(cx.x - inner, cx.y + inner),
                                ImVec2(cx.x + inner, cx.y + inner), colour);
        list->AddTriangleFilled(ImVec2(cx.x - r, cx.y), ImVec2(cx.x - inner, cx.y - inner),
                                ImVec2(cx.x - inner, cx.y + inner), colour);
        list->AddRectFilled(ImVec2(cx.x - inner, cx.y - inner), ImVec2(cx.x + inner, cx.y + inner), colour);
        list->AddCircleFilled(ImVec2(c.x + s * 0.64F, c.y - s * 0.62F), std::max(1.5F, s * 0.16F), colour, 12);
        return;
    }
    if (category == "Save states") {
        // Clean floppy-disk / snapshot cartridge silhouette with notch and label slot.
        const float half = s * 0.82F;
        const float cut = half * 0.42F;
        const ImVec2 pts[5] = {
            ImVec2(std::round(c.x - half), std::round(c.y - half)),
            ImVec2(std::round(c.x + half - cut), std::round(c.y - half)),
            ImVec2(std::round(c.x + half), std::round(c.y - half + cut)),
            ImVec2(std::round(c.x + half), std::round(c.y + half)),
            ImVec2(std::round(c.x - half), std::round(c.y + half)),
        };
        list->AddPolyline(pts, 5, colour, ImDrawFlags_Closed, stroke);
        // Top shutter window.
        list->AddRect(ImVec2(std::round(c.x - half * 0.45F), std::round(c.y - half)),
                      ImVec2(std::round(c.x + half * 0.25F), std::round(c.y - half * 0.28F)),
                      colour, 1.0F, 0, stroke * 0.85F);
        // Bottom label box.
        list->AddRect(ImVec2(std::round(c.x - half * 0.52F), std::round(c.y + half * 0.12F)),
                      ImVec2(std::round(c.x + half * 0.52F), std::round(c.y + half)),
                      colour, 1.0F, 0, stroke * 0.85F);
        return;
    }
    if (category == "System") {
        // Three precision horizontal slider bars with staggered circular knobs.
        const float xL = std::round(c.x - s * 0.86F);
        const float xR = std::round(c.x + s * 0.86F);
        const float dy = s * 0.56F;
        const float knobR = std::max(2.2F, s * 0.22F);
        const std::array<ImVec2, 3> bars = {
            ImVec2(c.x - s * 0.28F, c.y - dy),
            ImVec2(c.x + s * 0.34F, c.y),
            ImVec2(c.x - s * 0.08F, c.y + dy),
        };
        for (const ImVec2& bar : bars) {
            const float y = std::round(bar.y);
            list->AddLine(ImVec2(xL, y), ImVec2(xR, y), colour, stroke);
            list->AddCircleFilled(ImVec2(std::round(bar.x), y), knobR, colour, 14);
        }
        return;
    }
    // Clean 2x2 grid fallback for any custom category name.
    const float g = s * 0.16F;
    const float cell = s * 0.56F;
    const float rad = std::max(1.5F, cell * 0.25F);
    list->AddRectFilled(ImVec2(c.x - g - cell, c.y - g - cell), ImVec2(c.x - g, c.y - g), colour, rad);
    list->AddRectFilled(ImVec2(c.x + g, c.y - g - cell), ImVec2(c.x + g + cell, c.y - g), colour, rad);
    list->AddRectFilled(ImVec2(c.x - g - cell, c.y + g), ImVec2(c.x - g, c.y + g + cell), colour, rad);
    list->AddRectFilled(ImVec2(c.x + g, c.y + g), ImVec2(c.x + g + cell, c.y + g + cell), colour, rad);
}

bool IsOnOffBooleanRow(const Row& row) {
    if (row.Values.size() != 2U) return false;
    if (row.Values[0].SwatchRgba32 != 0U || row.Values[1].SwatchRgba32 != 0U) return false;
    return (row.Values[0].Name == "off" && row.Values[1].Name == "on") ||
           (row.Values[0].Name == "on" && row.Values[1].Name == "off");
}

void DrawTexturePacksScreen(State& state, float width, float height) {
    if (state.TexPackItems.empty()) return;

    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;
    const ImU32 kShadow = theme.Shadow;
    const ImU32 kPanel = theme.Panel;
    const ImU32 kPanelLight = theme.PanelLight;
    const ImU32 kButtonSelected = theme.ButtonSelected;
    const ImU32 kSelectRim = theme.SelectRim;
    const ImU32 kText = theme.Text;
    const ImU32 kSelectedText = theme.SelectedText;
    const ImU32 kNoteText = theme.NoteText;
    const ImU32 kOn = theme.AccentOn;
    const ImU32 kOff = theme.AccentOff;
    const ImU32 kDivider = theme.Divider;
    const ImU32 kFooterBg = theme.FooterBg;
    const ImU32 kControlSurface = theme.ControlSurface;
    const ImU32 kControlSurfaceSel = theme.ControlSurfaceSelected;
    const ImU32 kControlText = theme.ControlText;
    const ImU32 kBadgeBg = theme.BadgeBg;
    const ImU32 kBadgeBorder = theme.BadgeBorder;
    const ImU32 kThumbFill = theme.ThumbFill;

    ImDrawList* list = ImGui::GetForegroundDrawList();
    const GameFonts& fonts = state.Fonts;
    const float dt = std::clamp(ImGui::GetIO().DeltaTime, 0.0F, 0.05F);
    const float smooth = dt > 0.0F ? (1.0F - std::exp(-24.0F * dt)) : 1.0F;

    int qualityMode = 2;
    if (const Row* hdRow = state.TheMenu.Find("hd_textures")) {
        qualityMode = std::clamp(hdRow->Current, 0, 2);
    }
    const bool masterOff = (qualityMode == 0);

    const int totalItems = static_cast<int>(state.TexPackItems.size());
    int enabledCount = 0;
    for (const auto& item : state.TexPackItems) {
        if (item.Enabled) ++enabledCount;
    }

    constexpr int kMaxVisible = 5;
    const int visCount = std::max(1, std::min(totalItems, kMaxVisible));

    // Backdrop dim over the underlying Settings menu.
    list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(width, height), IM_COL32(0, 0, 0, 140));

    const float modalW = std::round(std::min(width * 0.78F, height * 1.38F));
    const float modalHdrH = std::round(height * 0.068F);
    const float qualityBarH = std::round(height * 0.064F);
    const float sectionHdrH = std::round(height * 0.036F);
    const float modalPad = std::round(height * 0.018F);
    const float listPadY = std::round(height * 0.012F);
    const float modalDescH = std::round(height * 0.044F);
    const float modalHintsH = std::round(height * 0.056F);
    const float modalFootH = modalDescH + modalHintsH;
    const float itemGap = std::max(4.0F, std::round(height * 0.008F));
    const float maxBodyH = std::max(
        80.0F,
        std::round(height * 0.88F) - modalHdrH - qualityBarH - sectionHdrH - modalFootH - listPadY * 2.0F);
    const float idealItemH = std::round(height * 0.094F);
    const float itemH = std::max(
        46.0F,
        std::floor(std::min(idealItemH,
                            (maxBodyH - itemGap * static_cast<float>(std::max(0, visCount - 1))) /
                                static_cast<float>(visCount))));
    const float listH = static_cast<float>(visCount) * itemH +
                        static_cast<float>(std::max(0, visCount - 1)) * itemGap;
    const float modalH = modalHdrH + qualityBarH + sectionHdrH + listPadY * 2.0F + listH + modalFootH;

    const ImVec2 mMin(std::round((width - modalW) * 0.5F), std::round((height - modalH) * 0.5F));
    const ImVec2 mMax(mMin.x + modalW, mMin.y + modalH);
    const float mRound = std::round(height * 0.020F);
    const float contentPadX = std::round(modalPad * 1.25F);

    // Elevation shadow + Switch card frame.
    list->AddRectFilled(ImVec2(mMin.x - 5.0F, mMin.y + 9.0F), ImVec2(mMax.x + 5.0F, mMax.y + 14.0F),
                        ScaleAlpha(kShadow, 0.62F), mRound + 5.0F);
    list->AddRectFilled(ImVec2(mMin.x - 2.0F, mMin.y - 2.0F), ImVec2(mMax.x + 2.0F, mMax.y + 2.0F),
                        WithAlpha(kSelectRim, 224), mRound + 2.0F);
    list->AddRectFilled(mMin, mMax, kPanel, mRound);
    list->AddRectFilled(mMin, ImVec2(mMax.x, mMin.y + modalHdrH), kPanelLight, mRound,
                        ImDrawFlags_RoundCornersTop);
    list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH), mMax, kFooterBg, mRound,
                        ImDrawFlags_RoundCornersBottom);
    list->AddRectFilled(ImVec2(mMin.x, mMin.y + modalHdrH - 1.0F),
                        ImVec2(mMax.x, mMin.y + modalHdrH + 0.5F), kDivider);
    list->AddRectFilled(ImVec2(mMin.x, mMin.y + modalHdrH + qualityBarH - 1.0F),
                        ImVec2(mMax.x, mMin.y + modalHdrH + qualityBarH + 0.5F), kDivider);
    list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH - 1.0F),
                        ImVec2(mMax.x, mMax.y - modalFootH + 0.5F), kDivider);

    // Header: "Texture packs" on left, pack summary pill on right.
    const std::string_view uiLang = state.SelectedUiLanguageCode;
    const float hdrTextSz = std::round(height * 0.0285F);
    DrawBodyText(list, fonts, hdrTextSz,
                 ImVec2(std::round(mMin.x + contentPadX),
                        std::round(mMin.y + (modalHdrH - hdrTextSz) * 0.50F)),
                 kSelectedText, TranslateUiCStr("Texture packs", uiLang));
    {
        std::string summaryText;
        if (totalItems == 1 && enabledCount == 1) {
            summaryText = TranslateUiCStr("1 pack", uiLang);
        } else {
            summaryText = TranslateUiDynamic(
                std::to_string(enabledCount) + " / " + std::to_string(totalItems) + " active", uiLang);
        }
        const bool showActiveDot = (!masterOff && enabledCount > 0);
        const float stSz = std::round(height * 0.0205F);
        const float pillH = std::round(modalHdrH * 0.58F);
        const float dotR = showActiveDot ? std::max(3.5F, pillH * 0.14F) : 0.0F;
        const float dotSpace = showActiveDot ? (dotR * 2.0F + pillH * 0.24F) : 0.0F;
        const float maxStW = std::max(60.0F, modalW * 0.42F - dotSpace);
        const float rawW = TextWidth(BodyFont(fonts, stSz), stSz, summaryText.c_str());
        const float drawSz = rawW > maxStW ? std::max(10.0F, stSz * (maxStW / rawW)) : stSz;
        const float txtW = TextWidth(BodyFont(fonts, drawSz), drawSz, summaryText.c_str());
        const float pillW = txtW + dotSpace + pillH * 0.85F;
        const float hdrMidY = mMin.y + modalHdrH * 0.5F;
        const ImVec2 pMax(std::round(mMax.x - contentPadX), std::round(hdrMidY + pillH * 0.5F));
        const ImVec2 pMin(std::round(pMax.x - pillW), std::round(hdrMidY - pillH * 0.5F));
        list->AddRectFilled(pMin, pMax, showActiveDot ? WithAlpha(kOn, 32) : kControlSurface, pillH * 0.48F);
        list->AddRect(pMin, pMax, showActiveDot ? WithAlpha(kOn, 185) : kDivider, pillH * 0.48F, 0, 1.0F);
        const float startX = (pMin.x + pMax.x - (txtW + dotSpace)) * 0.5F;
        if (showActiveDot) {
            list->AddCircleFilled(ImVec2(std::round(startX + dotR), hdrMidY), dotR, kOn, 16);
        }
        DrawBodyText(list, fonts, drawSz,
                     ImVec2(std::round(startX + dotSpace), std::round(hdrMidY - drawSz * 0.50F)),
                     showActiveDot ? kSelectedText : kNoteText, summaryText.c_str());
    }

    // Top Quality Bar: [L]  Off  |  Half  |  Full  [R]
    {
        const float barTop = mMin.y + modalHdrH;
        const float barMidY = barTop + qualityBarH * 0.5F;
        const float barAlpha = state.TexPackGrabbed ? 0.55F : 1.0F;
        const float shCapH = std::round(qualityBarH * 0.52F);
        const float shCapW = std::round(shCapH * 1.48F);
        const float shFontSz = std::round(shCapH * 0.62F);
        auto drawShoulderPill = [&](float xLeft, const char* txt) {
            const ImVec2 sMin(std::round(xLeft), std::round(barMidY - shCapH * 0.5F));
            const ImVec2 sMax(std::round(xLeft + shCapW), std::round(barMidY + shCapH * 0.5F));
            list->AddRectFilled(sMin, sMax, ScaleAlpha(kBadgeBg, barAlpha), shCapH * 0.45F);
            list->AddRect(sMin, sMax, ScaleAlpha(kBadgeBorder, barAlpha), shCapH * 0.45F, 0, 1.2F);
            const float tw = TextWidth(BodyFont(fonts, shFontSz), shFontSz, txt);
            DrawBodyText(list, fonts, shFontSz,
                         ImVec2(std::round((sMin.x + sMax.x - tw) * 0.5F),
                                std::round(barMidY - shFontSz * 0.50F)),
                         ScaleAlpha(ContrastTextOn(kBadgeBg), barAlpha), txt);
        };
        const float leftL = mMin.x + contentPadX;
        const float rightR = mMax.x - contentPadX - shCapW;
        drawShoulderPill(leftL, "L");
        drawShoulderPill(rightR, "R");

        const float innerLeft = leftL + shCapW + modalPad * 0.75F;
        const float innerRight = rightR - modalPad * 0.75F;
        const float pillGap = std::round(modalPad * 0.65F);
        constexpr std::array<const char*, 3> kQualityLabels{"Off", "Half", "Full"};
        const float pillW = std::floor(
            (innerRight - innerLeft - pillGap * static_cast<float>(kQualityLabels.size() - 1U)) /
            static_cast<float>(kQualityLabels.size()));
        const float pillH = std::round(qualityBarH * 0.66F);
        const float pillRad = pillH * 0.46F;
        const float qualTxtSz = std::round(height * 0.0215F);
        for (size_t qi = 0U; qi < kQualityLabels.size(); ++qi) {
            const bool isActive = (static_cast<int>(qi) == qualityMode);
            const ImVec2 pMin(std::round(innerLeft + static_cast<float>(qi) * (pillW + pillGap)),
                              std::round(barMidY - pillH * 0.5F));
            const ImVec2 pMax(pMin.x + pillW, pMin.y + pillH);
            const ImU32 pFill = isActive ? kControlSurfaceSel : kControlSurface;
            const ImU32 pBorder = isActive ? kSelectRim : kDivider;
            const ImU32 pInk = isActive ? kSelectedText : kControlText;
            list->AddRectFilled(pMin, pMax, ScaleAlpha(pFill, barAlpha), pillRad);
            list->AddRect(pMin, pMax, ScaleAlpha(pBorder, barAlpha), pillRad, 0, isActive ? 2.0F : 1.0F);

            const char* qLabel = TranslateUiCStr(kQualityLabels[qi], uiLang);
            const float dotSpace = isActive ? (pillH * 0.46F) : 0.0F;
            const float maxTxtW = std::max(36.0F, pillW - pillH * 0.65F - dotSpace);
            const float rawW = TextWidth(BodyFont(fonts, qualTxtSz), qualTxtSz, qLabel);
            const float drawSz = rawW > maxTxtW ? std::max(10.0F, qualTxtSz * (maxTxtW / rawW)) : qualTxtSz;
            const float txtW = TextWidth(BodyFont(fonts, drawSz), drawSz, qLabel);
            const float startX = (pMin.x + pMax.x - (txtW + dotSpace)) * 0.5F;
            if (isActive) {
                const float dotR = std::max(3.5F, pillH * 0.14F);
                const ImU32 dotCol = (qi == 0U) ? kOff : kOn;
                list->AddCircleFilled(ImVec2(std::round(startX + dotR), barMidY), dotR,
                                      ScaleAlpha(dotCol, barAlpha), 16);
            }
            DrawBodyText(list, fonts, drawSz,
                         ImVec2(std::round(startX + dotSpace), std::round(barMidY - drawSz * 0.50F)),
                         ScaleAlpha(pInk, barAlpha), qLabel);
        }
    }

    // Quiet column/section datum strip above the pack sheet.
    const float sectionTop = mMin.y + modalHdrH + qualityBarH;
    const float listLeft = mMin.x + contentPadX;
    const bool hasScroll = totalItems > visCount;
    const float scrollTrackW = hasScroll ? std::max(4.0F, std::round(height * 0.0045F)) : 0.0F;
    const float listRight = mMax.x - contentPadX - (hasScroll ? (scrollTrackW + modalPad * 0.55F) : 0.0F);
    {
        const float secMidY = sectionTop + sectionHdrH * 0.56F;
        const float secSz = std::round(height * 0.0165F);
        DrawBodyText(list, fonts, secSz,
                     ImVec2(std::round(listLeft), std::round(secMidY - secSz * 0.50F)),
                     ScaleAlpha(kNoteText, 0.80F), TranslateUiCStr("INSTALLED PACKS", uiLang));
        if (totalItems >= 2) {
            const char* rightHint = TranslateUiCStr(
                state.TexPackGrabbed ? "Reordering priority..." : "Highest priority at top", uiLang);
            const float rhW = TextWidth(BodyFont(fonts, secSz), secSz, rightHint);
            DrawBodyText(list, fonts, secSz,
                         ImVec2(std::round(listRight - rhW), std::round(secMidY - secSz * 0.50F)),
                         state.TexPackGrabbed ? kSelectRim : ScaleAlpha(kNoteText, 0.74F), rightHint);
        }
        list->AddLine(ImVec2(listLeft, std::round(sectionTop + sectionHdrH - 1.0F)),
                      ImVec2(listRight, std::round(sectionTop + sectionHdrH - 1.0F)),
                      ScaleAlpha(kDivider, 0.75F), 1.0F);
    }

    // Smooth toggle knob animation + scroll window.
    if (state.TexPackTogglePos.size() != state.TexPackItems.size()) {
        state.TexPackTogglePos.resize(state.TexPackItems.size());
        for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
            state.TexPackTogglePos[i] = state.TexPackItems[i].Enabled ? 1.0F : 0.0F;
        }
    } else {
        for (size_t i = 0U; i < state.TexPackItems.size(); ++i) {
            const float target = state.TexPackItems[i].Enabled ? 1.0F : 0.0F;
            state.TexPackTogglePos[i] += (target - state.TexPackTogglePos[i]) * smooth;
            if (std::fabs(target - state.TexPackTogglePos[i]) < 0.01F) {
                state.TexPackTogglePos[i] = target;
            }
        }
    }

    const int cursor = std::clamp(state.TexPackSelected, 0, totalItems - 1);
    int scrollTop = std::clamp(state.TexPackScroll, 0, std::max(0, totalItems - visCount));
    if (cursor < scrollTop) scrollTop = cursor;
    if (cursor >= scrollTop + visCount) scrollTop = cursor - visCount + 1;
    state.TexPackScroll = scrollTop;

    // Zero-pill-on-pill Pack Priority Sheet (unselected rows sit directly on kPanel
    // separated by 1px hairline dividers; only the focused/grabbed row lifts).
    const float listTop = sectionTop + sectionHdrH + listPadY;
    const float focusPadX = std::round(contentPadX * 0.28F);
    const float focusBarW = std::max(3.5F, std::round(height * 0.0042F));
    const float focusBarInset = std::round(itemH * 0.14F);
    const float cardRad = std::round(itemH * 0.20F);
    const float nameSz = std::round(std::min(itemH * 0.34F, height * 0.0245F));
    const float metaSz = std::round(std::min(itemH * 0.245F, height * 0.0185F));
    const float rankSz = std::round(std::min(itemH * 0.285F, height * 0.0205F));
    const float stateSz = std::round(std::min(itemH * 0.30F, height * 0.0215F));
    const float trackH = std::round(std::clamp(itemH * 0.36F, 18.0F, 30.0F));
    const float trackW = std::round(trackH * 1.88F);
    const float stateGap = std::round(trackH * 0.45F);
    const float maxStateLblW = std::max(TextWidth(BodyFont(fonts, stateSz), stateSz, TranslateUiCStr("On", uiLang)),
                                        TextWidth(BodyFont(fonts, stateSz), stateSz, TranslateUiCStr("Off", uiLang)));
    const float rankColW = std::max(std::round(itemH * 0.72F),
                                    TextWidth(BodyFont(fonts, rankSz), rankSz, "#99") + std::round(itemH * 0.30F));

    float iy = listTop;
    for (int vi = 0; vi < visCount; ++vi) {
        const int idx = scrollTop + vi;
        if (idx >= totalItems) break;
        const auto& entry = state.TexPackItems[static_cast<size_t>(idx)];
        const bool isFocused = (idx == cursor);
        const bool isGrabbed = isFocused && state.TexPackGrabbed;
        const float rowY = std::round(iy);
        const float iMidY = rowY + itemH * 0.5F;

        // Crisp 1px hairline divider between unselected rows (never touching the focused card).
        if (vi + 1 < visCount && (idx + 1) < totalItems && !isFocused && (idx + 1) != cursor) {
            const float divY = std::round(rowY + itemH + itemGap * 0.5F);
            list->AddLine(ImVec2(listLeft, divY), ImVec2(listRight, divY), kDivider, 1.0F);
        }

        // Focused or lifted grabbed card (drawn behind row content).
        if (isFocused) {
            const float liftExpandX = isGrabbed ? 2.0F : 0.0F;
            const ImVec2 fMin(listLeft - focusPadX - liftExpandX, rowY);
            const ImVec2 fMax(listRight + focusPadX + liftExpandX, rowY + itemH);
            if (isGrabbed) {
                list->AddRectFilled(ImVec2(fMin.x - 2.0F, fMin.y + 6.0F),
                                    ImVec2(fMax.x + 2.0F, fMax.y + 9.0F),
                                    ScaleAlpha(kShadow, 0.34F), cardRad + 2.0F);
                list->AddRectFilled(ImVec2(fMin.x, fMin.y + 3.5F),
                                    ImVec2(fMax.x, fMax.y + 5.5F),
                                    ScaleAlpha(kShadow, 0.56F), cardRad);
                list->AddRectFilled(fMin, fMax, kButtonSelected, cardRad);
                list->AddRectFilled(fMin, fMax, WithAlpha(kSelectRim, 28), cardRad);
                list->AddRect(fMin, fMax, kSelectRim, cardRad, 0,
                              std::max(2.0F, std::round(height * 0.0024F)));
            } else {
                list->AddRectFilled(ImVec2(fMin.x, fMin.y + 3.0F), ImVec2(fMax.x, fMax.y + 4.5F),
                                    ScaleAlpha(kShadow, 0.34F), cardRad);
                list->AddRectFilled(fMin, fMax, kButtonSelected, cardRad);
                list->AddRect(fMin, fMax, kSelectRim, cardRad, 0,
                              std::max(1.8F, std::round(height * 0.0020F)));
            }
            const float barH = std::round(itemH * (isGrabbed ? 0.62F : 0.54F));
            const float barX = fMin.x + focusBarInset;
            list->AddRectFilled(ImVec2(barX, std::round(iMidY - barH * 0.5F)),
                                ImVec2(barX + focusBarW, std::round(iMidY + barH * 0.5F)),
                                kSelectRim, focusBarW * 0.5F);
        }

        // Left Rank Column (#1, #2, ...; with vector up/down reorder arrows when grabbed).
        const float rankLeft = std::round(listLeft + std::max(0.0F, focusBarInset + focusBarW + itemH * 0.08F - focusPadX));
        const float rankCenterX = rankLeft + rankColW * 0.5F;
        char rankBuf[16];
        std::snprintf(rankBuf, sizeof(rankBuf), "#%d", idx + 1);
        const float rankTxtW = TextWidth(BodyFont(fonts, rankSz), rankSz, rankBuf);
        if (isGrabbed) {
            const float triH = std::max(5.0F, std::round(itemH * 0.11F));
            const float triW = triH * 1.45F;
            const float triGap = std::max(3.5F, std::round(itemH * 0.065F));
            const bool canUp = (idx > 0);
            const bool canDown = (idx + 1 < totalItems);
            const ImU32 upCol = canUp ? kSelectRim : ScaleAlpha(kNoteText, 0.28F);
            const ImU32 downCol = canDown ? kSelectRim : ScaleAlpha(kNoteText, 0.28F);
            const float upBaseY = std::round(iMidY - rankSz * 0.52F - triGap);
            list->AddTriangleFilled(ImVec2(rankCenterX, upBaseY - triH),
                                    ImVec2(rankCenterX - triW * 0.5F, upBaseY),
                                    ImVec2(rankCenterX + triW * 0.5F, upBaseY), upCol);
            DrawBodyText(list, fonts, rankSz,
                         ImVec2(std::round(rankCenterX - rankTxtW * 0.5F),
                                std::round(iMidY - rankSz * 0.50F)),
                         kSelectRim, rankBuf);
            const float downBaseY = std::round(iMidY + rankSz * 0.52F + triGap);
            list->AddTriangleFilled(ImVec2(rankCenterX, downBaseY + triH),
                                    ImVec2(rankCenterX - triW * 0.5F, downBaseY),
                                    ImVec2(rankCenterX + triW * 0.5F, downBaseY), downCol);
        } else {
            const bool isTopActive = (idx == 0 && entry.Enabled && !masterOff);
            if (isTopActive) {
                const float badgeH = std::round(itemH * 0.42F);
                const float badgeW = std::min(rankColW, std::max(badgeH * 1.42F, rankTxtW + badgeH * 0.68F));
                const ImVec2 bMin(std::round(rankCenterX - badgeW * 0.5F), std::round(iMidY - badgeH * 0.5F));
                const ImVec2 bMax(std::round(rankCenterX + badgeW * 0.5F), std::round(iMidY + badgeH * 0.5F));
                list->AddRectFilled(bMin, bMax, kSelectRim, badgeH * 0.45F);
                DrawBodyText(list, fonts, rankSz,
                             ImVec2(std::round(rankCenterX - rankTxtW * 0.5F),
                                    std::round(iMidY - rankSz * 0.50F)),
                             ContrastTextOn(kSelectRim), rankBuf);
            } else {
                const ImU32 rankInk = entry.Enabled
                                          ? (isFocused ? kSelectedText : ScaleAlpha(kNoteText, 0.88F))
                                          : ScaleAlpha(kNoteText, 0.48F);
                DrawBodyText(list, fonts, rankSz,
                             ImVec2(std::round(rankCenterX - rankTxtW * 0.5F),
                                    std::round(iMidY - rankSz * 0.50F)),
                             rankInk, rankBuf);
            }
        }

        // Right Column: Tactile Switch Toggle (dimmed gently when master quality is Off).
        const float toggleAlpha = masterOff ? 0.46F : 1.0F;
        const float t = state.TexPackTogglePos[static_cast<size_t>(idx)];
        const ImVec2 tMin(std::round(listRight - trackW), std::round(iMidY - trackH * 0.5F));
        const ImVec2 tMax(std::round(listRight), std::round(iMidY + trackH * 0.5F));
        const float tRad = trackH * 0.5F;
        const ImU32 trackCol = ScaleAlpha(LerpColour(kOff, kOn, t), toggleAlpha);
        list->AddRectFilled(tMin, tMax, trackCol, tRad);
        list->AddRect(tMin, tMax,
                      ScaleAlpha(entry.Enabled ? IM_COL32(255, 255, 255, 42) : WithAlpha(kBadgeBorder, 32), toggleAlpha),
                      tRad, 0, 1.0F);
        const float thumbR = trackH * 0.385F;
        const float thumbX = tMin.x + tRad + t * (trackW - trackH);
        list->AddCircleFilled(ImVec2(thumbX, iMidY + 1.5F), thumbR,
                              ScaleAlpha(IM_COL32(0, 0, 0, 58), toggleAlpha), 24);
        list->AddCircleFilled(ImVec2(thumbX, iMidY), thumbR, ScaleAlpha(kThumbFill, toggleAlpha), 24);

        const char* stateLabel = TranslateUiCStr(entry.Enabled ? "On" : "Off", uiLang);
        const float stLblW = TextWidth(BodyFont(fonts, stateSz), stateSz, stateLabel);
        const ImU32 stCol = ScaleAlpha(entry.Enabled ? kOn : kNoteText, toggleAlpha);
        DrawBodyText(list, fonts, stateSz,
                     ImVec2(std::round(tMin.x - stateGap - stLblW), std::round(iMidY - stateSz * 0.50F)),
                     stCol, stateLabel);

        // Main Text Column: Pack DisplayName (primary) over Metadata (secondary).
        const float textLeft = std::round(rankLeft + rankColW + itemH * 0.22F);
        const float controlsLeft = tMin.x - stateGap - maxStateLblW;
        const float maxTextW = std::max(80.0F, controlsLeft - itemH * 0.28F - textLeft);

        const std::string& displayName = entry.DisplayName.empty() ? entry.Id : entry.DisplayName;
        const float rawNameW = TextWidth(BodyFont(fonts, nameSz), nameSz, displayName.c_str());
        const float drawNameSz = rawNameW > maxTextW ? std::max(11.0F, nameSz * (maxTextW / rawNameW)) : nameSz;
        const float nameAlpha = entry.Enabled ? (masterOff ? 0.72F : 1.0F) : 0.52F;
        const ImU32 nameCol = ScaleAlpha(isFocused ? kSelectedText : kText, nameAlpha);
        DrawBodyText(list, fonts, drawNameSz,
                     ImVec2(textLeft, std::round(rowY + itemH * 0.31F - drawNameSz * 0.50F)),
                     nameCol, displayName.c_str());

        const std::string metaLine = FormatTexturePackMetaLine(entry, uiLang);
        const float rawMetaW = TextWidth(BodyFont(fonts, metaSz), metaSz, metaLine.c_str());
        const float drawMetaSz = rawMetaW > maxTextW ? std::max(10.0F, metaSz * (maxTextW / rawMetaW)) : metaSz;
        const float metaAlpha = entry.Enabled ? (masterOff ? 0.65F : 0.90F) : 0.48F;
        DrawBodyText(list, fonts, drawMetaSz,
                     ImVec2(textLeft, std::round(rowY + itemH * 0.70F - drawMetaSz * 0.50F)),
                     ScaleAlpha(kNoteText, metaAlpha), metaLine.c_str());

        iy += itemH + itemGap;
    }

    if (hasScroll) {
        const float trackX = mMax.x - contentPadX - scrollTrackW;
        const float trackTop = listTop;
        const float trackHScroll = listH;
        list->AddRectFilled(ImVec2(trackX, trackTop), ImVec2(trackX + scrollTrackW, trackTop + trackHScroll),
                            ScaleAlpha(kDivider, 0.55F), scrollTrackW * 0.5F);
        const float thumbH = std::max(24.0F, trackHScroll * (static_cast<float>(visCount) /
                                                             static_cast<float>(totalItems)));
        const float maxScroll = static_cast<float>(std::max<int>(1, totalItems - visCount));
        const float thumbY = trackTop + (trackHScroll - thumbH) * (static_cast<float>(scrollTop) / maxScroll);
        list->AddRectFilled(ImVec2(trackX, thumbY), ImVec2(trackX + scrollTrackW, thumbY + thumbH),
                            kSelectRim, scrollTrackW * 0.5F);
    }

    // Footer Band: Context-sensitive description line + hairline + right-aligned action hints.
    const float footTop = mMax.y - modalFootH;
    const float descMidY = footTop + modalDescH * 0.52F;
    const float hintsMidY = footTop + modalDescH + modalHintsH * 0.48F;
    const float footLeft = mMin.x + contentPadX;
    const float footRight = mMax.x - contentPadX;
    {
        const char* descText = nullptr;
        if (state.TexPackGrabbed) {
            descText = TranslateUiCStr("Move pack up or down in priority, then press A to place", uiLang);
        } else if (totalItems >= 2) {
            descText = TranslateUiCStr("Top pack overrides lower packs.", uiLang);
        } else {
            descText = TranslateUiCStr("Add more packs as subfolders in textures/.", uiLang);
        }
        const float noteSz = std::round(height * 0.0205F);
        const float accentW = std::max(3.0F, std::round(height * 0.0032F));
        const float accentH = std::round(noteSz * 0.92F);
        list->AddRectFilled(ImVec2(footLeft, std::round(descMidY - accentH * 0.5F)),
                            ImVec2(footLeft + accentW, std::round(descMidY + accentH * 0.5F)),
                            kSelectRim, accentW * 0.5F);
        const float textStartX = footLeft + accentW + std::round(noteSz * 0.55F);
        const float maxNoteW = std::max(40.0F, footRight - textStartX);
        const float rawNoteW = TextWidth(BodyFont(fonts, noteSz), noteSz, descText);
        const float drawNoteSz = rawNoteW > maxNoteW ? std::max(10.0F, noteSz * (maxNoteW / rawNoteW)) : noteSz;
        DrawBodyText(list, fonts, drawNoteSz,
                     ImVec2(textStartX, std::round(descMidY - drawNoteSz * 0.50F)),
                     kNoteText, descText);

        list->AddLine(ImVec2(footLeft, std::round(footTop + modalDescH)),
                      ImVec2(footRight, std::round(footTop + modalDescH)),
                      ScaleAlpha(kDivider, 0.55F), 1.0F);
    }

    {
        enum class BadgeKind : uint8_t { Circle, WideCap, VerticalStep };
        struct TexPrompt {
            const char* Cap = "";
            const char* Label = "";
            BadgeKind Kind = BadgeKind::Circle;
        };
        std::array<TexPrompt, 5> prompts{};
        size_t promptCount = 0U;
        if (state.TexPackGrabbed) {
            prompts[promptCount++] = {"", TranslateUiCStr("Move", uiLang), BadgeKind::VerticalStep};
            prompts[promptCount++] = {"A", TranslateUiCStr("Drop", uiLang), BadgeKind::Circle};
            prompts[promptCount++] = {"B", TranslateUiCStr("Cancel", uiLang), BadgeKind::Circle};
        } else if (totalItems >= 2) {
            prompts[promptCount++] = {"A", TranslateUiCStr("Toggle", uiLang), BadgeKind::Circle};
            prompts[promptCount++] = {"Y", TranslateUiCStr("Reorder", uiLang), BadgeKind::Circle};
            prompts[promptCount++] = {"L/R", TranslateUiCStr("Quality", uiLang), BadgeKind::WideCap};
            prompts[promptCount++] = {"X", TranslateUiCStr("Reset", uiLang), BadgeKind::Circle};
            prompts[promptCount++] = {"B", TranslateUiCStr("Back", uiLang), BadgeKind::Circle};
        } else {
            prompts[promptCount++] = {"A", TranslateUiCStr("Toggle", uiLang), BadgeKind::Circle};
            prompts[promptCount++] = {"L/R", TranslateUiCStr("Quality", uiLang), BadgeKind::WideCap};
            prompts[promptCount++] = {"B", TranslateUiCStr("Back", uiLang), BadgeKind::Circle};
        }

        float capSz = std::round(height * 0.0255F);
        float txtSz = std::round(height * 0.0195F);
        float capGap = std::round(capSz * 0.34F);
        float grpGap = std::round(capSz * 1.05F);
        const auto badgeWFor = [&](const TexPrompt& p, float cSz) {
            if (p.Kind == BadgeKind::VerticalStep) return std::round(cSz * 1.12F);
            if (p.Kind == BadgeKind::WideCap) return WideCapBadgeWidth(fonts, cSz, p.Cap);
            return cSz;
        };
        const auto measure = [&](float cSz, float tSz, float cGap, float gGap) {
            float total = 0.0F;
            for (size_t i = 0U; i < promptCount; ++i) {
                total += badgeWFor(prompts[i], cSz) + cGap + TextWidth(BodyFont(fonts, tSz), tSz, prompts[i].Label);
                if (i + 1U < promptCount) total += gGap;
            }
            return total;
        };
        float totalW = measure(capSz, txtSz, capGap, grpGap);
        const float maxW = std::max(160.0F, footRight - footLeft);
        if (totalW > maxW && totalW > 0.0F) {
            const float s = std::max(0.70F, maxW / totalW);
            capSz = std::max(14.0F, std::floor(capSz * s));
            txtSz = std::max(11.0F, std::floor(txtSz * s));
            capGap = std::max(4.0F, std::floor(capGap * s));
            grpGap = std::max(8.0F, std::floor(grpGap * s));
            totalW = measure(capSz, txtSz, capGap, grpGap);
        }
        float fx = std::max(footLeft, std::round(footRight - totalW));
        for (size_t i = 0U; i < promptCount; ++i) {
            const float bw = badgeWFor(prompts[i], capSz);
            const ImVec2 c(fx + bw * 0.5F, hintsMidY);
            if (prompts[i].Kind == BadgeKind::VerticalStep) {
                DrawVerticalStepBadge(list, c, capSz, kBadgeBg, kBadgeBorder);
            } else if (prompts[i].Kind == BadgeKind::WideCap) {
                DrawWideCapBadge(list, fonts, c, capSz, prompts[i].Cap, kBadgeBg, kBadgeBorder);
            } else {
                DrawButtonBadge(list, fonts, c, capSz, prompts[i].Cap, kBadgeBg, kBadgeBorder);
            }
            fx += bw + capGap;
            const float lw = TextWidth(BodyFont(fonts, txtSz), txtSz, prompts[i].Label);
            DrawBodyText(list, fonts, txtSz, ImVec2(fx, std::round(hintsMidY - txtSz * 0.50F)),
                         kNoteText, prompts[i].Label);
            fx += lw + grpGap;
        }
    }
}

void DrawMenuImpl(State& state, float width, float height) {
    const auto& hooks = StarboardCtr::GetTitleHooks();
    const auto& theme = hooks.MenuTheme;
    const ImU32 kDim = theme.Dim;
    const ImU32 kShadow = theme.Shadow;
    const ImU32 kRim = theme.Rim;
    const ImU32 kPanel = theme.Panel;
    const ImU32 kPanelLight = theme.PanelLight;
    const ImU32 kButtonSelected = theme.ButtonSelected;
    const ImU32 kSelectRim = theme.SelectRim;
    const ImU32 kTitleText = theme.TitleText;
    const ImU32 kText = theme.Text;
    const ImU32 kSelectedText = theme.SelectedText;
    const ImU32 kNoteText = theme.NoteText;
    const ImU32 kOn = theme.AccentOn;
    const ImU32 kOff = theme.AccentOff;
    const ImU32 kOther = theme.AccentOther;
    const ImU32 kDivider = theme.Divider;
    const ImU32 kSidebar = theme.Sidebar;
    const ImU32 kSidebarActive = theme.SidebarActive;
    const ImU32 kSidebarText = theme.SidebarText;
    const ImU32 kSidebarActiveText = theme.SidebarActiveText;
    const ImU32 kFooterBg = theme.FooterBg;
    const ImU32 kControlSurface = theme.ControlSurface;
    const ImU32 kControlSurfaceSel = theme.ControlSurfaceSelected;
    const ImU32 kControlText = theme.ControlText;
    const ImU32 kBadgeBg = theme.BadgeBg;
    const ImU32 kBadgeBorder = theme.BadgeBorder;
    const ImU32 kThumbFill = theme.ThumbFill;

    ImDrawList* list = ImGui::GetForegroundDrawList();
    const auto& rows = state.TheMenu.Rows();
    const auto& categories = state.TheMenu.Categories();
    const bool hasTabs = categories.size() > 1U;
    const bool sidebarFocused = hasTabs && state.TheMenu.SidebarFocused();
    const size_t activeCat = state.TheMenu.ActiveCategory();
    const GameFonts& fonts = state.Fonts;
    const float dt = std::clamp(ImGui::GetIO().DeltaTime, 0.0F, 0.05F);
    const float smooth = dt > 0.0F ? (1.0F - std::exp(-24.0F * dt)) : 1.0F;
    static uint64_t sCachedPackGen = UINT64_MAX;
    static bool sCachedPackReady = false;
    static std::vector<Sm3dl::Renderer::AzaharDiscoveredTexturePack> sCachedDiscoveredPacks;
    {
        const auto& packRt = Sm3dl::Renderer::AzaharTexturePackRuntime::Instance();
        const uint64_t curGen = packRt.PackGeneration();
        const bool curReady = packRt.IsIndexReady();
        if (curGen != sCachedPackGen || curReady != sCachedPackReady) {
            sCachedDiscoveredPacks = packRt.DiscoveredPacks();
            sCachedPackGen = curGen;
            sCachedPackReady = curReady;
        }
    }
    const auto& discoveredTexturePacks = sCachedDiscoveredPacks;

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    const std::optional<SwitchUpdaterUiSnapshot> updaterSnap =
        state.Updater != nullptr ? std::optional<SwitchUpdaterUiSnapshot>(state.Updater->Snapshot()) : std::nullopt;
    if (updaterSnap.has_value()) {
        std::string status = updaterSnap->ChipText;
        if (!updaterSnap->NoteText.empty()) status += " | " + updaterSnap->NoteText;
        if (status != state.UpdaterLoggedStatus) {
            state.UpdaterLoggedStatus = status;
            state.LogLines.push_back("check_updates_status=" + status);
        }
    }
#endif

    // --- Architectural proportions (consistent across 1080p docked & 720p handheld) ---
    constexpr size_t kMaxVisibleSlots = 9U;
    const size_t maxCatRows = hasTabs ? std::max<size_t>(5U, state.TheMenu.MaxCategoryRowCount())
                                      : std::max<size_t>(1U, state.TheMenu.ListedCount());
    const size_t slotCount = std::min<size_t>(maxCatRows, kMaxVisibleSlots);
    const float panelWidth = std::round(std::min(width * (hasTabs ? 0.80F : 0.66F), height * (hasTabs ? 1.42F : 1.18F)));
    const float sidebarW = hasTabs ? std::round(panelWidth * 0.255F) : 0.0F;
    const float headerH = std::round(height * 0.082F);
    const float bottomBandH = std::round(height * 0.126F);
    const float listPadY = std::round(height * 0.015F);
    const float maxPanelH = std::round(height * 0.860F);
    const float availRowsH = std::max(120.0F, maxPanelH - headerH - bottomBandH - listPadY * 2.0F);
    const float idealRowStep = std::round(height * 0.072F);
    const float rowStep = std::floor(std::min(idealRowStep, availRowsH / static_cast<float>(slotCount)));
    const float rowGap = std::max(3.0F, std::round(rowStep * 0.095F));
    const float rowH = std::max(24.0F, rowStep - rowGap);
    const float panelHeight = headerH + listPadY * 2.0F + static_cast<float>(slotCount) * rowStep + bottomBandH;

    const ImVec2 panelMin(std::round((width - panelWidth) * 0.5F), std::round((height - panelHeight) * 0.5F));
    const ImVec2 panelMax(panelMin.x + panelWidth, panelMin.y + panelHeight);
    const float splitX = panelMin.x + sidebarW;
    const float headerEndY = panelMin.y + headerH;
    const float bottomBandTop = panelMax.y - bottomBandH;
    const float rounding = std::round(height * 0.022F);
    const float rim = std::max(2.5F, std::round(height * 0.0032F));

    // --- Soft dimmed backdrop (single full-screen pass) ---
    list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(width, height), kDim);

    // --- Single crisp ambient elevation shadow behind the floating console card ---
    const float s1 = std::round(height * 0.011F);
    const float s2 = std::round(height * 0.005F);
    list->AddRectFilled(ImVec2(panelMin.x - s2, panelMin.y + s1), ImVec2(panelMax.x + s2, panelMax.y + s1 + s2),
                        ScaleAlpha(kShadow, 0.52F), rounding + rim + s2);

    // --- Two-pane architectural surfaces (non-overlapping bands to minimize fillrate) ---
    if (hasTabs) {
        // Left navigation rail.
        list->AddRectFilled(panelMin, ImVec2(splitX, panelMax.y), kSidebar, rounding, ImDrawFlags_RoundCornersLeft);
        // Right header band.
        list->AddRectFilled(ImVec2(splitX, panelMin.y), ImVec2(panelMax.x, headerEndY), kPanelLight, rounding,
                            ImDrawFlags_RoundCornersTopRight);
        // Right content sheet (between header and footer: zero hidden overdraw).
        list->AddRectFilled(ImVec2(splitX, headerEndY), ImVec2(panelMax.x, bottomBandTop), kPanel);
        // Right bottom description & action strip.
        list->AddRectFilled(ImVec2(splitX, bottomBandTop), panelMax, kFooterBg, rounding,
                            ImDrawFlags_RoundCornersBottomRight);
        // Continuous architectural hairline rules (vertical split + horizontal header/footer datums).
        list->AddRectFilled(ImVec2(splitX - 1.0F, panelMin.y), ImVec2(splitX + 0.5F, panelMax.y), kDivider);
        list->AddRectFilled(ImVec2(panelMin.x, headerEndY - 1.0F), ImVec2(panelMax.x, headerEndY + 0.5F), kDivider);
        list->AddRectFilled(ImVec2(panelMin.x, bottomBandTop - 1.0F), ImVec2(panelMax.x, bottomBandTop + 0.5F),
                            kDivider);
    } else {
        list->AddRectFilled(panelMin, ImVec2(panelMax.x, headerEndY), kPanelLight, rounding,
                            ImDrawFlags_RoundCornersTop);
        list->AddRectFilled(ImVec2(panelMin.x, headerEndY), ImVec2(panelMax.x, bottomBandTop), kPanel);
        list->AddRectFilled(ImVec2(panelMin.x, bottomBandTop), panelMax, kFooterBg, rounding,
                            ImDrawFlags_RoundCornersBottom);
        list->AddRectFilled(ImVec2(panelMin.x, headerEndY - 1.0F), ImVec2(panelMax.x, headerEndY + 0.5F), kDivider);
        list->AddRectFilled(ImVec2(panelMin.x, bottomBandTop - 1.0F), ImVec2(panelMax.x, bottomBandTop + 0.5F),
                            kDivider);
    }
    // Outer crisp rim border (stroked, zero interior overdraw) + delicate 1px inner bevel sheen.
    list->AddRect(ImVec2(panelMin.x - rim * 0.5F, panelMin.y - rim * 0.5F),
                  ImVec2(panelMax.x + rim * 0.5F, panelMax.y + rim * 0.5F),
                  kRim, rounding + rim * 0.5F, 0, rim);
    list->AddRect(ImVec2(panelMin.x + 1.0F, panelMin.y + 1.0F), ImVec2(panelMax.x - 1.0F, panelMax.y - 1.0F),
                  IM_COL32(255, 255, 255, 34), std::max(1.0F, rounding - 1.0F), 0, 1.0F);

    // --- Left Navigation Rail ---
    const std::string_view uiLang = state.SelectedUiLanguageCode;
    const float railPadX = std::round(sidebarW * 0.085F);
    if (hasTabs) {
        // Title ("Settings") centred cleanly inside the rail header.
        std::string resolvedTitle;
        ImFont* titleFont = nullptr;
        ResolveSettingsTitleHeading(fonts, theme.UseGameTitleFont,
                                    TranslateUiCStr("Settings", uiLang),
                                    resolvedTitle, titleFont);
        const char* title = resolvedTitle.c_str();
        const bool usingGameTitle = (titleFont != nullptr && titleFont == fonts.Title && fonts.Title != fonts.Body);
        const float baseTitleSz = std::round(height * (usingGameTitle ? 0.042F : 0.036F));
        const float maxTitleW = std::max(40.0F, sidebarW - railPadX * 2.2F);
        const float rawTitleW = TextWidth(titleFont, baseTitleSz, title);
        const float titleSize =
            rawTitleW > maxTitleW ? std::max(14.0F, std::floor(baseTitleSz * (maxTitleW / rawTitleW))) : baseTitleSz;
        const float titleW = TextWidth(titleFont, titleSize, title);
        const ImVec2 titlePos(std::round(panelMin.x + (sidebarW - titleW) * 0.5F),
                              std::round(panelMin.y + (headerH - titleSize) * 0.48F));
        if (theme.TitleDropShadow) {
            const float drop = std::max(1.5F, std::round(titleSize * 0.055F));
            DrawText(list, titleFont, titleSize, ImVec2(titlePos.x + drop, titlePos.y + drop),
                     IM_COL32(0, 0, 0, 175), title);
        }
        const ImU32 resolvedTitleCol =
            usingGameTitle ? kTitleText
                           : ((ContrastTextOn(kSidebar) == IM_COL32(28, 24, 16, 255) && !theme.TitleDropShadow)
                                  ? kSidebarText
                                  : (titleFont != nullptr ? kTitleText : kSidebarText));
        if (!usingGameTitle && titleFont != nullptr) {
            DrawBoldText(list, titleFont, titleSize, titlePos, resolvedTitleCol, title);
        } else {
            DrawText(list, titleFont, titleSize, titlePos, resolvedTitleCol, title);
        }
        if (usingGameTitle) {
            // Subtle accent underline anchors the title lettering inside the rail header.
            const float ruleW = std::min(sidebarW - railPadX * 2.4F, titleW * 0.92F);
            const float ruleX = std::round(panelMin.x + (sidebarW - ruleW) * 0.5F);
            const float ruleY = std::round(std::min(headerEndY - 6.0F, titlePos.y + titleSize + 5.0F));
            const ImU32 ruleCol = ScaleAlpha(kSelectRim, 0.72F);
            list->AddRectFilled(ImVec2(ruleX, ruleY), ImVec2(ruleX + ruleW, ruleY + 2.0F), ruleCol, 1.0F);
        }

        // Vertical category items with custom crisp vector icons.
        const float railBodyTop = headerEndY + listPadY;
        const float railBodyH = std::max(40.0F, (bottomBandTop - listPadY) - railBodyTop);
        const float idealCatH = std::round(height * 0.056F);
        const float idealCatGap = std::round(height * 0.010F);
        const float totalIdealCatH = static_cast<float>(categories.size()) * idealCatH +
                                     static_cast<float>(categories.size() - 1U) * idealCatGap;
        const float catScale = totalIdealCatH > railBodyH ? (railBodyH / totalIdealCatH) : 1.0F;
        const float catH = std::round(idealCatH * catScale);
        const float catGap = std::round(idealCatGap * catScale);
        const float catTextSize = std::round(std::min(catH * 0.46F, height * 0.0255F));
        const float iconSz = std::round(catH * 0.43F);
        const float catRadius = std::round(catH * 0.24F);
        const float barW = std::max(3.5F, std::round(height * 0.0042F));
        const float barInset = std::round(catH * 0.16F);
        const float iconCenterX = std::round(panelMin.x + railPadX + barInset + barW + catH * 0.36F);
        const float labelX = std::round(iconCenterX + iconSz * 0.86F);
        const float catChevH = std::round(catH * 0.24F);
        const float catChevW = std::round(catChevH * 0.65F);
        const float catChevRight = splitX - railPadX - std::round(catH * 0.26F);
        const float maxCatLabelW = std::max(24.0F, (catChevRight - catChevW - catH * 0.16F) - labelX);

        const float targetSidebarY = railBodyTop + static_cast<float>(activeCat) * (catH + catGap);
        if (!state.MenuAnim.Active) {
            state.MenuAnim.SidebarFocusY = targetSidebarY;
        } else {
            state.MenuAnim.SidebarFocusY += (targetSidebarY - state.MenuAnim.SidebarFocusY) * smooth;
            if (std::fabs(targetSidebarY - state.MenuAnim.SidebarFocusY) < 0.5F) {
                state.MenuAnim.SidebarFocusY = targetSidebarY;
            }
        }

        // Smooth gliding category selection pill (elevated focus ring when sidebar focused,
        // calm resting tint when editing settings on the right).
        {
            const ImVec2 cMin(panelMin.x + railPadX, std::round(state.MenuAnim.SidebarFocusY));
            const ImVec2 cMax(splitX - railPadX, std::round(state.MenuAnim.SidebarFocusY + catH));
            const float midY = (cMin.y + cMax.y) * 0.5F;
            if (sidebarFocused) {
                list->AddRectFilled(ImVec2(cMin.x, cMin.y + 3.0F), ImVec2(cMax.x, cMax.y + 4.5F),
                                    ScaleAlpha(kShadow, 0.34F), catRadius);
                list->AddRectFilled(cMin, cMax, kSidebarActive, catRadius);
                list->AddRect(cMin, cMax, kSelectRim, catRadius, 0,
                              std::max(1.8F, std::round(height * 0.0020F)));
            } else {
                list->AddRectFilled(cMin, cMax, ScaleAlpha(kSidebarActive, 0.72F), catRadius);
                list->AddRect(cMin, cMax, WithAlpha(kSelectRim, 72), catRadius, 0, 1.0F);
            }
            const float barH = std::round(catH * 0.54F);
            const float barX = cMin.x + barInset;
            list->AddRectFilled(ImVec2(barX, std::round(midY - barH * 0.5F)),
                                ImVec2(barX + barW, std::round(midY + barH * 0.5F)),
                                sidebarFocused ? kSelectRim : ScaleAlpha(kSelectRim, 0.65F), barW * 0.5F);
            if (sidebarFocused) {
                list->AddTriangleFilled(ImVec2(catChevRight, midY),
                                        ImVec2(catChevRight - catChevW, midY - catChevH * 0.5F),
                                        ImVec2(catChevRight - catChevW, midY + catChevH * 0.5F), kSelectRim);
            }
        }

        float cy = railBodyTop;
        for (size_t c = 0U; c < categories.size(); ++c) {
            const bool active = (c == activeCat);
            const float midY = cy + catH * 0.5F;
            const ImU32 iconCol = active ? (sidebarFocused ? kSelectRim : ScaleAlpha(kSelectRim, 0.78F))
                                         : ScaleAlpha(kSidebarText, 0.80F);
            DrawCategoryIcon(list, categories[c], ImVec2(iconCenterX, midY), iconSz, iconCol);

            const std::string catLabelText(StarboardCtr::TitleSettingCategoryLabel(
                StarboardCtr::GetTitleHooks().Settings, categories[c]));
            const char* catLabel = TranslateUiCStr(catLabelText.c_str(), uiLang);
            const float rawW = TextWidth(BodyFont(fonts, catTextSize), catTextSize, catLabel);
            const float drawSz = rawW > maxCatLabelW ? std::max(10.0F, catTextSize * (maxCatLabelW / rawW)) : catTextSize;
            DrawBodyText(list, fonts, drawSz, ImVec2(labelX, std::round(midY - drawSz * 0.50F)),
                         active ? (sidebarFocused ? kSidebarActiveText : ScaleAlpha(kSidebarActiveText, 0.88F))
                                : kSidebarText,
                         catLabel);
            cy += catH + catGap;
        }

        // Rail bottom band: clean two-line signature (game name over Starboard).
        const float railBotMid1 = bottomBandTop + bottomBandH * 0.36F;
        const float railBotMid2 = bottomBandTop + bottomBandH * 0.70F;
        const std::string titleSig = hooks.Identity.DisplayName.empty()
                                         ? std::string("Starboard")
                                         : std::string(hooks.Identity.DisplayName);
        const float baseSigSz = std::round(height * 0.0185F);
        const float maxSigW = std::max(40.0F, sidebarW - railPadX * 1.8F);
        const float rawSigW = TextWidth(BodyFont(fonts, baseSigSz), baseSigSz, titleSig.c_str());
        const float sigSz = rawSigW > maxSigW ? std::max(10.0F, baseSigSz * (maxSigW / rawSigW)) : baseSigSz;
        const float sigW = TextWidth(BodyFont(fonts, sigSz), sigSz, titleSig.c_str());
        const bool showSubBrand = (titleSig != "Starboard");
        const float titleY = showSubBrand ? std::round(railBotMid1 - sigSz * 0.50F)
                                          : std::round(bottomBandTop + (bottomBandH - sigSz) * 0.50F);
        DrawBodyText(list, fonts, sigSz,
                     ImVec2(std::round(panelMin.x + (sidebarW - sigW) * 0.5F), titleY),
                     ScaleAlpha(kSidebarText, 0.86F), titleSig.c_str());

        if (showSubBrand) {
            const char* brandLabel = "Starboard";
            const float brandSz = std::round(height * 0.0165F);
            const float brandW = TextWidth(BodyFont(fonts, brandSz), brandSz, brandLabel);
            DrawBodyText(list, fonts, brandSz,
                         ImVec2(std::round(panelMin.x + (sidebarW - brandW) * 0.5F),
                                std::round(railBotMid2 - brandSz * 0.50F)),
                         ScaleAlpha(kSidebarText, 0.56F), brandLabel);
        }
    }

    // --- Collect listed rows for the active category ---
    std::vector<size_t> listedRows;
    listedRows.reserve(rows.size());
    size_t selectedSlot = 0U;
    for (size_t i = 0U; i < rows.size(); ++i) {
        if (!state.TheMenu.Listed(i)) continue;
        if (i == state.TheMenu.Selected()) selectedSlot = listedRows.size();
        listedRows.push_back(i);
    }

    // --- Right Content Header (Category title + subtle "1 / N" counter) ---
    const float contentX = hasTabs ? splitX : panelMin.x;
    const float contentW = panelMax.x - contentX;
    const float contentPadX = std::round(contentW * 0.042F);
    const float rowLeft = contentX + contentPadX;
    const float rowRight = panelMax.x - contentPadX;

    if (hasTabs && activeCat < categories.size()) {
        const float catHdrSz = std::round(height * 0.034F);
        const std::string catHeader(StarboardCtr::TitleSettingCategoryLabel(
            StarboardCtr::GetTitleHooks().Settings, categories[activeCat]));
        DrawBodyText(list, fonts, catHdrSz,
                     ImVec2(rowLeft, std::round(panelMin.y + (headerH - catHdrSz) * 0.50F)),
                     kSelectedText, TranslateUiCStr(catHeader.c_str(), uiLang));
    } else {
        std::string resolvedTitle;
        ImFont* titleFont = nullptr;
        ResolveSettingsTitleHeading(fonts, true, TranslateUiCStr("SETTINGS", uiLang),
                                    resolvedTitle, titleFont);
        const char* title = resolvedTitle.c_str();
        const float titleSize = std::round(height * 0.048F);
        const float titleW = TextWidth(titleFont, titleSize, title);
        DrawText(list, titleFont, titleSize,
                 ImVec2(std::round(contentX + (contentW - titleW) * 0.5F),
                        std::round(panelMin.y + (headerH - titleSize) * 0.50F)),
                 titleFont != nullptr ? kTitleText : kText, title);
    }

    // --- Smooth 60 FPS animation state & right-pane scrolling ---
    const float rowsTop = headerEndY + listPadY;
    const bool scrollable = listedRows.size() > slotCount;
    if (!state.MenuAnim.Active || state.MenuAnim.LastCategory != activeCat) {
        state.MenuAnim.ScrollTop = 0U;
    }
    if (scrollable) {
        if (selectedSlot < state.MenuAnim.ScrollTop) {
            state.MenuAnim.ScrollTop = selectedSlot;
        } else if (selectedSlot >= state.MenuAnim.ScrollTop + slotCount) {
            state.MenuAnim.ScrollTop = selectedSlot + 1U - slotCount;
        }
        const size_t maxTop = listedRows.size() - slotCount;
        if (state.MenuAnim.ScrollTop > maxTop) state.MenuAnim.ScrollTop = maxTop;
    } else {
        state.MenuAnim.ScrollTop = 0U;
    }
    const size_t firstVisibleSlot = state.MenuAnim.ScrollTop;
    const size_t visibleEndSlot = std::min(listedRows.size(), firstVisibleSlot + slotCount);
    const size_t visibleSelectedSlot = selectedSlot - firstVisibleSlot;
    const float targetFocusY = rowsTop + static_cast<float>(visibleSelectedSlot) * rowStep;
    if (!state.MenuAnim.Active || state.MenuAnim.TogglePos.size() != rows.size()) {
        state.MenuAnim.Active = true;
        state.MenuAnim.LastCategory = activeCat;
        state.MenuAnim.FocusY = targetFocusY;
        state.MenuAnim.TogglePos.resize(rows.size());
        for (size_t i = 0U; i < rows.size(); ++i) {
            const bool isOn = rows[i].Current >= 0 && static_cast<size_t>(rows[i].Current) < rows[i].Values.size() &&
                              rows[i].Values[static_cast<size_t>(rows[i].Current)].Name == "on";
            state.MenuAnim.TogglePos[i] = isOn ? 1.0F : 0.0F;
        }
    } else {
        if (state.MenuAnim.LastCategory != activeCat) {
            state.MenuAnim.LastCategory = activeCat;
            state.MenuAnim.FocusY = targetFocusY;
        } else {
            state.MenuAnim.FocusY += (targetFocusY - state.MenuAnim.FocusY) * smooth;
            if (std::fabs(targetFocusY - state.MenuAnim.FocusY) < 0.5F) state.MenuAnim.FocusY = targetFocusY;
        }
        for (size_t i = 0U; i < rows.size(); ++i) {
            const bool isOn = rows[i].Current >= 0 && static_cast<size_t>(rows[i].Current) < rows[i].Values.size() &&
                              rows[i].Values[static_cast<size_t>(rows[i].Current)].Name == "on";
            const float target = isOn ? 1.0F : 0.0F;
            state.MenuAnim.TogglePos[i] += (target - state.MenuAnim.TogglePos[i]) * smooth;
            if (std::fabs(target - state.MenuAnim.TogglePos[i]) < 0.01F) state.MenuAnim.TogglePos[i] = target;
        }
    }

    // --- Elevated Focus Card (drawn behind rows, zero unselected pill clutter!) ---
    const float cardRadius = std::round(rowH * 0.22F);
    const float focusPadX = std::round(contentPadX * 0.34F);
    const float focusBarW = std::max(3.5F, std::round(height * 0.0042F));
    const float focusBarInset = std::round(rowH * 0.16F);
    if (!listedRows.empty() && !sidebarFocused) {
        const ImVec2 fMin(rowLeft - focusPadX, std::round(state.MenuAnim.FocusY));
        const ImVec2 fMax(rowRight + focusPadX, std::round(state.MenuAnim.FocusY + rowH));
        const float fMidY = (fMin.y + fMax.y) * 0.5F;
        list->AddRectFilled(ImVec2(fMin.x, fMin.y + 3.0F), ImVec2(fMax.x, fMax.y + 4.5F),
                            ScaleAlpha(kShadow, 0.32F), cardRadius);
        list->AddRectFilled(fMin, fMax, kButtonSelected, cardRadius);
        list->AddRect(fMin, fMax, kSelectRim, cardRadius, 0, std::max(1.8F, std::round(height * 0.0020F)));
        const float barH = std::round(rowH * 0.54F);
        const float barX = fMin.x + focusBarInset;
        list->AddRectFilled(ImVec2(barX, std::round(fMidY - barH * 0.5F)),
                            ImVec2(barX + focusBarW, std::round(fMidY + barH * 0.5F)), kSelectRim, focusBarW * 0.5F);
    }

    // --- Hairline Dividers & Settings Rows ---
    const float labelIndent = std::round(focusBarInset + focusBarW + rowH * 0.14F - focusPadX);
    const float labelX = rowLeft + std::max(0.0F, labelIndent);
    const float labelSize = std::round(std::min(rowH * 0.44F, height * 0.0265F));
    const float valueSize = std::round(std::min(rowH * 0.39F, height * 0.0235F));
    const float controlW = std::round(std::clamp(contentW * 0.275F, 155.0F, 308.0F));
    const float controlRight = rowRight;

    // Subtle scrollbar when a category holds more rows than fit on one page.
    if (scrollable) {
        const float barTrackW = std::max(3.5F, std::round(height * 0.0040F));
        const float barTrackX = std::round(panelMax.x - contentPadX * 0.42F - barTrackW * 0.5F);
        const float barTrackTop = rowsTop + 2.0F;
        const float barTrackH = std::max(32.0F, static_cast<float>(slotCount) * rowStep - rowGap - 4.0F);
        list->AddRectFilled(ImVec2(barTrackX, barTrackTop), ImVec2(barTrackX + barTrackW, barTrackTop + barTrackH),
                            WithAlpha(kDivider, 90), barTrackW * 0.5F);
        const float thumbH = std::max(24.0F, barTrackH * (static_cast<float>(slotCount) / static_cast<float>(listedRows.size())));
        const float scrollFrac = static_cast<float>(firstVisibleSlot) / static_cast<float>(listedRows.size() - slotCount);
        const float thumbY = barTrackTop + scrollFrac * (barTrackH - thumbH);
        list->AddRectFilled(ImVec2(barTrackX, thumbY), ImVec2(barTrackX + barTrackW, thumbY + thumbH),
                            ScaleAlpha(kSelectRim, 0.72F), barTrackW * 0.5F);
    }

    for (size_t slot = firstVisibleSlot; slot < visibleEndSlot; ++slot) {
        const size_t index = listedRows[slot];
        const Row& row = rows[index];
        const bool selected = !sidebarFocused && (index == state.TheMenu.Selected());
        const float y = rowsTop + static_cast<float>(slot - firstVisibleSlot) * rowStep;
        const float midY = y + rowH * 0.5F;

        // Crisp 1px hairline between unselected rows (never touching the elevated focus card).
        if (slot + 1U < visibleEndSlot && (sidebarFocused || (slot != selectedSlot && (slot + 1U) != selectedSlot))) {
            const float divY = std::round(y + rowH + rowGap * 0.5F);
            list->AddLine(ImVec2(rowLeft, divY), ImVec2(rowRight, divY), kDivider, 1.0F);
        }

        // Row label (auto-fitted cleanly so it never collides with the control column).
        const char* rowLabelText = TranslateUiCStr(row.Label.c_str(), uiLang);
        const float maxLabelW = std::max(60.0F, (controlRight - controlW - rowH * 0.40F) - labelX);
        const float rawLblW = TextWidth(BodyFont(fonts, labelSize), labelSize, rowLabelText);
        const float drawLblSz =
            rawLblW > maxLabelW ? std::max(11.0F, labelSize * (maxLabelW / rawLblW)) : labelSize;
        DrawBodyText(list, fonts, drawLblSz, ImVec2(labelX, std::round(midY - drawLblSz * 0.50F)),
                     selected ? kSelectedText : kText, rowLabelText);

        // --- Purpose-Built Native Controls ---
        const Value& value = row.Values[static_cast<size_t>(row.Current)];
        std::string dynamicChipText;
        const char* chipText = value.Name.c_str();
        if ((row.Key == "camera_zoom" || row.Key == "camera_distance") && value.Name == "Close") {
            if (const char* distTr = TranslateUiText("Close (distance)", uiLang); distTr != nullptr) {
                chipText = distTr;
            }
        } else if (row.Key == "language" && row.Current > 0) {
            if (value.FileText.has_value()) {
                chipText = NativeLanguageDisplayName(BodyFont(fonts, labelSize), *value.FileText,
                                                     value.Name.c_str());
            }
        } else {
            chipText = TranslateUiCStr(value.Name.c_str(), uiLang);
        }
        bool missingTexturePack = false;
        if (row.Key == "hd_textures") {
            if (!HasTexturePacksInstalled(discoveredTexturePacks)) {
                missingTexturePack = true;
                chipText = TranslateUiCStr("No pack", uiLang);
            } else {
                chipText = TranslateUiCStr("Open", uiLang);
            }
        }
        if (row.Key == "gw_cheat_mismatch") {
            missingTexturePack = true;
            chipText = TranslateUiCStr("Wrong region", uiLang);
        } else if (row.Key.rfind("gw_cheat_", 0U) == 0U) {
            const size_t idx = static_cast<size_t>(std::strtoull(row.Key.c_str() + 9U, nullptr, 10));
            const auto& entries = state.GatewayCheats.Entries();
            if (idx < entries.size() && (entries[idx].StaticCodePatch || entries[idx].HitCodePatch)) {
                missingTexturePack = true;
                chipText = TranslateUiCStr("Code patch", uiLang);
            }
        }
        bool isDownloading = false;
        int downloadPercent = 0;
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (row.Key == "update_channel" && !state.DevModeUnlocked) {
            missingTexturePack = true;
            chipText = TranslateUiCStr("Stable", uiLang);
        }
        if (row.Key == "update_version" && row.Values.size() <= 1U) {
            bool loading = false;
            bool hasErr = false;
            {
                std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
                loading = state.ReleaseListLoading;
                hasErr = !state.ReleaseListError.empty();
            }
            chipText = TranslateUiCStr(loading ? "Loading..." : (hasErr ? "Retry" : "Load list"), uiLang);
        }
        if (row.Key == "check_updates" && updaterSnap.has_value()) {
            chipText = TranslateUiCStr(updaterSnap->ChipText.c_str(), uiLang);
            if (updaterSnap->Phase == SwitchUpdaterUiPhase::Downloading &&
                updaterSnap->ProgressPercent < 100U) {
                isDownloading = true;
                downloadPercent = updaterSnap->ProgressPercent;
            }
        }
#endif

        // 1. Horizontal Slider (Volume, Stick Deadzones, etc.) or Download Progress Bar.
        const bool isSlider = row.IsSlider && row.Values.size() > 1U;
        if (isDownloading || isSlider) {
            const float frac = isDownloading
                                   ? std::clamp(static_cast<float>(downloadPercent) / 100.0F, 0.0F, 1.0F)
                                   : std::clamp(static_cast<float>(row.Current) /
                                                    static_cast<float>(row.Values.size() - 1U),
                                                0.0F, 1.0F);
            const ImU32 fillCol = isDownloading ? kOn : (selected ? kSelectRim : kOther);
            const float labelPad = std::round(rowH * 0.16F);
            const float minSlotW = TextWidth(BodyFont(fonts, valueSize), valueSize, "100%") + labelPad;
            const float pctW = TextWidth(BodyFont(fonts, valueSize), valueSize, chipText);
            const float pctSlotW = std::max(minSlotW, pctW + labelPad);
            DrawBodyText(list, fonts, valueSize,
                         ImVec2(std::round(controlRight - pctW), std::round(midY - valueSize * 0.50F)),
                         selected ? kSelectedText : kText, chipText);

            const float trackGap = std::round(rowH * 0.20F);
            const float trackH = std::max(6.0F, std::round(rowH * 0.14F));
            const float trackRight = controlRight - pctSlotW - trackGap;
            const float trackLeft = controlRight - controlW;
            const float trackW = std::max(0.0F, trackRight - trackLeft);
            if (trackW >= 24.0F) {
                const ImVec2 tMin(trackLeft, std::round(midY - trackH * 0.5F));
                const ImVec2 tMax(trackLeft + trackW, std::round(midY + trackH * 0.5F));
                const float tRad = trackH * 0.5F;
                list->AddRectFilled(tMin, tMax, selected ? kControlSurfaceSel : kControlSurface, tRad);
                list->AddRect(tMin, tMax, selected ? WithAlpha(kSelectRim, 140) : kDivider, tRad, 0, 1.0F);
                const float baseThumbR = std::max(6.5F, trackH * 1.15F);
                const float thumbR = selected ? (baseThumbR * 1.10F) : baseThumbR;
                const float thumbSpan = std::max(0.0F, trackW - baseThumbR);
                const float thumbX = tMin.x + baseThumbR * 0.5F + thumbSpan * frac;
                const float fillW = isDownloading
                                        ? (trackW * frac)
                                        : (frac > 0.0F ? std::max(0.0F, thumbX - tMin.x) : 0.0F);
                if (fillW > 0.5F) {
                    list->PushClipRect(tMin, ImVec2(std::min(tMax.x, tMin.x + fillW), tMax.y), true);
                    list->AddRectFilled(tMin, tMax, fillCol, tRad);
                    list->PopClipRect();
                }
                if (!isDownloading) {
                    if (selected) {
                        list->AddCircleFilled(ImVec2(thumbX, midY), thumbR + std::max(2.5F, trackH * 0.35F),
                                              WithAlpha(kSelectRim, 72), 28);
                    }
                    list->AddCircleFilled(ImVec2(thumbX, midY + 1.5F), thumbR,
                                          IM_COL32(0, 0, 0, selected ? 76 : 52), 24);
                    list->AddCircleFilled(ImVec2(thumbX, midY), thumbR, fillCol, 24);
                    list->AddCircleFilled(ImVec2(thumbX, midY), thumbR * (selected ? 0.62F : 0.66F), kThumbFill, 24);
                }
            }
            continue;
        }

        // 2. Disabled / Missing Pack Status Pill.
        if (missingTexturePack) {
            const float pillH = std::round(rowH * 0.54F);
            const float txtW = TextWidth(BodyFont(fonts, valueSize), valueSize, chipText);
            const float pillW = std::max(controlW * 0.48F, txtW + pillH * 0.90F);
            const ImVec2 pMin(controlRight - pillW, std::round(midY - pillH * 0.5F));
            const ImVec2 pMax(controlRight, std::round(midY + pillH * 0.5F));
            list->AddRectFilled(pMin, pMax, kControlSurface, pillH * 0.48F);
            list->AddRect(pMin, pMax, kDivider, pillH * 0.48F, 0, 1.0F);
            DrawBodyText(list, fonts, valueSize,
                         ImVec2(std::round((pMin.x + pMax.x - txtW) * 0.5F), std::round(midY - valueSize * 0.50F)),
                         kNoteText, chipText);
            continue;
        }

        // 3. Tactile Switch Toggle (on / off booleans).
        if (IsOnOffBooleanRow(row)) {
            const float t = state.MenuAnim.TogglePos[index];
            const bool isOn = value.Name == "on";
            const float trackH = std::round(std::clamp(rowH * 0.46F, 18.0F, 32.0F));
            const float trackW = std::round(trackH * 1.88F);
            const ImVec2 tMin(controlRight - trackW, std::round(midY - trackH * 0.5F));
            const ImVec2 tMax(controlRight, std::round(midY + trackH * 0.5F));
            const float tRad = trackH * 0.5F;
            const ImU32 trackCol = LerpColour(kOff, kOn, t);
            list->AddRectFilled(tMin, tMax, trackCol, tRad);
            list->AddRect(tMin, tMax, isOn ? IM_COL32(255, 255, 255, 42) : WithAlpha(kBadgeBorder, 32), tRad, 0, 1.0F);
            const float thumbR = trackH * 0.385F;
            const float thumbX = tMin.x + tRad + t * (trackW - trackH);
            list->AddCircleFilled(ImVec2(thumbX, midY + 1.5F), thumbR, IM_COL32(0, 0, 0, 58), 24);
            list->AddCircleFilled(ImVec2(thumbX, midY), thumbR, kThumbFill, 24);

            const char* stateLabel = TranslateUiCStr(isOn ? "On" : "Off", uiLang);
            const float lblW = TextWidth(BodyFont(fonts, valueSize), valueSize, stateLabel);
            const float lblGap = std::round(trackH * 0.48F);
            DrawBodyText(list, fonts, valueSize,
                         ImVec2(std::round(tMin.x - lblGap - lblW), std::round(midY - valueSize * 0.50F)),
                         isOn ? kOn : kNoteText, stateLabel);
            continue;
        }

        // 4. Dropdown Select (Target version) or Action Button (Switch Mii Editor, Update game).
        if (row.Key == "update_version") {
            const float dropH = std::round(rowH * 0.62F);
            const ImVec2 dMin(controlRight - controlW, std::round(midY - dropH * 0.5F));
            const ImVec2 dMax(controlRight, std::round(midY + dropH * 0.5F));
            const float dRad = std::round(dropH * 0.28F);
            list->AddRectFilled(dMin, dMax, selected ? kControlSurfaceSel : kControlSurface, dRad);
            list->AddRect(dMin, dMax, selected ? WithAlpha(kSelectRim, 200) : kDivider, dRad, 0,
                          selected ? 1.5F : 1.0F);
            const float chevW = dropH * 0.28F;
            const float chevH = chevW * 0.62F;
            const float chevPad = std::round(dropH * 0.36F);
            const float chevX = dMax.x - chevPad - chevW * 0.5F;
            const ImU32 chevCol = selected ? kSelectRim : ScaleAlpha(kControlText, 0.55F);
            list->AddTriangleFilled(ImVec2(chevX - chevW * 0.5F, midY - chevH * 0.45F),
                                    ImVec2(chevX + chevW * 0.5F, midY - chevH * 0.45F),
                                    ImVec2(chevX, midY + chevH * 0.55F), chevCol);
            const float textLeft = dMin.x + std::round(dropH * 0.38F);
            const float maxDropW = std::max(24.0F, (chevX - chevW * 0.5F - chevPad * 0.6F) - textLeft);
            const float rawW = TextWidth(BodyFont(fonts, valueSize), valueSize, chipText);
            const float drawSz = rawW > maxDropW ? std::max(10.0F, valueSize * (maxDropW / rawW)) : valueSize;
            DrawBodyText(list, fonts, drawSz,
                         ImVec2(std::round(textLeft), std::round(midY - drawSz * 0.50F)),
                         selected ? kSelectedText : kControlText, chipText);
            continue;
        }
        const bool hdTexturesSubmenu =
            (row.Key == "hd_textures" && !discoveredTexturePacks.empty());
        if (row.Values.size() == 1U || row.Key == "edit_miis" || row.Key == "check_updates" ||
            hdTexturesSubmenu) {
            ImU32 btnFill = selected ? kOther : kControlSurface;
            ImU32 btnBorder = selected ? WithAlpha(kOther, 220) : kDivider;
            ImU32 btnText = selected ? ContrastTextOn(kOther) : kControlText;
            const bool miiOpening =
                (row.Key == "edit_miis") && (state.MiiEditorPendingFrames > 0 || state.MiiEditorRequested);
            const bool isOpenAction =
                (row.Key == "edit_miis" || row.Key == "button_mapping" || hdTexturesSubmenu) && !miiOpening;
            const char* btnLabel =
                miiOpening ? TranslateUiCStr("Opening...", uiLang)
                           : ((row.Key == "edit_miis" || row.Key == "button_mapping")
                                  ? TranslateUiCStr("Open", uiLang)
                                  : chipText);
            if (row.Key == "reset_all_settings") {
                const ImU32 dangerCol = IM_COL32(214, 62, 62, 255);
                btnFill = selected ? dangerCol : kControlSurface;
                btnBorder = selected ? dangerCol : WithAlpha(dangerCol, 150);
                btnText = selected ? IM_COL32(255, 255, 255, 255) : dangerCol;
            }
            if (const int slotIdx = SavestateSlotIndexFromKey(row.Key); slotIdx >= 0) {
                const auto& slotInfo = state.SavestateSlotInfos[static_cast<size_t>(slotIdx)];
                btnLabel = TranslateUiCStr(slotInfo.StatusText.c_str(), uiLang);
                if (slotInfo.Occupied) {
                    btnFill = selected ? kOn : kControlSurface;
                    btnBorder = selected ? kOn : WithAlpha(kOn, 165);
                    btnText = selected ? ContrastTextOn(kOn) : kOn;
                } else {
                    btnFill = kControlSurface;
                    btnBorder = selected ? WithAlpha(kSelectRim, 170) : kDivider;
                    btnText = kNoteText;
                }
            }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
            if (row.Key == "check_updates" && updaterSnap.has_value()) {
                if (updaterSnap->Phase == SwitchUpdaterUiPhase::UpdateAvailable ||
                    updaterSnap->Phase == SwitchUpdaterUiPhase::InstalledReadyToRestart ||
                    updaterSnap->Phase == SwitchUpdaterUiPhase::Downloading) {
                    btnFill = kOn;
                    btnBorder = kOn;
                    btnText = ContrastTextOn(kOn);
                } else if (updaterSnap->Phase == SwitchUpdaterUiPhase::UpToDate ||
                           updaterSnap->Phase == SwitchUpdaterUiPhase::Checking) {
                    btnFill = kControlSurface;
                    btnBorder = selected ? WithAlpha(kSelectRim, 175) : kDivider;
                    btnText = kNoteText;
                }
            }
#endif
            const float btnH = std::round(rowH * 0.58F);
            const float chevGap = isOpenAction ? btnH * 0.28F : 0.0F;
            const float chH = btnH * 0.27F;
            const float chW = chH * 0.65F;
            const float chevExtra = isOpenAction ? (chevGap + chW) : 0.0F;
            const float rawW = TextWidth(BodyFont(fonts, valueSize), valueSize, btnLabel);
            const float maxBtnTextW = std::max(40.0F, controlW - btnH * 0.95F - chevExtra);
            const float drawSz = rawW > maxBtnTextW ? std::max(10.0F, valueSize * (maxBtnTextW / rawW)) : valueSize;
            const float txtW = TextWidth(BodyFont(fonts, drawSz), drawSz, btnLabel);
            const float btnW = std::clamp(txtW + btnH * 1.05F + chevExtra, controlW * 0.52F, controlW);
            const ImVec2 bMin(controlRight - btnW, std::round(midY - btnH * 0.5F));
            const ImVec2 bMax(controlRight, std::round(midY + btnH * 0.5F));
            const float bRad = btnH * 0.48F;
            list->AddRectFilled(bMin, bMax, btnFill, bRad);
            list->AddRect(bMin, bMax, btnBorder, bRad, 0, selected ? 1.5F : 1.0F);
            const float contentLeft = (bMin.x + bMax.x - (txtW + chevExtra)) * 0.5F;
            DrawBodyText(list, fonts, drawSz, ImVec2(std::round(contentLeft), std::round(midY - drawSz * 0.50F)),
                         btnText, btnLabel);
            if (isOpenAction) {
                const float chX = std::round(contentLeft + txtW + chevGap);
                list->AddTriangleFilled(ImVec2(chX + chW, midY), ImVec2(chX, midY - chH * 0.5F),
                                        ImVec2(chX, midY + chH * 0.5F), btnText);
            }
            continue;
        }

        // 5. Multi-Option Stepper (sleek surface + crisp chevrons + discrete step bar).
        const bool hasPips = row.Values.size() >= 3U && row.Values.size() <= 8U;
        const float stepH = std::round(rowH * (hasPips ? 0.70F : 0.62F));
        const ImVec2 sMin(controlRight - controlW, std::round(midY - stepH * 0.5F));
        const ImVec2 sMax(controlRight, std::round(midY + stepH * 0.5F));
        const float sRad = std::round(stepH * 0.28F);
        list->AddRectFilled(sMin, sMax, selected ? kControlSurfaceSel : kControlSurface, sRad);
        list->AddRect(sMin, sMax, selected ? WithAlpha(kSelectRim, 185) : kDivider, sRad, 0, selected ? 1.5F : 1.0F);

        const float chevH = stepH * 0.25F;
        const float chevW = chevH * 0.70F;
        const float chevPad = std::round(stepH * 0.34F);
        const bool canStep = row.Values.size() > 1U;
        const ImU32 activeChev = selected ? kSelectRim : ScaleAlpha(kControlText, 0.45F);
        const ImU32 mutedChev = ScaleAlpha(kControlText, 0.16F);
        const float textCenterY = hasPips ? (midY - stepH * 0.12F) : midY;
        const float lx = sMin.x + chevPad;
        list->AddTriangleFilled(ImVec2(lx, textCenterY), ImVec2(lx + chevW, textCenterY - chevH * 0.5F),
                                ImVec2(lx + chevW, textCenterY + chevH * 0.5F), canStep ? activeChev : mutedChev);
        const float rx = sMax.x - chevPad;
        list->AddTriangleFilled(ImVec2(rx, textCenterY), ImVec2(rx - chevW, textCenterY - chevH * 0.5F),
                                ImVec2(rx - chevW, textCenterY + chevH * 0.5F), canStep ? activeChev : mutedChev);

        const float baseStepValSz = hasPips ? std::round(valueSize * 0.92F) : valueSize;
        const bool hasSwatch = (value.SwatchRgba32 != 0U);
        const float swatchR = hasSwatch ? std::max(4.0F, std::round(baseStepValSz * 0.34F)) : 0.0F;
        const float swatchGap = hasSwatch ? std::max(5.0F, std::round(baseStepValSz * 0.34F)) : 0.0F;
        const float swatchExtra = hasSwatch ? (swatchR * 2.0F + swatchGap) : 0.0F;
        const float maxInnerW = std::max(20.0F, controlW - (chevPad + chevW) * 2.35F);
        const float maxValW = std::max(16.0F, maxInnerW - swatchExtra);
        const float rawValW = TextWidth(BodyFont(fonts, baseStepValSz), baseStepValSz, chipText);
        const float valSz = rawValW > maxValW ? std::max(10.0F, baseStepValSz * (maxValW / rawValW)) : baseStepValSz;
        const float valW = TextWidth(BodyFont(fonts, valSz), valSz, chipText);
        const float contentLeft = (sMin.x + sMax.x - (swatchExtra + valW)) * 0.5F;
        if (hasSwatch) {
            const ImU32 swatchCol = (value.SwatchRgba32 & 0xFF000000U) != 0U
                                        ? static_cast<ImU32>(value.SwatchRgba32)
                                        : WithAlpha(static_cast<ImU32>(value.SwatchRgba32), 255U);
            const float sr = static_cast<float>(swatchCol & 0xFFU);
            const float sg = static_cast<float>((swatchCol >> 8U) & 0xFFU);
            const float sb = static_cast<float>((swatchCol >> 16U) & 0xFFU);
            const float luma = 0.299F * sr + 0.587F * sg + 0.114F * sb;
            const ImVec2 sc(std::round(contentLeft + swatchR), std::round(textCenterY));
            const ImU32 outerBorder = luma > 160.0F ? IM_COL32(20, 24, 30, 130) : IM_COL32(255, 255, 255, 115);
            const ImU32 innerRing = luma > 160.0F ? IM_COL32(0, 0, 0, 48) : IM_COL32(255, 255, 255, 58);
            list->AddCircleFilled(ImVec2(sc.x, sc.y + 1.0F), swatchR, IM_COL32(0, 0, 0, 44), 24);
            list->AddCircleFilled(sc, swatchR, swatchCol, 24);
            list->AddCircle(sc, swatchR, outerBorder, 24, 1.25F);
            list->AddCircle(sc, std::max(1.0F, swatchR - 1.25F), innerRing, 24, 0.75F);
        }
        DrawBodyText(list, fonts, valSz,
                     ImVec2(std::round(contentLeft + swatchExtra), std::round(textCenterY - valSz * 0.50F)),
                     kControlText, chipText);

        if (hasPips) {
            const size_t n = row.Values.size();
            const float pipH = std::max(2.5F, std::round(stepH * 0.068F));
            const float pipGap = std::max(3.5F, std::round(stepH * 0.105F));
            const float pipSpanW = std::min(controlW * 0.58F, static_cast<float>(n) * stepH * 0.50F);
            const float pipW = std::max(6.0F, (pipSpanW - pipGap * static_cast<float>(n - 1U)) / static_cast<float>(n));
            const float totalPipW = pipW * static_cast<float>(n) + pipGap * static_cast<float>(n - 1U);
            float px = std::round((sMin.x + sMax.x - totalPipW) * 0.5F);
            const float py = std::round(sMax.y - pipH - std::max(3.0F, stepH * 0.085F));
            for (size_t p = 0U; p < n; ++p) {
                const bool cur = static_cast<int>(p) == row.Current;
                const ImU32 pipCol = cur ? (selected ? kSelectRim : kOther) : ScaleAlpha(kNoteText, 0.28F);
                list->AddRectFilled(ImVec2(px, py), ImVec2(px + pipW, py + pipH), pipCol, pipH * 0.5F);
                px += pipW + pipGap;
            }
        }
    }

    // --- Anchored Bottom Description Strip & Right-Aligned Action Prompts ---
    const float descZoneH = bottomBandH * 0.50F;
    const float footZoneH = bottomBandH - descZoneH;
    const float descMidY = bottomBandTop + descZoneH * 0.52F;
    const float footMidY = bottomBandTop + descZoneH + footZoneH * 0.46F;
    const float noteSize = std::round(height * 0.0215F);

    if (sidebarFocused && activeCat < categories.size()) {
        const std::string& cat = categories[activeCat];
        const char* catNote = "Press A or Right to adjust settings in this category";
        if (cat == "Display") {
            catNote = hooks.ShowDistanceFogSetting
                          ? "Resolution, fog, upscaling, texture packs, and overlays"
                          : "Resolution, upscaling, texture packs, and overlays";
        } else if (cat == "Appearance") {
            catNote = "Customise character and visual colour presets";
        } else if (cat == "Controls") {
            catNote = state.ControlConfig != nullptr
                          ? "Button mapping, menu shortcut, stick deadzones, and rumble"
                          : "Menu shortcut, button hints, and HD Rumble";
        } else if (cat == "Camera") {
            catNote = hooks.ShowMotionSettings
                          ? "Camera distance, axis inversion, and motion aiming"
                          : "Adjust how far back the camera sits";
        } else if (cat == "Audio") {
            catNote = "Adjust overall, music, and sound effect volume";
        } else if (cat == "Cheats") {
            catNote = "Optional gameplay modifiers and custom cheats";
        } else if (cat == "Save states") {
            catNote = "Save, load, overwrite, or delete snapshot slots";
        } else if (cat == "System") {
            const bool showSysMii = hooks.ShowMiiSettings && hooks.ShowSystemMiiSettings;
            if (showSysMii) {
                catNote = state.AvailableLanguages.size() > 1U
                              ? "Language, Mii selection, updates, and settings reset"
                              : "Mii selection, updates, and settings reset";
            } else {
                catNote = state.AvailableLanguages.size() > 1U
                              ? "Language, software updates, and settings reset"
                              : "Software updates and settings reset";
            }
        }
        const float accentW = std::max(3.0F, std::round(height * 0.0032F));
        const float accentH = std::round(noteSize * 0.92F);
        list->AddRectFilled(ImVec2(rowLeft, std::round(descMidY - accentH * 0.5F)),
                            ImVec2(rowLeft + accentW, std::round(descMidY + accentH * 0.5F)),
                            kSelectRim, accentW * 0.5F);
        const float textStartX = rowLeft + accentW + std::round(noteSize * 0.55F);
        const float maxNoteW = std::max(40.0F, rowRight - textStartX);
        // A title may word the line for its own category.
        const std::string titleNote(StarboardCtr::TitleSettingCategoryNote(
            StarboardCtr::GetTitleHooks().Settings, cat, catNote));
        const std::string translatedCatNote = TranslateUiDynamic(titleNote, uiLang);
        catNote = translatedCatNote.c_str();
        const float rawNoteW = TextWidth(BodyFont(fonts, noteSize), noteSize, catNote);
        const float drawNoteSz = rawNoteW > maxNoteW ? std::max(10.0F, noteSize * (maxNoteW / rawNoteW)) : noteSize;
        DrawBodyText(list, fonts, drawNoteSz,
                     ImVec2(textStartX, std::round(descMidY - drawNoteSz * 0.50F)), kNoteText, catNote);
    } else if (const size_t selected = state.TheMenu.Selected(); selected < rows.size()) {
        const char* note = nullptr;
        std::string dynamicNote;
        if (!rows[selected].Description.empty()) {
            note = rows[selected].Description.c_str();
        } else if (rows[selected].When == Applies::NextStart) {
            note = "Takes effect the next time the game starts";
        }
        if (rows[selected].Key == "hd_textures") {
            if (!HasTexturePacksInstalled(discoveredTexturePacks)) {
#if defined(__SWITCH__)
                dynamicNote = "No pack found in " + hooks.Identity.SwitchPath("textures/");
#else
                dynamicNote = "No pack found in textures/";
#endif
            } else if (discoveredTexturePacks.size() >= 2U) {
                dynamicNote = "Press A to manage texture packs, quality, and priority";
            } else if (discoveredTexturePacks.size() == 1U) {
                dynamicNote = "Press A to manage texture pack and quality";
            } else {
                dynamicNote = "Custom textures from textures/ (Half uses less memory)";
            }
            note = dynamicNote.c_str();
        }
        if (const int slotIdx = SavestateSlotIndexFromKey(rows[selected].Key); slotIdx >= 0) {
            const auto& slotInfo = state.SavestateSlotInfos[static_cast<size_t>(slotIdx)];
            note = slotInfo.Occupied
                       ? (slotIdx == 0
                              ? "Press A to overwrite, X to load, R to copy to a slot, or Y to delete"
                              : "Press A to overwrite, X to load, or Y to delete this slot")
                       : "Empty slot - press A to save current gameplay and save data";
        }
        if (rows[selected].Key == "menu_combo") {
            dynamicNote = std::string("Hold ") +
                          ShortcutComboLabel(state.TheMenu.ActiveShortcutCombo()) +
                          " for 0.5s to open or close Settings";
            note = dynamicNote.c_str();
        }
        if (rows[selected].Key == "hud_scale") {
            note = state.DockedMode
                       ? "Adjust on-screen HUD size (docked mode)"
                       : "Adjust on-screen HUD size (handheld mode)";
        }
        if (rows[selected].Key == "language") {
            if (rows[selected].Current != rows[selected].Configured) {
                note = "Restart the game to apply the new language";
            } else if (rows[selected].Current == 0) {
                const char* activeLabel = NativeLanguageDisplayName(
                    BodyFont(fonts, noteSize), state.ActiveBootLanguageCode,
                    state.ActiveBootLanguageLabel.c_str());
                dynamicNote = std::string("Follow Switch system language (active: ") +
                              activeLabel + ")";
                note = dynamicNote.c_str();
            } else {
                note = "Game language (applies on next launch)";
            }
        }
        if (rows[selected].Key == "mii") {
            note = StarboardCtr::MiiBridge::HasBridgeMiis()
                       ? "Mii shown on your save file (next start)"
                       : "Create Miis in the Switch Mii Editor";
        }
        if (rows[selected].Key == "edit_miis" &&
            (state.MiiEditorPendingFrames > 0 || state.MiiEditorRequested)) {
            note = "Opening Switch Mii Editor...";
        }
        if (rows[selected].Key.rfind("gw_cheat_", 0U) == 0U && rows[selected].Key != "gw_cheat_mismatch") {
            const size_t idx = static_cast<size_t>(std::strtoull(rows[selected].Key.c_str() + 9U, nullptr, 10));
            const auto& entries = state.GatewayCheats.Entries();
            if (idx < entries.size() && (entries[idx].StaticCodePatch || entries[idx].HitCodePatch)) {
                note = "Requires ARM32 code patching (not supported yet)";
            }
        }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
        if (rows[selected].Key == "update_channel") {
            if (!state.DevModeUnlocked) {
                if (state.DevUnlockTaps >= 4 && state.DevUnlockTaps < 7) {
                    const int left = 7 - state.DevUnlockTaps;
                    dynamicNote = std::to_string(left) +
                                  (left == 1 ? " more press to unlock developer options"
                                             : " more presses to unlock developer options");
                    note = dynamicNote.c_str();
                } else {
                    note = "Receiving stable releases";
                }
            } else if (state.DevJustUnlocked) {
                note = "Developer options unlocked";
            } else {
                note = "Switch between stable releases and test pre-releases";
            }
        }
        if (rows[selected].Key == "update_version") {
            std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
            if (state.ReleaseListLoading) {
                note = "Loading releases from GitHub...";
            } else if (!state.ReleaseListError.empty() && state.ReleaseListEntries.empty()) {
                dynamicNote = "Could not load releases: " + state.ReleaseListError;
                note = dynamicNote.c_str();
            } else if (state.ReleaseListEntries.empty()) {
                note = "Press A to load available releases";
            } else if (rows[selected].Current == 0) {
                note = "Press A to choose a specific version";
            } else {
                dynamicNote = "Selected " + rows[selected].Values[static_cast<size_t>(rows[selected].Current)].Name +
                              ", press Update game to install";
                note = dynamicNote.c_str();
            }
        }
        if (rows[selected].Key == "check_updates" && updaterSnap.has_value() && !updaterSnap->NoteText.empty()) {
            note = updaterSnap->NoteText.c_str();
        }
#endif
        if (note != nullptr) {
            const std::string translatedNote = TranslateUiDynamic(note, uiLang);
            const char* drawNote = translatedNote.c_str();
            const float accentW = std::max(3.0F, std::round(height * 0.0032F));
            const float accentH = std::round(noteSize * 0.92F);
            list->AddRectFilled(ImVec2(rowLeft, std::round(descMidY - accentH * 0.5F)),
                                ImVec2(rowLeft + accentW, std::round(descMidY + accentH * 0.5F)),
                                kSelectRim, accentW * 0.5F);
            const float textStartX = rowLeft + accentW + std::round(noteSize * 0.55F);
            const float maxNoteW = std::max(40.0F, rowRight - textStartX);
            const float rawNoteW = TextWidth(BodyFont(fonts, noteSize), noteSize, drawNote);
            const float drawNoteSz = rawNoteW > maxNoteW ? std::max(10.0F, noteSize * (maxNoteW / rawNoteW)) : noteSize;
            DrawBodyText(list, fonts, drawNoteSz,
                         ImVec2(textStartX, std::round(descMidY - drawNoteSz * 0.50F)), kNoteText, drawNote);
        }
    }

    // Subtle divider between description strip and button prompt bar.
    list->AddLine(ImVec2(rowLeft, std::round(bottomBandTop + descZoneH)),
                  ImVec2(rowRight, std::round(bottomBandTop + descZoneH)), ScaleAlpha(kDivider, 0.55F), 1.0F);

    // Action prompts: right-aligned Joy-Con caps, dynamically adapted to the active row.
    struct FooterPrompt {
        const char* Cap = "";
        const char* Label = "";
        bool SliderBadge = false;
    };
    std::array<FooterPrompt, 5> prompts{};
    size_t promptCount = 0U;
    const char* change = sidebarFocused ? "Open" : "Change";
    const char* close = (hasTabs && !sidebarFocused) ? "Back" : "Close";
    bool isSavestateSlotRow = false;
    bool savestateSlotOccupied = false;
    bool savestateSlotIsQuick = false;
    bool isHdTexturesManageRow = false;
    bool isSliderRow = false;
    bool selectedCanReset = false;
    const bool anyResettableInTab = state.TheMenu.HasResettableInActiveCategory();
    if (!sidebarFocused) {
        if (const size_t selected = state.TheMenu.Selected(); selected < rows.size()) {
            if (const int slotIdx = SavestateSlotIndexFromKey(rows[selected].Key); slotIdx >= 0) {
                isSavestateSlotRow = true;
                savestateSlotOccupied = state.SavestateSlotInfos[static_cast<size_t>(slotIdx)].Occupied;
                savestateSlotIsQuick = (slotIdx == 0);
                change = savestateSlotOccupied ? "Overwrite" : "Save";
            } else if (rows[selected].Key == "hd_textures" && !discoveredTexturePacks.empty()) {
                isHdTexturesManageRow = true;
            } else if (rows[selected].Key == "edit_miis") {
                change = (state.MiiEditorPendingFrames > 0 || state.MiiEditorRequested) ? "Opening..." : "Open";
            } else if (rows[selected].Key == "button_mapping") {
                change = "Open";
            } else if (rows[selected].Key == "reset_all_settings") {
                change = "Reset";
            } else if (rows[selected].Key == "update_version") {
                change = "Choose";
            } else if (rows[selected].IsSlider) {
                isSliderRow = true;
                change = "Adjust";
            }
            selectedCanReset = rows[selected].CanReset();
        }
    }
#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    if (updaterSnap.has_value() &&
        (updaterSnap->Phase == SwitchUpdaterUiPhase::Checking ||
         updaterSnap->Phase == SwitchUpdaterUiPhase::Downloading)) {
        close = "Cancel";
    }
    if (!sidebarFocused) {
        if (const size_t selected = state.TheMenu.Selected();
            selected < rows.size() && rows[selected].Key == "check_updates" && updaterSnap.has_value()) {
            if (updaterSnap->Phase == SwitchUpdaterUiPhase::Checking ||
                updaterSnap->Phase == SwitchUpdaterUiPhase::Downloading) {
                change = "Updating...";
            } else if (updaterSnap->Phase == SwitchUpdaterUiPhase::InstalledReadyToRestart) {
                change = updaterSnap->ChipText == "relaunching" ? "Relaunching..." : "Restart";
            } else if (updaterSnap->Phase == SwitchUpdaterUiPhase::UpdateAvailable) {
                change = "Install";
            } else {
                change = "Check";
            }
        }
    }
#endif
    if (isSavestateSlotRow) {
        prompts[promptCount++] = {"A", change, false};
        if (savestateSlotOccupied) {
            prompts[promptCount++] = {"X", "Load", false};
            if (savestateSlotIsQuick) {
                prompts[promptCount++] = {"R", "Copy", false};
            }
            prompts[promptCount++] = {"Y", "Delete", false};
        }
        prompts[promptCount++] = {"B", close, false};
    } else if (isHdTexturesManageRow) {
        prompts[promptCount++] = {"A", "Manage", false};
        if (!sidebarFocused && selectedCanReset) {
            prompts[promptCount++] = {"Y", "Reset", false};
        }
        if (!sidebarFocused && anyResettableInTab) {
            prompts[promptCount++] = {"X", "Reset tab", false};
        }
        prompts[promptCount++] = {"B", close, false};
    } else {
        prompts[promptCount++] = {"A", change, isSliderRow};
        if (!sidebarFocused && selectedCanReset) {
            prompts[promptCount++] = {"Y", "Reset", false};
        }
        if (!sidebarFocused && anyResettableInTab) {
            prompts[promptCount++] = {"X", "Reset tab", false};
        }
        prompts[promptCount++] = {"B", close, false};
    }

    for (size_t i = 0U; i < promptCount; ++i) {
        prompts[i].Label = TranslateUiCStr(prompts[i].Label, uiLang);
    }

    float capSize = std::round(height * 0.0285F);
    float footerTextSz = std::round(height * 0.0205F);
    float capGap = std::round(capSize * 0.34F);
    float groupGap = std::round(capSize * 1.05F);
    const auto badgeWFor = [](const FooterPrompt& p, float cSz) {
        return p.SliderBadge ? std::round(cSz * 1.38F) : cSz;
    };
    const auto measurePrompts = [&](float cSz, float tSz, float cGap, float gGap) {
        float total = 0.0F;
        for (size_t i = 0U; i < promptCount; ++i) {
            total += badgeWFor(prompts[i], cSz) + cGap + TextWidth(BodyFont(fonts, tSz), tSz, prompts[i].Label);
            if (i + 1U < promptCount) total += gGap;
        }
        return total;
    };
    float promptW = measurePrompts(capSize, footerTextSz, capGap, groupGap);
    const float maxPromptW = std::max(120.0F, rowRight - rowLeft);
    if (promptW > maxPromptW && promptW > 0.0F) {
        const float shrink = std::max(0.72F, maxPromptW / promptW);
        capSize = std::max(14.0F, std::floor(capSize * shrink));
        footerTextSz = std::max(11.0F, std::floor(footerTextSz * shrink));
        capGap = std::max(4.0F, std::floor(capGap * shrink));
        groupGap = std::max(8.0F, std::floor(groupGap * shrink));
        promptW = measurePrompts(capSize, footerTextSz, capGap, groupGap);
    }
    float fx = std::max(rowLeft, std::round(rowRight - promptW));
    for (size_t i = 0U; i < promptCount; ++i) {
        const float bw = badgeWFor(prompts[i], capSize);
        if (prompts[i].SliderBadge) {
            DrawSliderStepBadge(list, ImVec2(fx + bw * 0.5F, footMidY), capSize, kBadgeBg, kBadgeBorder);
        } else {
            DrawButtonBadge(list, fonts, ImVec2(fx + bw * 0.5F, footMidY), capSize, prompts[i].Cap,
                            kBadgeBg, kBadgeBorder);
        }
        fx += bw + capGap;
        const float lblW = TextWidth(BodyFont(fonts, footerTextSz), footerTextSz, prompts[i].Label);
        DrawBodyText(list, fonts, footerTextSz, ImVec2(fx, std::round(footMidY - footerTextSz * 0.50F)),
                     kNoteText, prompts[i].Label);
        fx += lblW + groupGap;
    }

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
    // --- Floating Switch-style Dropdown Picker for Target version ---
    if (state.VersionDropdownOpen) {
        const Row* verRow = state.TheMenu.Find("update_version");
        if (verRow != nullptr && !verRow->Values.empty()) {
            list->AddRectFilled(panelMin, panelMax, IM_COL32(0, 0, 0, 128), rounding);
            const size_t totalItems = verRow->Values.size();
            bool loadingNow = false;
            std::string loadErr;
            {
                std::lock_guard<std::mutex> lock(state.ReleaseListMutex);
                loadingNow = state.ReleaseListLoading;
                loadErr = state.ReleaseListError;
            }
            const int maxVisible = 6;
            const int visCount = std::max(1, std::min<int>(static_cast<int>(totalItems), maxVisible));
            const bool showStatusLine = loadingNow || (!loadErr.empty() && totalItems <= 1U);
            const float dropW = std::round(panelWidth * 0.48F);
            const float dropHeaderH = std::round(height * 0.062F);
            const float dropItemH = std::round(height * 0.056F);
            const float dropItemGap = std::max(3.0F, std::round(height * 0.006F));
            const float dropPad = std::round(height * 0.018F);
            const float statusLineH = showStatusLine ? std::round(height * 0.036F) : 0.0F;
            const float dropFootH = std::round(height * 0.052F);
            const float listH = static_cast<float>(visCount) * dropItemH +
                                static_cast<float>(std::max(0, visCount - 1)) * dropItemGap;
            const float dropH = dropHeaderH + dropPad + listH + statusLineH + dropPad + dropFootH;
            const ImVec2 dMin(std::round(panelMin.x + (panelWidth - dropW) * 0.5F),
                              std::round(panelMin.y + (panelHeight - dropH) * 0.5F));
            const ImVec2 dMax(dMin.x + dropW, dMin.y + dropH);
            const float dRound = std::round(height * 0.018F);

            // Elevation shadow + modal card frame.
            list->AddRectFilled(ImVec2(dMin.x - 4.0F, dMin.y + 8.0F), ImVec2(dMax.x + 4.0F, dMax.y + 12.0F),
                                ScaleAlpha(kShadow, 0.58F), dRound + 4.0F);
            list->AddRectFilled(ImVec2(dMin.x - 2.0F, dMin.y - 2.0F), ImVec2(dMax.x + 2.0F, dMax.y + 2.0F),
                                WithAlpha(kSelectRim, 220), dRound + 2.0F);
            list->AddRectFilled(dMin, dMax, kPanel, dRound);
            list->AddRectFilled(dMin, ImVec2(dMax.x, dMin.y + dropHeaderH), kPanelLight, dRound,
                                ImDrawFlags_RoundCornersTop);
            list->AddRectFilled(ImVec2(dMin.x, dMax.y - dropFootH), dMax, kFooterBg, dRound,
                                ImDrawFlags_RoundCornersBottom);
            list->AddRectFilled(ImVec2(dMin.x, dMin.y + dropHeaderH - 1.0F),
                                ImVec2(dMax.x, dMin.y + dropHeaderH + 0.5F), kDivider);
            list->AddRectFilled(ImVec2(dMin.x, dMax.y - dropFootH - 1.0F),
                                ImVec2(dMax.x, dMax.y - dropFootH + 0.5F), kDivider);

            const float hdrTextSz = std::round(height * 0.0265F);
            DrawBodyText(list, fonts, hdrTextSz,
                         ImVec2(std::round(dMin.x + dropPad * 1.1F),
                                std::round(dMin.y + (dropHeaderH - hdrTextSz) * 0.50F)),
                         kSelectedText, TranslateUiCStr("Target version", uiLang));

            const int cursor = std::clamp(state.VersionDropdownCursor, 0, static_cast<int>(totalItems) - 1);
            int scrollTop = std::clamp(state.VersionDropdownScroll, 0,
                                       std::max(0, static_cast<int>(totalItems) - visCount));
            if (cursor < scrollTop) scrollTop = cursor;
            if (cursor >= scrollTop + visCount) scrollTop = cursor - visCount + 1;
            state.VersionDropdownScroll = scrollTop;

            const float itemLeft = dMin.x + dropPad;
            const bool hasScroll = static_cast<int>(totalItems) > visCount;
            const float scrollTrackW = hasScroll ? std::max(4.0F, std::round(height * 0.0045F)) : 0.0F;
            const float itemRight = dMax.x - dropPad - (hasScroll ? (scrollTrackW + dropPad * 0.55F) : 0.0F);
            const float itemTextSz = std::round(height * 0.0245F);
            const float itemRad = std::round(dropItemH * 0.24F);
            float iy = dMin.y + dropHeaderH + dropPad;
            for (int vi = 0; vi < visCount; ++vi) {
                const int idx = scrollTop + vi;
                if (idx >= static_cast<int>(totalItems)) break;
                const bool isFocused = (idx == cursor);
                const bool isCurrent = (idx == verRow->Current);
                const ImVec2 iMin(itemLeft, std::round(iy));
                const ImVec2 iMax(itemRight, std::round(iy + dropItemH));
                const float iMidY = (iMin.y + iMax.y) * 0.5F;
                if (isFocused) {
                    list->AddRectFilled(iMin, iMax, kControlSurfaceSel, itemRad);
                    list->AddRect(iMin, iMax, kSelectRim, itemRad, 0, 1.8F);
                    const float barW = std::max(3.5F, std::round(height * 0.0038F));
                    const float barH = std::round(dropItemH * 0.54F);
                    list->AddRectFilled(ImVec2(iMin.x + 6.0F, std::round(iMidY - barH * 0.5F)),
                                        ImVec2(iMin.x + 6.0F + barW, std::round(iMidY + barH * 0.5F)),
                                        kSelectRim, barW * 0.5F);
                } else {
                    list->AddRectFilled(iMin, iMax, ScaleAlpha(kControlSurface, 0.55F), itemRad);
                }
                const char* itemLabel = verRow->Values[static_cast<size_t>(idx)].Name.c_str();
                const float lblX = std::round(iMin.x + dropItemH * 0.42F);
                const float rightReserve = isCurrent ? (dropItemH * 0.65F) : (dropItemH * 0.30F);
                const float maxLblW = std::max(40.0F, (iMax.x - rightReserve) - lblX);
                const float rawW = TextWidth(BodyFont(fonts, itemTextSz), itemTextSz, itemLabel);
                const float drawSz = rawW > maxLblW ? std::max(10.0F, itemTextSz * (maxLblW / rawW)) : itemTextSz;
                DrawBodyText(list, fonts, drawSz, ImVec2(lblX, std::round(iMidY - drawSz * 0.50F)),
                             isFocused ? kSelectedText : kText, itemLabel);
                if (isCurrent) {
                    const float dotR = std::max(4.5F, std::round(dropItemH * 0.13F));
                    list->AddCircleFilled(ImVec2(iMax.x - dropItemH * 0.36F, iMidY), dotR, kOn, 20);
                }
                iy += dropItemH + dropItemGap;
            }

            if (hasScroll) {
                const float trackX = dMax.x - dropPad - scrollTrackW;
                const float trackTop = dMin.y + dropHeaderH + dropPad;
                const float trackH = listH;
                list->AddRectFilled(ImVec2(trackX, trackTop), ImVec2(trackX + scrollTrackW, trackTop + trackH),
                                    ScaleAlpha(kDivider, 0.55F), scrollTrackW * 0.5F);
                const float thumbH = std::max(20.0F, trackH * (static_cast<float>(visCount) /
                                                               static_cast<float>(totalItems)));
                const float maxScroll = static_cast<float>(std::max<int>(1, static_cast<int>(totalItems) - visCount));
                const float thumbY = trackTop + (trackH - thumbH) * (static_cast<float>(scrollTop) / maxScroll);
                list->AddRectFilled(ImVec2(trackX, thumbY), ImVec2(trackX + scrollTrackW, thumbY + thumbH),
                                    kSelectRim, scrollTrackW * 0.5F);
            }

            if (showStatusLine) {
                const std::string statusMsg = TranslateUiDynamic(
                    loadingNow ? std::string("Loading releases from GitHub...")
                               : ("Could not load releases: " + loadErr),
                    uiLang);
                const float stSz = std::round(height * 0.0195F);
                const float stY = std::round(dMin.y + dropHeaderH + dropPad + listH + statusLineH * 0.5F - stSz * 0.5F);
                const float maxStW = std::max(40.0F, dropW - dropPad * 2.0F);
                const float rawStW = TextWidth(BodyFont(fonts, stSz), stSz, statusMsg.c_str());
                const float drawStSz = rawStW > maxStW ? std::max(10.0F, stSz * (maxStW / rawStW)) : stSz;
                DrawBodyText(list, fonts, drawStSz, ImVec2(std::round(itemLeft), stY), kNoteText, statusMsg.c_str());
            }

            // Dropdown footer prompts: [A] Select   [B] Cancel
            const float dFootMidY = dMax.y - dropFootH * 0.5F;
            const float dCapSz = std::round(height * 0.025F);
            const float dFootSz = std::round(height * 0.0195F);
            const float dCapGap = std::round(dCapSz * 0.34F);
            const float dGrpGap = std::round(dCapSz * 1.05F);
            const char* selLbl = TranslateUiCStr("Select", uiLang);
            const char* canLbl = TranslateUiCStr("Cancel", uiLang);
            const float selW = TextWidth(BodyFont(fonts, dFootSz), dFootSz, selLbl);
            const float canW = TextWidth(BodyFont(fonts, dFootSz), dFootSz, canLbl);
            const float dPromptW = dCapSz + dCapGap + selW + dGrpGap + dCapSz + dCapGap + canW;
            float dfx = std::round(dMax.x - dropPad - dPromptW);
            DrawButtonBadge(list, fonts, ImVec2(dfx + dCapSz * 0.5F, dFootMidY), dCapSz, "A", kBadgeBg, kBadgeBorder);
            dfx += dCapSz + dCapGap;
            DrawBodyText(list, fonts, dFootSz, ImVec2(dfx, std::round(dFootMidY - dFootSz * 0.50F)), kNoteText,
                         selLbl);
            dfx += selW + dGrpGap;
            DrawButtonBadge(list, fonts, ImVec2(dfx + dCapSz * 0.5F, dFootMidY), dCapSz, "B", kBadgeBg, kBadgeBorder);
            dfx += dCapSz + dCapGap;
            DrawBodyText(list, fonts, dFootSz, ImVec2(dfx, std::round(dFootMidY - dFootSz * 0.50F)), kNoteText,
                         canLbl);
        }
    }
#endif

    // --- Revamped Two-Column Switch-Style Controller Button Mapping Screen ---
    if (state.ButtonMapOpen && state.ControlConfig != nullptr) {
        const auto cfg = state.ControlConfig->Snapshot().Config;
        const auto mapped = ExtractMappedButtons(cfg);
        const auto defaultPreset = DefaultTitleButtonMappingPreset();
        const auto defaultMapped = PresetGamepadButtons(defaultPreset);
        const auto activePreset = DetectActiveButtonMappingPreset(cfg);
        const auto nowTp = std::chrono::steady_clock::now();
        const bool showFeedback = !state.ButtonMapFeedbackText.empty() && nowTp < state.ButtonMapFeedbackExpiresAt;

        list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(width, height), IM_COL32(0, 0, 0, 140));
        const float modalW = std::round(std::min(width * 0.86F, height * 1.50F));
        const float modalH = std::round(height * 0.88F);
        const ImVec2 mMin(std::round((width - modalW) * 0.5F), std::round((height - modalH) * 0.5F));
        const ImVec2 mMax(mMin.x + modalW, mMin.y + modalH);
        const float mRound = std::round(height * 0.020F);
        const float modalHdrH = std::round(height * 0.068F);
        const float modalFootH = std::round(height * 0.058F);
        const float modalPad = std::round(height * 0.018F);

        // Elevation shadow + crisp Switch modal frame.
        list->AddRectFilled(ImVec2(mMin.x - 5.0F, mMin.y + 9.0F), ImVec2(mMax.x + 5.0F, mMax.y + 14.0F),
                            ScaleAlpha(kShadow, 0.62F), mRound + 5.0F);
        list->AddRectFilled(ImVec2(mMin.x - 2.0F, mMin.y - 2.0F), ImVec2(mMax.x + 2.0F, mMax.y + 2.0F),
                            WithAlpha(kSelectRim, 224), mRound + 2.0F);
        list->AddRectFilled(mMin, mMax, kPanel, mRound);
        list->AddRectFilled(mMin, ImVec2(mMax.x, mMin.y + modalHdrH), kPanelLight, mRound,
                            ImDrawFlags_RoundCornersTop);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH), mMax, kFooterBg, mRound,
                            ImDrawFlags_RoundCornersBottom);
        list->AddRectFilled(ImVec2(mMin.x, mMin.y + modalHdrH - 1.0F),
                            ImVec2(mMax.x, mMin.y + modalHdrH + 0.5F), kDivider);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH - 1.0F),
                            ImVec2(mMax.x, mMax.y - modalFootH + 0.5F), kDivider);

        // Header: title on left, optional transient feedback / Custom badge on right.
        const float hdrTextSz = std::round(height * 0.0285F);
        DrawBodyText(list, fonts, hdrTextSz,
                     ImVec2(std::round(mMin.x + modalPad * 1.15F),
                            std::round(mMin.y + (modalHdrH - hdrTextSz) * 0.50F)),
                     kSelectedText, TranslateUiCStr("Button mapping", uiLang));
        {
            const bool isCustom = !activePreset.has_value() || *activePreset != defaultPreset;
            if (showFeedback || isCustom) {
                const std::string hdrBadge = showFeedback
                                                 ? TranslateUiDynamic(state.ButtonMapFeedbackText, uiLang)
                                                 : std::string(TranslateUiCStr("Custom", uiLang));
                const float stSz = std::round(height * 0.0205F);
                const float pillH = std::round(modalHdrH * 0.58F);
                const float maxStW = std::max(80.0F, modalW * 0.52F);
                const float rawW = TextWidth(BodyFont(fonts, stSz), stSz, hdrBadge.c_str());
                const float drawSz = rawW > maxStW ? std::max(10.0F, stSz * (maxStW / rawW)) : stSz;
                const float txtW = TextWidth(BodyFont(fonts, drawSz), drawSz, hdrBadge.c_str());
                const float pillW = txtW + pillH * 0.85F;
                const float hdrMidY = mMin.y + modalHdrH * 0.5F;
                const ImVec2 pMax(std::round(mMax.x - modalPad * 1.15F), std::round(hdrMidY + pillH * 0.5F));
                const ImVec2 pMin(std::round(pMax.x - pillW), std::round(hdrMidY - pillH * 0.5F));
                const ImU32 pFill = showFeedback ? kOn : kControlSurface;
                const ImU32 pInk = showFeedback ? ContrastTextOn(kOn) : kNoteText;
                list->AddRectFilled(pMin, pMax, pFill, pillH * 0.48F);
                list->AddRect(pMin, pMax, showFeedback ? kOn : kDivider, pillH * 0.48F, 0, 1.0F);
                DrawBodyText(list, fonts, drawSz,
                             ImVec2(std::round((pMin.x + pMax.x - txtW) * 0.5F),
                                    std::round(hdrMidY - drawSz * 0.50F)),
                             pInk, hdrBadge.c_str());
            }
        }

        // Two-Column Body: Left ~43% Authentic Switch Controller Diagram, Right ~57% Action List.
        const float bodyTop = mMin.y + modalHdrH + modalPad;
        const float bodyBottom = mMax.y - modalFootH - modalPad;
        const float innerW = modalW - modalPad * 2.0F;
        const float colGap = std::round(modalPad * 0.95F);
        const float leftColW = std::round((innerW - colGap) * 0.43F);
        const float leftColMinX = mMin.x + modalPad;
        const float leftColMaxX = leftColMinX + leftColW;
        const float rightColMinX = leftColMaxX + colGap;
        const float rightColMaxX = mMax.x - modalPad;

        const int totalItems = static_cast<int>(kButtonMapEntryCount);
        const int cursor = std::clamp(state.ButtonMapSelected, 0, totalItems - 1);
        const NativeGamepadButton highlightedBound = mapped[static_cast<size_t>(cursor)];
        const std::optional<NativeControlAction> selected3dsAction =
            kButtonMapEntries[static_cast<size_t>(cursor)].Action;
        const ControllerDiagramStyle activeDiagramStyle = DetectConnectedSwitchControllerStyle();

        // Left Column Card: Auto-Detected Switch Controller Silhouette + Live Highlights + Callout.
        {
            const ImVec2 cMin(leftColMinX, bodyTop);
            const ImVec2 cMax(leftColMaxX, bodyBottom);
            const float cRad = std::round(height * 0.015F);
            list->AddRectFilled(cMin, cMax, ScaleAlpha(kControlSurface, 0.72F), cRad);
            list->AddRect(cMin, cMax, kDivider, cRad, 0, 1.0F);

            const float cardTopHdrH = std::round(height * 0.052F);
            const float cardBotCapH = std::round(height * 0.068F);
            {
                const float viewAlpha = state.ButtonMapCapturing ? 0.45F : 1.0F;
                const float pillH = std::round(cardTopHdrH * 0.64F);
                const float pillMidY = cMin.y + cardTopHdrH * 0.54F;
                const float lblSz = std::round(height * 0.0175F);
                const char* viewLabel = TranslateUiCStr(ControllerDiagramStyleLabel(activeDiagramStyle), uiLang);
                const float maxTextW = std::max(60.0F, (cMax.x - cMin.x) - modalPad * 1.8F);
                const float rawTW = TextWidth(BodyFont(fonts, lblSz), lblSz, viewLabel);
                const float drawSz = rawTW > maxTextW ? std::max(10.0F, lblSz * (maxTextW / rawTW)) : lblSz;
                const float txtW = TextWidth(BodyFont(fonts, drawSz), drawSz, viewLabel);
                const float pillW = std::min((cMax.x - cMin.x) - modalPad * 1.1F,
                                             txtW + pillH * 0.90F);
                const ImVec2 vMin(std::round((cMin.x + cMax.x - pillW) * 0.5F),
                                  std::round(pillMidY - pillH * 0.5F));
                const ImVec2 vMax(vMin.x + pillW, vMin.y + pillH);
                list->AddRectFilled(vMin, vMax, ScaleAlpha(kPanelLight, viewAlpha), pillH * 0.48F);
                list->AddRect(vMin, vMax, ScaleAlpha(kDivider, viewAlpha), pillH * 0.48F, 0, 1.1F);
                DrawBodyText(list, fonts, drawSz,
                             ImVec2(std::round((vMin.x + vMax.x - txtW) * 0.5F),
                                    std::round(pillMidY - drawSz * 0.50F)),
                             ScaleAlpha(kSelectedText, viewAlpha), viewLabel);
            }

            const bool capturingPulse = state.ButtonMapCapturing &&
                ((static_cast<int>(std::chrono::duration<float>(
                     nowTp - state.ButtonMapCaptureStartedAt).count() * 4.0F) % 2) == 0);
            uint64_t liveButtonMask = 0U;
            constexpr std::array<NativeGamepadButton, 16> kDiagramButtons{{
                NativeGamepadButton::A, NativeGamepadButton::B,
                NativeGamepadButton::X, NativeGamepadButton::Y,
                NativeGamepadButton::LeftShoulder, NativeGamepadButton::RightShoulder,
                NativeGamepadButton::LeftTrigger, NativeGamepadButton::RightTrigger,
                NativeGamepadButton::Back, NativeGamepadButton::Start,
                NativeGamepadButton::LeftStick, NativeGamepadButton::RightStick,
                NativeGamepadButton::DpadUp, NativeGamepadButton::DpadDown,
                NativeGamepadButton::DpadLeft, NativeGamepadButton::DpadRight,
            }};
            for (const NativeGamepadButton btn : kDiagramButtons) {
                if (IsLiveMenuButtonHeld(state.ButtonMapLiveButtons, btn)) {
                    liveButtonMask |= (uint64_t{1} << static_cast<uint32_t>(btn));
                }
            }
            uint64_t liveActionMask = 0U;
            for (size_t i = 0U; i < kButtonMapEntryCount; ++i) {
                if (IsLiveMenuButtonHeld(state.ButtonMapLiveButtons, mapped[i])) {
                    liveActionMask |= (uint64_t{1} << static_cast<uint32_t>(kButtonMapEntries[i].Action));
                }
            }
            const ControllerDiagramFonts diagramFonts{
                fonts.Text,
                fonts.Body,
                fonts.BodySmall,
                StarboardCtr::GetTitleHooks().MenuTheme.BoldGameBodyFont,
                kBodyFontSmallCutoffPixels,
            };
            DrawControllerDiagram(list, diagramFonts,
                                  ImVec2(cMin.x + 8.0F, cMin.y + cardTopHdrH),
                                  ImVec2(cMax.x - 8.0F, cMax.y - cardBotCapH),
                                  activeDiagramStyle, highlightedBound, selected3dsAction,
                                  liveButtonMask, liveActionMask,
                                  kSelectRim, kOn, capturingPulse);

            // Bottom callout box inside controller card.
            const ImVec2 callMin(cMin.x + modalPad * 0.65F, cMax.y - cardBotCapH + 4.0F);
            const ImVec2 callMax(cMax.x - modalPad * 0.65F, cMax.y - modalPad * 0.60F);
            const float callRad = std::round((callMax.y - callMin.y) * 0.30F);
            list->AddRectFilled(callMin, callMax, state.ButtonMapCapturing ? kControlSurfaceSel : kPanelLight, callRad);
            list->AddRect(callMin, callMax, state.ButtonMapCapturing ? kOn : kDivider, callRad, 0,
                          state.ButtonMapCapturing ? 1.5F : 1.0F);

            std::string callout;
            if (state.ButtonMapCapturing) {
                callout = TranslateUiDynamic(
                    std::string("Rebinding ") +
                        TranslateButtonMapActionLabel(ButtonMapActionLabel(static_cast<size_t>(cursor)), uiLang),
                    uiLang);
            } else {
                callout = std::string(TranslateButtonMapActionLabel(
                              ButtonMapActionLabel(static_cast<size_t>(cursor)), uiLang)) +
                          "  ->  Switch " + TranslateUiCStr(SwitchGamepadButtonLabel(highlightedBound), uiLang);
            }
            const float callSz = std::round(height * 0.0195F);
            const float maxCallW = std::max(40.0F, (callMax.x - callMin.x) - 16.0F);
            const float rawCallW = TextWidth(BodyFont(fonts, callSz), callSz, callout.c_str());
            const float drawCallSz = rawCallW > maxCallW ? std::max(10.0F, callSz * (maxCallW / rawCallW)) : callSz;
            const float callW = TextWidth(BodyFont(fonts, drawCallSz), drawCallSz, callout.c_str());
            DrawBodyText(list, fonts, drawCallSz,
                         ImVec2(std::round((callMin.x + callMax.x - callW) * 0.5F),
                                std::round((callMin.y + callMax.y - drawCallSz) * 0.50F)),
                         state.ButtonMapCapturing ? kSelectedText : kText, callout.c_str());
        }

        // Right Column: Scrollable 3DS Action -> Bound Switch Button List.
        {
            constexpr int kMaxVisible = 8;
            const int visCount = std::min(totalItems, kMaxVisible);
            int scrollTop = std::clamp(state.ButtonMapScroll, 0, std::max(0, totalItems - visCount));
            if (cursor < scrollTop) scrollTop = cursor;
            if (cursor >= scrollTop + visCount) scrollTop = cursor - visCount + 1;
            state.ButtonMapScroll = scrollTop;

            const bool hasScroll = totalItems > visCount;
            const float scrollTrackW = hasScroll ? std::max(4.0F, std::round(height * 0.0045F)) : 0.0F;
            const float itemLeft = rightColMinX;
            const float itemRight = rightColMaxX - (hasScroll ? (scrollTrackW + modalPad * 0.55F) : 0.0F);

            const float colHdrH = std::round(height * 0.028F);
            const float colHdrGap = std::max(4.0F, std::round(height * 0.007F));
            {
                const float hdrSz = std::round(height * 0.0155F);
                const float hdrMidY = bodyTop + colHdrH * 0.45F;
                DrawBodyText(list, fonts, hdrSz,
                             ImVec2(std::round(itemLeft + 8.0F), std::round(hdrMidY - hdrSz * 0.50F)),
                             ScaleAlpha(kNoteText, 0.80F), TranslateUiCStr("3DS ACTION", uiLang));
                const char* rHdr = TranslateUiCStr("SWITCH BUTTON", uiLang);
                const float rhW = TextWidth(BodyFont(fonts, hdrSz), hdrSz, rHdr);
                DrawBodyText(list, fonts, hdrSz,
                             ImVec2(std::round(itemRight - rhW - 8.0F), std::round(hdrMidY - hdrSz * 0.50F)),
                             ScaleAlpha(kNoteText, 0.80F), rHdr);
                list->AddLine(ImVec2(itemLeft, std::round(bodyTop + colHdrH - 1.0F)),
                              ImVec2(itemRight, std::round(bodyTop + colHdrH - 1.0F)),
                              ScaleAlpha(kDivider, 0.75F), 1.0F);
            }

            const float listTop = bodyTop + colHdrH + colHdrGap;
            const float bannerGap = state.ButtonMapCapturing ? std::round(modalPad * 0.55F) : 0.0F;
            const float bannerH = state.ButtonMapCapturing ? std::round(height * 0.052F) : 0.0F;
            const float listAvailH = std::max(100.0F, bodyBottom - listTop - bannerH - bannerGap);
            const float itemGap = std::max(4.0F, std::round(height * 0.0075F));
            const float itemH = std::floor((listAvailH - itemGap * static_cast<float>(std::max(0, visCount - 1))) /
                                           static_cast<float>(visCount));
            const float listH = static_cast<float>(visCount) * itemH +
                                static_cast<float>(std::max(0, visCount - 1)) * itemGap;
            const float itemTextSz = std::round(std::min(itemH * 0.44F, height * 0.0245F));
            const float pillTextSz = std::round(std::min(itemH * 0.40F, height * 0.0220F));
            const float itemRad = std::round(itemH * 0.24F);

            float iy = listTop;
            for (int vi = 0; vi < visCount; ++vi) {
                const int idx = scrollTop + vi;
                if (idx >= totalItems) break;
                const bool isFocused = !state.ButtonMapPresetFocused && (idx == cursor);
                const bool isCapturingRow =
                    state.ButtonMapCapturing &&
                    (kButtonMapEntries[static_cast<size_t>(idx)].Action == state.ButtonMapCaptureAction);
                const NativeGamepadButton bound = mapped[static_cast<size_t>(idx)];
                const bool isModified = (bound != defaultMapped[static_cast<size_t>(idx)]);

                const ImVec2 iMin(itemLeft, std::round(iy));
                const ImVec2 iMax(itemRight, std::round(iy + itemH));
                const float iMidY = (iMin.y + iMax.y) * 0.5F;
                if (isFocused || isCapturingRow) {
                    list->AddRectFilled(iMin, iMax, kControlSurfaceSel, itemRad);
                    list->AddRect(iMin, iMax, isCapturingRow ? kOn : kSelectRim, itemRad, 0, 2.0F);
                    const float barW = std::max(3.5F, std::round(height * 0.0040F));
                    const float barH = std::round(itemH * 0.54F);
                    list->AddRectFilled(ImVec2(iMin.x + 7.0F, std::round(iMidY - barH * 0.5F)),
                                        ImVec2(iMin.x + 7.0F + barW, std::round(iMidY + barH * 0.5F)),
                                        isCapturingRow ? kOn : kSelectRim, barW * 0.5F);
                } else {
                    list->AddRectFilled(iMin, iMax, ScaleAlpha(kControlSurface, 0.55F), itemRad);
                }

                // Right-side Switch button pill badge (or glowing capture prompt).
                const float pillH = std::round(itemH * 0.66F);
                const char* pillLabel = TranslateUiCStr(
                    isCapturingRow ? "Press a button..." : SwitchGamepadButtonLabel(bound), uiLang);
                const float pillTxtW = TextWidth(BodyFont(fonts, pillTextSz), pillTextSz, pillLabel);
                const float minPillW = isCapturingRow ? ((iMax.x - iMin.x) * 0.44F) : (itemH * 1.75F);
                const float pillW = std::min((iMax.x - iMin.x) * 0.50F,
                                             std::max(minPillW, pillTxtW + pillH * 1.05F));
                const ImVec2 pMax(iMax.x - std::round(itemH * 0.24F), std::round(iMidY + pillH * 0.5F));
                const ImVec2 pMin(pMax.x - pillW, std::round(iMidY - pillH * 0.5F));
                const float pRad = pillH * 0.46F;
                const bool liveDown = !isCapturingRow && IsLiveMenuButtonHeld(state.ButtonMapLiveButtons, bound);
                const ImU32 pFill = isCapturingRow ? kOn
                                                   : (liveDown ? kOn : (isFocused ? kSelectRim : kPanelLight));
                const ImU32 pBorder = isCapturingRow ? kOn
                                                     : (liveDown ? kOn : (isFocused ? kSelectRim : kDivider));
                const ImU32 pInk = (isCapturingRow || liveDown)
                                       ? ContrastTextOn(kOn)
                                       : (isFocused ? ContrastTextOn(kSelectRim) : kControlText);
                list->AddRectFilled(pMin, pMax, pFill, pRad);
                list->AddRect(pMin, pMax, pBorder, pRad, 0, (isFocused || isCapturingRow || liveDown) ? 1.5F : 1.0F);
                const float maxPillTxtW = std::max(24.0F, pillW - pillH * 0.85F);
                const float drawPillSz =
                    pillTxtW > maxPillTxtW ? std::max(10.0F, pillTextSz * (maxPillTxtW / pillTxtW)) : pillTextSz;
                const float drawnPillW = TextWidth(BodyFont(fonts, drawPillSz), drawPillSz, pillLabel);
                DrawBodyText(list, fonts, drawPillSz,
                             ImVec2(std::round((pMin.x + pMax.x - drawnPillW) * 0.5F),
                                    std::round(iMidY - drawPillSz * 0.50F)),
                             pInk, pillLabel);

                // Left-side 3DS action label + subtle modified indicator dot.
                const char* actionLabel = TranslateButtonMapActionLabel(
                    ButtonMapActionLabel(static_cast<size_t>(idx)), uiLang);
                const float lblX = std::round(iMin.x + itemH * 0.46F);
                const float modSpace = isModified ? (itemH * 0.34F) : 0.0F;
                const float maxLblW = std::max(40.0F, (pMin.x - itemH * 0.30F - modSpace) - lblX);
                const float rawW = TextWidth(BodyFont(fonts, itemTextSz), itemTextSz, actionLabel);
                const float drawSz = rawW > maxLblW ? std::max(10.0F, itemTextSz * (maxLblW / rawW)) : itemTextSz;
                DrawBodyText(list, fonts, drawSz, ImVec2(lblX, std::round(iMidY - drawSz * 0.50F)),
                             (isFocused || isCapturingRow) ? kSelectedText : kText, actionLabel);
                if (isModified) {
                    const float lblW = TextWidth(BodyFont(fonts, drawSz), drawSz, actionLabel);
                    const float dotR = std::max(3.0F, itemH * 0.085F);
                    list->AddCircleFilled(ImVec2(std::round(lblX + lblW + itemH * 0.22F), iMidY),
                                          dotR, kSelectRim, 14);
                }

                iy += itemH + itemGap;
            }

            if (hasScroll) {
                const float trackX = rightColMaxX - scrollTrackW;
                const float trackTop = listTop;
                const float trackH = listH;
                list->AddRectFilled(ImVec2(trackX, trackTop), ImVec2(trackX + scrollTrackW, trackTop + trackH),
                                    ScaleAlpha(kDivider, 0.55F), scrollTrackW * 0.5F);
                const float thumbH = std::max(24.0F, trackH * (static_cast<float>(visCount) /
                                                               static_cast<float>(totalItems)));
                const float maxScroll = static_cast<float>(std::max<int>(1, totalItems - visCount));
                const float thumbY = trackTop + (trackH - thumbH) * (static_cast<float>(scrollTop) / maxScroll);
                list->AddRectFilled(ImVec2(trackX, thumbY), ImVec2(trackX + scrollTrackW, thumbY + thumbH),
                                    kSelectRim, scrollTrackW * 0.5F);
            }

            if (state.ButtonMapCapturing) {
                const float bTop = std::round(bodyBottom - bannerH);
                const ImVec2 bMin(itemLeft, bTop);
                const ImVec2 bMax(rightColMaxX, bodyBottom);
                const float bRad = std::round(bannerH * 0.26F);
                const ImU32 bannerBorder = state.ButtonMapPendingB ? IM_COL32(236, 152, 48, 255) : kOn;
                list->AddRectFilled(bMin, bMax, ScaleAlpha(kControlSurfaceSel, 0.96F), bRad);
                list->AddRect(bMin, bMax, bannerBorder, bRad, 0, 1.6F);
                const float progH = std::max(3.0F, std::round(bannerH * 0.12F));
                float progFrac = 0.0F;
                if (state.ButtonMapPendingB) {
                    progFrac = std::clamp(
                        static_cast<float>(state.ButtonMapPendingBHoldSec / kButtonMapCancelHoldSeconds),
                        0.0F, 1.0F);
                } else {
                    const float elapsed =
                        std::chrono::duration<float>(nowTp - state.ButtonMapCaptureStartedAt).count();
                    progFrac = std::clamp(1.0F - elapsed / kButtonMapCaptureTimeoutSeconds, 0.0F, 1.0F);
                }
                const float progW = std::max(0.0F, (bMax.x - bMin.x - 10.0F) * progFrac);
                if (progW > 1.0F) {
                    list->AddRectFilled(ImVec2(bMin.x + 5.0F, bMax.y - progH - 3.0F),
                                        ImVec2(bMin.x + 5.0F + progW, bMax.y - 3.0F),
                                        bannerBorder, progH * 0.5F);
                }
                const char* capMsg = TranslateUiCStr(
                    state.ButtonMapPendingB ? "Keep holding B to cancel, or release to bind B"
                                            : "Press a button... (hold B to cancel)",
                    uiLang);
                const float capSz = std::round(height * 0.0205F);
                const float maxCapW = std::max(40.0F, (bMax.x - bMin.x) - modalPad);
                const float rawCapW = TextWidth(BodyFont(fonts, capSz), capSz, capMsg);
                const float drawCapSz = rawCapW > maxCapW ? std::max(10.0F, capSz * (maxCapW / rawCapW)) : capSz;
                const float capW = TextWidth(BodyFont(fonts, drawCapSz), drawCapSz, capMsg);
                DrawBodyText(list, fonts, drawCapSz,
                             ImVec2(std::round((bMin.x + bMax.x - capW) * 0.5F),
                                    std::round((bMin.y + bMax.y - progH - drawCapSz) * 0.5F)),
                             kSelectedText, capMsg);
            }
        }

        // Footer legend: (-) 3DS/Switch view   (A) Rebind/Apply   (Y) Reset button   (X) Reset mapping   (B) Done
        {
            const float mFootMidY = mMax.y - modalFootH * 0.5F;
            float mCapSz = std::round(height * 0.0255F);
            float mFootSz = std::round(height * 0.0195F);
            if (state.ButtonMapCapturing) {
                const char* waitTxt = TranslateUiCStr(
                    "Press any Switch button to bind  |  Hold B to cancel", uiLang);
                const float wW = TextWidth(BodyFont(fonts, mFootSz), mFootSz, waitTxt);
                DrawBodyText(list, fonts, mFootSz,
                             ImVec2(std::round((mMin.x + mMax.x - wW) * 0.5F),
                                    std::round(mFootMidY - mFootSz * 0.50F)),
                             kNoteText, waitTxt);
            } else {
                struct MapPrompt {
                    const char* Cap;
                    const char* Label;
                };
                std::array<MapPrompt, 4> mPrompts{};
                size_t mCount = 0U;
                mPrompts[mCount++] = {"A", TranslateUiCStr("Rebind", uiLang)};
                mPrompts[mCount++] = {"Y", TranslateUiCStr("Reset button", uiLang)};
                mPrompts[mCount++] = {"X", TranslateUiCStr("Reset all", uiLang)};
                mPrompts[mCount++] = {"B", TranslateUiCStr("Done", uiLang)};

                float mCapGap = std::round(mCapSz * 0.34F);
                float mGrpGap = std::round(mCapSz * 1.05F);
                const auto measureMapPrompts = [&](float cSz, float tSz, float cGap, float gGap) {
                    float total = 0.0F;
                    for (size_t i = 0U; i < mCount; ++i) {
                        total += cSz + cGap + TextWidth(BodyFont(fonts, tSz), tSz, mPrompts[i].Label);
                        if (i + 1U < mCount) total += gGap;
                    }
                    return total;
                };
                float mPromptW = measureMapPrompts(mCapSz, mFootSz, mCapGap, mGrpGap);
                const float maxPW = std::max(160.0F, modalW - modalPad * 2.2F);
                if (mPromptW > maxPW && mPromptW > 0.0F) {
                    const float s = std::max(0.70F, maxPW / mPromptW);
                    mCapSz = std::max(14.0F, std::floor(mCapSz * s));
                    mFootSz = std::max(11.0F, std::floor(mFootSz * s));
                    mCapGap = std::max(4.0F, std::floor(mCapGap * s));
                    mGrpGap = std::max(8.0F, std::floor(mGrpGap * s));
                    mPromptW = measureMapPrompts(mCapSz, mFootSz, mCapGap, mGrpGap);
                }
                float mfx = std::round(mMax.x - modalPad * 1.15F - mPromptW);
                for (size_t i = 0U; i < mCount; ++i) {
                    DrawButtonBadge(list, fonts, ImVec2(mfx + mCapSz * 0.5F, mFootMidY), mCapSz,
                                    mPrompts[i].Cap, kBadgeBg, kBadgeBorder);
                    mfx += mCapSz + mCapGap;
                    const float lw = TextWidth(BodyFont(fonts, mFootSz), mFootSz, mPrompts[i].Label);
                    DrawBodyText(list, fonts, mFootSz,
                                 ImVec2(mfx, std::round(mFootMidY - mFootSz * 0.50F)),
                                 kNoteText, mPrompts[i].Label);
                    mfx += lw + mGrpGap;
                }
            }
        }
    }

    // --- Switch-Style Texture Packs Manager Sub-Screen ---
    if (state.TexPackOpen) {
        DrawTexturePacksScreen(state, width, height);
    }

    // --- Centered Copy Quick Save to Slot 1..4 Picker Modal ---
    if (state.CopyQuickModalOpen) {
        list->AddRectFilled(panelMin, panelMax, IM_COL32(0, 0, 0, 148), rounding);
        const float modalW = std::clamp(std::round(panelWidth * 0.50F), 320.0F, std::round(panelWidth * 0.72F));
        const float modalHdrH = std::round(height * 0.060F);
        const float modalPad = std::round(height * 0.020F);
        const float slotRowH = std::round(height * 0.056F);
        const float slotGap = std::max(4.0F, std::round(height * 0.008F));
        const float modalFootH = std::round(height * 0.048F);
        constexpr int kCopyTargetCount = kSavestateSlotCount - 1; // Slot 1..4
        const float listH = static_cast<float>(kCopyTargetCount) * slotRowH +
                            static_cast<float>(kCopyTargetCount - 1) * slotGap;
        const float modalH = modalHdrH + modalPad + listH + modalPad + modalFootH;
        const ImVec2 mMin(std::round(panelMin.x + (panelWidth - modalW) * 0.5F),
                          std::round(panelMin.y + (panelHeight - modalH) * 0.5F));
        const ImVec2 mMax(mMin.x + modalW, mMin.y + modalH);
        const float mRad = std::round(height * 0.018F);
        list->AddRectFilled(ImVec2(mMin.x + 4.0F, mMin.y + 8.0F), ImVec2(mMax.x + 4.0F, mMax.y + 8.0F),
                            kShadow, mRad);
        list->AddRectFilled(mMin, mMax, kPanel, mRad);
        list->AddRectFilled(mMin, ImVec2(mMax.x, mMin.y + modalHdrH), kPanelLight, mRad, ImDrawFlags_RoundCornersTop);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH), mMax, kFooterBg, mRad,
                            ImDrawFlags_RoundCornersBottom);
        list->AddRect(mMin, mMax, kSelectRim, mRad, 0, 2.0F);
        list->AddLine(ImVec2(mMin.x + 1.0F, mMin.y + modalHdrH), ImVec2(mMax.x - 1.0F, mMin.y + modalHdrH),
                      kDivider, 1.0F);
        list->AddLine(ImVec2(mMin.x + 1.0F, mMax.y - modalFootH), ImVec2(mMax.x - 1.0F, mMax.y - modalFootH),
                      kDivider, 1.0F);

        const float hdrSz = std::round(height * 0.0265F);
        DrawBodyText(list, fonts, hdrSz,
                     ImVec2(std::round(mMin.x + modalPad * 1.15F),
                            std::round(mMin.y + (modalHdrH - hdrSz) * 0.50F)),
                     kSelectedText, TranslateUiCStr("Copy Quick save to slot", uiLang));

        const float itemLeft = mMin.x + modalPad * 1.15F;
        const float itemRight = mMax.x - modalPad * 1.15F;
        const float itemTextSz = std::round(height * 0.0235F);
        const float statusSz = std::round(height * 0.0195F);
        const float itemRad = std::round(slotRowH * 0.24F);
        float sy = mMin.y + modalHdrH + modalPad;
        const int chosenSlot = std::clamp(state.CopyQuickModalCursor, 1, kSavestateSlotCount - 1);
        for (int s = 1; s < kSavestateSlotCount; ++s) {
            const bool sel = (s == chosenSlot);
            const auto& info = state.SavestateSlotInfos[static_cast<size_t>(s)];
            const ImVec2 rMin(itemLeft, std::round(sy));
            const ImVec2 rMax(itemRight, std::round(sy + slotRowH));
            const float rMidY = (rMin.y + rMax.y) * 0.5F;
            list->AddRectFilled(rMin, rMax, sel ? kControlSurfaceSel : ScaleAlpha(kControlSurface, 0.55F), itemRad);
            if (sel) {
                list->AddRect(rMin, rMax, kSelectRim, itemRad, 0, 2.0F);
            }
            DrawBodyText(list, fonts, itemTextSz,
                         ImVec2(std::round(rMin.x + slotRowH * 0.36F), std::round(rMidY - itemTextSz * 0.50F)),
                         sel ? kSelectedText : kText,
                         TranslateUiCStr(kSavestateSlotLabels[static_cast<size_t>(s)], uiLang));
            const char* st = TranslateUiCStr(info.StatusText.c_str(), uiLang);
            const float stW = TextWidth(BodyFont(fonts, statusSz), statusSz, st);
            DrawBodyText(list, fonts, statusSz,
                         ImVec2(std::round(rMax.x - stW - slotRowH * 0.36F), std::round(rMidY - statusSz * 0.50F)),
                         info.Occupied ? kOn : kNoteText, st);
            sy += slotRowH + slotGap;
        }

        const float fMidY = mMax.y - modalFootH * 0.5F;
        const float fCap = std::round(height * 0.024F);
        const float fTxt = std::round(height * 0.0195F);
        const float fGap = std::round(fCap * 0.34F);
        const float fGrp = std::round(fCap * 1.05F);
        const char* copyLbl = TranslateUiCStr("Copy", uiLang);
        const char* cancelLbl = TranslateUiCStr("Cancel", uiLang);
        const float copyW = fCap + fGap + TextWidth(BodyFont(fonts, fTxt), fTxt, copyLbl);
        const float cancelW = fCap + fGap + TextWidth(BodyFont(fonts, fTxt), fTxt, cancelLbl);
        float cx = std::round(mMax.x - modalPad * 1.15F - (copyW + fGrp + cancelW));
        DrawButtonBadge(list, fonts, ImVec2(cx + fCap * 0.5F, fMidY), fCap, "A", kBadgeBg, kBadgeBorder);
        cx += fCap + fGap;
        DrawBodyText(list, fonts, fTxt, ImVec2(cx, std::round(fMidY - fTxt * 0.50F)), kNoteText, copyLbl);
        cx += TextWidth(BodyFont(fonts, fTxt), fTxt, copyLbl) + fGrp;
        DrawButtonBadge(list, fonts, ImVec2(cx + fCap * 0.5F, fMidY), fCap, "B", kBadgeBg, kBadgeBorder);
        cx += fCap + fGap;
        DrawBodyText(list, fonts, fTxt, ImVec2(cx, std::round(fMidY - fTxt * 0.50F)), kNoteText, cancelLbl);
    }

    // --- Centered Confirmation Modal (Reset / Reset All / Overwrite / Delete) ---
    if (state.ConfirmModal.Open()) {
        list->AddRectFilled(panelMin, panelMax, IM_COL32(0, 0, 0, 148), rounding);
        const float modalW = std::clamp(std::round(panelWidth * 0.52F), 320.0F, std::round(panelWidth * 0.78F));
        const float modalHdrH = std::round(height * 0.060F);
        const float modalPad = std::round(height * 0.022F);
        const float bodyH = std::round(height * 0.068F);
        const float btnH = std::round(height * 0.058F);
        const float modalFootH = std::round(height * 0.048F);
        const float modalH = modalHdrH + modalPad + bodyH + modalPad * 0.75F + btnH + modalPad + modalFootH;
        const ImVec2 mMin(std::round(panelMin.x + (panelWidth - modalW) * 0.5F),
                          std::round(panelMin.y + (panelHeight - modalH) * 0.5F));
        const ImVec2 mMax(mMin.x + modalW, mMin.y + modalH);
        const float mRound = std::round(height * 0.018F);

        const ImU32 destructiveAccent = IM_COL32(226, 74, 74, 255);
        const ImU32 modalRim = state.ConfirmModal.Destructive ? destructiveAccent : kSelectRim;
        list->AddRectFilled(ImVec2(mMin.x - 4.0F, mMin.y + 8.0F), ImVec2(mMax.x + 4.0F, mMax.y + 12.0F),
                            ScaleAlpha(kShadow, 0.62F), mRound + 4.0F);
        list->AddRectFilled(ImVec2(mMin.x - 2.0F, mMin.y - 2.0F), ImVec2(mMax.x + 2.0F, mMax.y + 2.0F),
                            WithAlpha(modalRim, 224), mRound + 2.0F);
        list->AddRectFilled(mMin, mMax, kPanel, mRound);
        list->AddRectFilled(mMin, ImVec2(mMax.x, mMin.y + modalHdrH), kPanelLight, mRound,
                            ImDrawFlags_RoundCornersTop);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH), mMax, kFooterBg, mRound,
                            ImDrawFlags_RoundCornersBottom);
        list->AddRectFilled(ImVec2(mMin.x, mMin.y + modalHdrH - 1.0F),
                            ImVec2(mMax.x, mMin.y + modalHdrH + 0.5F), kDivider);
        list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH - 1.0F),
                            ImVec2(mMax.x, mMax.y - modalFootH + 0.5F), kDivider);

        const std::string modalTitle = TranslateUiDynamic(state.ConfirmModal.Title, uiLang);
        const std::string modalBody = TranslateUiDynamic(state.ConfirmModal.Body, uiLang);
        const float hdrSz = std::round(height * 0.0255F);
        DrawBodyText(list, fonts, hdrSz,
                     ImVec2(std::round(mMin.x + modalPad),
                            std::round(mMin.y + (modalHdrH - hdrSz) * 0.50F)),
                     kSelectedText, modalTitle.c_str());

        const float bodySz = std::round(height * 0.024F);
        const float maxBodyW = std::max(80.0F, modalW - modalPad * 2.0F);
        const float rawBodyW = TextWidth(BodyFont(fonts, bodySz), bodySz, modalBody.c_str());
        const float drawBodySz = rawBodyW > maxBodyW ? std::max(11.0F, bodySz * (maxBodyW / rawBodyW)) : bodySz;
        const float drawnBodyW = TextWidth(BodyFont(fonts, drawBodySz), drawBodySz, modalBody.c_str());
        const float bodyCenterY = mMin.y + modalHdrH + modalPad + bodyH * 0.5F;
        DrawBodyText(list, fonts, drawBodySz,
                     ImVec2(std::round((mMin.x + mMax.x - drawnBodyW) * 0.5F),
                            std::round(bodyCenterY - drawBodySz * 0.50F)),
                     kText, modalBody.c_str());

        const float btnGap = std::round(modalPad * 0.90F);
        const float btnW = std::floor((modalW - modalPad * 2.0F - btnGap) * 0.5F);
        const float btnTop = std::round(mMin.y + modalHdrH + modalPad + bodyH + modalPad * 0.75F);
        const float btnRad = std::round(btnH * 0.28F);
        const float btnTextSz = std::round(height * 0.0235F);
        const std::array<const char*, 2> btnLabels = {
            TranslateUiCStr("Cancel", uiLang),
            TranslateUiCStr(state.ConfirmModal.ConfirmLabel.c_str(), uiLang)};
        for (int bi = 0; bi < 2; ++bi) {
            const bool focused = (state.ConfirmModal.FocusedButton == bi);
            const bool isConfirmDestructive = (bi == 1 && state.ConfirmModal.Destructive);
            const ImVec2 bMin(std::round(mMin.x + modalPad + static_cast<float>(bi) * (btnW + btnGap)), btnTop);
            const ImVec2 bMax(bMin.x + btnW, btnTop + btnH);
            const ImU32 accent = isConfirmDestructive ? destructiveAccent : kSelectRim;
            const ImU32 fill = focused ? accent : kControlSurface;
            const ImU32 border = focused ? accent : kDivider;
            const ImU32 ink = focused ? ContrastTextOn(accent) : kControlText;
            list->AddRectFilled(bMin, bMax, fill, btnRad);
            list->AddRect(bMin, bMax, border, btnRad, 0, focused ? 2.0F : 1.2F);
            const float maxLblW = std::max(40.0F, btnW - btnH * 0.4F);
            const float rawW = TextWidth(BodyFont(fonts, btnTextSz), btnTextSz, btnLabels[static_cast<size_t>(bi)]);
            const float drawSz = rawW > maxLblW ? std::max(10.0F, btnTextSz * (maxLblW / rawW)) : btnTextSz;
            const float lblW = TextWidth(BodyFont(fonts, drawSz), drawSz, btnLabels[static_cast<size_t>(bi)]);
            DrawBodyText(list, fonts, drawSz,
                         ImVec2(std::round((bMin.x + bMax.x - lblW) * 0.5F),
                                std::round((bMin.y + bMax.y - drawSz) * 0.50F)),
                         ink, btnLabels[static_cast<size_t>(bi)]);
        }

        const float cFootMidY = mMax.y - modalFootH * 0.5F;
        const float cCapSz = std::round(height * 0.0235F);
        const float cFootSz = std::round(height * 0.0185F);
        const float cCapGap = std::round(cCapSz * 0.34F);
        const float cGrpGap = std::round(cCapSz * 1.0F);
        const char* selLbl = TranslateUiCStr("Select", uiLang);
        const char* canLbl = TranslateUiCStr("Cancel", uiLang);
        const float selW = TextWidth(BodyFont(fonts, cFootSz), cFootSz, selLbl);
        const float canW = TextWidth(BodyFont(fonts, cFootSz), cFootSz, canLbl);
        const float cPromptW = cCapSz + cCapGap + selW + cGrpGap + cCapSz + cCapGap + canW;
        float cfx = std::round(mMax.x - modalPad - cPromptW);
        DrawButtonBadge(list, fonts, ImVec2(cfx + cCapSz * 0.5F, cFootMidY), cCapSz, "A", kBadgeBg, kBadgeBorder);
        cfx += cCapSz + cCapGap;
        DrawBodyText(list, fonts, cFootSz, ImVec2(cfx, std::round(cFootMidY - cFootSz * 0.50F)), kNoteText, selLbl);
        cfx += selW + cGrpGap;
        DrawButtonBadge(list, fonts, ImVec2(cfx + cCapSz * 0.5F, cFootMidY), cCapSz, "B", kBadgeBg, kBadgeBorder);
        cfx += cCapSz + cCapGap;
        DrawBodyText(list, fonts, cFootSz, ImVec2(cfx, std::round(cFootMidY - cFootSz * 0.50F)), kNoteText, canLbl);
    }
}

namespace {

struct MiiFavRgb {
    uint8_t R;
    uint8_t G;
    uint8_t B;
};

constexpr MiiFavRgb kMiiFavouriteRgb[12] = {
    {210, 30, 20},   {255, 110, 25},  {255, 216, 31},  {120, 210, 32},
    {0, 120, 48},    {10, 72, 180},   {58, 170, 226},  {246, 92, 125},
    {115, 40, 173},  {72, 56, 24},    {224, 224, 224}, {24, 24, 20},
};

inline MiiFavRgb MiiEntryFavRgb(const StarboardCtr::StarboardMiiEntry& entry) noexcept {
    uint8_t fav = 0U;
    if (entry.SwitchInfo.has_value()) {
        fav = entry.SwitchInfo->FavouriteColour;
    } else if (entry.Cfsd.size() >= 0x1AU) {
        const uint16_t details = static_cast<uint16_t>(
            entry.Cfsd[0x18U] | (static_cast<uint16_t>(entry.Cfsd[0x19U]) << 8U));
        fav = static_cast<uint8_t>((details >> 10U) & 0x0FU);
    }
    return kMiiFavouriteRgb[fav % 12U];
}

constexpr uint32_t kMiiPickerAtlasCellSize = 128U;
constexpr uint32_t kMiiPickerAtlasMaxEntries = 64U;

void RebuildMiiPickerAtlasIfNeeded(State& state) {
    if (!state.MiiPickerAtlasDirty) return;
    state.MiiPickerAtlasDirty = false;

    const auto clearAtlas = [&]() {
        if (state.MiiPickerAtlasTexId != 0U) {
            Fast::Deko3dUnregisterImGuiTexture(state.MiiPickerAtlasTexId);
            state.MiiPickerAtlasTexId = 0U;
        }
        state.MiiPickerAtlasCols = 0U;
        state.MiiPickerAtlasRows = 0U;
        state.MiiPickerAtlasCount = 0U;
    };

    const uint32_t count = static_cast<uint32_t>(
        std::min<size_t>(state.MiiPickerEntries.size(), kMiiPickerAtlasMaxEntries));
    if (count == 0U) {
        clearAtlas();
        return;
    }

    const uint32_t cols = std::min<uint32_t>(count, 8U);
    const uint32_t rows = (count + cols - 1U) / cols;
    const uint32_t atlasW = cols * kMiiPickerAtlasCellSize;
    const uint32_t atlasH = rows * kMiiPickerAtlasCellSize;
    std::vector<uint8_t> atlas(static_cast<size_t>(atlasW) * atlasH * 4U, 0U);

    bool anyRealModel = false;
    std::vector<uint8_t> cell;
    for (uint32_t i = 0U; i < count; ++i) {
        bool usedReal = false;
        if (!StarboardCtr::MiiBridge::RenderEntryPortraitRgba8(
                state.MiiPickerEntries[i], kMiiPickerAtlasCellSize, cell, &usedReal) ||
            !usedReal ||
            cell.size() != static_cast<size_t>(kMiiPickerAtlasCellSize) * kMiiPickerAtlasCellSize * 4U) {
            continue;
        }
        anyRealModel = true;
        const uint32_t dstCol = i % cols;
        const uint32_t dstRow = i / cols;
        for (uint32_t y = 0U; y < kMiiPickerAtlasCellSize; ++y) {
            const size_t srcOff = static_cast<size_t>(y) * kMiiPickerAtlasCellSize * 4U;
            const size_t dstOff =
                (static_cast<size_t>(dstRow * kMiiPickerAtlasCellSize + y) * atlasW +
                 dstCol * kMiiPickerAtlasCellSize) * 4U;
            std::memcpy(atlas.data() + dstOff, cell.data() + srcOff,
                        static_cast<size_t>(kMiiPickerAtlasCellSize) * 4U);
        }
    }

    if (!anyRealModel) {
        clearAtlas();
        std::fprintf(stderr, "STARBOARD_MII picker_atlas unavailable (count=%u, no MiiModel archive)\n", count);
        return;
    }

    state.MiiPickerAtlasTexId = Fast::Deko3dRegisterImGuiRgba8Texture(
        state.MiiPickerAtlasTexId, atlas.data(), atlasW, atlasH);
    state.MiiPickerAtlasCols = cols;
    state.MiiPickerAtlasRows = rows;
    state.MiiPickerAtlasCount = count;
    std::fprintf(stderr, "STARBOARD_MII picker_atlas count=%u size=%ux%u real=1 tex=0x%x\n",
                 count, atlasW, atlasH, state.MiiPickerAtlasTexId);
}

} // namespace

void DrawMiiPickerImpl(State& state, float width, float height) {
    RebuildMiiPickerAtlasIfNeeded(state);
    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;
    const GameFonts& fonts = state.Fonts;
    ImDrawList* list = ImGui::GetForegroundDrawList();

    const ImU32 kDim = theme.Dim;
    const ImU32 kShadow = theme.Shadow;
    const ImU32 kPanel = theme.Panel;
    const ImU32 kPanelLight = theme.PanelLight;
    const ImU32 kFooterBg = theme.FooterBg;
    const ImU32 kSelectRim = theme.SelectRim;
    const ImU32 kText = theme.Text;
    const ImU32 kSelectedText = theme.SelectedText;
    const ImU32 kNoteText = theme.NoteText;
    const ImU32 kOn = theme.AccentOn;
    const ImU32 kDivider = theme.Divider;
    const ImU32 kControlSurface = theme.ControlSurface;
    const ImU32 kBadgeBg = theme.BadgeBg;
    const ImU32 kBadgeBorder = theme.BadgeBorder;

    // Soft dimmed backdrop with subtle edge vignette.
    list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(width, height), kDim);
    {
        const float vigH = std::round(height * 0.16F);
        list->AddRectFilledMultiColor(ImVec2(0.0F, 0.0F), ImVec2(width, vigH),
                                      IM_COL32(0, 0, 0, 58), IM_COL32(0, 0, 0, 58),
                                      IM_COL32(0, 0, 0, 0), IM_COL32(0, 0, 0, 0));
        list->AddRectFilledMultiColor(ImVec2(0.0F, height - vigH), ImVec2(width, height),
                                      IM_COL32(0, 0, 0, 0), IM_COL32(0, 0, 0, 0),
                                      IM_COL32(0, 0, 0, 68), IM_COL32(0, 0, 0, 68));
    }

    const int totalItems = static_cast<int>(state.MiiPickerEntries.size());
    const int totalRows = std::max(1, (totalItems + kMiiPickerCols - 1) / kMiiPickerCols);
    const int visRows = std::min(totalRows, kMiiPickerVisibleRows);
    const bool openingEditor = (state.MiiEditorPendingFrames > 0 || state.MiiEditorRequested);

    // Nintendo Switch Mii selector layout: square face cards arranged in rows
    // with full Mii names centred underneath each square.
    const float modalW = std::round(std::clamp(width * 0.70F, 520.0F, height * 1.24F));
    const float modalHdrH = std::round(height * 0.072F);
    const float modalPad = std::round(height * 0.024F);
    const float modalFootH = std::round(height * 0.058F);
    const float colGap = std::round(height * 0.022F);
    const float rowGap = std::round(height * 0.022F);
    const bool hasScroll = totalRows > visRows;
    const float scrollTrackW = hasScroll ? std::max(4.0F, std::round(height * 0.0045F)) : 0.0F;
    const float gridW = modalW - modalPad * 2.0F - (hasScroll ? (scrollTrackW + modalPad * 0.60F) : 0.0F);
    const float sqSize = std::floor(std::min(
        (gridW - colGap * static_cast<float>(kMiiPickerCols - 1)) / static_cast<float>(kMiiPickerCols),
        height * 0.255F));
    const float nameBandH = std::round(height * 0.040F);
    const float cellH = sqSize + nameBandH;
    const float gridH = static_cast<float>(visRows) * cellH +
                        static_cast<float>(std::max(0, visRows - 1)) * rowGap;
    const float modalH = modalHdrH + modalPad + gridH + modalPad + modalFootH;

    const ImVec2 mMin(std::round((width - modalW) * 0.5F), std::round((height - modalH) * 0.5F));
    const ImVec2 mMax(mMin.x + modalW, mMin.y + modalH);
    const float mRound = std::round(height * 0.020F);

    // Elevation shadow + Switch card frame.
    list->AddRectFilled(ImVec2(mMin.x - 5.0F, mMin.y + 9.0F), ImVec2(mMax.x + 5.0F, mMax.y + 14.0F),
                        ScaleAlpha(kShadow, 0.62F), mRound + 5.0F);
    list->AddRectFilled(ImVec2(mMin.x - 2.0F, mMin.y - 2.0F), ImVec2(mMax.x + 2.0F, mMax.y + 2.0F),
                        WithAlpha(kSelectRim, 224), mRound + 2.0F);
    list->AddRectFilled(mMin, mMax, kPanel, mRound);
    list->AddRectFilled(mMin, ImVec2(mMax.x, mMin.y + modalHdrH), kPanelLight, mRound,
                        ImDrawFlags_RoundCornersTop);
    list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH), mMax, kFooterBg, mRound,
                        ImDrawFlags_RoundCornersBottom);
    list->AddRectFilled(ImVec2(mMin.x, mMin.y + modalHdrH - 1.0F),
                        ImVec2(mMax.x, mMin.y + modalHdrH + 0.5F), kDivider);
    list->AddRectFilled(ImVec2(mMin.x, mMax.y - modalFootH - 1.0F),
                        ImVec2(mMax.x, mMax.y - modalFootH + 0.5F), kDivider);

    const int cursor = totalItems > 0 ? std::clamp(state.MiiPickerSelected, 0, totalItems - 1) : 0;
    const int cursorRow = cursor / kMiiPickerCols;
    int scrollRow = std::clamp(state.MiiPickerScroll, 0, std::max(0, totalRows - visRows));
    if (cursorRow < scrollRow) scrollRow = cursorRow;
    if (cursorRow >= scrollRow + visRows) scrollRow = cursorRow - visRows + 1;
    state.MiiPickerScroll = scrollRow;

    // Header: clean Switch-style title only (no distracting item counter).
    const std::string_view uiLang = state.SelectedUiLanguageCode;
    const std::string title = state.MiiPickerTitle.empty()
                                  ? std::string(TranslateUiCStr("Select a Mii", uiLang))
                                  : state.MiiPickerTitle;
    const float hdrSz = std::round(height * 0.0285F);
    const float maxTitleW = std::max(80.0F, modalW - modalPad * 2.2F);
    const float rawTitleW = TextWidth(BodyFont(fonts, hdrSz), hdrSz, title.c_str());
    const float drawTitleSz = rawTitleW > maxTitleW ? std::max(11.0F, hdrSz * (maxTitleW / rawTitleW)) : hdrSz;
    DrawBodyText(list, fonts, drawTitleSz,
                 ImVec2(std::round(mMin.x + modalPad * 1.05F),
                        std::round(mMin.y + (modalHdrH - drawTitleSz) * 0.50F)),
                 kSelectedText, title.c_str());

    // Centre the columns horizontally inside the grid area.
    const int shownCols = std::min(kMiiPickerCols, std::max(1, totalItems));
    const float usedRowW = static_cast<float>(shownCols) * sqSize +
                           static_cast<float>(std::max(0, shownCols - 1)) * colGap;
    const float gridLeft = std::round(mMin.x + modalPad + (gridW - usedRowW) * 0.5F);
    const float gridTop = std::round(mMin.y + modalHdrH + modalPad);
    const float sqRad = std::round(sqSize * 0.10F);
    const float nameSz = std::round(height * 0.0225F);

    for (int vr = 0; vr < visRows; ++vr) {
        const int rowIdx = scrollRow + vr;
        const float cyTop = std::round(gridTop + static_cast<float>(vr) * (cellH + rowGap));
        for (int col = 0; col < kMiiPickerCols; ++col) {
            const int idx = rowIdx * kMiiPickerCols + col;
            if (idx >= totalItems) break;
            const auto& entry = state.MiiPickerEntries[static_cast<size_t>(idx)];
            const bool isFocused = (idx == cursor);

            const float cxLeft = std::round(gridLeft + static_cast<float>(col) * (sqSize + colGap));
            const ImVec2 sqMin(cxLeft, cyTop);
            const ImVec2 sqMax(cxLeft + sqSize, cyTop + sqSize);

            // Switch-style square Mii card with soft elevation + clean light portrait tile.
            if (isFocused) {
                const float g = std::max(4.0F, std::round(sqSize * 0.032F));
                list->AddRectFilled(ImVec2(sqMin.x - g, sqMin.y - g),
                                    ImVec2(sqMax.x + g, sqMax.y + g),
                                    WithAlpha(kSelectRim, 72), sqRad + g);
            }
            list->AddRectFilled(ImVec2(sqMin.x, sqMin.y + 3.0F), ImVec2(sqMax.x, sqMax.y + 4.0F),
                                IM_COL32(0, 0, 0, 42), sqRad);
            const ImU32 tileBg = isFocused ? IM_COL32(252, 253, 255, 255) : IM_COL32(240, 242, 247, 255);
            list->AddRectFilled(sqMin, sqMax, tileBg, sqRad);

            // Soft subtle bottom favourite-colour tint gradient inside the Switch portrait square.
            const MiiFavRgb favRgb = MiiEntryFavRgb(entry);
            list->AddRectFilledMultiColor(
                ImVec2(sqMin.x + 2.0F, sqMin.y + sqSize * 0.45F),
                ImVec2(sqMax.x - 2.0F, sqMax.y - 2.0F),
                IM_COL32(favRgb.R, favRgb.G, favRgb.B, 0),
                IM_COL32(favRgb.R, favRgb.G, favRgb.B, 0),
                IM_COL32(favRgb.R, favRgb.G, favRgb.B, 28),
                IM_COL32(favRgb.R, favRgb.G, favRgb.B, 28));

            // Render real 3D Switch Mii portrait from the console MiiModel atlas when available,
            // or a clean monogram badge on firmwareless emulators without the system archive.
            list->PushClipRect(ImVec2(sqMin.x + 2.0F, sqMin.y + 2.0F),
                               ImVec2(sqMax.x - 2.0F, sqMax.y - 2.0F), true);
            if (state.MiiPickerAtlasTexId != 0U &&
                state.MiiPickerAtlasCols > 0U &&
                state.MiiPickerAtlasRows > 0U &&
                static_cast<uint32_t>(idx) < state.MiiPickerAtlasCount) {
                const uint32_t aCol = static_cast<uint32_t>(idx) % state.MiiPickerAtlasCols;
                const uint32_t aRow = static_cast<uint32_t>(idx) / state.MiiPickerAtlasCols;
                const float atlasW = static_cast<float>(state.MiiPickerAtlasCols * kMiiPickerAtlasCellSize);
                const float atlasH = static_cast<float>(state.MiiPickerAtlasRows * kMiiPickerAtlasCellSize);
                const float cellF = static_cast<float>(kMiiPickerAtlasCellSize);
                const float u0 = (static_cast<float>(aCol) * cellF + 0.5F) / atlasW;
                const float u1 = (static_cast<float>(aCol + 1U) * cellF - 0.5F) / atlasW;
                const float v0 = (static_cast<float>(aRow) * cellF + 0.5F) / atlasH;
                const float v1 = (static_cast<float>(aRow + 1U) * cellF - 0.5F) / atlasH;
                const float padX = std::round(sqSize * 0.02F);
                const float padTop = std::round(sqSize * 0.03F);
                list->AddImage((ImTextureID)(uintptr_t)state.MiiPickerAtlasTexId,
                               ImVec2(sqMin.x + padX, sqMin.y + padTop),
                               ImVec2(sqMax.x - padX, sqMax.y - 1.0F),
                               ImVec2(u0, v0), ImVec2(u1, v1), IM_COL32(255, 255, 255, 255));
            } else {
                const ImVec2 center(std::round(sqMin.x + sqSize * 0.5F),
                                    std::round(sqMin.y + sqSize * 0.5F));
                const float badgeR = std::round(sqSize * 0.30F);
                const ImU32 favCol = IM_COL32(favRgb.R, favRgb.G, favRgb.B, 235);
                list->AddCircleFilled(center, badgeR, favCol, 32);
                char initial[2] = {'M', '\0'};
                if (!entry.DisplayName.empty()) {
                    unsigned char ch = static_cast<unsigned char>(entry.DisplayName[0]);
                    if (ch >= 'a' && ch <= 'z') ch = static_cast<unsigned char>(ch - 'a' + 'A');
                    if (ch >= 0x20U && ch <= 0x7EU) initial[0] = static_cast<char>(ch);
                }
                const float initSz = std::round(badgeR * 1.10F);
                const float initW = TextWidth(BodyFont(fonts, initSz), initSz, initial);
                DrawBodyText(list, fonts, initSz,
                             ImVec2(std::round(center.x - initW * 0.5F),
                                    std::round(center.y - initSz * 0.52F)),
                             ContrastTextOn(favCol), initial);
            }
            list->PopClipRect();

            // Crisp Switch-style border around the square tile.
            if (isFocused) {
                list->AddRect(sqMin, sqMax, kSelectRim, sqRad, 0, std::max(3.0F, std::round(sqSize * 0.026F)));
            } else {
                list->AddRect(sqMin, sqMax, ScaleAlpha(kDivider, 0.90F), sqRad, 0, 1.2F);
            }

            // Full Mii name centred cleanly underneath the square card.
            const char* nameStr = entry.DisplayName.empty() ? "Mii" : entry.DisplayName.c_str();
            const float maxNameW = sqSize + colGap * 0.45F;
            const float rawNameW = TextWidth(BodyFont(fonts, nameSz), nameSz, nameStr);
            const float drawNameSz =
                rawNameW > maxNameW ? std::max(11.0F, nameSz * (maxNameW / rawNameW)) : nameSz;
            const float finalNameW = TextWidth(BodyFont(fonts, drawNameSz), drawNameSz, nameStr);
            const float nameY = std::round(sqMax.y + (nameBandH - drawNameSz) * 0.56F);
            DrawBodyText(list, fonts, drawNameSz,
                         ImVec2(std::round(cxLeft + (sqSize - finalNameW) * 0.5F), nameY),
                         isFocused ? kSelectedText : kText, nameStr);
        }
    }

    if (hasScroll) {
        const float trackX = mMax.x - modalPad - scrollTrackW;
        const float trackTop = gridTop;
        const float trackH = gridH;
        list->AddRectFilled(ImVec2(trackX, trackTop), ImVec2(trackX + scrollTrackW, trackTop + trackH),
                            ScaleAlpha(kDivider, 0.55F), scrollTrackW * 0.5F);
        const float thumbH = std::max(24.0F, trackH * (static_cast<float>(visRows) /
                                                       static_cast<float>(totalRows)));
        const float maxScroll = static_cast<float>(std::max<int>(1, totalRows - visRows));
        const float thumbY = trackTop + (trackH - thumbH) * (static_cast<float>(scrollRow) / maxScroll);
        list->AddRectFilled(ImVec2(trackX, thumbY), ImVec2(trackX + scrollTrackW, thumbY + thumbH),
                            kSelectRim, scrollTrackW * 0.5F);
    }

    // Footer band (ASCII only): fixed-height footer shows either centered
    // "Opening Switch Mii Editor..." status or action prompts without resizing the modal.
    {
        const float fMidY = mMax.y - modalFootH * 0.5F;
        if (openingEditor) {
            const char* msg = TranslateUiCStr("Opening Switch Mii Editor...", uiLang);
            const float baseSz = std::round(height * 0.0205F);
            const float dotR = std::max(3.5F, std::round(modalFootH * 0.11F));
            const float dotGap = std::round(dotR * 2.2F);
            const float maxMsgW = std::max(80.0F, modalW - modalPad * 2.4F - (dotR * 2.0F + dotGap));
            const float rawW = TextWidth(BodyFont(fonts, baseSz), baseSz, msg);
            const float drawSz = rawW > maxMsgW ? std::max(10.0F, baseSz * (maxMsgW / rawW)) : baseSz;
            const float stW = TextWidth(BodyFont(fonts, drawSz), drawSz, msg);
            const float totalW = dotR * 2.0F + dotGap + stW;
            const float startX = std::round((mMin.x + mMax.x - totalW) * 0.5F);
            list->AddCircleFilled(ImVec2(std::round(startX + dotR), fMidY), dotR, kSelectRim, 16);
            DrawBodyText(list, fonts, drawSz,
                         ImVec2(std::round(startX + dotR * 2.0F + dotGap), std::round(fMidY - drawSz * 0.50F)),
                         kSelectRim, msg);
        } else {
            struct PickerPrompt {
                const char* Cap;
                const char* Label;
            };
            std::array<PickerPrompt, 3> pList{};
            size_t pCount = 0U;
            pList[pCount++] = {"A", TranslateUiCStr("Select", uiLang)};
#if defined(__SWITCH__)
            pList[pCount++] = {"Y", TranslateUiCStr("Mii Editor", uiLang)};
#endif
            if (state.MiiPickerEnableCancel) {
                pList[pCount++] = {"B", TranslateUiCStr("Cancel", uiLang)};
            }
            float capSz = std::round(height * 0.0255F);
            float txtSz = std::round(height * 0.0195F);
            float capGap = std::round(capSz * 0.34F);
            float grpGap = std::round(capSz * 1.05F);
            const auto measure = [&](float cSz, float tSz, float cGap, float gGap) {
                float total = 0.0F;
                for (size_t i = 0U; i < pCount; ++i) {
                    total += cSz + cGap + TextWidth(BodyFont(fonts, tSz), tSz, pList[i].Label);
                    if (i + 1U < pCount) total += gGap;
                }
                return total;
            };
            float totalW = measure(capSz, txtSz, capGap, grpGap);
            const float maxW = std::max(140.0F, modalW - modalPad * 2.2F);
            if (totalW > maxW && totalW > 0.0F) {
                const float s = std::max(0.72F, maxW / totalW);
                capSz = std::max(14.0F, std::floor(capSz * s));
                txtSz = std::max(11.0F, std::floor(txtSz * s));
                capGap = std::max(4.0F, std::floor(capGap * s));
                grpGap = std::max(8.0F, std::floor(grpGap * s));
                totalW = measure(capSz, txtSz, capGap, grpGap);
            }
            float fx = std::round(mMax.x - modalPad * 1.1F - totalW);
            for (size_t i = 0U; i < pCount; ++i) {
                DrawButtonBadge(list, fonts, ImVec2(fx + capSz * 0.5F, fMidY), capSz, pList[i].Cap,
                                kBadgeBg, kBadgeBorder);
                fx += capSz + capGap;
                const float lw = TextWidth(BodyFont(fonts, txtSz), txtSz, pList[i].Label);
                DrawBodyText(list, fonts, txtSz,
                             ImVec2(fx, std::round(fMidY - txtSz * 0.50F)), kNoteText, pList[i].Label);
                fx += lw + grpGap;
            }
        }
    }
}

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)

float DrawUpdateToastImpl(State& state, float width, float height, float bottomHudLift,
                          bool overlayTopLeft, float shortcutStackOffset) {
    if (state.TheMenu.Open() || state.MiiPickerOpen) return 0.0F;
    std::string text;
    std::optional<std::chrono::steady_clock::time_point> started;
    {
        std::lock_guard<std::mutex> lock(state.ToastMutex);
        if (!state.UpdateToastStarted.has_value() || state.UpdateToastText.empty()) {
            return 0.0F;
        }
        text = state.UpdateToastText;
        started = state.UpdateToastStarted;
    }
    if (const size_t pos = text.find(" (hold "); pos != std::string::npos) {
        text.erase(pos);
    }
    const float elapsed = std::chrono::duration<float>(std::chrono::steady_clock::now() - *started).count();
    if (elapsed < 0.0F || elapsed >= kUpdateToastDurationSeconds) {
        std::lock_guard<std::mutex> lock(state.ToastMutex);
        state.UpdateToastStarted.reset();
        return 0.0F;
    }
    float alpha = 1.0F;
    if (elapsed < 0.30F) {
        alpha = elapsed / 0.30F;
    } else if (elapsed > kUpdateToastDurationSeconds - 1.0F) {
        alpha = std::clamp(kUpdateToastDurationSeconds - elapsed, 0.0F, 1.0F);
    }
    const auto aByte = [alpha](int base) {
        return static_cast<int>(std::lround(static_cast<float>(base) * alpha));
    };
    const float textSize = std::max(16.0F, std::round(height * 0.028F));
    const float padX = textSize * 0.85F;
    const float padY = textSize * 0.45F;
    const float dotR = textSize * 0.24F;
    const float dotGap = textSize * 0.48F;
    const float textW = TextWidth(BodyFont(state.Fonts, textSize), textSize, text.c_str());
    const float pillW = std::min(width - textSize * 2.0F, padX * 2.0F + dotR * 2.0F + dotGap + textW);
    const float pillH = textSize + padY * 2.0F;
    const auto hud = ComputeCornerHudPillMetrics(height);
    float stack = overlayTopLeft ? 0.0F : (bottomHudLift + shortcutStackOffset);
    if (state.FpsCounterPosition == 1) stack += hud.PillHeight + hud.Gap;
    if (state.GpuTime) stack += hud.PillHeight + hud.Gap;
    const float pMinY = overlayTopLeft
        ? std::round(hud.MarginY + stack)
        : std::round(height - hud.MarginY - stack - pillH);
    const ImVec2 pMin(hud.MarginX, pMinY);
    const ImVec2 pMax(pMin.x + pillW, pMin.y + pillH);
    const float radius = pillH * 0.5F;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    list->AddRectFilled(ImVec2(pMin.x + 2.0F, pMin.y + 3.0F), ImVec2(pMax.x + 2.0F, pMax.y + 3.0F),
                        IM_COL32(0, 0, 0, aByte(95)), radius);
    list->AddRectFilled(pMin, pMax, IM_COL32(20, 26, 38, aByte(228)), radius);
    list->AddRect(pMin, pMax, IM_COL32(255, 255, 255, aByte(185)), radius, 0, std::max(1.5F, height * 0.002F));
    const ImVec2 dotC(pMin.x + padX + dotR, (pMin.y + pMax.y) * 0.5F);
    list->AddCircleFilled(dotC, dotR, IM_COL32(52, 200, 89, aByte(255)), 16);
    DrawBodyText(list, state.Fonts, textSize,
                 ImVec2(dotC.x + dotR + dotGap, std::round(pMin.y + (pillH - textSize) * 0.5F)),
                 IM_COL32(248, 250, 255, aByte(255)), text.c_str());
    return pillH + hud.Gap;
}
#endif

void DrawStatusToastImpl(State& state, float width, float height, float bottomHudLift,
                         bool overlayTopLeft, float extraStackOffset, float offsetX) {
    std::string text;
    std::chrono::steady_clock::time_point startedAt{};
    std::chrono::steady_clock::time_point expiresAt{};
    {
        std::lock_guard<std::mutex> lock(state.StatusToastMutex);
        if (state.StatusToastText.empty()) return;
        text = state.StatusToastText;
        startedAt = state.StatusToastStartedAt;
        expiresAt = state.StatusToastExpiresAt;
    }
    text = TranslateUiDynamic(text, state.SelectedUiLanguageCode);
    const auto now = std::chrono::steady_clock::now();
    const float remaining = std::chrono::duration<float>(expiresAt - now).count();
    if (remaining <= 0.0F) {
        std::lock_guard<std::mutex> lock(state.StatusToastMutex);
        if (state.StatusToastExpiresAt <= now) {
            state.StatusToastText.clear();
        }
        return;
    }
    const float elapsed = std::chrono::duration<float>(now - startedAt).count();
    float alpha = 1.0F;
    if (elapsed >= 0.0F && elapsed < 0.06F) {
        alpha = std::clamp(elapsed / 0.06F, 0.0F, 1.0F);
    }
    if (remaining < 0.35F) {
        alpha = std::min(alpha, std::clamp(remaining / 0.35F, 0.0F, 1.0F));
    }
    const auto aByte = [alpha](int base) {
        return static_cast<int>(std::lround(static_cast<float>(base) * alpha));
    };
    const auto hud = ComputeCornerHudPillMetrics(height);
    const float textSize = std::max(16.0F, std::round(height * 0.025F));
    const float padX = textSize * 0.80F;
    const float padY = textSize * 0.42F;
    const float dotR = textSize * 0.22F;
    const float dotGap = textSize * 0.46F;
    const float rawTextW = TextWidth(BodyFont(state.Fonts, textSize), textSize, text.c_str());
    const bool shiftRightOfBottomLeft = !overlayTopLeft && offsetX > hud.MarginX;
    const float pMinX = shiftRightOfBottomLeft ? std::round(offsetX) : hud.MarginX;
    const float pillW =
        std::min(std::max(80.0F, width - pMinX - hud.MarginX),
                 padX * 2.0F + dotR * 2.0F + dotGap + rawTextW);
    const float pillH = std::max(hud.PillHeight, textSize + padY * 2.0F);
    float stack = (overlayTopLeft ? 0.0F : bottomHudLift) +
                  (shiftRightOfBottomLeft ? 0.0F : extraStackOffset);
    if (!shiftRightOfBottomLeft) {
        if (state.FpsCounterPosition == 1) stack += hud.PillHeight + hud.Gap;
        if (!state.TheMenu.Open() && state.GpuTime) stack += hud.PillHeight + hud.Gap;
    }
    const float pMinY = overlayTopLeft
        ? std::round(hud.MarginY + stack)
        : std::round(height - hud.MarginY - stack - pillH);
    const ImVec2 pMin(pMinX, pMinY);
    const ImVec2 pMax(pMin.x + pillW, pMin.y + pillH);
    const float radius = pillH * 0.5F;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    list->AddRectFilled(ImVec2(pMin.x + 2.0F, pMin.y + 3.0F), ImVec2(pMax.x + 2.0F, pMax.y + 3.0F),
                        IM_COL32(0, 0, 0, aByte(115)), radius);
    list->AddRectFilled(pMin, pMax, IM_COL32(16, 22, 34, aByte(238)), radius);
    list->AddRect(pMin, pMax, IM_COL32(255, 255, 255, aByte(205)), radius, 0, std::max(1.5F, height * 0.002F));
    const ImVec2 dotC(pMin.x + padX + dotR, (pMin.y + pMax.y) * 0.5F);
    const ImU32 accentDot = StarboardCtr::GetTitleHooks().MenuTheme.SelectRim;
    list->AddCircleFilled(dotC, dotR, ScaleAlpha(accentDot, alpha), 16);
    const float maxTextW = std::max(40.0F, pillW - (padX * 2.0F + dotR * 2.0F + dotGap));
    const float drawSz = rawTextW > maxTextW ? std::max(11.0F, textSize * (maxTextW / rawTextW)) : textSize;
    DrawBodyText(list, state.Fonts, drawSz,
                 ImVec2(dotC.x + dotR + dotGap, std::round(pMin.y + (pillH - drawSz) * 0.5F)),
                 IM_COL32(248, 250, 255, aByte(255)), text.c_str());
}


} // namespace

namespace Detail {

void DrawMenu(State& state, float width, float height) {
    DrawMenuImpl(state, width, height);
}

void DrawMiiPicker(State& state, float width, float height) {
    DrawMiiPickerImpl(state, width, height);
}

#if defined(__SWITCH__) && defined(SM3DL_ENABLE_SWITCH_UPDATER)
float DrawUpdateToast(State& state, float width, float height, float bottomHudLift,
                      bool overlayTopLeft, float shortcutStackOffset) {
    return DrawUpdateToastImpl(state, width, height, bottomHudLift, overlayTopLeft, shortcutStackOffset);
}
#endif

void DrawStatusToast(State& state, float width, float height, float bottomHudLift,
                     bool overlayTopLeft, float extraStackOffset, float offsetX) {
    DrawStatusToastImpl(state, width, height, bottomHudLift, overlayTopLeft, extraStackOffset, offsetX);
}

ImFont* ResolveBodyFont(const OverlayFonts& fonts, float size) noexcept {
    const GameFonts gf{fonts.Title, fonts.Text, fonts.Body, fonts.BodySmall};
    return BodyFont(gf, size);
}

void DrawOverlayBodyText(ImDrawList* list, const OverlayFonts& fonts, float size,
                         ImVec2 position, ImU32 colour, const char* text) {
    const GameFonts gf{fonts.Title, fonts.Text, fonts.Body, fonts.BodySmall};
    DrawBodyText(list, gf, size, position, colour, text);
}

void DrawOverlayButtonBadge(ImDrawList* list, const OverlayFonts& fonts, ImVec2 centre,
                            float iconSize, const char* label, ImU32 bg, ImU32 ink) {
    const GameFonts gf{fonts.Title, fonts.Text, fonts.Body, fonts.BodySmall};
    DrawButtonBadge(list, gf, centre, iconSize, label, bg, ink);
}

void DrawOverlayWideCapBadge(ImDrawList* list, const OverlayFonts& fonts, ImVec2 centre,
                             float iconSize, const char* label, ImU32 bg, ImU32 ink) {
    const GameFonts gf{fonts.Title, fonts.Text, fonts.Body, fonts.BodySmall};
    DrawWideCapBadge(list, gf, centre, iconSize, label, bg, ink);
}

ImU32 ScaleOverlayAlpha(ImU32 col, float factor) noexcept {
    return ScaleAlpha(col, factor);
}

} // namespace Detail

} // namespace Sm3dlNativeGame::SettingsMenuRuntime
