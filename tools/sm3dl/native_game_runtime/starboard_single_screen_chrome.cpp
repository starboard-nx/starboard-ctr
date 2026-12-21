#include "sm3dl_native_settings_menu_runtime.h"

#include "starboard_title_hooks.h"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace Sm3dlNativeGame::SettingsMenuRuntime {
namespace {

float MeasureTextWidth(ImFont* font, float size, const char* text) {
    ImFont* used = font != nullptr ? font : ImGui::GetFont();
    return used->CalcTextSizeA(size, 1.0e9F, 0.0F, text).x;
}

ImU32 WithAlpha(ImU32 col, uint8_t alpha) noexcept {
    return (col & 0x00FFFFFFU) | (static_cast<ImU32>(alpha) << 24U);
}

ImU32 ScaleAlpha(ImU32 col, float factor) noexcept {
    const uint8_t a = static_cast<uint8_t>((col >> 24U) & 0xFFU);
    const int scaled = static_cast<int>(std::lround(static_cast<float>(a) * std::clamp(factor, 0.0F, 1.0F)));
    return WithAlpha(col, static_cast<uint8_t>(std::clamp(scaled, 0, 255)));
}

ImU32 ContrastTextOn(ImU32 bg) noexcept {
    const float r = static_cast<float>(bg & 0xFFU);
    const float g = static_cast<float>((bg >> 8U) & 0xFFU);
    const float b = static_cast<float>((bg >> 16U) & 0xFFU);
    const float luma = 0.299F * r + 0.587F * g + 0.114F * b;
    return luma > 152.0F ? IM_COL32(28, 24, 16, 255) : IM_COL32(255, 255, 255, 255);
}

} // namespace

void DrawCornerMinimapBezel(float x, float y, float w, float h, float openAlpha) {
    if (w <= 0.0F || h <= 0.0F) {
        return;
    }
    const float alpha = std::clamp(openAlpha, 0.0F, 1.0F);
    if (alpha <= 0.001F) {
        return;
    }
    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    const ImVec2 pMin(std::round(x), std::round(y));
    const ImVec2 pMax(std::round(x + w), std::round(y + h));
    const float rim = std::max(2.0F, std::round(h * 0.011F));
    const float accent = std::max(1.0F, rim * 0.5F);
    const float s1 = std::max(4.0F, std::round(h * 0.030F));
    const float s2 = std::max(2.0F, std::round(h * 0.015F));
    const float radius = std::max(3.0F, std::round(h * 0.025F));
    auto drawOutsideRing = [&](float padOut, float thick, float yShift, ImU32 col, float r) {
        const float expand = padOut + thick * 0.5F;
        list->AddRect(
            ImVec2(pMin.x - expand, pMin.y - expand + yShift),
            ImVec2(pMax.x + expand, pMax.y + expand + yShift),
            col, r, 0, thick);
    };
    drawOutsideRing(rim, s1, std::min(s2, rim), ScaleAlpha(theme.Shadow, 0.24F * alpha), radius + rim + s1 * 0.5F);
    drawOutsideRing(rim, s2, std::min(1.5F, rim), ScaleAlpha(theme.Shadow, 0.45F * alpha), radius + rim + s2 * 0.5F);
    drawOutsideRing(accent, rim, 0.0F, ScaleAlpha(theme.Rim, 0.92F * alpha), radius + rim * 0.5F);
    drawOutsideRing(0.0F, accent, 0.0F, ScaleAlpha(theme.SelectRim, 0.55F * alpha), std::max(1.5F, radius * 0.5F));
}

void DrawBottomScreenModalChrome(const BottomScreenModalChromeSpec& spec) {
    if (spec.OverlayWidth <= 0.0F || spec.OverlayHeight <= 0.0F ||
        spec.WindowWidth == 0U || spec.WindowHeight == 0U) {
        return;
    }
    const float t = std::clamp(spec.OpenProgress, 0.0F, 1.0F);
    const float ease = 1.0F - (1.0F - t) * (1.0F - t) * (1.0F - t);
    if (ease <= 0.001F) {
        return;
    }

    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    const float winW = static_cast<float>(spec.WindowWidth);
    const float winH = static_cast<float>(spec.WindowHeight);
    const ImVec2 pMin(std::round(spec.OverlayX), std::round(spec.OverlayY));
    const ImVec2 pMax(std::round(spec.OverlayX + spec.OverlayWidth),
                      std::round(spec.OverlayY + spec.OverlayHeight));
    const bool hasUpperCard =
        spec.HasUpperCard && spec.UpperWidth > 0.0F && spec.UpperHeight > 0.0F;
    const ImVec2 uMin(std::round(spec.UpperX), std::round(spec.UpperY));
    const ImVec2 uMax(std::round(spec.UpperX + spec.UpperWidth),
                      std::round(spec.UpperY + spec.UpperHeight));

    const float rim = std::max(2.5F, std::round(winH * 0.0035F));
    const float accent = std::max(1.5F, std::round(winH * 0.0020F));
    const float outerRadius = std::round(winH * 0.014F);
    const float s1 = std::round(winH * 0.014F);
    const float s2 = std::round(winH * 0.007F);
    const float s3 = std::round(winH * 0.003F);

    auto drawOutsideRing = [&](const ImVec2& cMin, const ImVec2& cMax,
                               float padOut, float thick, float yShift,
                               ImU32 col, float r) {
        const float expand = padOut + thick * 0.5F;
        list->AddRect(
            ImVec2(cMin.x - expand, cMin.y - expand + yShift),
            ImVec2(cMax.x + expand, cMax.y + expand + yShift),
            col, r, 0, thick);
    };

    float spanLeft = pMin.x;
    float spanRight = pMax.x;
    float spanTop = pMin.y;
    float spanBottom = pMax.y;

    if (hasUpperCard) {
        const bool lowerOnLeft = pMin.x <= uMin.x;
        const ImVec2 leftMin = lowerOnLeft ? pMin : uMin;
        const ImVec2 leftMax = lowerOnLeft ? pMax : uMax;
        const ImVec2 rightMin = lowerOnLeft ? uMin : pMin;
        const ImVec2 rightMax = lowerOnLeft ? uMax : pMax;
        spanLeft = std::min(leftMin.x, rightMin.x);
        spanRight = std::max(leftMax.x, rightMax.x);
        spanTop = std::min(leftMin.y, rightMin.y);
        spanBottom = std::max(leftMax.y, rightMax.y);

        // Five non-overlapping frame bands around the two side-by-side cards
        // so both upper and lower scanouts stay completely unobstructed.
        const ImU32 frameCol = ScaleAlpha(theme.Sidebar, 0.96F * ease);
        if (spanTop > 0.0F) {
            list->AddRectFilled(ImVec2(0.0F, 0.0F), ImVec2(winW, spanTop), frameCol);
        }
        if (spanBottom < winH) {
            list->AddRectFilled(ImVec2(0.0F, spanBottom), ImVec2(winW, winH), frameCol);
        }
        if (leftMin.x > 0.0F) {
            list->AddRectFilled(ImVec2(0.0F, spanTop), ImVec2(leftMin.x, spanBottom), frameCol);
        }
        if (rightMin.x > leftMax.x) {
            list->AddRectFilled(ImVec2(leftMax.x, spanTop), ImVec2(rightMin.x, spanBottom), frameCol);
        }
        if (rightMax.x < winW) {
            list->AddRectFilled(ImVec2(rightMax.x, spanTop), ImVec2(winW, spanBottom), frameCol);
        }
        // Fill any vertical slack if the two cards differ slightly in height.
        if (leftMin.y > spanTop) {
            list->AddRectFilled(ImVec2(leftMin.x, spanTop), ImVec2(leftMax.x, leftMin.y), frameCol);
        }
        if (leftMax.y < spanBottom) {
            list->AddRectFilled(ImVec2(leftMin.x, leftMax.y), ImVec2(leftMax.x, spanBottom), frameCol);
        }
        if (rightMin.y > spanTop) {
            list->AddRectFilled(ImVec2(rightMin.x, spanTop), ImVec2(rightMax.x, rightMin.y), frameCol);
        }
        if (rightMax.y < spanBottom) {
            list->AddRectFilled(ImVec2(rightMin.x, rightMax.y), ImVec2(rightMax.x, spanBottom), frameCol);
        }

        // Upper card elevation shadows + neutral theme.Rim frame.
        drawOutsideRing(uMin, uMax, rim, s1, std::min(s2, rim), ScaleAlpha(theme.Shadow, 0.24F * ease),
                        outerRadius + rim + s1 * 0.5F);
        drawOutsideRing(uMin, uMax, rim, s2, std::min(s3, rim), ScaleAlpha(theme.Shadow, 0.44F * ease),
                        outerRadius + rim + s2 * 0.5F);
        drawOutsideRing(uMin, uMax, rim, s3, std::min(1.5F, rim), ScaleAlpha(theme.Shadow, 0.64F * ease),
                        outerRadius + rim + s3 * 0.5F);
        drawOutsideRing(uMin, uMax, accent, rim, 0.0F, ScaleAlpha(theme.Rim, 0.92F * ease),
                        outerRadius + rim * 0.5F);
        drawOutsideRing(uMin, uMax, 0.0F, accent, 0.0F, ScaleAlpha(theme.Rim, 0.45F * ease),
                        std::max(2.0F, outerRadius * 0.5F));

        // Interactive lower drawer elevation shadows + highlighted theme.SelectRim border.
        drawOutsideRing(pMin, pMax, rim, s1, std::min(s2, rim), ScaleAlpha(theme.Shadow, 0.24F * ease),
                        outerRadius + rim + s1 * 0.5F);
        drawOutsideRing(pMin, pMax, rim, s2, std::min(s3, rim), ScaleAlpha(theme.Shadow, 0.44F * ease),
                        outerRadius + rim + s2 * 0.5F);
        drawOutsideRing(pMin, pMax, rim, s3, std::min(1.5F, rim), ScaleAlpha(theme.Shadow, 0.64F * ease),
                        outerRadius + rim + s3 * 0.5F);
        drawOutsideRing(pMin, pMax, accent, rim, 0.0F, ScaleAlpha(theme.Rim, ease),
                        outerRadius + rim * 0.5F);
        drawOutsideRing(pMin, pMax, 0.0F, accent, 0.0F, ScaleAlpha(theme.SelectRim, ease),
                        std::max(2.0F, outerRadius * 0.5F));
    } else {
        // Fullscreen dimmed backdrop split cleanly around overlayRect (and an
        // optional extracted side detail card cutout) so active UI panels stay
        // at 100% brightness while the 3D background dims softly.
        const float dimScale = std::clamp(
            std::isfinite(spec.DimAlphaScale) ? spec.DimAlphaScale : 1.0F,
            0.0F, 1.0F);
        const float unDimBot = std::clamp(
            std::isfinite(spec.UnDimBottomFraction) ? spec.UnDimBottomFraction : 0.0F,
            0.0F, 0.60F);
        const float dimMaxY = std::round(winH * (1.0F - unDimBot));
        const float dimFadeH = unDimBot > 0.001F ? std::round(winH * 0.055F) : 0.0F;
        const float dimSolidMaxY = std::max(0.0F, dimMaxY - dimFadeH);
        const auto addDimRect = [&](float x0, float y0, float x1, float y1) {
            if (x1 <= x0 || y1 <= y0 || dimScale <= 0.001F) {
                return;
            }
            const float clippedY1 = std::min(y1, dimMaxY);
            if (clippedY1 <= y0) {
                return;
            }
            const float baseAlpha = ease * dimScale;
            if (dimFadeH <= 0.5F || clippedY1 <= dimSolidMaxY) {
                list->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, clippedY1), ScaleAlpha(theme.Dim, baseAlpha));
                return;
            }
            if (y0 < dimSolidMaxY) {
                list->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, dimSolidMaxY), ScaleAlpha(theme.Dim, baseAlpha));
            }
            const float gradY0 = std::max(y0, dimSolidMaxY);
            if (clippedY1 > gradY0) {
                const float t0 = std::clamp((dimMaxY - gradY0) / dimFadeH, 0.0F, 1.0F);
                const float t1 = std::clamp((dimMaxY - clippedY1) / dimFadeH, 0.0F, 1.0F);
                const ImU32 cTop = ScaleAlpha(theme.Dim, baseAlpha * t0);
                const ImU32 cBot = ScaleAlpha(theme.Dim, baseAlpha * t1);
                list->AddRectFilledMultiColor(ImVec2(x0, gradY0), ImVec2(x1, clippedY1), cTop, cTop, cBot, cBot);
            }
        };
        const bool hasSideCutout =
            spec.HasSideCutout && spec.SideCutoutWidth > 0.0F && spec.SideCutoutHeight > 0.0F;
        if (hasSideCutout) {
            const ImVec2 cMin(std::round(spec.SideCutoutX), std::round(spec.SideCutoutY));
            const ImVec2 cMax(std::round(spec.SideCutoutX + spec.SideCutoutWidth),
                              std::round(spec.SideCutoutY + spec.SideCutoutHeight));
            const bool lowerOnLeft = pMin.x <= cMin.x;
            const ImVec2 leftMin = lowerOnLeft ? pMin : cMin;
            const ImVec2 leftMax = lowerOnLeft ? pMax : cMax;
            const ImVec2 rightMin = lowerOnLeft ? cMin : pMin;
            const ImVec2 rightMax = lowerOnLeft ? cMax : pMax;
            spanLeft = std::min(leftMin.x, rightMin.x);
            spanRight = std::max(leftMax.x, rightMax.x);
            spanTop = std::min(leftMin.y, rightMin.y);
            spanBottom = std::max(leftMax.y, rightMax.y);
            if (dimScale > 0.001F) {
                const float bandBot = std::min(spanBottom, dimMaxY);
                addDimRect(0.0F, 0.0F, winW, spanTop);
                addDimRect(0.0F, bandBot, winW, dimMaxY);
                addDimRect(0.0F, spanTop, leftMin.x, bandBot);
                addDimRect(leftMax.x, spanTop, rightMin.x, bandBot);
                addDimRect(rightMax.x, spanTop, winW, bandBot);
                addDimRect(leftMin.x, spanTop, leftMax.x, std::min(leftMin.y, bandBot));
                addDimRect(leftMin.x, leftMax.y, leftMax.x, bandBot);
                addDimRect(rightMin.x, spanTop, rightMax.x, std::min(rightMin.y, bandBot));
                addDimRect(rightMin.x, rightMax.y, rightMax.x, bandBot);
                const float chamferFrac = std::clamp(
                    std::isfinite(spec.SideCutoutCornerChamfer) ? spec.SideCutoutCornerChamfer : 0.0F,
                    0.0F, 0.25F);
                const float cLeg = std::round(
                    std::min(cMax.x - cMin.x, cMax.y - cMin.y) * chamferFrac);
                if (cLeg >= 2.0F) {
                    const ImU32 cornerDim = ScaleAlpha(theme.Dim, ease * dimScale);
                    list->AddTriangleFilled(cMin, ImVec2(cMin.x + cLeg, cMin.y), ImVec2(cMin.x, cMin.y + cLeg), cornerDim);
                    list->AddTriangleFilled(ImVec2(cMax.x, cMin.y), ImVec2(cMax.x - cLeg, cMin.y), ImVec2(cMax.x, cMin.y + cLeg), cornerDim);
                    list->AddTriangleFilled(ImVec2(cMin.x, cMax.y), ImVec2(cMin.x + cLeg, cMax.y), ImVec2(cMin.x, cMax.y - cLeg), cornerDim);
                    list->AddTriangleFilled(cMax, ImVec2(cMax.x - cLeg, cMax.y), ImVec2(cMax.x, cMax.y - cLeg), cornerDim);
                }
            }
        } else if (dimScale > 0.001F) {
            const float clippedPMaxY = std::min(pMax.y, dimMaxY);
            addDimRect(0.0F, 0.0F, winW, pMin.y);
            addDimRect(0.0F, clippedPMaxY, winW, dimMaxY);
            addDimRect(0.0F, pMin.y, pMin.x, clippedPMaxY);
            addDimRect(pMax.x, pMin.y, winW, clippedPMaxY);
        }

        // Crisp multi-pass elevation shadow and rounded accent border strictly outside overlayRect.
        drawOutsideRing(pMin, pMax, rim, s1, std::min(s2, rim), ScaleAlpha(theme.Shadow, 0.24F * ease),
                        outerRadius + rim + s1 * 0.5F);
        drawOutsideRing(pMin, pMax, rim, s2, std::min(s3, rim), ScaleAlpha(theme.Shadow, 0.44F * ease),
                        outerRadius + rim + s2 * 0.5F);
        drawOutsideRing(pMin, pMax, rim, s3, std::min(1.5F, rim), ScaleAlpha(theme.Shadow, 0.64F * ease),
                        outerRadius + rim + s3 * 0.5F);
        drawOutsideRing(pMin, pMax, accent, rim, 0.0F,
                        spec.DarkRim ? ScaleAlpha(theme.Shadow, 0.80F * ease) : ScaleAlpha(theme.Rim, ease),
                        outerRadius + rim * 0.5F);
        drawOutsideRing(pMin, pMax, 0.0F, accent, 0.0F,
                        spec.DarkRim ? ScaleAlpha(theme.Shadow, 0.90F * ease) : ScaleAlpha(theme.SelectRim, ease),
                        std::max(2.0F, outerRadius * 0.5F));
    }

    auto drawKeyCap = [&](float xLeft, float midY, float capH, const char* keyText,
                          ImU32 bgCol, ImU32 borderCol, ImU32 textCol) -> float {
        const float fontSz = std::round(capH * 0.58F);
        ImFont* fnt = ResolveMenuBodyFont(fontSz);
        const float tw = MeasureTextWidth(fnt, fontSz, keyText);
        const float capW = std::max(capH * 1.05F, tw + capH * 0.58F);
        const float rad = capH * 0.46F;
        const ImVec2 cMin(std::round(xLeft), std::round(midY - capH * 0.5F));
        const ImVec2 cMax(std::round(xLeft + capW), std::round(midY + capH * 0.5F));
        list->AddRectFilled(cMin, cMax, bgCol, rad);
        list->AddRect(cMin, cMax, borderCol, rad, 0, std::max(1.2F, capH * 0.07F));
        DrawMenuBodyText(list, fontSz, std::round((cMin.x + cMax.x - tw) * 0.5F),
                         std::round(midY - fontSz * 0.52F), textCol, keyText);
        return capW;
    };

    const float edgePad = std::max(12.0F, std::round(winW * 0.02F));

    // Switch-style top tab pill bar centred above the active card span and clamped inside window margins.
    if (!spec.BootPhase && !spec.AutoModalMode) {
        struct TabPill {
            uint8_t Id = 0U;
            const char* Key = nullptr;
            const char* Label = nullptr;
            float Width = 0.0F;
        };
        std::array<TabPill, 4> tabs{};
        size_t tabCount = 0U;
#if defined(__SWITCH__)
        constexpr const char* kLeftTabKey = "L";
        constexpr const char* kRightTabKey = "R";
#else
        constexpr const char* kLeftTabKey = "ZL";
        constexpr const char* kRightTabKey = "ZR";
#endif
        if (spec.ZlTabLabel != nullptr && spec.ZlTabLabel[0] != '\0') {
            tabs[tabCount++] = {1U, kLeftTabKey, spec.ZlTabLabel, 0.0F};
        }
        if (spec.BaseTabLabel != nullptr && spec.BaseTabLabel[0] != '\0') {
            tabs[tabCount++] = {0U, "-", spec.BaseTabLabel, 0.0F};
        }
        if (spec.ZrTabLabel != nullptr && spec.ZrTabLabel[0] != '\0') {
            tabs[tabCount++] = {2U, kRightTabKey, spec.ZrTabLabel, 0.0F};
        }
        if (spec.StartTabLabel != nullptr && spec.StartTabLabel[0] != '\0') {
            tabs[tabCount++] = {3U, "+", spec.StartTabLabel, 0.0F};
        }
        if (tabCount > 0U) {
            const float availTop = std::max(24.0F, spanTop - rim - 6.0F);
            float pillH = std::clamp(std::round(winH * 0.049F), 26.0F, std::min(54.0F, availTop * 0.72F));
            float pillGap = std::round(pillH * 0.28F);
            const auto measureTabs = [&](float h, float gap) {
                const float padX = std::round(h * 0.36F);
                const float capH = std::round(h * 0.62F);
                const float capGap = std::round(h * 0.22F);
                const float lblSz = std::round(h * 0.45F);
                ImFont* capFont = ResolveMenuBodyFont(std::round(capH * 0.58F));
                ImFont* lblFont = ResolveMenuBodyFont(lblSz);
                float sumW = 0.0F;
                for (size_t i = 0U; i < tabCount; ++i) {
                    const float keyW = MeasureTextWidth(capFont, std::round(capH * 0.58F), tabs[i].Key);
                    const float capW = std::max(capH * 1.05F, keyW + capH * 0.58F);
                    const float lblW = MeasureTextWidth(lblFont, lblSz, tabs[i].Label);
                    tabs[i].Width = std::round(padX * 2.0F + capW + capGap + lblW);
                    sumW += tabs[i].Width;
                }
                return sumW + gap * static_cast<float>(tabCount - 1U);
            };
            float totalW = measureTabs(pillH, pillGap);
            const float maxBarW = std::max(120.0F, winW - edgePad * 2.0F);
            if (totalW > maxBarW && totalW > 0.0F) {
                const float s = maxBarW / totalW;
                pillH = std::max(22.0F, std::floor(pillH * s));
                pillGap = std::max(6.0F, std::floor(pillGap * s));
                totalW = measureTabs(pillH, pillGap);
            }
            const float padX = std::round(pillH * 0.36F);
            const float capH = std::round(pillH * 0.62F);
            const float capGap = std::round(pillH * 0.22F);
            const float lblSz = std::round(pillH * 0.45F);
            const float slideY = (1.0F - ease) * std::round(winH * 0.014F);
            const float barBottom = std::max(pillH + 4.0F, spanTop - rim - std::max(10.0F, winH * 0.018F) - slideY);
            const float barTop = std::max(4.0F, barBottom - pillH);
            const float pillRad = pillH * 0.48F;
            const float maxBarX = std::max(edgePad, winW - edgePad - totalW);
            float curX = std::clamp(std::round((winW - totalW) * 0.5F), edgePad, maxBarX);
            const float midY = (barTop + barTop + pillH) * 0.5F;
            for (size_t i = 0U; i < tabCount; ++i) {
                const bool active = (tabs[i].Id == spec.ActiveTab);
                const ImVec2 tMin(curX, barTop);
                const ImVec2 tMax(curX + tabs[i].Width, barTop + pillH);
                if (active) {
                    list->AddRectFilled(ImVec2(tMin.x, tMin.y + 2.5F), ImVec2(tMax.x, tMax.y + 3.5F),
                                        ScaleAlpha(theme.Shadow, 0.52F * ease), pillRad);
                    list->AddRectFilled(tMin, tMax, ScaleAlpha(theme.SidebarActive, ease), pillRad);
                    list->AddRect(tMin, tMax, ScaleAlpha(theme.SelectRim, ease), pillRad, 0,
                                  std::max(1.8F, std::round(winH * 0.0022F)));
                    const ImU32 badgeBg = ScaleAlpha(theme.SelectRim, ease);
                    const float capW = drawKeyCap(tMin.x + padX, midY, capH, tabs[i].Key, badgeBg,
                                                  badgeBg, ScaleAlpha(ContrastTextOn(theme.SelectRim), ease));
                    DrawMenuBodyText(list, lblSz, std::round(tMin.x + padX + capW + capGap),
                                     std::round(midY - lblSz * 0.52F),
                                     ScaleAlpha(theme.SidebarActiveText, ease), tabs[i].Label);
                } else {
                    list->AddRectFilled(ImVec2(tMin.x, tMin.y + 1.5F), ImVec2(tMax.x, tMax.y + 2.5F),
                                        ScaleAlpha(theme.Shadow, 0.28F * ease), pillRad);
                    list->AddRectFilled(tMin, tMax, ScaleAlpha(theme.TabInactive, ease), pillRad);
                    list->AddRect(tMin, tMax, ScaleAlpha(theme.Rim, 0.35F * ease), pillRad, 0, 1.0F);
                    const float capW = drawKeyCap(tMin.x + padX, midY, capH, tabs[i].Key,
                                                  ScaleAlpha(theme.BadgeBg, 0.90F * ease),
                                                  ScaleAlpha(theme.BadgeBorder, 0.85F * ease),
                                                  ScaleAlpha(ContrastTextOn(theme.BadgeBg), ease));
                    DrawMenuBodyText(list, lblSz, std::round(tMin.x + padX + capW + capGap),
                                     std::round(midY - lblSz * 0.52F),
                                     ScaleAlpha(theme.TabInactiveText, ease), tabs[i].Label);
                }
                curX += tabs[i].Width + pillGap;
            }
        }
    }

    // Bottom control legend pill strip using theme.FooterBg + crisp Switch button badges.
    if (!spec.HideFooterLegend) {
        const float stripH = std::clamp(std::round(winH * 0.045F), 24.0F, 48.0F);
        const float capH = std::round(stripH * 0.60F);
        const float lblSz = std::round(stripH * 0.44F);
        const float capSz = std::round(capH * 0.58F);
        ImFont* capFont = ResolveMenuBodyFont(capSz);
        ImFont* lblFont = ResolveMenuBodyFont(lblSz);
        const auto capWFor = [&](const char* k) {
            return std::max(capH * 1.05F, MeasureTextWidth(capFont, capSz, k) + capH * 0.58F);
        };
        const float padX = std::round(stripH * 0.48F);
        const float itemGap = std::round(stripH * 0.65F);
        const float pieceGap = std::round(stripH * 0.16F);
        const float slashW = MeasureTextWidth(lblFont, lblSz, "/");
        const float plusW = MeasureTextWidth(lblFont, lblSz, "+");

        const float touchW = spec.HideTouchCursorHint
                                 ? 0.0F
                                 : (capWFor("R-Stick") + pieceGap + plusW + pieceGap + capWFor("A") +
                                    pieceGap * 1.4F + MeasureTextWidth(lblFont, lblSz, "Touch"));
        float contentW = 0.0F;
        if (spec.BootPhase) {
            const float selectW = capWFor("D-Pad") + pieceGap + slashW + pieceGap + capWFor("A") +
                                  pieceGap * 1.4F + MeasureTextWidth(lblFont, lblSz, "Select");
            contentW = selectW;
        } else if (spec.AutoModalMode) {
            const float selectW = capWFor("D-Pad") + pieceGap + slashW + pieceGap + capWFor("A") +
                                  pieceGap * 1.4F + MeasureTextWidth(lblFont, lblSz, "Select");
            const float backW = capWFor("B") + pieceGap * 1.4F + MeasureTextWidth(lblFont, lblSz, "Back");
            contentW = selectW + itemGap + backW;
        } else {
            float closeW = capWFor("-");
            if (spec.ClosesOnB) {
                closeW += pieceGap + slashW + pieceGap + capWFor("B");
            }
            closeW += pieceGap * 1.4F + MeasureTextWidth(lblFont, lblSz, "Close");
            contentW = closeW;
        }
        if (!spec.HideTouchCursorHint) {
            contentW += itemGap + touchW;
        }
        const float totalW = contentW + padX * 2.0F;
        const float slideY = (1.0F - ease) * std::round(winH * 0.014F);
        const float stripTop = std::min(spanBottom + rim + std::max(10.0F, winH * 0.018F) + slideY,
                                        winH - stripH - 4.0F);
        const float maxStripX = std::max(edgePad, winW - edgePad - totalW);
        const float stripX = std::clamp(std::round((spanLeft + spanRight - totalW) * 0.5F), edgePad, maxStripX);
        const ImVec2 fMin(stripX, std::round(stripTop));
        const ImVec2 fMax(std::round(fMin.x + totalW), std::round(fMin.y + stripH));
        const float fRad = stripH * 0.48F;
        const float fMidY = (fMin.y + fMax.y) * 0.5F;

        list->AddRectFilled(ImVec2(fMin.x, fMin.y + 2.0F), ImVec2(fMax.x, fMax.y + 3.0F),
                            ScaleAlpha(theme.Shadow, 0.50F * ease), fRad);
        list->AddRectFilled(fMin, fMax, ScaleAlpha(theme.FooterBg, ease), fRad);
        list->AddRect(fMin, fMax, ScaleAlpha(theme.Rim, 0.85F * ease), fRad, 0, 1.4F);

        const ImU32 bBg = ScaleAlpha(theme.BadgeBg, ease);
        const ImU32 bBorder = ScaleAlpha(theme.BadgeBorder, ease);
        const ImU32 bInk = ScaleAlpha(ContrastTextOn(theme.BadgeBg), ease);
        const ImU32 lCol = ScaleAlpha(theme.Text, ease);
        const ImU32 sepCol = ScaleAlpha(theme.NoteText, ease);
        float x = fMin.x + padX;
        const auto drawLabel = [&](const char* txt, ImU32 col) {
            DrawMenuBodyText(list, lblSz, std::round(x), std::round(fMidY - lblSz * 0.52F), col, txt);
            x += MeasureTextWidth(lblFont, lblSz, txt);
        };
        if (spec.BootPhase) {
            x += drawKeyCap(x, fMidY, capH, "D-Pad", bBg, bBorder, bInk) + pieceGap;
            drawLabel("/", sepCol);
            x += pieceGap;
            x += drawKeyCap(x, fMidY, capH, "A", bBg, bBorder, bInk) + pieceGap * 1.4F;
            drawLabel("Select", lCol);
        } else if (spec.AutoModalMode) {
            x += drawKeyCap(x, fMidY, capH, "D-Pad", bBg, bBorder, bInk) + pieceGap;
            drawLabel("/", sepCol);
            x += pieceGap;
            x += drawKeyCap(x, fMidY, capH, "A", bBg, bBorder, bInk) + pieceGap * 1.4F;
            drawLabel("Select", lCol);
            x += itemGap;
            x += drawKeyCap(x, fMidY, capH, "B", bBg, bBorder, bInk) + pieceGap * 1.4F;
            drawLabel("Back", lCol);
        } else {
            x += drawKeyCap(x, fMidY, capH, "-", bBg, bBorder, bInk);
            if (spec.ClosesOnB) {
                x += pieceGap;
                drawLabel("/", sepCol);
                x += pieceGap;
                x += drawKeyCap(x, fMidY, capH, "B", bBg, bBorder, bInk);
            }
            x += pieceGap * 1.4F;
            drawLabel("Close", lCol);
        }
        if (!spec.HideTouchCursorHint) {
            x += itemGap;
            x += drawKeyCap(x, fMidY, capH, "R-Stick", bBg, bBorder, bInk) + pieceGap;
            drawLabel("+", sepCol);
            x += pieceGap;
            x += drawKeyCap(x, fMidY, capH, "A", bBg, bBorder, bInk) + pieceGap * 1.4F;
            drawLabel("Touch", lCol);
        }
    }

    // Virtual right-stick touch cursor tinted with theme.SelectRim + theme.Shadow.
    if (spec.CursorActive) {
        const float cx = spec.OverlayX + (spec.CursorX / 320.0F) * spec.OverlayWidth;
        const float cy = spec.OverlayY + (spec.CursorY / 240.0F) * spec.OverlayHeight;
        const float r = std::max(8.0F, spec.OverlayHeight * 0.018F);
        list->AddCircle(ImVec2(cx + 1.0F, cy + 1.5F), r + 1.5F,
                        ScaleAlpha(theme.Shadow, 0.85F * ease), 24, 3.5F);
        list->AddCircle(ImVec2(cx, cy), r, ScaleAlpha(theme.SelectRim, ease), 24, 2.4F);
        list->AddCircleFilled(ImVec2(cx, cy), std::max(2.5F, r * 0.25F),
                              ScaleAlpha(theme.ButtonSelected, ease), 12);
        list->AddCircle(ImVec2(cx, cy), std::max(2.5F, r * 0.25F),
                        ScaleAlpha(theme.SelectRim, ease), 12, 1.2F);
    }
}

void DrawQuickTapPromptPill(const char* keyLabel, const char* actionLabel,
                            uint32_t windowWidth, uint32_t windowHeight,
                            float openAlpha) {
    if (windowWidth == 0U || windowHeight == 0U) {
        return;
    }
    const bool hasKey = keyLabel != nullptr && keyLabel[0] != '\0';
    const bool hasAction = actionLabel != nullptr && actionLabel[0] != '\0';
    if (!hasKey && !hasAction) {
        return;
    }
    const float t = std::clamp(openAlpha, 0.0F, 1.0F);
    const float ease = 1.0F - (1.0F - t) * (1.0F - t) * (1.0F - t);
    if (ease <= 0.001F) {
        return;
    }
    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;
    ImDrawList* list = ImGui::GetForegroundDrawList();
    const float winW = static_cast<float>(windowWidth);
    const float winH = static_cast<float>(windowHeight);
    const float pillH = std::clamp(std::round(winH * 0.048F), 26.0F, 52.0F);
    const float capH = std::round(pillH * 0.62F);
    const float capSz = std::round(capH * 0.56F);
    const float lblSz = std::round(pillH * 0.45F);
    const float padX = std::round(pillH * 0.42F);
    const float capGap = std::round(pillH * 0.26F);
    ImFont* capFont = ResolveMenuBodyFont(capSz);
    ImFont* lblFont = ResolveMenuBodyFont(lblSz);
    const float keyW = hasKey ? MeasureTextWidth(capFont, capSz, keyLabel) : 0.0F;
    const float capW = hasKey ? std::max(capH * 1.05F, keyW + capH * 0.62F) : 0.0F;
    const float lblW = hasAction ? MeasureTextWidth(lblFont, lblSz, actionLabel) : 0.0F;
    const float totalW = std::round(padX * 2.0F + capW + (hasKey && hasAction ? capGap : 0.0F) + lblW);
    const float marginX = std::round(winW * 0.028F);
    const float marginY = std::round(winH * 0.036F);
    const float slideY = (1.0F - ease) * std::round(winH * 0.012F);
    const ImVec2 pMin(std::round(winW - marginX - totalW),
                      std::round(winH - marginY - pillH + slideY));
    const ImVec2 pMax(std::round(pMin.x + totalW), std::round(pMin.y + pillH));
    const float rad = pillH * 0.48F;
    const float midY = (pMin.y + pMax.y) * 0.5F;

    list->AddRectFilled(ImVec2(pMin.x, pMin.y + 2.0F), ImVec2(pMax.x, pMax.y + 3.5F),
                        ScaleAlpha(theme.Shadow, 0.54F * ease), rad);
    list->AddRectFilled(pMin, pMax, ScaleAlpha(theme.FooterBg, 0.94F * ease), rad);
    list->AddRect(pMin, pMax, ScaleAlpha(theme.Rim, 0.90F * ease), rad, 0, 1.5F);

    float x = pMin.x + padX;
    if (hasKey) {
        const float capRad = capH * 0.46F;
        const ImVec2 cMin(std::round(x), std::round(midY - capH * 0.5F));
        const ImVec2 cMax(std::round(x + capW), std::round(midY + capH * 0.5F));
        list->AddRectFilled(cMin, cMax, ScaleAlpha(theme.BadgeBg, ease), capRad);
        list->AddRect(cMin, cMax, ScaleAlpha(theme.BadgeBorder, ease), capRad, 0,
                      std::max(1.2F, capH * 0.07F));
        DrawMenuBodyText(list, capSz, std::round((cMin.x + cMax.x - keyW) * 0.5F),
                         std::round(midY - capSz * 0.52F),
                         ScaleAlpha(ContrastTextOn(theme.BadgeBg), ease), keyLabel);
        x += capW + (hasAction ? capGap : 0.0F);
    }
    if (hasAction) {
        DrawMenuBodyText(list, lblSz, std::round(x), std::round(midY - lblSz * 0.52F),
                         ScaleAlpha(theme.Text, ease), actionLabel);
    }
}

void DrawSubtitleStripBackdrop(ImDrawList* list, float winW, float winH, float alpha,
                               float stripHeightFraction) {
    if (winW <= 0.0F || winH <= 0.0F) {
        return;
    }
    const float clampedAlpha = std::clamp(alpha, 0.0F, 1.0F);
    if (clampedAlpha <= 0.01F) {
        return;
    }
    if (list == nullptr) {
        list = ImGui::GetForegroundDrawList();
        if (list == nullptr) {
            return;
        }
    }
    const float frac = std::clamp(stripHeightFraction, 0.04F, 0.45F);
    const float stripH = std::round(winH * frac);
    const float topY = std::max(0.0F, winH - stripH);
    const float midY = std::round(topY + stripH * 0.36F);
    const auto& theme = StarboardCtr::GetTitleHooks().MenuTheme;

    // Two-band vertical gradient scrim: 0% at top edge easing smoothly into
    // 72% charcoal at the bottom edge so cinema captions stay legible over
    // bright scenes without framing them in an opaque box.
    const ImU32 colTop = IM_COL32(10, 12, 16, 0);
    const ImU32 colMid = IM_COL32(10, 12, 16, static_cast<int>(std::lround(255.0F * 0.44F * clampedAlpha)));
    const ImU32 colBot = IM_COL32(10, 12, 16, static_cast<int>(std::lround(255.0F * 0.72F * clampedAlpha)));
    list->AddRectFilledMultiColor(ImVec2(0.0F, topY), ImVec2(winW, midY), colTop, colTop, colMid, colMid);
    list->AddRectFilledMultiColor(ImVec2(0.0F, midY), ImVec2(winW, winH), colMid, colMid, colBot, colBot);

    // Subtle tapered hairline accent near the upper portion of the strip.
    const float lineInset = std::round(winW * 0.14F);
    const float lineY = std::round(topY + stripH * 0.16F);
    const ImU32 lineMid = ScaleAlpha(theme.Rim, 0.18F * clampedAlpha);
    const ImU32 lineEdge = WithAlpha(theme.Rim, 0U);
    const float midX = winW * 0.5F;
    list->AddRectFilledMultiColor(ImVec2(lineInset, lineY), ImVec2(midX, lineY + 1.0F),
                                  lineEdge, lineMid, lineMid, lineEdge);
    list->AddRectFilledMultiColor(ImVec2(midX, lineY), ImVec2(winW - lineInset, lineY + 1.0F),
                                  lineMid, lineEdge, lineEdge, lineMid);
}

} // namespace Sm3dlNativeGame::SettingsMenuRuntime
