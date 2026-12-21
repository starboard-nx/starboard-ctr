#include "starboard_controller_diagram.h"

#if defined(__SWITCH__)
#include <switch.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace Sm3dlNativeGame::SettingsMenuRuntime {
namespace {

float TextWidth(ImFont* font, float size, const char* text) {
    ImFont* used = font != nullptr ? font : ImGui::GetFont();
    return used->CalcTextSizeA(size, 1.0e9F, 0.0F, text).x;
}

void DrawText(ImDrawList* list, ImFont* font, float size, ImVec2 position, ImU32 colour, const char* text) {
    const ImVec2 snapped(std::round(position.x), std::round(position.y));
    list->AddText(font != nullptr ? font : ImGui::GetFont(), size, snapped, colour, text);
}

void DrawBoldText(ImDrawList* list, ImFont* font, float size, ImVec2 position, ImU32 colour, const char* text) {
    const float shift = std::max(1.0F, std::round(size * 0.05F));
    DrawText(list, font, size, position, colour, text);
    DrawText(list, font, size, ImVec2(position.x + shift, position.y), colour, text);
}

ImFont* BodyFont(const ControllerDiagramFonts& fonts, float size) {
    if (fonts.BodySmall != nullptr && size <= fonts.BodySmallCutoffPixels) {
        return fonts.BodySmall;
    }
    return fonts.Body != nullptr ? fonts.Body : fonts.Text;
}

void DrawBodyText(ImDrawList* list, const ControllerDiagramFonts& fonts, float size, ImVec2 position, ImU32 colour,
                  const char* text) {
    if (fonts.Body != nullptr) {
        DrawText(list, BodyFont(fonts, size), size, position, colour, text);
    } else if (fonts.BoldGameBodyFont) {
        DrawBoldText(list, fonts.Text, size, position, colour, text);
    } else {
        DrawText(list, fonts.Text, size, position, colour, text);
    }
}

ImU32 WithAlpha(ImU32 col, uint8_t alpha) {
    return (col & 0x00FFFFFFU) | (static_cast<ImU32>(alpha) << 24U);
}

ImU32 ContrastTextOn(ImU32 bg) {
    const float r = static_cast<float>(bg & 0xFFU);
    const float g = static_cast<float>((bg >> 8U) & 0xFFU);
    const float b = static_cast<float>((bg >> 16U) & 0xFFU);
    const float luma = 0.299F * r + 0.587F * g + 0.114F * b;
    return luma > 152.0F ? IM_COL32(28, 24, 16, 255) : IM_COL32(255, 255, 255, 255);
}

} // namespace

ControllerDiagramStyle DetectConnectedSwitchControllerStyle() noexcept {
#if defined(__SWITCH__)
    if ((hidGetNpadStyleSet(HidNpadIdType_No1) & HidNpadStyleTag_NpadFullKey) != 0U) {
        HidNpadFullKeyState st{};
        if (hidGetNpadStatesFullKey(HidNpadIdType_No1, &st, 1U) > 0U &&
            (st.attributes & static_cast<u32>(HidNpadAttribute_IsConnected)) != 0U) {
            return ControllerDiagramStyle::SwitchPro;
        }
    }
    if ((hidGetNpadStyleSet(HidNpadIdType_No1) & HidNpadStyleTag_NpadJoyDual) != 0U) {
        HidNpadJoyDualState st{};
        constexpr u32 kJoyDualConnectedMask =
            static_cast<u32>(HidNpadAttribute_IsConnected) |
            static_cast<u32>(HidNpadAttribute_IsLeftConnected) |
            static_cast<u32>(HidNpadAttribute_IsRightConnected);
        if (hidGetNpadStatesJoyDual(HidNpadIdType_No1, &st, 1U) > 0U &&
            (st.attributes & kJoyDualConnectedMask) != 0U) {
            return ControllerDiagramStyle::SwitchJoyCon;
        }
    }
    if ((hidGetNpadStyleSet(HidNpadIdType_Handheld) & HidNpadStyleTag_NpadHandheld) != 0U) {
        HidNpadHandheldState st{};
        if (hidGetNpadStatesHandheld(HidNpadIdType_Handheld, &st, 1U) > 0U &&
            (st.attributes & static_cast<u32>(HidNpadAttribute_IsConnected)) != 0U) {
            return ControllerDiagramStyle::SwitchHandheld;
        }
    }
    if (appletGetOperationMode() == AppletOperationMode_Handheld) {
        return ControllerDiagramStyle::SwitchHandheld;
    }
    return ControllerDiagramStyle::SwitchPro;
#else
    return ControllerDiagramStyle::SwitchPro;
#endif
}

const char* ControllerDiagramStyleLabel(ControllerDiagramStyle style) noexcept {
    switch (style) {
    case ControllerDiagramStyle::SwitchHandheld: return "Handheld";
    case ControllerDiagramStyle::SwitchJoyCon:   return "Joy-Con";
    case ControllerDiagramStyle::Nintendo3ds:    return "Nintendo 3DS";
    case ControllerDiagramStyle::SwitchPro:
    default:                                     return "Pro Controller";
    }
}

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
                           bool capturingPulse) {
    const float availW = std::max(80.0F, (areaMax.x - areaMin.x) * 0.92F);
    const float availH = std::max(60.0F, (areaMax.y - areaMin.y) * 0.88F);
    float aspect = 1.24F;
    if (style == ControllerDiagramStyle::SwitchHandheld) aspect = 1.94F;
    else if (style == ControllerDiagramStyle::SwitchJoyCon) aspect = 1.38F;
    else if (style == ControllerDiagramStyle::Nintendo3ds) aspect = 1.62F;

    const float ctrlW = std::min(availW, availH * aspect);
    const float ctrlH = ctrlW / aspect;
    const float cx = (areaMin.x + areaMax.x) * 0.5F;
    const float cy = (areaMin.y + areaMax.y) * 0.5F + ctrlH * 0.03F;

    const auto pt = [cx, cy, ctrlW, ctrlH](float nx, float ny) -> ImVec2 {
        return ImVec2(std::round(cx + nx * ctrlW), std::round(cy + ny * ctrlH));
    };

    const ImU32 shellShadow = IM_COL32(0, 0, 0, 74);
    const ImU32 shellBody = IM_COL32(36, 42, 54, 255);
    const ImU32 shellInner = IM_COL32(46, 54, 68, 255);
    const ImU32 shellRim = IM_COL32(255, 255, 255, 38);
    const ImU32 screenFrame = IM_COL32(22, 26, 34, 255);
    const ImU32 screenGlass = IM_COL32(30, 38, 52, 255);
    const ImU32 capRestFill = IM_COL32(64, 72, 86, 255);
    const ImU32 capRestRim = IM_COL32(126, 138, 158, 155);
    const ImU32 capRestInk = IM_COL32(228, 236, 248, 238);

    auto resolveStyle = [&](bool isBound, bool isHeld, ImU32& fill, ImU32& rim, ImU32& ink,
                            bool& glow, ImU32& glowCol) {
        glow = isBound || isHeld;
        if (isHeld) {
            fill = liveCol;
            rim = IM_COL32(255, 255, 255, 240);
            ink = ContrastTextOn(liveCol);
            glowCol = liveCol;
        } else if (isBound) {
            const ImU32 col = capturingPulse ? liveCol : boundCol;
            fill = col;
            rim = IM_COL32(255, 255, 255, 232);
            ink = ContrastTextOn(col);
            glowCol = col;
        } else {
            fill = capRestFill;
            rim = capRestRim;
            ink = capRestInk;
            glowCol = 0U;
        }
    };

    auto buttonStyle = [&](NativeGamepadButton btn, ImU32& fill, ImU32& rim, ImU32& ink,
                           bool& glow, ImU32& glowCol) {
        const bool isBound = (btn != NativeGamepadButton::None && btn == boundHighlight);
        const uint32_t bit = static_cast<uint32_t>(btn);
        const bool isHeld = (bit < 64U) && ((liveButtonMask & (uint64_t{1} << bit)) != 0U);
        resolveStyle(isBound, isHeld, fill, rim, ink, glow, glowCol);
    };

    auto action3dsStyle = [&](NativeControlAction act, ImU32& fill, ImU32& rim, ImU32& ink,
                              bool& glow, ImU32& glowCol) {
        const bool isBound = selected3dsAction.has_value() && (*selected3dsAction == act);
        const uint32_t bit = static_cast<uint32_t>(act);
        const bool isHeld = (bit < 64U) && ((liveActionMask & (uint64_t{1} << bit)) != 0U);
        resolveStyle(isBound, isHeld, fill, rim, ink, glow, glowCol);
    };

    auto drawPill = [&](float nx, float ny, float nw, float nh, float radFrac,
                        ImU32 fill, ImU32 rim, ImU32 ink, bool glow, ImU32 glowCol,
                        const char* label, float lblScale = 0.62F) {
        const float halfW = nw * ctrlW * 0.5F;
        const float halfH = nh * ctrlH * 0.5F;
        const ImVec2 c = pt(nx, ny);
        const ImVec2 bMin(std::round(c.x - halfW), std::round(c.y - halfH));
        const ImVec2 bMax(std::round(c.x + halfW), std::round(c.y + halfH));
        const float rad = std::max(3.0F, (bMax.y - bMin.y) * radFrac);
        if (glow) {
            const float g = std::max(3.0F, ctrlW * 0.015F);
            list->AddRectFilled(ImVec2(bMin.x - g, bMin.y - g), ImVec2(bMax.x + g, bMax.y + g),
                                WithAlpha(glowCol, 88), rad + g);
            list->AddRect(ImVec2(bMin.x - g * 0.5F, bMin.y - g * 0.5F),
                          ImVec2(bMax.x + g * 0.5F, bMax.y + g * 0.5F),
                          WithAlpha(glowCol, 220), rad + g * 0.5F, 0, 1.4F);
        }
        list->AddRectFilled(bMin, bMax, fill, rad);
        list->AddRect(bMin, bMax, rim, rad, 0, glow ? 1.8F : 1.1F);
        if (label != nullptr && label[0] != '\0') {
            float lblSz = std::max(9.0F, std::round((bMax.y - bMin.y) * lblScale));
            const float maxW = std::max(12.0F, (bMax.x - bMin.x) - 6.0F);
            const float rawW = TextWidth(BodyFont(fonts, lblSz), lblSz, label);
            if (rawW > maxW && rawW > 0.0F) {
                lblSz = std::max(8.0F, lblSz * (maxW / rawW));
            }
            const float tw = TextWidth(BodyFont(fonts, lblSz), lblSz, label);
            DrawBodyText(list, fonts, lblSz,
                         ImVec2(std::round((bMin.x + bMax.x - tw) * 0.5F),
                                std::round(c.y - lblSz * 0.50F)),
                         ink, label);
        }
    };

    auto drawPillButton = [&](float nx, float ny, float nw, float nh, float radFrac,
                              NativeGamepadButton btn, const char* label) {
        ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
        bool glow = false;
        buttonStyle(btn, fill, rim, ink, glow, glowCol);
        drawPill(nx, ny, nw, nh, radFrac, fill, rim, ink, glow, glowCol, label);
    };

    auto drawCenterSymbolButton = [&](float nx, float ny, float rFrac,
                                      NativeGamepadButton btn, bool isPlus) {
        ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
        bool glow = false;
        buttonStyle(btn, fill, rim, ink, glow, glowCol);
        const ImVec2 c = pt(nx, ny);
        const float r = std::max(6.0F, ctrlW * rFrac);
        if (glow) {
            list->AddCircleFilled(c, r + std::max(3.0F, ctrlW * 0.015F), WithAlpha(glowCol, 92), 20);
        }
        list->AddCircleFilled(c, r, fill, 20);
        list->AddCircle(c, r, rim, 20, glow ? 1.8F : 1.1F);
        const float arm = r * 0.48F;
        const float thick = std::max(1.6F, r * 0.22F);
        list->AddRectFilled(ImVec2(c.x - arm, c.y - thick * 0.5F),
                            ImVec2(c.x + arm, c.y + thick * 0.5F), ink, thick * 0.35F);
        if (isPlus) {
            list->AddRectFilled(ImVec2(c.x - thick * 0.5F, c.y - arm),
                                ImVec2(c.x + thick * 0.5F, c.y + arm), ink, thick * 0.35F);
        }
    };

    auto drawStick = [&](float nx, float ny, float wellFrac,
                         NativeGamepadButton btn, const char* label) {
        ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
        bool glow = false;
        buttonStyle(btn, fill, rim, ink, glow, glowCol);
        const ImVec2 c = pt(nx, ny);
        const float wellR = std::max(10.0F, ctrlW * wellFrac);
        const float capR = wellR * 0.78F;
        list->AddCircleFilled(c, wellR, IM_COL32(24, 28, 36, 255), 28);
        list->AddCircle(c, wellR, IM_COL32(255, 255, 255, 26), 28, 1.0F);
        if (glow) {
            const float gR = wellR + std::max(3.0F, ctrlW * 0.014F);
            list->AddCircleFilled(c, gR, WithAlpha(glowCol, 88), 28);
            list->AddCircle(c, gR, WithAlpha(glowCol, 220), 28, 1.4F);
        }
        list->AddCircleFilled(c, capR, fill, 24);
        list->AddCircle(c, capR, rim, 24, glow ? 1.8F : 1.1F);
        const float lblSz = std::max(8.5F, std::round(capR * 0.84F));
        const float tw = TextWidth(BodyFont(fonts, lblSz), lblSz, label);
        DrawBodyText(list, fonts, lblSz,
                     ImVec2(std::round(c.x - tw * 0.5F), std::round(c.y - lblSz * 0.50F)),
                     ink, label);
    };

    auto drawFaceDiamond = [&](float nx, float ny, float distFrac, float btnRFrac, bool is3ds) {
        const ImVec2 fc = pt(nx, ny);
        const float dist = std::max(11.0F, ctrlW * distFrac);
        const float btnR = std::max(6.0F, ctrlW * btnRFrac);
        struct FaceSpec {
            NativeGamepadButton PadBtn;
            NativeControlAction Act3ds;
            const char* Label;
            float Dx;
            float Dy;
        };
        const std::array<FaceSpec, 4> faces{{
            {NativeGamepadButton::X, NativeControlAction::X, "X", 0.0F, -dist},
            {NativeGamepadButton::Y, NativeControlAction::Y, "Y", -dist, 0.0F},
            {NativeGamepadButton::A, NativeControlAction::A, "A", dist, 0.0F},
            {NativeGamepadButton::B, NativeControlAction::B, "B", 0.0F, dist},
        }};
        for (const auto& f : faces) {
            ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
            bool glow = false;
            if (is3ds) {
                action3dsStyle(f.Act3ds, fill, rim, ink, glow, glowCol);
            } else {
                buttonStyle(f.PadBtn, fill, rim, ink, glow, glowCol);
            }
            const ImVec2 c(std::round(fc.x + f.Dx), std::round(fc.y + f.Dy));
            if (glow) {
                const float gR = btnR + std::max(3.0F, ctrlW * 0.015F);
                list->AddCircleFilled(c, gR, WithAlpha(glowCol, 96), 24);
                list->AddCircle(c, gR, WithAlpha(glowCol, 225), 24, 1.4F);
            }
            list->AddCircleFilled(c, btnR, fill, 24);
            list->AddCircle(c, btnR, rim, 24, glow ? 1.8F : 1.1F);
            const float lblSz = std::max(9.0F, std::round(btnR * 1.18F));
            const float tw = TextWidth(BodyFont(fonts, lblSz), lblSz, f.Label);
            DrawBodyText(list, fonts, lblSz,
                         ImVec2(std::round(c.x - tw * 0.5F), std::round(c.y - lblSz * 0.50F)),
                         ink, f.Label);
        }
    };

    auto drawJoyConDpadButtons = [&](float nx, float ny, float distFrac, float btnRFrac) {
        const ImVec2 dc = pt(nx, ny);
        const float dist = std::max(11.0F, ctrlW * distFrac);
        const float btnR = std::max(6.0F, ctrlW * btnRFrac);
        struct DirSpec {
            NativeGamepadButton Btn;
            float Dx;
            float Dy;
            float DirX;
            float DirY;
        };
        const std::array<DirSpec, 4> dirs{{
            {NativeGamepadButton::DpadUp, 0.0F, -dist, 0.0F, -1.0F},
            {NativeGamepadButton::DpadDown, 0.0F, dist, 0.0F, 1.0F},
            {NativeGamepadButton::DpadLeft, -dist, 0.0F, -1.0F, 0.0F},
            {NativeGamepadButton::DpadRight, dist, 0.0F, 1.0F, 0.0F},
        }};
        for (const auto& d : dirs) {
            ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
            bool glow = false;
            buttonStyle(d.Btn, fill, rim, ink, glow, glowCol);
            const ImVec2 c(std::round(dc.x + d.Dx), std::round(dc.y + d.Dy));
            if (glow) {
                const float gR = btnR + std::max(3.0F, ctrlW * 0.014F);
                list->AddCircleFilled(c, gR, WithAlpha(glowCol, 96), 24);
                list->AddCircle(c, gR, WithAlpha(glowCol, 225), 24, 1.4F);
            }
            list->AddCircleFilled(c, btnR, fill, 24);
            list->AddCircle(c, btnR, rim, 24, glow ? 1.8F : 1.1F);
            const float ts = btnR * 0.45F;
            const ImVec2 tip(c.x + d.DirX * ts, c.y + d.DirY * ts);
            const ImVec2 baseC(c.x - d.DirX * ts * 0.72F, c.y - d.DirY * ts * 0.72F);
            const ImVec2 perp(-d.DirY * ts * 0.85F, d.DirX * ts * 0.85F);
            list->AddTriangleFilled(tip, ImVec2(baseC.x + perp.x, baseC.y + perp.y),
                                    ImVec2(baseC.x - perp.x, baseC.y - perp.y), ink);
        }
    };

    auto drawCrossDpad = [&](float nx, float ny, float armLenFrac, float armHalfTFrac, bool is3ds) {
        const ImVec2 dc = pt(nx, ny);
        const float armLen = std::max(10.0F, ctrlW * armLenFrac);
        const float armHalfT = std::max(4.5F, ctrlW * armHalfTFrac);
        const float armRad = std::max(2.0F, armHalfT * 0.35F);
        list->AddRectFilled(ImVec2(dc.x - armLen - 2.0F, dc.y - armHalfT - 2.0F),
                            ImVec2(dc.x + armLen + 2.0F, dc.y + armHalfT + 2.0F),
                            IM_COL32(24, 28, 36, 255), armRad + 1.5F);
        list->AddRectFilled(ImVec2(dc.x - armHalfT - 2.0F, dc.y - armLen - 2.0F),
                            ImVec2(dc.x + armHalfT + 2.0F, dc.y + armLen + 2.0F),
                            IM_COL32(24, 28, 36, 255), armRad + 1.5F);
        list->AddRectFilled(ImVec2(dc.x - armHalfT, dc.y - armHalfT),
                            ImVec2(dc.x + armHalfT, dc.y + armHalfT), capRestFill, 1.0F);
        struct DpadArm {
            NativeGamepadButton PadBtn;
            NativeControlAction Act3ds;
            ImVec2 Min;
            ImVec2 Max;
            ImVec2 TriA;
            ImVec2 TriB;
            ImVec2 TriC;
        };
        const float triS = armHalfT * 0.48F;
        const float triOff = armHalfT + (armLen - armHalfT) * 0.52F;
        const std::array<DpadArm, 4> arms{{
            {NativeGamepadButton::DpadUp, NativeControlAction::DpadUp,
             ImVec2(dc.x - armHalfT, dc.y - armLen), ImVec2(dc.x + armHalfT, dc.y - armHalfT * 0.5F),
             ImVec2(dc.x, dc.y - triOff - triS * 0.65F),
             ImVec2(dc.x - triS, dc.y - triOff + triS * 0.55F),
             ImVec2(dc.x + triS, dc.y - triOff + triS * 0.55F)},
            {NativeGamepadButton::DpadDown, NativeControlAction::DpadDown,
             ImVec2(dc.x - armHalfT, dc.y + armHalfT * 0.5F), ImVec2(dc.x + armHalfT, dc.y + armLen),
             ImVec2(dc.x, dc.y + triOff + triS * 0.65F),
             ImVec2(dc.x - triS, dc.y + triOff - triS * 0.55F),
             ImVec2(dc.x + triS, dc.y + triOff - triS * 0.55F)},
            {NativeGamepadButton::DpadLeft, NativeControlAction::DpadLeft,
             ImVec2(dc.x - armLen, dc.y - armHalfT), ImVec2(dc.x - armHalfT * 0.5F, dc.y + armHalfT),
             ImVec2(dc.x - triOff - triS * 0.65F, dc.y),
             ImVec2(dc.x - triOff + triS * 0.55F, dc.y - triS),
             ImVec2(dc.x - triOff + triS * 0.55F, dc.y + triS)},
            {NativeGamepadButton::DpadRight, NativeControlAction::DpadRight,
             ImVec2(dc.x + armHalfT * 0.5F, dc.y - armHalfT), ImVec2(dc.x + armLen, dc.y + armHalfT),
             ImVec2(dc.x + triOff + triS * 0.65F, dc.y),
             ImVec2(dc.x + triOff - triS * 0.55F, dc.y - triS),
             ImVec2(dc.x + triOff - triS * 0.55F, dc.y + triS)},
        }};
        for (const auto& arm : arms) {
            ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
            bool glow = false;
            if (is3ds) {
                action3dsStyle(arm.Act3ds, fill, rim, ink, glow, glowCol);
            } else {
                buttonStyle(arm.PadBtn, fill, rim, ink, glow, glowCol);
            }
            if (glow) {
                const float g = std::max(2.5F, ctrlW * 0.012F);
                list->AddRectFilled(ImVec2(arm.Min.x - g, arm.Min.y - g),
                                    ImVec2(arm.Max.x + g, arm.Max.y + g),
                                    WithAlpha(glowCol, 96), armRad + g);
            }
            list->AddRectFilled(arm.Min, arm.Max, fill, armRad);
            list->AddRect(arm.Min, arm.Max, rim, armRad, 0, glow ? 1.6F : 0.9F);
            list->AddTriangleFilled(arm.TriA, arm.TriB, arm.TriC, ink);
        }
    };

    const ImVec2 sh(2.0F, 5.0F);

    if (style == ControllerDiagramStyle::SwitchHandheld) {
        // Nintendo Switch Handheld: console screen + left/right attached Joy-Con rails.
        drawPillButton(-0.40F, -0.45F, 0.145F, 0.125F, 0.36F, NativeGamepadButton::LeftTrigger, "ZL");
        drawPillButton(0.40F, -0.45F, 0.145F, 0.125F, 0.36F, NativeGamepadButton::RightTrigger, "ZR");
        drawPillButton(-0.40F, -0.34F, 0.175F, 0.110F, 0.45F, NativeGamepadButton::LeftShoulder, "L");
        drawPillButton(0.40F, -0.34F, 0.175F, 0.110F, 0.45F, NativeGamepadButton::RightShoulder, "R");

        const float jcRad = std::round(ctrlH * 0.24F);
        const ImVec2 lJcMin = pt(-0.49F, -0.28F);
        const ImVec2 lJcMax = pt(-0.305F, 0.42F);
        const ImVec2 rJcMin = pt(0.305F, -0.28F);
        const ImVec2 rJcMax = pt(0.49F, 0.42F);
        const ImVec2 midMin = pt(-0.31F, -0.28F);
        const ImVec2 midMax = pt(0.31F, 0.42F);

        // Shadow.
        list->AddRectFilled(ImVec2(lJcMin.x + sh.x, lJcMin.y + sh.y),
                            ImVec2(rJcMax.x + sh.x, rJcMax.y + sh.y), shellShadow, jcRad);
        // Attached Left Joy-Con (subtle cool blue rail accent).
        list->AddRectFilled(lJcMin, lJcMax, IM_COL32(34, 48, 66, 255), jcRad, ImDrawFlags_RoundCornersLeft);
        list->AddRect(lJcMin, lJcMax, IM_COL32(84, 178, 240, 150), jcRad, ImDrawFlags_RoundCornersLeft, 1.4F);
        // Attached Right Joy-Con (subtle warm red rail accent).
        list->AddRectFilled(rJcMin, rJcMax, IM_COL32(62, 36, 44, 255), jcRad, ImDrawFlags_RoundCornersRight);
        list->AddRect(rJcMin, rJcMax, IM_COL32(236, 98, 102, 150), jcRad, ImDrawFlags_RoundCornersRight, 1.4F);
        // Center Switch Console Body + Glossy Screen Bezel.
        list->AddRectFilled(midMin, midMax, shellBody, 2.0F);
        list->AddRect(midMin, midMax, shellRim, 2.0F, 0, 1.1F);
        const ImVec2 scrMin = pt(-0.275F, -0.21F);
        const ImVec2 scrMax = pt(0.275F, 0.35F);
        list->AddRectFilled(scrMin, scrMax, screenFrame, 4.0F);
        const ImVec2 dispMin = pt(-0.250F, -0.17F);
        const ImVec2 dispMax = pt(0.250F, 0.31F);
        list->AddRectFilled(dispMin, dispMax, screenGlass, 2.0F);
        const ImVec2 sheen[4] = {
            dispMin, ImVec2(dispMin.x + (dispMax.x - dispMin.x) * 0.48F, dispMin.y),
            ImVec2(dispMin.x + (dispMax.x - dispMin.x) * 0.22F, dispMax.y), ImVec2(dispMin.x, dispMax.y),
        };
        list->AddConvexPolyFilled(sheen, 4, IM_COL32(255, 255, 255, 10));
        // Metallic rail seam lines.
        list->AddLine(ImVec2(midMin.x, midMin.y), ImVec2(midMin.x, midMax.y), IM_COL32(14, 16, 22, 235), 2.0F);
        list->AddLine(ImVec2(midMax.x, midMin.y), ImVec2(midMax.x, midMax.y), IM_COL32(14, 16, 22, 235), 2.0F);

        drawCenterSymbolButton(-0.345F, -0.20F, 0.025F, NativeGamepadButton::Back, false);
        drawCenterSymbolButton(0.345F, -0.20F, 0.025F, NativeGamepadButton::Start, true);
        drawStick(-0.402F, -0.05F, 0.052F, NativeGamepadButton::LeftStick, "L3");
        drawJoyConDpadButtons(-0.402F, 0.21F, 0.044F, 0.022F);
        drawFaceDiamond(0.402F, -0.05F, 0.044F, 0.022F, false);
        drawStick(0.402F, 0.21F, 0.052F, NativeGamepadButton::RightStick, "R3");
        return;
    }

    if (style == ControllerDiagramStyle::SwitchJoyCon) {
        // Paired Detached Dual Joy-Con L + R silhouettes with inner SL/SR rail strips.
        drawPillButton(-0.26F, -0.45F, 0.21F, 0.115F, 0.36F, NativeGamepadButton::LeftTrigger, "ZL");
        drawPillButton(0.26F, -0.45F, 0.21F, 0.115F, 0.36F, NativeGamepadButton::RightTrigger, "ZR");
        drawPillButton(-0.26F, -0.32F, 0.27F, 0.105F, 0.45F, NativeGamepadButton::LeftShoulder, "L");
        drawPillButton(0.26F, -0.32F, 0.27F, 0.105F, 0.45F, NativeGamepadButton::RightShoulder, "R");

        const float outerRad = std::round(ctrlW * 0.12F);
        const ImVec2 lMin = pt(-0.41F, -0.26F);
        const ImVec2 lMax = pt(-0.095F, 0.45F);
        const ImVec2 rMin = pt(0.095F, -0.26F);
        const ImVec2 rMax = pt(0.41F, 0.45F);

        list->AddRectFilled(ImVec2(lMin.x + sh.x, lMin.y + sh.y), ImVec2(lMax.x + sh.x, lMax.y + sh.y),
                            shellShadow, outerRad, ImDrawFlags_RoundCornersLeft);
        list->AddRectFilled(ImVec2(rMin.x + sh.x, rMin.y + sh.y), ImVec2(rMax.x + sh.x, rMax.y + sh.y),
                            shellShadow, outerRad, ImDrawFlags_RoundCornersRight);

        // Left Joy-Con body + inner rail bar.
        list->AddRectFilled(lMin, lMax, IM_COL32(34, 48, 66, 255), outerRad, ImDrawFlags_RoundCornersLeft);
        list->AddRect(lMin, lMax, IM_COL32(84, 178, 240, 165), outerRad, ImDrawFlags_RoundCornersLeft, 1.5F);
        const float railW = std::max(4.0F, std::round(ctrlW * 0.018F));
        list->AddRectFilled(ImVec2(lMax.x - railW, lMin.y + 4.0F), ImVec2(lMax.x, lMax.y - 4.0F),
                            IM_COL32(20, 24, 32, 245), 1.5F);

        // Right Joy-Con body + inner rail bar.
        list->AddRectFilled(rMin, rMax, IM_COL32(62, 36, 44, 255), outerRad, ImDrawFlags_RoundCornersRight);
        list->AddRect(rMin, rMax, IM_COL32(236, 98, 102, 165), outerRad, ImDrawFlags_RoundCornersRight, 1.5F);
        list->AddRectFilled(ImVec2(rMin.x, rMin.y + 4.0F), ImVec2(rMin.x + railW, rMax.y - 4.0F),
                            IM_COL32(20, 24, 32, 245), 1.5F);

        drawCenterSymbolButton(-0.155F, -0.17F, 0.032F, NativeGamepadButton::Back, false);
        drawCenterSymbolButton(0.155F, -0.17F, 0.032F, NativeGamepadButton::Start, true);
        drawStick(-0.265F, -0.02F, 0.078F, NativeGamepadButton::LeftStick, "L3");
        drawJoyConDpadButtons(-0.265F, 0.25F, 0.068F, 0.034F);
        drawFaceDiamond(0.265F, -0.02F, 0.068F, 0.034F, false);
        drawStick(0.265F, 0.25F, 0.078F, NativeGamepadButton::RightStick, "R3");
        return;
    }

    if (style == ControllerDiagramStyle::Nintendo3ds) {
        // Nintendo 3DS / New 3DS face layout: L / ZL / ZR / R shoulders,
        // clamshell hinge, Circle Pad, + D-Pad, lower touch screen, ABXY, Start / Select.
        auto draw3dsPill = [&](float nx, float ny, float nw, float nh, float radFrac,
                               NativeControlAction act, const char* label, float lblScale = 0.62F) {
            ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
            bool glow = false;
            action3dsStyle(act, fill, rim, ink, glow, glowCol);
            drawPill(nx, ny, nw, nh, radFrac, fill, rim, ink, glow, glowCol, label, lblScale);
        };

        // Top shoulders: L, ZL, ZR, R.
        draw3dsPill(-0.37F, -0.37F, 0.20F, 0.12F, 0.45F, NativeControlAction::L, "L");
        draw3dsPill(-0.16F, -0.37F, 0.16F, 0.11F, 0.40F, NativeControlAction::Zl, "ZL");
        draw3dsPill(0.16F, -0.37F, 0.16F, 0.11F, 0.40F, NativeControlAction::Zr, "ZR");
        draw3dsPill(0.37F, -0.37F, 0.20F, 0.12F, 0.45F, NativeControlAction::R, "R");

        // Clamshell lower deck body + hinge barrel.
        const ImVec2 bodyMin = pt(-0.485F, -0.27F);
        const ImVec2 bodyMax = pt(0.485F, 0.42F);
        const float bodyRad = std::round(ctrlW * 0.065F);
        list->AddRectFilled(ImVec2(bodyMin.x + sh.x, bodyMin.y + sh.y),
                            ImVec2(bodyMax.x + sh.x, bodyMax.y + sh.y), shellShadow, bodyRad);
        list->AddRectFilled(bodyMin, bodyMax, shellBody, bodyRad);
        list->AddRectFilled(ImVec2(bodyMin.x + 3.0F, bodyMin.y + 3.0F),
                            ImVec2(bodyMax.x - 3.0F, bodyMax.y - 3.0F), shellInner, std::max(2.0F, bodyRad - 2.0F));
        list->AddRect(bodyMin, bodyMax, shellRim, bodyRad, 0, 1.3F);

        // Top clamshell hinge strip.
        const ImVec2 hMin = pt(-0.44F, -0.29F);
        const ImVec2 hMax = pt(0.44F, -0.22F);
        list->AddRectFilled(hMin, hMax, IM_COL32(28, 34, 44, 255), (hMax.y - hMin.y) * 0.45F);
        list->AddRect(hMin, hMax, IM_COL32(255, 255, 255, 32), (hMax.y - hMin.y) * 0.45F, 0, 1.0F);

        // Center 4:3 lower touch screen.
        const ImVec2 tsFrameMin = pt(-0.205F, -0.18F);
        const ImVec2 tsFrameMax = pt(0.205F, 0.23F);
        list->AddRectFilled(tsFrameMin, tsFrameMax, screenFrame, 4.0F);
        list->AddRect(tsFrameMin, tsFrameMax, IM_COL32(255, 255, 255, 28), 4.0F, 0, 1.0F);
        const ImVec2 tsMin = pt(-0.185F, -0.15F);
        const ImVec2 tsMax = pt(0.185F, 0.20F);
        list->AddRectFilled(tsMin, tsMax, screenGlass, 2.0F);
        const ImVec2 tsSheen[4] = {
            tsMin, ImVec2(tsMin.x + (tsMax.x - tsMin.x) * 0.45F, tsMin.y),
            ImVec2(tsMin.x + (tsMax.x - tsMin.x) * 0.18F, tsMax.y), ImVec2(tsMin.x, tsMax.y),
        };
        list->AddConvexPolyFilled(tsSheen, 4, IM_COL32(255, 255, 255, 11));

        // Left: Circle Pad (smooth light disc) + classic cross D-Pad.
        {
            const ImVec2 cpc = pt(-0.345F, -0.06F);
            const float wellR = std::max(11.0F, ctrlW * 0.078F);
            const float padR = wellR * 0.80F;
            list->AddCircleFilled(cpc, wellR, IM_COL32(24, 28, 36, 255), 28);
            list->AddCircle(cpc, wellR, IM_COL32(255, 255, 255, 26), 28, 1.0F);
            list->AddCircleFilled(cpc, padR, IM_COL32(118, 128, 144, 255), 28);
            list->AddCircle(cpc, padR, IM_COL32(190, 200, 214, 185), 28, 1.1F);
            list->AddCircle(cpc, padR * 0.68F, IM_COL32(255, 255, 255, 34), 24, 1.0F);
        }
        drawCrossDpad(-0.345F, 0.205F, 0.078F, 0.026F, true);

        // Right: tiny C-Stick nub + ABXY diamond.
        {
            const ImVec2 nub = pt(0.262F, -0.135F);
            const float nubR = std::max(4.0F, ctrlW * 0.022F);
            list->AddCircleFilled(nub, nubR + 1.5F, IM_COL32(24, 28, 36, 255), 16);
            list->AddCircleFilled(nub, nubR, IM_COL32(114, 124, 140, 255), 16);
        }
        drawFaceDiamond(0.355F, 0.045F, 0.072F, 0.036F, true);

        // Bottom-center SELECT and START pill buttons under the touchscreen.
        draw3dsPill(-0.105F, 0.325F, 0.175F, 0.105F, 0.45F, NativeControlAction::Select, "SELECT", 0.54F);
        draw3dsPill(0.105F, 0.325F, 0.175F, 0.105F, 0.45F, NativeControlAction::Start, "START", 0.54F);

        // Tiny classic 3DS power LED indicator in bottom-right corner.
        list->AddCircleFilled(pt(0.425F, 0.335F), std::max(2.0F, ctrlW * 0.010F),
                              IM_COL32(72, 224, 146, 220), 12);
        return;
    }

    // Default: Authentic Nintendo Switch Pro Controller silhouette rendered
    // with smooth cubic Bezier curves, curved wraparound L/R bumpers, subtle
    // ZL/ZR shoulder triggers, smoked translucent centre chassis, matte dark
    // ergonomic grips, asymmetrical recessed sticks, Nintendo cross D-Pad,
    // ABXY diamond, - / + / Capture / Home buttons, and 4 player LEDs.
    auto appendCubic = [](std::vector<ImVec2>& out, ImVec2 p0, ImVec2 p1, ImVec2 p2, ImVec2 p3, int steps) {
        for (int i = 1; i <= steps; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(steps);
            const float u = 1.0F - t;
            out.emplace_back(
                u * u * u * p0.x + 3.0F * u * u * t * p1.x + 3.0F * u * t * t * p2.x + t * t * t * p3.x,
                u * u * u * p0.y + 3.0F * u * u * t * p1.y + 3.0F * u * t * t * p2.y + t * t * t * p3.y);
        }
    };
    auto fillStarFan = [&](const std::vector<ImVec2>& poly, ImVec2 hub, ImU32 col, ImVec2 offset = ImVec2(0.0F, 0.0F)) {
        const size_t n = poly.size();
        if (n < 3U) return;
        // Disable per-triangle AA fill fringe so adjacent fan triangles never show radial seams;
        // the caller strokes the outer perimeter with anti-aliased AddPolyline instead.
        const ImDrawListFlags savedFlags = list->Flags;
        list->Flags &= ~ImDrawListFlags_AntiAliasedFill;
        const ImVec2 h(hub.x + offset.x, hub.y + offset.y);
        for (size_t i = 0U; i < n; ++i) {
            const ImVec2& a = poly[i];
            const ImVec2& b = poly[(i + 1U) % n];
            list->AddTriangleFilled(h, ImVec2(a.x + offset.x, a.y + offset.y),
                                    ImVec2(b.x + offset.x, b.y + offset.y), col);
        }
        list->Flags = savedFlags;
    };
    auto fillQuadStrip = [&](const std::vector<ImVec2>& outerArc, const std::vector<ImVec2>& innerArc,
                             ImU32 fill, ImU32 rim, bool glow, ImU32 glowCol) {
        const size_t n = std::min(outerArc.size(), innerArc.size());
        if (n < 2U) return;
        std::vector<ImVec2> closed;
        closed.reserve(n * 2U);
        for (size_t i = 0U; i < n; ++i) closed.push_back(outerArc[i]);
        for (size_t i = n; i-- > 0U;) closed.push_back(innerArc[i]);
        if (glow) {
            list->AddPolyline(closed.data(), static_cast<int>(closed.size()),
                              WithAlpha(glowCol, 145), ImDrawFlags_Closed, std::max(5.0F, ctrlW * 0.020F));
        }
        const ImDrawListFlags savedFlags = list->Flags;
        list->Flags &= ~ImDrawListFlags_AntiAliasedFill;
        for (size_t i = 0U; i + 1U < n; ++i) {
            list->AddQuadFilled(outerArc[i], outerArc[i + 1U], innerArc[i + 1U], innerArc[i], fill);
        }
        list->Flags = savedFlags;
        list->AddPolyline(closed.data(), static_cast<int>(closed.size()),
                          fill, ImDrawFlags_Closed, 1.4F);
        list->AddPolyline(closed.data(), static_cast<int>(closed.size()),
                          rim, ImDrawFlags_Closed, glow ? 2.0F : 1.25F);
    };

    // Smooth curved ZL / ZR rear triggers + curved wraparound L / R bumpers (quad-strip filled, zero seams).
    auto drawCurvedShoulder = [&](float side, bool isTrigger, NativeGamepadButton btn, const char* label) {
        ImU32 fill = 0U, rim = 0U, ink = 0U, glowCol = 0U;
        bool glow = false;
        buttonStyle(btn, fill, rim, ink, glow, glowCol);
        std::vector<ImVec2> outerArc;
        std::vector<ImVec2> innerArc;
        if (isTrigger) {
            const ImVec2 o0 = pt(side * 0.188F, -0.436F);
            const ImVec2 o3 = pt(side * 0.382F, -0.406F);
            outerArc.push_back(o0);
            appendCubic(outerArc, o0, pt(side * 0.246F, -0.466F), pt(side * 0.336F, -0.458F), o3, 12);
            const ImVec2 i0 = pt(side * 0.184F, -0.382F);
            const ImVec2 i3 = pt(side * 0.376F, -0.358F);
            innerArc.push_back(i0);
            appendCubic(innerArc, i0, pt(side * 0.252F, -0.398F), pt(side * 0.330F, -0.392F), i3, 12);
        } else {
            const ImVec2 o0 = pt(side * 0.170F, -0.368F);
            const ImVec2 o3 = pt(side * 0.435F, -0.268F);
            outerArc.push_back(o0);
            appendCubic(outerArc, o0, pt(side * 0.268F, -0.386F), pt(side * 0.378F, -0.360F), o3, 12);
            const ImVec2 i0 = pt(side * 0.172F, -0.295F);
            const ImVec2 i3 = pt(side * 0.402F, -0.220F);
            innerArc.push_back(i0);
            appendCubic(innerArc, i0, pt(side * 0.265F, -0.308F), pt(side * 0.355F, -0.284F), i3, 12);
        }
        fillQuadStrip(outerArc, innerArc, fill, rim, glow, glowCol);
        const float lblSz = std::max(9.0F, std::round(ctrlW * 0.042F));
        const float tw = TextWidth(BodyFont(fonts, lblSz), lblSz, label);
        const ImVec2 lc = isTrigger ? pt(side * 0.285F, -0.418F) : pt(side * 0.300F, -0.332F);
        DrawBodyText(list, fonts, lblSz,
                     ImVec2(std::round(lc.x - tw * 0.5F), std::round(lc.y - lblSz * 0.50F)),
                     ink, label);
    };
    drawCurvedShoulder(-1.0F, true, NativeGamepadButton::LeftTrigger, "ZL");
    drawCurvedShoulder(1.0F, true, NativeGamepadButton::RightTrigger, "ZR");
    drawCurvedShoulder(-1.0F, false, NativeGamepadButton::LeftShoulder, "L");
    drawCurvedShoulder(1.0F, false, NativeGamepadButton::RightShoulder, "R");

    // Smooth single-contour Switch Pro Controller silhouette pieces (strictly star-shaped).
    std::vector<ImVec2> centerHull;
    {
        const ImVec2 tL = pt(-0.310F, -0.298F);
        const ImVec2 tR = pt(0.310F, -0.298F);
        const ImVec2 sR = pt(0.455F, -0.145F);
        const ImVec2 bR = pt(0.285F, 0.190F);
        const ImVec2 bL = pt(-0.285F, 0.190F);
        const ImVec2 sL = pt(-0.455F, -0.145F);
        centerHull.push_back(tL);
        appendCubic(centerHull, tL, pt(-0.12F, -0.312F), pt(0.12F, -0.312F), tR, 10);
        appendCubic(centerHull, tR, pt(0.405F, -0.290F), pt(0.455F, -0.225F), sR, 8);
        appendCubic(centerHull, sR, pt(0.460F, 0.02F), pt(0.390F, 0.165F), bR, 8);
        appendCubic(centerHull, bR, pt(0.12F, 0.198F), pt(-0.12F, 0.198F), bL, 10);
        appendCubic(centerHull, bL, pt(-0.390F, 0.165F), pt(-0.460F, 0.02F), sL, 8);
        appendCubic(centerHull, sL, pt(-0.455F, -0.225F), pt(-0.405F, -0.290F), tL, 8);
    }
    auto makeGripContour = [&](float side, bool innerMatte) {
        std::vector<ImVec2> g;
        const float inset = innerMatte ? 0.010F : 0.0F;
        const ImVec2 topOut = pt(side * (0.455F - inset), innerMatte ? 0.032F : -0.155F);
        const ImVec2 midOut = pt(side * (0.492F - inset), 0.255F);
        const ImVec2 tipOut = pt(side * (0.448F - inset), 0.432F);
        const ImVec2 tipMid = pt(side * (0.372F), 0.452F - inset);
        const ImVec2 tipIn = pt(side * (0.305F + inset), 0.405F);
        const ImVec2 innerTop = pt(side * (0.248F + inset), innerMatte ? 0.152F : 0.150F);
        g.push_back(topOut);
        appendCubic(g, topOut, pt(side * (0.488F - inset), 0.020F),
                    pt(side * (0.498F - inset), 0.155F), midOut, 10);
        appendCubic(g, midOut, pt(side * (0.490F - inset), 0.348F),
                    pt(side * (0.478F - inset), 0.408F), tipOut, 8);
        appendCubic(g, tipOut, pt(side * (0.422F - inset), 0.456F - inset),
                    pt(side * 0.395F, 0.456F - inset), tipMid, 6);
        appendCubic(g, tipMid, pt(side * 0.340F, 0.452F - inset),
                    pt(side * (0.318F + inset), 0.435F - inset), tipIn, 6);
        appendCubic(g, tipIn, pt(side * (0.285F + inset), 0.345F),
                    pt(side * (0.268F + inset), 0.235F), innerTop, 8);
        if (innerMatte) {
            appendCubic(g, innerTop, pt(side * 0.315F, 0.118F), pt(side * 0.385F, 0.075F), topOut, 8);
        } else {
            g.push_back(pt(side * 0.280F, -0.110F));
        }
        return g;
    };
    const auto leftGrip = makeGripContour(-1.0F, false);
    const auto rightGrip = makeGripContour(1.0F, false);
    const auto leftMatte = makeGripContour(-1.0F, true);
    const auto rightMatte = makeGripContour(1.0F, true);

    // Unified outer perimeter polyline (clean closed silhouette rim, zero seams).
    std::vector<ImVec2> outerRim;
    {
        const ImVec2 tL = pt(-0.310F, -0.298F);
        const ImVec2 tR = pt(0.310F, -0.298F);
        const ImVec2 sR = pt(0.455F, -0.155F);
        const ImVec2 mR = pt(0.492F, 0.255F);
        const ImVec2 oR = pt(0.448F, 0.432F);
        const ImVec2 cR = pt(0.372F, 0.452F);
        const ImVec2 iR = pt(0.305F, 0.405F);
        const ImVec2 bR = pt(0.245F, 0.185F);
        const ImVec2 bL = pt(-0.245F, 0.185F);
        const ImVec2 iL = pt(-0.305F, 0.405F);
        const ImVec2 cL = pt(-0.372F, 0.452F);
        const ImVec2 oL = pt(-0.448F, 0.432F);
        const ImVec2 mL = pt(-0.492F, 0.255F);
        const ImVec2 sL = pt(-0.455F, -0.155F);
        outerRim.push_back(tL);
        appendCubic(outerRim, tL, pt(-0.12F, -0.312F), pt(0.12F, -0.312F), tR, 10);
        appendCubic(outerRim, tR, pt(0.405F, -0.290F), pt(0.455F, -0.228F), sR, 8);
        appendCubic(outerRim, sR, pt(0.488F, 0.020F), pt(0.498F, 0.155F), mR, 10);
        appendCubic(outerRim, mR, pt(0.490F, 0.348F), pt(0.478F, 0.408F), oR, 8);
        appendCubic(outerRim, oR, pt(0.422F, 0.456F), pt(0.395F, 0.456F), cR, 6);
        appendCubic(outerRim, cR, pt(0.340F, 0.452F), pt(0.318F, 0.435F), iR, 6);
        appendCubic(outerRim, iR, pt(0.285F, 0.338F), pt(0.272F, 0.215F), bR, 8);
        appendCubic(outerRim, bR, pt(0.115F, 0.194F), pt(-0.115F, 0.194F), bL, 10);
        appendCubic(outerRim, bL, pt(-0.272F, 0.215F), pt(-0.285F, 0.338F), iL, 8);
        appendCubic(outerRim, iL, pt(-0.318F, 0.435F), pt(-0.340F, 0.452F), cL, 6);
        appendCubic(outerRim, cL, pt(-0.395F, 0.456F), pt(-0.422F, 0.456F), oL, 6);
        appendCubic(outerRim, oL, pt(-0.478F, 0.408F), pt(-0.490F, 0.348F), mL, 8);
        appendCubic(outerRim, mL, pt(-0.498F, 0.155F), pt(-0.488F, 0.020F), sL, 10);
        appendCubic(outerRim, sL, pt(-0.455F, -0.228F), pt(-0.405F, -0.290F), tL, 8);
    }

    const ImU32 proShell = IM_COL32(52, 56, 66, 255);
    const ImU32 proCenter = IM_COL32(60, 65, 76, 255);
    const ImU32 proGripMatte = IM_COL32(36, 40, 48, 255);
    const ImU32 proSeam = IM_COL32(255, 255, 255, 28);
    const ImU32 proOuterEdge = IM_COL32(130, 138, 154, 155);

    // Soft uniform drop shadow behind the Switch Pro Controller silhouette (no internal overlap blotches).
    {
        std::vector<ImVec2> shRim1;
        std::vector<ImVec2> shRim2;
        shRim1.reserve(outerRim.size());
        shRim2.reserve(outerRim.size());
        for (const auto& p : outerRim) {
            shRim1.emplace_back(p.x, p.y + 5.0F);
            shRim2.emplace_back(p.x, p.y + 2.5F);
        }
        list->AddPolyline(shRim1.data(), static_cast<int>(shRim1.size()),
                          IM_COL32(0, 0, 0, 28), ImDrawFlags_Closed, 8.0F);
        list->AddPolyline(shRim2.data(), static_cast<int>(shRim2.size()),
                          IM_COL32(0, 0, 0, 42), ImDrawFlags_Closed, 4.0F);
    }

    // Main translucent charcoal Pro Controller shell + smooth anti-aliased fill rim.
    fillStarFan(leftGrip, pt(-0.375F, 0.175F), proShell);
    fillStarFan(rightGrip, pt(0.375F, 0.175F), proShell);
    fillStarFan(centerHull, pt(0.0F, -0.055F), proShell);

    // Subtle matte lower grip shells (signature two-tone Switch Pro Controller grips).
    fillStarFan(leftMatte, pt(-0.382F, 0.275F), proGripMatte);
    fillStarFan(rightMatte, pt(0.382F, 0.275F), proGripMatte);
    list->AddPolyline(leftMatte.data(), static_cast<int>(leftMatte.size()), proGripMatte, ImDrawFlags_Closed, 1.2F);
    list->AddPolyline(rightMatte.data(), static_cast<int>(rightMatte.size()), proGripMatte, ImDrawFlags_Closed, 1.2F);
    // Curved grip seam lines matching the real Switch Pro Controller handle joint.
    {
        std::vector<ImVec2> lSeam{pt(-0.450F, 0.032F)};
        appendCubic(lSeam, pt(-0.450F, 0.032F), pt(-0.385F, 0.075F), pt(-0.315F, 0.118F), pt(-0.258F, 0.152F), 8);
        list->AddPolyline(lSeam.data(), static_cast<int>(lSeam.size()), proSeam, 0, 1.25F);
        std::vector<ImVec2> rSeam{pt(0.450F, 0.032F)};
        appendCubic(rSeam, pt(0.450F, 0.032F), pt(0.385F, 0.075F), pt(0.315F, 0.118F), pt(0.258F, 0.152F), 8);
        list->AddPolyline(rSeam.data(), static_cast<int>(rSeam.size()), proSeam, 0, 1.25F);
    }

    // Smoked translucent central face plate accent + crisp unified anti-aliased silhouette bevel.
    {
        std::vector<ImVec2> inlay;
        const ImVec2 a = pt(-0.205F, -0.255F), b = pt(0.205F, -0.255F);
        const ImVec2 c = pt(0.228F, 0.145F), d = pt(-0.228F, 0.145F);
        inlay.push_back(a);
        appendCubic(inlay, a, pt(0.0F, -0.266F), pt(0.0F, -0.266F), b, 6);
        inlay.push_back(c);
        appendCubic(inlay, c, pt(0.0F, 0.154F), pt(0.0F, 0.154F), d, 6);
        fillStarFan(inlay, pt(0.0F, -0.055F), proCenter);
        list->AddPolyline(inlay.data(), static_cast<int>(inlay.size()), proCenter, ImDrawFlags_Closed, 1.2F);
    }
    list->AddPolyline(outerRim.data(), static_cast<int>(outerRim.size()),
                      proShell, ImDrawFlags_Closed, 2.2F);
    list->AddPolyline(outerRim.data(), static_cast<int>(outerRim.size()),
                      proOuterEdge, ImDrawFlags_Closed, 1.5F);

    // Capture (rounded square) & Home (ringed circle) below - and +, plus 4 player LEDs.
    {
        const ImVec2 capMin = pt(-0.084F, -0.052F);
        const ImVec2 capMax = pt(-0.042F, 0.000F);
        list->AddRectFilled(capMin, capMax, IM_COL32(42, 46, 56, 240), 2.5F);
        list->AddRect(capMin, capMax, IM_COL32(110, 118, 134, 150), 2.5F, 0, 1.0F);
        list->AddCircleFilled(ImVec2((capMin.x + capMax.x) * 0.5F, (capMin.y + capMax.y) * 0.5F),
                              std::max(2.0F, (capMax.x - capMin.x) * 0.24F), IM_COL32(26, 28, 34, 240), 12);
        const ImVec2 homeC = pt(0.063F, -0.027F);
        const float homeR = std::max(4.5F, ctrlW * 0.025F);
        list->AddCircleFilled(homeC, homeR, IM_COL32(42, 46, 56, 240), 18);
        list->AddCircle(homeC, homeR, IM_COL32(142, 152, 170, 185), 18, 1.3F);
    }
    const float ledR = std::max(1.6F, ctrlW * 0.0075F);
    const float ledGap = ctrlW * 0.028F;
    const float ledY = pt(0.0F, 0.145F).y;
    for (int i = 0; i < 4; ++i) {
        const float lx = cx + (static_cast<float>(i) - 1.5F) * ledGap;
        list->AddCircleFilled(ImVec2(std::round(lx), ledY), ledR,
                              i == 0 ? IM_COL32(96, 236, 138, 240) : IM_COL32(96, 108, 126, 130), 10);
    }

    drawCenterSymbolButton(-0.108F, -0.150F, 0.032F, NativeGamepadButton::Back, false);
    drawCenterSymbolButton(0.108F, -0.150F, 0.032F, NativeGamepadButton::Start, true);
    drawStick(-0.292F, -0.102F, 0.074F, NativeGamepadButton::LeftStick, "L3");
    drawCrossDpad(-0.168F, 0.068F, 0.072F, 0.024F, false);
    drawFaceDiamond(0.292F, -0.102F, 0.068F, 0.034F, false);
    drawStick(0.168F, 0.068F, 0.072F, NativeGamepadButton::RightStick, "R3");
}

} // namespace Sm3dlNativeGame::SettingsMenuRuntime
