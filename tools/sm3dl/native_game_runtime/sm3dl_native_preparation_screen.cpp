#include "sm3dl_native_preparation_screen.h"
#include "sm3dl_native_settings_menu_runtime.h"
#include "sm3dl_switch_loading_screen.h"
#include "starboard_ui_i18n.h"

#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstring>

namespace Sm3dlNativeGame {
namespace {

ImFont* SelectLoadingImGuiFont() {
    const ImGuiIO& io = ImGui::GetIO();
    if (io.Fonts != nullptr) {
        for (int i = 0; i < io.Fonts->Fonts.Size; ++i) {
            ImFont* candidate = io.Fonts->Fonts[i];
            if (candidate != nullptr &&
                std::strcmp(candidate->GetDebugName(), "MenuBody") == 0) {
                return candidate;
            }
        }
    }
    return ImGui::GetFont();
}

} // namespace

void DrawLoadingScreenImGui(const char* label, const char* detail, float fraction,
                            double elapsedSeconds) {
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    if (viewport == nullptr || viewport->Size.x <= 0.0F || viewport->Size.y <= 0.0F) {
        return;
    }
    ImDrawList* draw = ImGui::GetForegroundDrawList(const_cast<ImGuiViewport*>(viewport));
    const ImVec2 origin = viewport->Pos;
    const ImVec2 size = viewport->Size;
    draw->AddRectFilled(origin, ImVec2(origin.x + size.x, origin.y + size.y),
                        IM_COL32(kLoadingBgR8, kLoadingBgG8, kLoadingBgB8, 255));

    ImFont* font = SelectLoadingImGuiFont();
    const float scale = std::max(1.0F, size.y / 720.0F);
    const float titleSize = 32.0F * scale;
    const float detailSize = 20.0F * scale;
    const std::string uiLang = SettingsMenuRuntime::ActiveUiLanguageCode();
    const char* rawLabel = (label != nullptr && label[0] != '\0') ? label : "Starting up";
    const char* safeLabel = TranslateUiCStr(rawLabel, uiLang);
    const std::string translatedDetail = (detail != nullptr && detail[0] != '\0')
                                             ? TranslateUiDynamic(detail, uiLang)
                                             : std::string();
    const char* safeDetail = translatedDetail.c_str();

    const float centerX = origin.x + size.x * 0.5F;
    const float centerY = origin.y + size.y * 0.5F;
    const float titleTopY = centerY - 56.0F * scale;
    const float detailTopY = centerY - 14.0F * scale;

    // Matching Starboard tricolor horizon accent above the stage title
    // (Port Red / Sail White / Starboard Cyan) for a seamless CPU -> GPU handoff.
    const float accentW = 96.0F * scale;
    const float accentH = 4.0F * scale;
    const float accentY0 = titleTopY - 22.0F * scale;
    const float accentY1 = accentY0 + accentH;
    const float accentX0 = centerX - accentW * 0.5F;
    const float segW = accentW / 3.0F;
    draw->AddRectFilled(ImVec2(accentX0, accentY0), ImVec2(accentX0 + segW, accentY1),
                        IM_COL32(255, 59, 78, 245), accentH * 0.5F, ImDrawFlags_RoundCornersLeft);
    draw->AddRectFilled(ImVec2(accentX0 + segW - 1.0F, accentY0),
                        ImVec2(accentX0 + segW * 2.0F + 1.0F, accentY1),
                        IM_COL32(248, 250, 252, 255), 0.0F);
    draw->AddRectFilled(ImVec2(accentX0 + segW * 2.0F, accentY0),
                        ImVec2(accentX0 + accentW, accentY1),
                        IM_COL32(0, 195, 227, 245), accentH * 0.5F, ImDrawFlags_RoundCornersRight);

    const ImVec2 titleExtent = font->CalcTextSizeA(titleSize, FLT_MAX, 0.0F, safeLabel);
    draw->AddText(font, titleSize,
                  ImVec2(centerX - titleExtent.x * 0.5F, titleTopY),
                  IM_COL32(kLoadingTitleR8, kLoadingTitleG8, kLoadingTitleB8, 255), safeLabel);
    if (safeDetail[0] != '\0') {
        const ImVec2 detailExtent = font->CalcTextSizeA(detailSize, FLT_MAX, 0.0F, safeDetail);
        draw->AddText(font, detailSize,
                      ImVec2(centerX - detailExtent.x * 0.5F, detailTopY),
                      IM_COL32(kLoadingDetailR8, kLoadingDetailG8, kLoadingDetailB8, 255), safeDetail);
    }

    const float barWidth = std::min(size.x * 0.44F, 560.0F * scale);
    const float barHeight = 8.0F * scale;
    const float barRadius = barHeight * 0.5F;
    const ImVec2 barMin(centerX - barWidth * 0.5F, centerY + 28.0F * scale);
    const ImVec2 barMax(barMin.x + barWidth, barMin.y + barHeight);
    draw->AddRectFilled(ImVec2(barMin.x - 1.0F, barMin.y - 1.0F),
                        ImVec2(barMax.x + 1.0F, barMax.y + 1.0F),
                        IM_COL32(kLoadingTrackBorderR8, kLoadingTrackBorderG8,
                                 kLoadingTrackBorderB8, 255),
                        barRadius + 1.0F);
    draw->AddRectFilled(barMin, barMax,
                        IM_COL32(kLoadingTrackR8, kLoadingTrackG8, kLoadingTrackB8, 255),
                        barRadius);

    const float clampedFraction = std::clamp(fraction, 0.0F, 1.0F);
    const float fillWidth = barWidth * clampedFraction;
    if (fillWidth >= 2.0F) {
        draw->AddRectFilled(barMin, ImVec2(barMin.x + fillWidth, barMax.y),
                            IM_COL32(kLoadingFillR8, kLoadingFillG8, kLoadingFillB8, 255),
                            barRadius);
        const float tipWidth = std::min(fillWidth, 14.0F * scale);
        draw->AddRectFilled(ImVec2(barMin.x + fillWidth - tipWidth, barMin.y),
                            ImVec2(barMin.x + fillWidth, barMax.y),
                            IM_COL32(kLoadingFillTipR8, kLoadingFillTipG8, kLoadingFillTipB8, 160),
                            barRadius);
    }

    LoadingSpinnerDot dots[kLoadingSpinnerDotCount];
    ComputeLoadingSpinnerDots(static_cast<uint32_t>(size.x), static_cast<uint32_t>(size.y),
                              elapsedSeconds, dots);
    for (uint32_t i = 0U; i < kLoadingSpinnerDotCount; ++i) {
        draw->AddCircleFilled(ImVec2(origin.x + dots[i].CenterX, origin.y + dots[i].CenterY),
                              dots[i].Radius,
                              IM_COL32(dots[i].R, dots[i].G, dots[i].B, dots[i].A), 16);
    }
}

void NativePreparationScreen::Draw(const Fast::Renderer3ds::PicaPreparationStatus& status) const {
    if (!CoversFrame()) return;

    char detail[96];
    float phaseFraction = 1.0F;
    if (mPhase == Phase::Programs && !status.ProgramsReady) {
        std::snprintf(detail, sizeof(detail), "Programs %zu / %zu", status.PreparedParts, status.Parts);
        const float inner = status.Parts == 0U ? 1.0F
            : static_cast<float>(status.PreparedParts) / static_cast<float>(status.Parts);
        phaseFraction = 0.90F + 0.04F * std::clamp(inner, 0.0F, 1.0F);
    } else if (mPhase == Phase::Programs && !status.TexturesReady) {
        std::snprintf(detail, sizeof(detail), "Textures %zu / %zu",
                      status.PreparedTextureParts, status.TextureParts);
        const float inner = status.TextureParts == 0U ? 1.0F
            : static_cast<float>(status.PreparedTextureParts) / static_cast<float>(status.TextureParts);
        phaseFraction = 0.94F + 0.01F * std::clamp(inner, 0.0F, 1.0F);
    } else if (mPhase == Phase::Programs) {
        std::snprintf(detail, sizeof(detail), "Upscaler");
        phaseFraction = 0.95F;
    } else {
        std::snprintf(detail, sizeof(detail), "First frames");
        const float inner = static_cast<float>(std::min(mSteadyFrames, kSteadyFrames)) /
                            static_cast<float>(kSteadyFrames);
        phaseFraction = 0.95F + 0.05F * std::clamp(inner, 0.0F, 1.0F);
    }

    auto& loading = SwitchLoadingScreen::Instance();
    loading.SetProgress(phaseFraction, detail);
    const auto snapshot = loading.Snapshot();
    DrawLoadingScreenImGui("Preparing the renderer", detail,
                           std::max(snapshot.Fraction, phaseFraction),
                           snapshot.ElapsedSeconds);
}

} // namespace Sm3dlNativeGame
