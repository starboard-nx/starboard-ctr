#pragma once

// Live-reloadable dev HUD/layout tuning overrides (config/hud_tune.ini).
//
// Zero cost when config/hud_tune.ini is absent. When present, parses clean INI
// sections to override UpperHudRegion, LowerHudRegion, DialogTransform,
// ModalPanelTransform, and PopupTransform coordinates/scales without rebuilding
// the Switch NRO.
//
// Example config/hud_tune.ini:
//   [upper_hud.0]
//   target_x = 18.0
//   target_y = 10.0
//   scale = 0.68
//
//   [lower_hud.0]
//   target_x = 384.0
//   target_y = 42.0
//   scale = 0.65
//
//   [dialog]
//   scale = 0.70
//   target_y = 226.0

#include "ctr_title_profile.h"

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace Sm3dlNativeGame {

namespace detail {

inline std::string_view TrimIni(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1U);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1U);
    return s;
}

inline bool ParseIniFloat(std::string_view v, float& out) noexcept {
    std::string tmp(v);
    char* end = nullptr;
    const float parsed = std::strtof(tmp.c_str(), &end);
    if (end == tmp.c_str()) return false;
    out = parsed;
    return true;
}

inline bool ParseIniBool(std::string_view v, bool& out) noexcept {
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "off" || v == "no") {
        out = false;
        return true;
    }
    return false;
}

inline bool ParseIndexedSection(std::string_view sec, std::string_view prefix, size_t& idx) noexcept {
    if (!sec.starts_with(prefix)) return false;
    sec.remove_prefix(prefix.size());
    if (sec.empty()) return false;
    size_t val = 0U;
    for (char c : sec) {
        if (c < '0' || c > '9') return false;
        val = val * 10U + static_cast<size_t>(c - '0');
    }
    idx = val;
    return true;
}

} // namespace detail

// Applies INI text overrides directly onto `profile`. Returns number of fields applied.
inline size_t ApplyHudTuneIniText(std::string_view iniText, CtrTitleProfile& profile) noexcept {
    size_t applied = 0U;
    std::string section;
    size_t pos = 0U;
    while (pos < iniText.size()) {
        size_t eol = iniText.find('\n', pos);
        if (eol == std::string_view::npos) eol = iniText.size();
        std::string_view line = iniText.substr(pos, eol - pos);
        pos = eol + 1U;
        if (const size_t hash = line.find('#'); hash != std::string_view::npos) line = line.substr(0U, hash);
        if (const size_t semi = line.find(';'); semi != std::string_view::npos) line = line.substr(0U, semi);
        line = detail::TrimIni(line);
        if (line.empty()) continue;
        if (line.front() == '[' && line.back() == ']') {
            section = std::string(detail::TrimIni(line.substr(1U, line.size() - 2U)));
            continue;
        }
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos || section.empty()) continue;
        const std::string_view key = detail::TrimIni(line.substr(0U, eq));
        const std::string_view val = detail::TrimIni(line.substr(eq + 1U));
        if (key.empty() || val.empty()) continue;

        auto applyFloat = [&](std::string_view want, float& dst) {
            if (key == want && detail::ParseIniFloat(val, dst)) {
                ++applied;
                return true;
            }
            return false;
        };
        auto applyBool = [&](std::string_view want, bool& dst) {
            if (key == want && detail::ParseIniBool(val, dst)) {
                ++applied;
                return true;
            }
            return false;
        };

        size_t idx = 0U;
        if (detail::ParseIndexedSection(section, "upper_hud.", idx) && idx < profile.UpperHudRegionCount) {
            auto& r = profile.UpperHudRegions[idx];
            if (applyFloat("src_left", r.SrcLeft) || applyFloat("src_top", r.SrcTop) ||
                applyFloat("src_right", r.SrcRight) || applyFloat("src_bottom", r.SrcBottom) ||
                applyFloat("anchor_x", r.AnchorX) || applyFloat("anchor_y", r.AnchorY) ||
                applyFloat("target_x", r.TargetX) || applyFloat("target_y", r.TargetY) ||
                applyFloat("scale", r.Scale) || applyFloat("wide_side", r.WideSide) ||
                applyFloat("max_w", r.MaxDrawWidth) || applyFloat("max_h", r.MaxDrawHeight) ||
                applyFloat("min_w", r.MinDrawWidth) || applyFloat("min_h", r.MinDrawHeight) ||
                applyFloat("offscreen_slide_margin", r.OffscreenSlideMargin) ||
                applyFloat("suppress_below_top", r.SuppressBelowTop)) {
                continue;
            }
        } else if (detail::ParseIndexedSection(section, "lower_hud.", idx) && idx < profile.LowerHudRegionCount) {
            auto& r = profile.LowerHudRegions[idx];
            if (applyFloat("src_left", r.SrcLeft) || applyFloat("src_top", r.SrcTop) ||
                applyFloat("src_right", r.SrcRight) || applyFloat("src_bottom", r.SrcBottom) ||
                applyFloat("anchor_x", r.AnchorX) || applyFloat("anchor_y", r.AnchorY) ||
                applyFloat("target_x", r.TargetX) || applyFloat("target_y", r.TargetY) ||
                applyFloat("scale", r.Scale) || applyFloat("wide_side", r.WideSide) ||
                applyFloat("max_w", r.MaxDrawWidth) || applyFloat("max_h", r.MaxDrawHeight) ||
                applyFloat("absent_target_x", r.AbsentTargetX) || applyFloat("absent_target_y", r.AbsentTargetY) ||
                applyFloat("offscreen_slide_margin", r.OffscreenSlideMargin)) {
                continue;
            }
        } else if (section == "dialog") {
            auto& d = profile.DialogTransform;
            if (applyBool("enabled", d.Enabled) ||
                applyFloat("src_left", d.SrcLeft) || applyFloat("src_top", d.SrcTop) ||
                applyFloat("src_right", d.SrcRight) || applyFloat("src_bottom", d.SrcBottom) ||
                applyFloat("anchor_x", d.AnchorX) || applyFloat("anchor_y", d.AnchorY) ||
                applyFloat("target_x", d.TargetX) || applyFloat("target_y", d.TargetY) ||
                applyFloat("scale", d.Scale)) {
                continue;
            }
        } else if (section == "modal_panel") {
            auto& m = profile.ModalPanelTransform;
            if (applyBool("enabled", m.Enabled) ||
                applyFloat("src_left", m.SrcLeft) || applyFloat("src_top", m.SrcTop) ||
                applyFloat("src_right", m.SrcRight) || applyFloat("src_bottom", m.SrcBottom) ||
                applyFloat("anchor_x", m.AnchorX) || applyFloat("anchor_y", m.AnchorY) ||
                applyFloat("target_x", m.TargetX) || applyFloat("target_y", m.TargetY) ||
                applyFloat("scale", m.Scale) || applyFloat("wide_side", m.WideSide) ||
                applyFloat("cutout_x", m.CutoutX) || applyFloat("cutout_y", m.CutoutY) ||
                applyFloat("cutout_w", m.CutoutWidth) || applyFloat("cutout_h", m.CutoutHeight)) {
                continue;
            }
        } else if (section == "popup") {
            auto& p = profile.PopupTransform;
            if (applyBool("enabled", p.Enabled) || applyFloat("scale", p.Scale) ||
                applyFloat("clamp_left", p.ClampLeft) || applyFloat("clamp_top", p.ClampTop) ||
                applyFloat("clamp_right", p.ClampRight) || applyFloat("clamp_bottom", p.ClampBottom)) {
                continue;
            }
        }
    }
    return applied;
}

class HudTuneWatcher {
  public:
    bool Init(std::string path, const CtrTitleProfile& baseProfile) {
        mPath = std::move(path);
        mBaseProfile = baseProfile;
        mActive = false;
        mHasMtime = false;
        if (mPath.empty()) return false;
        std::error_code ec;
        if (!std::filesystem::exists(mPath, ec) || ec) {
            return false;
        }
        mActive = true;
        return true;
    }

    [[nodiscard]] bool Active() const noexcept { return mActive; }

    // Checks file mtime at most every `pollEveryFrames` calls; reloads into `outProfile`
    // only when the file actually changed on disk. Returns true when reloaded.
    bool PollReload(uint64_t frame, CtrTitleProfile& outProfile, size_t* outApplied = nullptr,
                    uint64_t pollEveryFrames = 30U) {
        if (!mActive) return false;
        if (mHasMtime && pollEveryFrames > 1U && (frame % pollEveryFrames) != 0U) {
            return false;
        }
        std::error_code ec;
        const auto mtime = std::filesystem::last_write_time(mPath, ec);
        if (ec) return false;
        if (mHasMtime && mtime == mLastMtime) return false;
        std::ifstream in(mPath, std::ios::binary);
        if (!in) return false;
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        mLastMtime = mtime;
        mHasMtime = true;
        outProfile = mBaseProfile;
        const size_t n = ApplyHudTuneIniText(text, outProfile);
        if (outApplied != nullptr) *outApplied = n;
        return true;
    }

  private:
    std::string mPath;
    CtrTitleProfile mBaseProfile{};
    bool mActive = false;
    bool mHasMtime = false;
    std::filesystem::file_time_type mLastMtime{};
};

} // namespace Sm3dlNativeGame
