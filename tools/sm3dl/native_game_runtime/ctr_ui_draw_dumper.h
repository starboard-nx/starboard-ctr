#pragma once

// One-shot structured 2D UI draw dumper (config/dump_ui_draws -> logs/ui_draws.jsonl).
//
// Zero hot-path cost when disabled (single bool check). When active on a
// requested frame, emits one compact JSONL line per 2D draw in CtrWidescreenFilter
// or CtrSingleScreenComposer, consumed directly by tools/dev/annotate_ui_draws.py.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame {

struct UiDrawDumpRecord {
    uint64_t Frame = 0U;
    const char* Pass = "upper"; // "upper" or "lower"
    uint32_t DrawIdx = 0U;
    bool Is3d = false;
    const char* Action = "keep"; // keep, relocate, suppress, lift, subtitle, dialog, modal_panel, lower_keep, drop_right_eye
    int32_t RuleIdx = -1;
    std::array<float, 4> Src{0.0F, 0.0F, 0.0F, 0.0F}; // [left, top, right, bottom]
    bool HasDst = false;
    std::array<float, 4> Dst{0.0F, 0.0F, 0.0F, 0.0F}; // [left, top, right, bottom]
    float WideSide = 0.0F;
    bool WideStretch = false;
    uint16_t Tex0Width = 0U;
    uint16_t Tex0Height = 0U;
    uint32_t Tex0Addr = 0U;
    uint32_t VertexCount = 0U;
    bool DepthTest = false;
    bool AlphaBlend = false;
    uint8_t ProbesMask = 0U;
};

[[nodiscard]] inline std::string FormatUiDrawDumpJsonLine(const UiDrawDumpRecord& rec) {
    char buf[512];
    int n = std::snprintf(
        buf, sizeof(buf),
        "{\"frame\":%llu,\"pass\":\"%s\",\"idx\":%u,\"is_3d\":%s,\"action\":\"%s\",\"rule\":%d,"
        "\"src\":[%.2f,%.2f,%.2f,%.2f]",
        static_cast<unsigned long long>(rec.Frame),
        rec.Pass != nullptr ? rec.Pass : "upper",
        rec.DrawIdx,
        rec.Is3d ? "true" : "false",
        rec.Action != nullptr ? rec.Action : "keep",
        rec.RuleIdx,
        rec.Src[0], rec.Src[1], rec.Src[2], rec.Src[3]);
    if (n < 0) return {};
    size_t pos = static_cast<size_t>(n);
    if (rec.HasDst && pos < sizeof(buf)) {
        const int added = std::snprintf(
            buf + pos, sizeof(buf) - pos,
            ",\"dst\":[%.2f,%.2f,%.2f,%.2f],\"wide_side\":%.2f,\"wide_stretch\":%s",
            rec.Dst[0], rec.Dst[1], rec.Dst[2], rec.Dst[3],
            rec.WideSide, rec.WideStretch ? "true" : "false");
        if (added > 0) pos += static_cast<size_t>(added);
    }
    if (pos < sizeof(buf)) {
        const int added = std::snprintf(
            buf + pos, sizeof(buf) - pos,
            ",\"tex0_w\":%u,\"tex0_h\":%u,\"tex0_addr\":\"0x%08x\",\"vtx\":%u,"
            "\"depth\":%s,\"blend\":%s,\"probes\":%u}\n",
            rec.Tex0Width, rec.Tex0Height, rec.Tex0Addr, rec.VertexCount,
            rec.DepthTest ? "true" : "false",
            rec.AlphaBlend ? "true" : "false",
            static_cast<unsigned>(rec.ProbesMask));
        if (added > 0) pos += static_cast<size_t>(added);
    }
    if (pos > sizeof(buf) - 1U) pos = sizeof(buf) - 1U;
    return std::string(buf, pos);
}

class UiDrawDumpSchedule {
  public:
    struct Range {
        uint64_t Start = 0U;
        uint64_t End = 0U;
    };

    // Spec examples: "120,240", "100-105,300", "every:60", "next".
    bool Parse(std::string_view spec) {
        Reset();
        auto trim = [](std::string_view s) {
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1U);
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1U);
            return s;
        };
        spec = trim(spec);
        if (spec.empty() || spec == "0" || spec == "off" || spec == "false") {
            return false;
        }
        size_t start = 0U;
        while (start < spec.size()) {
            size_t comma = spec.find(',', start);
            if (comma == std::string_view::npos) comma = spec.size();
            std::string_view tok = trim(spec.substr(start, comma - start));
            start = comma + 1U;
            if (tok.empty()) continue;
            if (tok == "next") {
                mDumpNext = true;
                mEnabled = true;
            } else if (tok.starts_with("every:")) {
                const uint64_t step = ParseU64(tok.substr(6U));
                if (step > 0U) {
                    mEvery = step;
                    mEnabled = true;
                }
            } else if (const size_t dash = tok.find('-'); dash != std::string_view::npos && dash > 0U) {
                const uint64_t a = ParseU64(tok.substr(0U, dash));
                const uint64_t b = ParseU64(tok.substr(dash + 1U));
                if (b >= a) {
                    mRanges.push_back({a, b});
                    mEnabled = true;
                }
            } else {
                const uint64_t f = ParseU64(tok);
                mRanges.push_back({f, f});
                mEnabled = true;
            }
        }
        return mEnabled;
    }

    void Reset() noexcept {
        mEnabled = false;
        mDumpNext = false;
        mEvery = 0U;
        mRanges.clear();
    }

    [[nodiscard]] bool Enabled() const noexcept { return mEnabled; }

    [[nodiscard]] bool ShouldDumpFrame(uint64_t frame) const noexcept {
        if (!mEnabled) return false;
        if (mDumpNext) return true;
        if (mEvery > 0U && frame > 0U && (frame % mEvery) == 0U) return true;
        for (const auto& r : mRanges) {
            if (frame >= r.Start && frame <= r.End) return true;
        }
        return false;
    }

    void ConsumeFrame(uint64_t /*frame*/) noexcept {
        if (mDumpNext) {
            mDumpNext = false;
            if (mEvery == 0U && mRanges.empty()) {
                mEnabled = false;
            }
        }
    }

  private:
    static uint64_t ParseU64(std::string_view s) noexcept {
        uint64_t v = 0U;
        for (char c : s) {
            if (c < '0' || c > '9') break;
            v = v * 10U + static_cast<uint64_t>(c - '0');
        }
        return v;
    }

    bool mEnabled = false;
    bool mDumpNext = false;
    uint64_t mEvery = 0U;
    std::vector<Range> mRanges;
};

class UiDrawDumper {
  public:
    bool Configure(std::string_view spec, const std::string& outputPath) {
        mOutputPath = outputPath;
        mBuffer.clear();
        mActiveFrame = 0U;
        mFrameActive = false;
        return mSchedule.Parse(spec);
    }

    void Disable() noexcept {
        mSchedule.Reset();
        mBuffer.clear();
        mFrameActive = false;
    }

    [[nodiscard]] bool Enabled() const noexcept { return mSchedule.Enabled(); }
    [[nodiscard]] bool FrameActive() const noexcept { return mFrameActive; }

    void BeginFrame(uint64_t frame) {
        mActiveFrame = frame;
        mFrameActive = mSchedule.ShouldDumpFrame(frame);
        if (mFrameActive) {
            mBuffer.clear();
            mBuffer.reserve(16384U);
        }
    }

    void Record(const UiDrawDumpRecord& rec) {
        if (!mFrameActive) return;
        mBuffer.append(FormatUiDrawDumpJsonLine(rec));
    }

    void EndFrame() {
        if (!mFrameActive) return;
        mFrameActive = false;
        mSchedule.ConsumeFrame(mActiveFrame);
        if (mBuffer.empty() || mOutputPath.empty()) return;
        std::ofstream out(mOutputPath, std::ios::out | std::ios::app | std::ios::binary);
        if (out) {
            out.write(mBuffer.data(), static_cast<std::streamsize>(mBuffer.size()));
        }
        mBuffer.clear();
    }

    [[nodiscard]] const std::string& PendingBufferForTesting() const noexcept { return mBuffer; }

  private:
    UiDrawDumpSchedule mSchedule;
    std::string mOutputPath;
    std::string mBuffer;
    uint64_t mActiveFrame = 0U;
    bool mFrameActive = false;
};

} // namespace Sm3dlNativeGame
