#pragma once

// The console compiles the stages no pack holds into
// shadercache/compiled/<key>.dksh, keyed by the GLSL text alone. A runtime
// linked with another shader compiler (UAM) would read the binaries the old
// one made: the folder names the compiler that filled it (compiler.stamp and
// legacy .compiler) and its stages are removed when that changes.

#include "fast/backends/gfx_deko3d_shader_pack.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace Fast::Deko3d {

inline constexpr std::string_view kCompiledCacheStampName = ".compiler";
inline constexpr std::string_view kCompiledCacheVisibleStampName = "compiler.stamp";

enum class CompiledCacheResetReason : uint8_t {
    Unchanged = 0,
    AdoptedFromSiblingStamp = 1,
    MissingStamp = 2,
    CompilerMismatch = 3,
};

struct CompiledCacheReset {
    bool Changed = false;
    bool Adopted = false;
    size_t Removed = 0;
    CompiledCacheResetReason Reason = CompiledCacheResetReason::Unchanged;
    std::string PreviousIdentity;
};

// A compiled stage's file name: 16 hex digits and ".dksh".
[[nodiscard]] inline bool IsCompiledStageName(std::string_view name) noexcept {
    return name.size() == 21U && name.substr(16) == ".dksh";
}

[[nodiscard]] constexpr std::string_view TrimStampAsciiWhitespace(std::string_view text) noexcept {
    while (!text.empty() &&
           (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' || text.front() == '\n')) {
        text.remove_prefix(1U);
    }
    while (!text.empty() &&
           (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' || text.back() == '\n')) {
        text.remove_suffix(1U);
    }
    return text;
}

[[nodiscard]] inline bool ReadCompilerStampFile(const std::filesystem::path& path, std::string& outIdentity,
                                                bool* outRawExact = nullptr, std::string_view expected = {}) {
    outIdentity.clear();
    if (outRawExact != nullptr) {
        *outRawExact = false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::string line;
    std::getline(in, line);
    if (outRawExact != nullptr) {
        *outRawExact = (line == expected);
    }
    const std::string_view trimmed = TrimStampAsciiWhitespace(line);
    outIdentity.assign(trimmed.data(), trimmed.size());
    return !outIdentity.empty();
}

inline void WriteCompilerStampFile(const std::filesystem::path& path, std::string_view identity) {
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (out) {
            out << identity << '\n';
            out.flush();
            if (out.good()) {
                out.close();
                std::error_code ec;
                std::filesystem::rename(tmp, path, ec);
                if (!ec) {
                    return;
                }
                std::filesystem::remove(tmp, ec);
            }
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << identity << '\n';
}

inline void WriteCompilerStamps(const std::filesystem::path& dir, std::string_view identity) {
    WriteCompilerStampFile(dir / kCompiledCacheVisibleStampName, identity);
    WriteCompilerStampFile(dir / kCompiledCacheStampName, identity);
}

// Checks sibling shadercache/precompile-{fast,exact}.stamp for a matching
// `uam=<identity>` token (either single-line or multi-line stamp format).
// This rescues valid compiled/*.dksh caches when a user or FTP client copies
// compiled/*.dksh without the hidden `.compiler` dotfile.
[[nodiscard]] inline bool SiblingPrecompileStampMatchesCompiler(const std::filesystem::path& compiledDir,
                                                                std::string_view identity) {
    const std::filesystem::path parent = compiledDir.parent_path();
    if (parent.empty() || parent == compiledDir) {
        return false;
    }
    for (const char* name : {"precompile-fast.stamp", "precompile-exact.stamp"}) {
        std::ifstream in(parent / name, std::ios::binary);
        if (!in) {
            continue;
        }
        std::string line;
        while (std::getline(in, line)) {
            std::string_view rest = TrimStampAsciiWhitespace(line);
            while (!rest.empty()) {
                const size_t sep = rest.find_first_of(" \t");
                const std::string_view token =
                    sep == std::string_view::npos ? rest : rest.substr(0U, sep);
                if (token.size() > 4U && token.substr(0U, 4U) == "uam=" && token.substr(4U) == identity) {
                    return true;
                }
                if (sep == std::string_view::npos) {
                    break;
                }
                rest.remove_prefix(sep + 1U);
                while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) {
                    rest.remove_prefix(1U);
                }
            }
        }
    }
    return false;
}

[[nodiscard]] inline bool IsValidCompiledStageFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return false;
    }
    const std::streamoff size = in.tellg();
    if (size <= 0 || size > static_cast<std::streamoff>(16U << 20)) {
        return false;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), size)) {
        return false;
    }
    const auto scratch = DkshPerWarpScratchBytes(bytes);
    return scratch.has_value() && *scratch <= kPerWarpScratchBytes;
}

// Removes the compiled stages when `dir` was filled by a compiler other than
// `identity` (or by one that left no stamp and no matching sibling precompile
// stamp), then records `identity` in both `compiler.stamp` and `.compiler`.
// An empty identity (a build without UAM) changes nothing.
inline CompiledCacheReset ResetCompiledCacheForCompiler(const std::filesystem::path& dir,
                                                        std::string_view identity) {
    CompiledCacheReset result;
    const std::string_view cleanIdentity = TrimStampAsciiWhitespace(identity);
    if (cleanIdentity.empty()) {
        return result;
    }
    const std::filesystem::path visibleStampPath = dir / kCompiledCacheVisibleStampName;
    const std::filesystem::path hiddenStampPath = dir / kCompiledCacheStampName;

    std::string visibleStamp;
    std::string hiddenStamp;
    bool visibleRawExact = false;
    bool hiddenRawExact = false;
    const bool hasVisible = ReadCompilerStampFile(visibleStampPath, visibleStamp, &visibleRawExact, cleanIdentity);
    const bool hasHidden = ReadCompilerStampFile(hiddenStampPath, hiddenStamp, &hiddenRawExact, cleanIdentity);

    const bool stampsMatch =
        (hasVisible && hasHidden && visibleStamp == cleanIdentity && hiddenStamp == cleanIdentity) ||
        (hasVisible && !hasHidden && visibleStamp == cleanIdentity) ||
        (!hasVisible && hasHidden && hiddenStamp == cleanIdentity);
    if (stampsMatch) {
        if (!hasVisible || !visibleRawExact) {
            WriteCompilerStampFile(visibleStampPath, cleanIdentity);
        }
        if (!hasHidden || !hiddenRawExact) {
            WriteCompilerStampFile(hiddenStampPath, cleanIdentity);
        }
        return result;
    }

    std::vector<std::filesystem::path> stages;
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(dir, error)) {
        if (IsCompiledStageName(entry.path().filename().string())) {
            stages.push_back(entry.path());
        }
    }

    if (!hasVisible && !hasHidden && SiblingPrecompileStampMatchesCompiler(dir, cleanIdentity)) {
        result.Adopted = true;
        result.Reason = CompiledCacheResetReason::AdoptedFromSiblingStamp;
        for (const auto& stage : stages) {
            if (!IsValidCompiledStageFile(stage)) {
                std::error_code removeError;
                if (std::filesystem::remove(stage, removeError)) {
                    ++result.Removed;
                }
            }
        }
        WriteCompilerStamps(dir, cleanIdentity);
        return result;
    }

    result.Changed = true;
    if (!hasVisible && !hasHidden) {
        result.Reason = CompiledCacheResetReason::MissingStamp;
    } else {
        result.Reason = CompiledCacheResetReason::CompilerMismatch;
        if (hasVisible && visibleStamp != cleanIdentity) {
            result.PreviousIdentity = visibleStamp;
        } else if (hasHidden && hiddenStamp != cleanIdentity) {
            result.PreviousIdentity = hiddenStamp;
        }
    }
    for (const auto& stage : stages) {
        std::error_code removeError;
        if (std::filesystem::remove(stage, removeError)) {
            ++result.Removed;
        }
    }
    // A stamp cut short reads as another compiler: the folder is emptied once more.
    WriteCompilerStamps(dir, cleanIdentity);
    return result;
}

} // namespace Fast::Deko3d
