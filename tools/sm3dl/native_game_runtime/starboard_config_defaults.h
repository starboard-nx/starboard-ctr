#pragma once

// Reusable first-boot config-default seeding helpers for starboard-ctr.
//
// Lets titles declare default config/ files (such as calibrated post_tune or
// texture-budget settings) via TitleHooks::DefaultConfigFiles so .nro-only
// upgraders and fresh installs receive title defaults automatically without
// ever overwriting an existing user file (including 0-byte flag files).

#include "starboard_title_hooks.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace StarboardCtr {

struct ConfigSeedResult {
    size_t Written = 0U;
    size_t SkippedExisting = 0U;
    size_t SkippedInvalid = 0U;
    size_t Failed = 0U;
};

// Accepts only plain single-component ASCII filenames inside config/ (no path
// separators, drive colons, dot-entries, NUL, or control bytes).
[[nodiscard]] constexpr bool IsValidConfigFilename(std::string_view filename) noexcept {
    if (filename.empty() || filename.size() > 128U ||
        filename == "." || filename == "..") {
        return false;
    }
    for (const char ch : filename) {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (u < 0x20U || u >= 0x7FU || ch == '/' || ch == '\\' || ch == ':') {
            return false;
        }
    }
    return true;
}

namespace detail {

[[nodiscard]] inline bool WriteExclusiveConfigFile(
    const std::filesystem::path& target, std::string_view contents,
    bool& outAlreadyExists) noexcept {
    outAlreadyExists = false;
    try {
        std::error_code stEc;
        const auto st = std::filesystem::symlink_status(target, stEc);
        if (!stEc && std::filesystem::exists(st)) {
            outAlreadyExists = true;
            return false;
        }

#if !defined(_WIN32)
        const std::string pathStr = target.string();
        const int fd = ::open(pathStr.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
        if (fd < 0) {
            if (errno == EEXIST) {
                outAlreadyExists = true;
            }
            return false;
        }
        size_t offset = 0U;
        bool writeOk = true;
        while (offset < contents.size()) {
            const ssize_t n = ::write(fd, contents.data() + offset, contents.size() - offset);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                writeOk = false;
                break;
            }
            if (n == 0) {
                writeOk = false;
                break;
            }
            offset += static_cast<size_t>(n);
        }
        const bool closeOk = (::close(fd) == 0);
        if (!writeOk || !closeOk) {
            std::error_code rmEc;
            std::filesystem::remove(target, rmEc);
            return false;
        }
        return true;
#else
        const std::string pathStr = target.string();
        std::FILE* file = std::fopen(pathStr.c_str(), "wbx");
        if (file == nullptr) {
            std::error_code checkEc;
            const auto checkSt = std::filesystem::symlink_status(target, checkEc);
            if (!checkEc && std::filesystem::exists(checkSt)) {
                outAlreadyExists = true;
            }
            return false;
        }
        const bool writeOk =
            contents.empty() ||
            std::fwrite(contents.data(), 1U, contents.size(), file) == contents.size();
        const bool closeOk = (std::fclose(file) == 0);
        if (!writeOk || !closeOk) {
            std::error_code rmEc;
            std::filesystem::remove(target, rmEc);
            return false;
        }
        return true;
#endif
    } catch (...) {
        return false;
    }
}

} // namespace detail

// Seeds every missing file from `defaults` into an existing `configDir`.
// Never creates `configDir` and never overwrites an existing file (even if
// 0 bytes). Safe and no-op when `defaults` is empty.
[[nodiscard]] inline ConfigSeedResult SeedMissingConfigFiles(
    const std::filesystem::path& configDir,
    std::span<const TitleDefaultConfigFile> defaults) noexcept {
    ConfigSeedResult result{};
    if (defaults.empty()) {
        return result;
    }
    try {
        std::error_code dirEc;
        const bool dirOk = std::filesystem::is_directory(configDir, dirEc) && !dirEc;
        if (!dirOk) {
            for (const TitleDefaultConfigFile& entry : defaults) {
                if (!IsValidConfigFilename(entry.Filename)) {
                    ++result.SkippedInvalid;
                } else {
                    ++result.Failed;
                }
            }
            return result;
        }

        for (const TitleDefaultConfigFile& entry : defaults) {
            if (!IsValidConfigFilename(entry.Filename)) {
                ++result.SkippedInvalid;
                continue;
            }
            const std::filesystem::path target = configDir / std::string(entry.Filename);
            bool alreadyExists = false;
            if (detail::WriteExclusiveConfigFile(target, entry.Contents, alreadyExists)) {
                ++result.Written;
            } else if (alreadyExists) {
                ++result.SkippedExisting;
            } else {
                ++result.Failed;
            }
        }
    } catch (...) {
        ++result.Failed;
    }
    return result;
}

// Convenience single-file wrapper over SeedMissingConfigFiles.
[[nodiscard]] inline ConfigSeedResult SeedMissingConfigFileOnce(
    const std::filesystem::path& configDir,
    std::string_view filename,
    std::string_view contents) noexcept {
    const TitleDefaultConfigFile entry{filename, contents};
    return SeedMissingConfigFiles(configDir, std::span<const TitleDefaultConfigFile>(&entry, 1U));
}

} // namespace StarboardCtr
