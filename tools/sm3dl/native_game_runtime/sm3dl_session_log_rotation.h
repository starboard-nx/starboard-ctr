#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>

namespace Sm3dlNativeGame {

namespace detail {

// Builds the numbered ring filename beside `path`:
//   logs/stderr.log -> logs/stderr.1.log
//   logs/deko3d.txt -> logs/deko3d.1.txt
//   logs/noext      -> logs/noext.1
inline std::filesystem::path MakeRotatedLogPath(const std::filesystem::path& path,
                                                size_t index) {
    std::filesystem::path rotated = path.stem();
    rotated += ".";
    rotated += std::to_string(index);
    rotated += path.extension();
    return path.parent_path().empty() ? rotated : (path.parent_path() / rotated);
}

inline void RemoveFileQuietly(const std::filesystem::path& path) {
#if defined(_WIN32)
    std::error_code ec;
    std::filesystem::remove(path, ec);
#else
    (void)std::remove(path.c_str());
#endif
}

// Horizon OS / FAT32 rename fails with EEXIST if `dst` already exists, so
// always delete `dst` before renaming `src` to `dst`.
inline bool HorizonSafeRenameFile(const std::filesystem::path& src,
                                  const std::filesystem::path& dst) {
    RemoveFileQuietly(dst);
#if defined(_WIN32)
    std::error_code ec;
    std::filesystem::rename(src, dst, ec);
    return !ec;
#else
    return std::rename(src.c_str(), dst.c_str()) == 0;
#endif
}

inline bool IsNonEmptyRegularFile(const std::filesystem::path& path,
                                  uint64_t* sizeOut = nullptr) {
    if (path.empty()) {
        return false;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        return false;
    }
    const uint64_t fileSize = std::filesystem::file_size(path, ec);
    if (ec || fileSize == 0U) {
        return false;
    }
    if (sizeOut != nullptr) {
        *sizeOut = fileSize;
    }
    return true;
}

inline bool RotateFileIntoRing(const std::filesystem::path& sourcePath,
                               const std::filesystem::path& ringBasePath,
                               size_t keepBackups,
                               const std::unordered_set<std::string>* ringDirEntries = nullptr) {
    if (keepBackups == 0U || ringBasePath.empty() ||
        !IsNonEmptyRegularFile(sourcePath)) {
        return false;
    }
    std::error_code ec;
    if (ringDirEntries == nullptr && !ringBasePath.parent_path().empty()) {
        std::filesystem::create_directories(ringBasePath.parent_path(), ec);
        if (ec) {
            return false;
        }
    }
    const auto hasRingEntry = [&](const std::filesystem::path& p) -> bool {
        if (ringDirEntries != nullptr) {
            return ringDirEntries->contains(p.filename().string());
        }
        std::error_code existsEc;
        return std::filesystem::exists(p, existsEc) && !existsEc;
    };
    const auto oldest = MakeRotatedLogPath(ringBasePath, keepBackups);
    if (hasRingEntry(oldest)) {
        RemoveFileQuietly(oldest);
    }
    for (size_t i = keepBackups; i >= 2U; --i) {
        const auto prev = MakeRotatedLogPath(ringBasePath, i - 1U);
        if (hasRingEntry(prev)) {
            const auto next = MakeRotatedLogPath(ringBasePath, i);
            (void)HorizonSafeRenameFile(prev, next);
        }
    }
    const auto firstBackup = MakeRotatedLogPath(ringBasePath, 1U);
    if (HorizonSafeRenameFile(sourcePath, firstBackup)) {
        return true;
    }
    // Cross-device fallback if sourcePath and ringBasePath live on different mounts.
    ec.clear();
    std::filesystem::copy_file(sourcePath, firstBackup,
                               std::filesystem::copy_options::overwrite_existing,
                               ec);
    if (ec) {
        return false;
    }
    RemoveFileQuietly(sourcePath);
    return true;
}

} // namespace detail

// Horizon-safe numbered ring rotation for a single log file:
// removes `base.<keepBackups>.ext`, shifts `base.<i-1>.ext -> base.<i>.ext`
// using remove-before-rename, then moves `path` -> `base.1.ext`.
// No-op (returns false) when `path` does not exist, is empty, or `keepBackups == 0`.
inline bool RotateLogFileRing(const std::filesystem::path& path,
                              size_t keepBackups = 5U) {
    return detail::RotateFileIntoRing(path, path, keepBackups);
}

// Rotates previous session logs (`stderr.log`, `deko3d.txt`, `appLogFilename`,
// `glthread.txt`) inside `logsDir` and archives previous `bootStatusPath` into
// `logsDir / "boot-status.1.txt"` (rotating `boot-status.1..<keepSessions>.txt`).
// Must be invoked at startup BEFORE opening stderr.log / deko3d.txt / app log /
// boot-status.txt.
inline void RotateSessionLogsAtStartup(
    const std::filesystem::path& logsDir,
    const std::filesystem::path& bootStatusPath,
    std::string_view appLogFilename,
    size_t keepSessions = 5U) {
    if (keepSessions == 0U) {
        return;
    }
    std::unordered_set<std::string> logEntries;
    bool haveLogEntries = false;
    if (!logsDir.empty()) {
        std::error_code ec;
        if (!std::filesystem::is_directory(logsDir, ec) || ec) {
            ec.clear();
            std::filesystem::create_directories(logsDir, ec);
        } else {
            for (std::filesystem::directory_iterator it(logsDir, ec), end;
                 !ec && it != end; it.increment(ec)) {
                logEntries.insert(it->path().filename().string());
            }
            haveLogEntries = !ec;
        }

        const auto rotateIfPresent = [&](const std::string& name) {
            if (haveLogEntries && !logEntries.contains(name)) {
                return;
            }
            (void)detail::RotateFileIntoRing(logsDir / name, logsDir / name, keepSessions,
                                             haveLogEntries ? &logEntries : nullptr);
        };
        rotateIfPresent("stderr.log");
        rotateIfPresent("deko3d.txt");
        rotateIfPresent("glthread.txt");

        if (!appLogFilename.empty() &&
            appLogFilename != "stderr.log" &&
            appLogFilename != "deko3d.txt" &&
            appLogFilename != "glthread.txt") {
            rotateIfPresent(std::string(appLogFilename));
        }
    }

    if (!bootStatusPath.empty()) {
        const std::filesystem::path archiveBase =
            !logsDir.empty()
                ? (logsDir / (bootStatusPath.has_filename()
                                  ? bootStatusPath.filename()
                                  : std::filesystem::path("boot-status.txt")))
                : bootStatusPath;
        (void)detail::RotateFileIntoRing(bootStatusPath, archiveBase, keepSessions,
                                         (!logsDir.empty() && haveLogEntries) ? &logEntries : nullptr);
    }
}

// Rotates `path` into its numbered ring if it exists and its size is >= `maxBytes`.
inline void RotateIfOversized(const std::filesystem::path& path,
                              uint64_t maxBytes,
                              size_t keepBackups = 3U) {
    if (maxBytes == 0U || keepBackups == 0U) {
        return;
    }
    uint64_t fileSize = 0U;
    if (detail::IsNonEmptyRegularFile(path, &fileSize) && fileSize >= maxBytes) {
        (void)RotateLogFileRing(path, keepBackups);
    }
}

} // namespace Sm3dlNativeGame
