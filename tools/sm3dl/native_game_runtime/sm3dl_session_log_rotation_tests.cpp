#include "sm3dl_session_log_rotation.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

int gFailures = 0;

void Require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "sm3dl_session_log_rotation_tests: FAIL: %s\n", message);
        ++gFailures;
    }
}

void WriteText(const std::filesystem::path& path, const std::string& content) {
    std::error_code ec;
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    Require(static_cast<bool>(out), "WriteText open");
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    Require(static_cast<bool>(out), "WriteText write");
}

std::string ReadText(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

struct TempDirGuard {
    std::filesystem::path Path;
    explicit TempDirGuard(const char* tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        Path = std::filesystem::temp_directory_path() /
               ("starboard_log_rotation_test_" + std::string(tag) + "_" +
                std::to_string(stamp));
        std::error_code ec;
        std::filesystem::remove_all(Path, ec);
        std::filesystem::create_directories(Path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(Path, ec);
    }
};

void TestMultiSessionRingRotation() {
    TempDirGuard tmp("ring");
    const auto logPath = tmp.Path / "logs" / "stderr.log";

    for (int session = 1; session <= 7; ++session) {
        WriteText(logPath, "session-" + std::to_string(session));
        Require(Sm3dlNativeGame::RotateLogFileRing(logPath, 5U),
                "RotateLogFileRing succeeds on non-empty file");
    }

    Require(!std::filesystem::exists(logPath),
            "Active log path moved into ring slot 1");
    Require(ReadText(tmp.Path / "logs" / "stderr.1.log") == "session-7", "Slot 1 == session-7");
    Require(ReadText(tmp.Path / "logs" / "stderr.2.log") == "session-6", "Slot 2 == session-6");
    Require(ReadText(tmp.Path / "logs" / "stderr.3.log") == "session-5", "Slot 3 == session-5");
    Require(ReadText(tmp.Path / "logs" / "stderr.4.log") == "session-4", "Slot 4 == session-4");
    Require(ReadText(tmp.Path / "logs" / "stderr.5.log") == "session-3", "Slot 5 == session-3");
    Require(!std::filesystem::exists(tmp.Path / "logs" / "stderr.6.log"),
            "Slot 6 does not exist (keep=5 evicted oldest)");
}

void TestEmptyAndMissingFilesSkipped() {
    TempDirGuard tmp("empty");
    const auto logPath = tmp.Path / "logs" / "deko3d.txt";

    // Missing file: no-op.
    Require(!Sm3dlNativeGame::RotateLogFileRing(logPath, 5U),
            "Missing file returns false");

    // Seed slot 1 with valid content.
    WriteText(logPath, "previous-run");
    Require(Sm3dlNativeGame::RotateLogFileRing(logPath, 5U), "Initial rotation");
    Require(ReadText(tmp.Path / "logs" / "deko3d.1.txt") == "previous-run",
            "Seeded slot 1");

    // Create 0-byte active file -> must NOT rotate or shift slot 1.
    WriteText(logPath, "");
    Require(!Sm3dlNativeGame::RotateLogFileRing(logPath, 5U),
            "Empty 0-byte file must be skipped");
    Require(ReadText(tmp.Path / "logs" / "deko3d.1.txt") == "previous-run",
            "Empty file skip preserved slot 1");
    Require(!std::filesystem::exists(tmp.Path / "logs" / "deko3d.2.txt"),
            "Empty file skip did not create slot 2");

    // keepBackups == 0: no-op.
    WriteText(logPath, "non-empty");
    Require(!Sm3dlNativeGame::RotateLogFileRing(logPath, 0U),
            "keepBackups == 0 returns false");
    Require(ReadText(logPath) == "non-empty", "keepBackups == 0 left file intact");
}

void TestRotateSessionLogsAtStartupAndBootStatusArchive() {
    TempDirGuard tmp("startup");
    const auto logsDir = tmp.Path / "logs";
    const auto bootStatusPath = tmp.Path / "boot-status.txt";

    for (int session = 1; session <= 6; ++session) {
        const std::string tag = "run-" + std::to_string(session);
        WriteText(logsDir / "stderr.log", "stderr:" + tag);
        WriteText(logsDir / "deko3d.txt", "deko3d:" + tag);
        WriteText(logsDir / "glthread.txt", "glthread:" + tag);
        WriteText(logsDir / "sm3dl.log", "app:" + tag);
        WriteText(bootStatusPath, "boot:" + tag);

        Sm3dlNativeGame::RotateSessionLogsAtStartup(logsDir, bootStatusPath,
                                                    "sm3dl.log", 5U);
    }

    // Active files rotated away, ready for session 7 to open fresh.
    Require(!std::filesystem::exists(logsDir / "stderr.log"), "stderr.log rotated");
    Require(!std::filesystem::exists(logsDir / "deko3d.txt"), "deko3d.txt rotated");
    Require(!std::filesystem::exists(logsDir / "glthread.txt"), "glthread.txt rotated");
    Require(!std::filesystem::exists(logsDir / "sm3dl.log"), "sm3dl.log rotated");
    Require(!std::filesystem::exists(bootStatusPath), "boot-status.txt archived");

    // Verify slot 1 (latest) and slot 5 (oldest retained) and absence of slot 6.
    Require(ReadText(logsDir / "stderr.1.log") == "stderr:run-6", "stderr.1");
    Require(ReadText(logsDir / "stderr.5.log") == "stderr:run-2", "stderr.5");
    Require(!std::filesystem::exists(logsDir / "stderr.6.log"), "no stderr.6");

    Require(ReadText(logsDir / "deko3d.1.txt") == "deko3d:run-6", "deko3d.1");
    Require(ReadText(logsDir / "glthread.1.txt") == "glthread:run-6", "glthread.1");
    Require(ReadText(logsDir / "sm3dl.1.log") == "app:run-6", "sm3dl.1");

    Require(ReadText(logsDir / "boot-status.1.txt") == "boot:run-6", "boot-status.1");
    Require(ReadText(logsDir / "boot-status.5.txt") == "boot:run-2", "boot-status.5");
    Require(!std::filesystem::exists(logsDir / "boot-status.6.txt"), "no boot-status.6");

    // Empty boot-status.txt must not overwrite or shift archived boot-status.1..5.txt.
    WriteText(bootStatusPath, "");
    Sm3dlNativeGame::RotateSessionLogsAtStartup(logsDir, bootStatusPath,
                                                "stderr.log", 5U);
    Require(ReadText(logsDir / "boot-status.1.txt") == "boot:run-6",
            "Empty boot-status.txt did not clobber archived boot-status.1.txt");
    Require(ReadText(logsDir / "stderr.1.log") == "stderr:run-6",
            "Passing appLogFilename==stderr.log did not double-rotate stderr.log");
}

void TestRotateIfOversized() {
    TempDirGuard tmp("oversized");
    const auto logPath = tmp.Path / "logs" / "runtime.log";

    // Below threshold: not rotated.
    WriteText(logPath, std::string(99U, 'A'));
    Sm3dlNativeGame::RotateIfOversized(logPath, 100U, 3U);
    Require(std::filesystem::exists(logPath), "Under-threshold file stays active");
    Require(!std::filesystem::exists(tmp.Path / "logs" / "runtime.1.log"),
            "Under-threshold file not rotated");

    // At/above threshold: rotates up to keepBackups=3.
    for (int i = 1; i <= 4; ++i) {
        WriteText(logPath, std::string(100U, static_cast<char>('0' + i)));
        Sm3dlNativeGame::RotateIfOversized(logPath, 100U, 3U);
    }

    Require(!std::filesystem::exists(logPath), "Oversized file rotated out");
    Require(ReadText(tmp.Path / "logs" / "runtime.1.log") == std::string(100U, '4'),
            "Oversized slot 1 == latest");
    Require(ReadText(tmp.Path / "logs" / "runtime.2.log") == std::string(100U, '3'),
            "Oversized slot 2");
    Require(ReadText(tmp.Path / "logs" / "runtime.3.log") == std::string(100U, '2'),
            "Oversized slot 3");
    Require(!std::filesystem::exists(tmp.Path / "logs" / "runtime.4.log"),
            "Oversized keepBackups=3 evicted slot 4");
}

void TestFilenameVariants() {
    TempDirGuard tmp("names");
    const auto noExt = tmp.Path / "trace";
    WriteText(noExt, "t1");
    Require(Sm3dlNativeGame::RotateLogFileRing(noExt, 2U), "No-extension rotate");
    Require(ReadText(tmp.Path / "trace.1") == "t1", "No-extension -> trace.1");

    const auto multiDot = tmp.Path / "my.app.log";
    WriteText(multiDot, "m1");
    Require(Sm3dlNativeGame::RotateLogFileRing(multiDot, 2U), "Multi-dot rotate");
    Require(ReadText(tmp.Path / "my.app.1.log") == "m1", "Multi-dot -> my.app.1.log");
}

} // namespace

int main() {
    TestMultiSessionRingRotation();
    TestEmptyAndMissingFilesSkipped();
    TestRotateSessionLogsAtStartupAndBootStatusArchive();
    TestRotateIfOversized();
    TestFilenameVariants();

    if (gFailures != 0) {
        std::fprintf(stderr, "sm3dl_session_log_rotation_tests: %d failure(s)\n", gFailures);
        return 1;
    }
    std::puts("sm3dl_session_log_rotation_tests: PASS");
    return 0;
}
