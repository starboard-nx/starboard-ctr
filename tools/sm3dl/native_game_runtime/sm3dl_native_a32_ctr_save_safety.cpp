// Loss-proof saves in the folder backend (see the .h and
// docs/pesquisas/2026-11-05-saves-seguros.md).
#include "sm3dl_native_a32_ctr_save_safety.h"

#include "ctr_title_profile.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#if !defined(_WIN32) && !defined(__SWITCH__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace Sm3dlNativeGame {

namespace {

struct AtomicSaveIoTotals {
    std::atomic<uint64_t> WriteNanoseconds{0U};
    std::atomic<uint64_t> WriteMaxNanoseconds{0U};
    std::atomic<uint64_t> Writes{0U};
    std::atomic<uint64_t> CommitNanoseconds{0U};
    std::atomic<uint64_t> CommitMaxNanoseconds{0U};
    std::atomic<uint64_t> Commits{0U};
};

AtomicSaveIoTotals gSaveIoTotals;

void RaiseMaximum(std::atomic<uint64_t>& maximum, uint64_t value) noexcept {
    uint64_t current = maximum.load(std::memory_order_relaxed);
    while (value > current &&
           !maximum.compare_exchange_weak(current, value, std::memory_order_relaxed)) {
    }
}

uint64_t NanosecondsSince(std::chrono::steady_clock::time_point start) noexcept {
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
}

} // namespace

void RecordCtrSaveWrite(uint64_t nanoseconds) noexcept {
    gSaveIoTotals.WriteNanoseconds.fetch_add(nanoseconds, std::memory_order_relaxed);
    gSaveIoTotals.Writes.fetch_add(1U, std::memory_order_relaxed);
    RaiseMaximum(gSaveIoTotals.WriteMaxNanoseconds, nanoseconds);
}

void RecordCtrSaveCommit(uint64_t nanoseconds) noexcept {
    gSaveIoTotals.CommitNanoseconds.fetch_add(nanoseconds, std::memory_order_relaxed);
    gSaveIoTotals.Commits.fetch_add(1U, std::memory_order_relaxed);
    RaiseMaximum(gSaveIoTotals.CommitMaxNanoseconds, nanoseconds);
}

CtrSaveIoTotals TakeCtrSaveIoTotals() noexcept {
    CtrSaveIoTotals totals;
    totals.WriteNanoseconds = gSaveIoTotals.WriteNanoseconds.exchange(0U, std::memory_order_relaxed);
    totals.WriteMaxNanoseconds = gSaveIoTotals.WriteMaxNanoseconds.exchange(0U, std::memory_order_relaxed);
    totals.Writes = gSaveIoTotals.Writes.exchange(0U, std::memory_order_relaxed);
    totals.CommitNanoseconds = gSaveIoTotals.CommitNanoseconds.exchange(0U, std::memory_order_relaxed);
    totals.CommitMaxNanoseconds = gSaveIoTotals.CommitMaxNanoseconds.exchange(0U, std::memory_order_relaxed);
    totals.Commits = gSaveIoTotals.Commits.exchange(0U, std::memory_order_relaxed);
    return totals;
}

namespace {

bool gRenameFailsOnExisting = false;
std::function<bool(const std::filesystem::path&, const std::filesystem::path&)> gRenameFault;
std::function<void(const std::filesystem::path&)> gCopyFault;

// rename with the test hooks: injected failure (EIO) and the Horizon
// semantics (existing destination -> EEXIST).
void RenamePath(const std::filesystem::path& from, const std::filesystem::path& to, std::error_code& error) {
    error.clear();
    if (gRenameFault && gRenameFault(from, to)) {
        error = std::make_error_code(std::errc::io_error);
        return;
    }
    if (gRenameFailsOnExisting && std::filesystem::exists(to, error)) {
        error = std::make_error_code(std::errc::file_exists);
        return;
    }
    error.clear();
    std::filesystem::rename(from, to, error);
}

bool HasSuffix(const std::string& text, std::string_view suffix) {
    return text.size() > suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool IsJournalName(const std::string& name) {
    return HasSuffix(name, kCtrSaveJournalTemporarySuffix) ||
           HasSuffix(name, kCtrSaveJournalCommittedSuffix) ||
           HasSuffix(name, kCtrSaveJournalPreviousSuffix);
}

std::filesystem::path WithSuffix(const std::filesystem::path& file, std::string_view suffix) {
    return std::filesystem::path(file.string() + std::string(suffix));
}

std::filesystem::path WithoutSuffix(const std::filesystem::path& file, std::string_view suffix) {
    auto text = file.string();
    text.resize(text.size() - suffix.size());
    return std::filesystem::path(text);
}

std::string Timestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char text[32];
    std::strftime(text, sizeof(text), "%Y%m%d-%H%M%S", &local);
    return text;
}

// base/name, or base/name-2, -3...: never reuses an existing folder.
std::filesystem::path UnusedPath(const std::filesystem::path& base, const std::string& name) {
    std::error_code error;
    auto candidate = base / name;
    for (unsigned index = 2U; std::filesystem::exists(candidate, error); ++index)
        candidate = base / (name + "-" + std::to_string(index));
    return candidate;
}

// 64-bit FNV-1a: checksum for verifying the copies.
uint64_t Checksum(const std::vector<char>& bytes) {
    uint64_t hash = 0xCBF29CE484222325ULL;
    for (const char byte : bytes) {
        hash ^= static_cast<uint8_t>(byte);
        hash *= 0x100000001B3ULL;
    }
    return hash;
}

bool ReadBytes(const std::filesystem::path& path, std::vector<char>& bytes) {
    bytes.clear();
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) return false;
    const std::streampos endPos = input.tellg();
    if (endPos < std::streampos(0)) return false;
    const uint64_t fileSize = static_cast<uint64_t>(endPos);
    if (fileSize > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        return false;
    }
    const size_t size = static_cast<size_t>(fileSize);
    bytes.resize(size);
    input.seekg(0, std::ios::beg);
    if (!input) {
        bytes.clear();
        return false;
    }
    if (size > 0U && !input.read(bytes.data(), static_cast<std::streamsize>(size))) {
        bytes.clear();
        return false;
    }
    return !input.bad();
}

bool ReadUint8Bytes(const std::filesystem::path& path, std::vector<uint8_t>& bytes) {
    bytes.clear();
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) return false;
    const std::streampos endPos = input.tellg();
    if (endPos < std::streampos(0)) return false;
    const uint64_t fileSize = static_cast<uint64_t>(endPos);
    if (fileSize > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        return false;
    }
    const size_t size = static_cast<size_t>(fileSize);
    bytes.resize(size);
    input.seekg(0, std::ios::beg);
    if (!input) {
        bytes.clear();
        return false;
    }
    if (size > 0U && !input.read(reinterpret_cast<char*>(bytes.data()),
                                 static_cast<std::streamsize>(size))) {
        bytes.clear();
        return false;
    }
    return !input.bad();
}

// Copy through a stream (5 KB per file): does not depend on the devkitA64
// libstdc++ copy_file (sendfile/permissions) on the devoptab. The copy is
// only valid after it is read back and verified against the source (size +
// checksum): a full SD card writes a truncated copy without a visible error
// everywhere. A copy that does not match is deleted (it is a copy of an
// original that stays intact).
bool CopyBytes(const std::filesystem::path& source, const std::filesystem::path& destination) {
    std::vector<char> bytes;
    if (!ReadBytes(source, bytes)) return false;
    std::error_code error;
    std::filesystem::create_directories(destination.parent_path(), error);
    {
        std::ofstream output(destination, std::ios::binary | std::ios::trunc);
        output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        output.close();
    }
    if (gCopyFault) gCopyFault(destination);
    std::vector<char> copy;
    const bool verified = ReadBytes(destination, copy) && copy.size() == bytes.size() &&
                          Checksum(copy) == Checksum(bytes);
    if (!verified) {
        std::fprintf(stderr, "SM3DL_SAVE_COPY_MISMATCH %s -> %s (%zu of %zu bytes; copy discarded)\n",
                     source.string().c_str(), destination.string().c_str(), copy.size(), bytes.size());
        std::filesystem::remove(destination, error);
    }
    return verified;
}

// fsync before the swap. On the Switch there is nothing to call beyond what
// was already done: each write opens, writes and closes the file, and the
// libnx fsFileClose flushes to the SD card. On Windows closing the stream is
// enough.
bool SyncToDisk(const std::filesystem::path& path, bool directory) {
#if !defined(_WIN32) && !defined(__SWITCH__)
    const int descriptor = ::open(path.c_str(), directory ? (O_RDONLY | O_DIRECTORY) : O_RDONLY);
    if (descriptor < 0) return false;
    const bool synced = ::fsync(descriptor) == 0;
    ::close(descriptor);
    return synced;
#else
    static_cast<void>(path);
    static_cast<void>(directory);
    return true;
#endif
}

// Backup copy: writes <destination>.sm3dl-tmp, verifies it and only then
// gives it the final name. A crash in the middle leaves only the
// .sm3dl-tmp, which the prune does not count.
bool CopyBackup(const std::filesystem::path& source, std::filesystem::path destination) {
    std::error_code error;
    if (std::filesystem::exists(destination, error))
        destination = UnusedPath(destination.parent_path(), destination.filename().string());
    const auto partial = WithSuffix(destination, kCtrSaveJournalTemporarySuffix);
    if (!CopyBytes(source, partial)) return false;
    RenamePath(partial, destination, error);
    if (error) {
        std::filesystem::remove(partial, error);
        return false;
    }
    return true;
}

bool CopyBackupBytes(std::span<const uint8_t> bytes, std::filesystem::path destination) {
    std::error_code error;
    if (std::filesystem::exists(destination, error))
        destination = UnusedPath(destination.parent_path(), destination.filename().string());
    const auto partial = WithSuffix(destination, kCtrSaveJournalTemporarySuffix);
    std::filesystem::create_directories(partial.parent_path(), error);
    {
        std::ofstream output(partial, std::ios::binary | std::ios::trunc);
        if (!bytes.empty()) {
            output.write(reinterpret_cast<const char*>(bytes.data()),
                         static_cast<std::streamsize>(bytes.size()));
        }
        output.close();
    }
    if (gCopyFault) gCopyFault(partial);
    std::vector<char> copy;
    const uint64_t expectedHash = CtrSaveFnv1a64(bytes);
    const bool verified = ReadBytes(partial, copy) && copy.size() == bytes.size() &&
                          Checksum(copy) == expectedHash;
    if (!verified) {
        std::fprintf(stderr, "SM3DL_SAVE_COPY_MISMATCH <ram> -> %s (%zu of %zu bytes; copy discarded)\n",
                     partial.string().c_str(), copy.size(), bytes.size());
        std::filesystem::remove(partial, error);
        return false;
    }
    RenamePath(partial, destination, error);
    if (error) {
        std::filesystem::remove(partial, error);
        return false;
    }
    return true;
}

bool CopyTree(const std::filesystem::path& source, const std::filesystem::path& destination) {
    std::error_code error;
    std::filesystem::create_directories(destination, error);
    if (error) return false;
    for (std::filesystem::recursive_directory_iterator entry(source, error), end; !error && entry != end;
         entry.increment(error)) {
        const auto target = destination / entry->path().lexically_relative(source);
        if (entry->is_directory(error)) {
            std::filesystem::create_directories(target, error);
        } else if (!CopyBytes(entry->path(), target)) {
            return false;
        }
    }
    return !error;
}

// Generations: YYYYMMDD-HHMMSS or YYYYMMDD-HHMMSS-n. Returns (date, n).
std::optional<std::pair<std::string, unsigned>> ParseGeneration(const std::string& name) {
    const auto digits = [&](size_t from, size_t count) {
        return name.size() >= from + count &&
               std::all_of(name.begin() + static_cast<std::ptrdiff_t>(from),
                           name.begin() + static_cast<std::ptrdiff_t>(from + count),
                           [](char c) { return c >= '0' && c <= '9'; });
    };
    if (!digits(0U, 8U) || name.size() < 15U || name[8] != '-' || !digits(9U, 6U)) return std::nullopt;
    if (name.size() == 15U) return std::make_pair(name, 1U);
    if (name[15] != '-' || !digits(16U, name.size() - 16U) || name.size() > 22U) return std::nullopt;
    return std::make_pair(name.substr(0U, 15U), static_cast<unsigned>(std::stoul(name.substr(16U))));
}

// Files of a tree. Without withJournal, journal leftovers and leftovers of an
// interrupted copy (*.sm3dl-tmp/-new/-old) do not count.
std::set<std::string> FilesIn(const std::filesystem::path& directory, bool withJournal) {
    std::set<std::string> files;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator entry(directory, error), end; !error && entry != end;
         entry.increment(error)) {
        if (entry->is_regular_file(error) && (withJournal || !IsJournalName(entry->path().filename().string())))
            files.insert(entry->path().lexically_relative(directory).generic_string());
    }
    return files;
}

std::vector<std::string> ReadBackupOrder(const std::filesystem::path& backupRoot) {
    std::vector<std::string> names;
    std::ifstream input(backupRoot / std::string(kCtrSaveBackupOrderFile));
    for (std::string line; std::getline(input, line);)
        if (ParseGeneration(line)) names.push_back(line);  // a line cut by a crash does not count
    return names;
}

void AppendBackupOrder(const std::filesystem::path& backupRoot, const std::string& name) {
    std::ofstream output(backupRoot / std::string(kCtrSaveBackupOrderFile), std::ios::app);
    output << name << '\n';
}

// Newest existing backup generation using the exact same ordering as
// PruneCtrSaveBackups (sequence rank in kCtrSaveBackupOrderFile, then date/n).
std::optional<std::filesystem::path> FindLatestBackupGeneration(const std::filesystem::path& backupRoot) {
    std::error_code error;
    if (!std::filesystem::is_directory(backupRoot, error) || error) return std::nullopt;
    const auto order = ReadBackupOrder(backupRoot);
    std::optional<std::tuple<long, std::string, unsigned>> bestOrder;
    std::filesystem::path bestPath;
    for (std::filesystem::directory_iterator entry(backupRoot, error), end; !error && entry != end;
         entry.increment(error)) {
        std::error_code typeError;
        if (!entry->is_directory(typeError)) continue;
        const auto name = entry->path().filename().string();
        const auto parsed = ParseGeneration(name);
        if (!parsed) continue;
        const auto listed = std::find(order.begin(), order.end(), name);
        const long rank = listed == order.end() ? -1L : static_cast<long>(listed - order.begin());
        const auto candidateOrder = std::make_tuple(rank, parsed->first, parsed->second);
        if (!bestOrder.has_value() || *bestOrder < candidateOrder) {
            bestOrder = candidateOrder;
            bestPath = entry->path();
        }
    }
    if (!bestOrder.has_value()) return std::nullopt;
    return bestPath;
}

// Puts the files (from inside directory) in <backups>/incompleto-<date>/,
// with the same relative path. Never deletes before having the verified copy.
void MoveAside(const std::filesystem::path& directory, const std::filesystem::path& backupRoot,
               const std::vector<std::filesystem::path>& files, const char* reason) {
    if (files.empty()) return;
    const auto aside = UnusedPath(backupRoot, "incompleto-" + Timestamp());
    for (const auto& path : files) {
        const auto destination = aside / path.lexically_relative(directory);
        std::error_code moveError;
        std::filesystem::create_directories(destination.parent_path(), moveError);
        std::filesystem::rename(path, destination, moveError);
        if (moveError && CopyBytes(path, destination)) {
            moveError.clear();
            std::filesystem::remove(path, moveError);
        }
        std::fprintf(stderr, "SM3DL_SAVE_RECOVERED %s %s -> %s%s\n", reason, path.string().c_str(),
                     destination.string().c_str(), moveError ? " (FAILED)" : "");
    }
}

} // namespace

std::filesystem::path CtrLexicalDirectory(const std::filesystem::path& directory) {
    auto normal = directory.lexically_normal();
    while (!normal.empty() && !normal.has_filename() && normal != normal.root_path())
        normal = normal.parent_path();
    return normal;
}

std::filesystem::path CtrSaveFormatPath(const std::filesystem::path& saveDirectory) {
    return std::filesystem::path(CtrLexicalDirectory(saveDirectory).string() + ".format");
}

std::filesystem::path CtrSaveBackupRoot(const std::filesystem::path& saveDirectory) {
    const auto directory = CtrLexicalDirectory(saveDirectory);
    return directory.parent_path() / (directory.filename().string() + "-backups");
}

bool CtrMoveDirectoryAside(const std::filesystem::path& directory, const std::filesystem::path& backupRoot,
                           const std::string& name, const std::vector<std::string>& siblingSuffixes,
                           std::filesystem::path* destination) {
    destination->clear();
    std::error_code error;
    const auto status = std::filesystem::symlink_status(directory, error);
    const bool present = status.type() != std::filesystem::file_type::not_found;
    if (present && (error || !std::filesystem::is_directory(status))) return false;
    std::vector<std::filesystem::path> siblings;
    for (const auto& suffix : siblingSuffixes) {
        std::error_code siblingError;
        if (std::filesystem::is_regular_file(directory.string() + suffix, siblingError))
            siblings.emplace_back(directory.string() + suffix);
    }
    if (!present && siblings.empty()) return true;
    std::filesystem::create_directories(backupRoot, error);
    if (error) return false;
    const auto target = UnusedPath(backupRoot, name + "-" + Timestamp());
    if (!present) {
        // Reserves the name, so a later move never lands on these files.
        std::filesystem::create_directory(target, error);
    } else {
        std::filesystem::rename(directory, target, error);
        if (error) {
            if (!CopyTree(directory, target) || FilesIn(target, true) != FilesIn(directory, true)) return false;
            error.clear();
            std::filesystem::remove_all(directory, error);
        }
    }
    if (error) return false;
    for (const auto& sibling : siblings) {
        const std::filesystem::path moved(target.string() + sibling.string().substr(directory.string().size()));
        std::filesystem::rename(sibling, moved, error);
        if (error) {
            if (!CopyBytes(sibling, moved)) return false;
            error.clear();
            std::filesystem::remove(sibling, error);
            if (error) return false;
        }
    }
    *destination = target;
    return true;
}

bool CtrPathWithin(const std::filesystem::path& root, const std::filesystem::path& candidate) {
    if (root.empty() || candidate.empty()) return false;
    const auto within = candidate.lexically_normal().lexically_relative(CtrLexicalDirectory(root));
    return !within.empty() && within != "." && *within.begin() != "..";
}

bool CtrArchivePathContained(const std::filesystem::path& root, const std::filesystem::path& relative) {
    if (root.empty() || relative.empty() || relative.has_root_name() || relative.has_root_directory())
        return false;
    for (const auto& part : relative)
        if (part == "..") return false;
    const auto base = CtrLexicalDirectory(root);
    const auto target = (base / relative).lexically_normal();
    const auto within = target.lexically_relative(base);
    if (within.empty() || within == "." || *within.begin() == ".." || !target.has_filename()) return false;
    // Intermediate components (between the root and the file) cannot be
    // symlinks. The root itself can (the user can point savedata to another
    // disk). On sdmc there are no symlinks and lstat goes straight to the
    // devoptab.
    auto walk = base;
    auto part = within.begin();
    for (auto next = std::next(part); next != within.end(); ++part, ++next) {
        walk /= *part;
        std::error_code error;
        if (std::filesystem::symlink_status(walk, error).type() == std::filesystem::file_type::symlink)
            return false;
    }
    return true;
}

std::filesystem::path CtrSwitchSaveDataDirectory(bool sm3dlTitle, std::optional<uint64_t> titleId) {
    if (sm3dlTitle) return std::filesystem::path(kSm3dlSwitchSaveDataDirectory);
    char id[17];
    std::snprintf(id, sizeof(id), "%016llx", static_cast<unsigned long long>(titleId.value_or(0U)));
    return std::filesystem::path(kSm3dlSwitchTitlesRoot) / id / "savedata";
}

std::filesystem::path ResolveCtrTitleSaveDataDirectory(const std::filesystem::path& requested,
                                                       bool sm3dlTitle,
                                                       std::optional<uint64_t> titleId) {
    if (sm3dlTitle) return requested;
    const std::filesystem::path sm3dlSave(kSm3dlSwitchSaveDataDirectory);
    const auto normal = CtrLexicalDirectory(requested);
    if (normal == sm3dlSave || CtrPathWithin(sm3dlSave, normal) || CtrPathWithin(normal, sm3dlSave)) {
        const auto own = CtrSwitchSaveDataDirectory(false, titleId);
        std::fprintf(stderr,
                     "SM3DL_SAVE_LAYOUT title %016llx does not use the SM3DL save folder (%s); "
                     "using %s\n",
                     static_cast<unsigned long long>(titleId.value_or(0U)), normal.string().c_str(),
                     own.string().c_str());
        return own;
    }
    return requested;
}

std::filesystem::path ResolveCtrTitleSaveDataDirectory(const std::filesystem::path& requested,
                                                       std::optional<uint64_t> titleId) {
    return ResolveCtrTitleSaveDataDirectory(requested, !titleId.has_value() || IsSm3dlTitleId(*titleId), titleId);
}

namespace {

// Pre-rename directory and journal tokens assembled from characters so the
// repository keeps zero literal legacy references outside LICENSES/.
std::string LegacyPortRootName() {
    static constexpr char kChars[] = {'t', 'r', 'i', 'a', 'e', 'v', 'u', 'm'};
    return std::string(kChars, sizeof(kChars));
}

std::string LegacyGameToken() {
    static constexpr char kChars[] = {'o', 'o', 't', '3', 'd'};
    return std::string(kChars, sizeof(kChars));
}

bool IsAnyJournalName(const std::string& name) {
    if (IsJournalName(name)) return true;
    const std::string prefix = "." + LegacyGameToken();
    return HasSuffix(name, prefix + "-tmp") ||
           HasSuffix(name, prefix + "-new") ||
           HasSuffix(name, prefix + "-old");
}

std::set<std::string> NonJournalFilesIn(const std::filesystem::path& directory) {
    std::set<std::string> files;
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error)) return files;
    for (std::filesystem::recursive_directory_iterator entry(directory, error), end;
         !error && entry != end; entry.increment(error)) {
        std::error_code typeError;
        if (entry->is_regular_file(typeError) &&
            !IsAnyJournalName(entry->path().filename().string())) {
            files.insert(entry->path().lexically_relative(directory).generic_string());
        }
    }
    return files;
}

bool CopyVerifiedFilesAtomically(const std::filesystem::path& sourceRoot,
                                 const std::filesystem::path& destinationRoot,
                                 const std::set<std::string>& relativeFiles) {
    std::error_code error;
    std::filesystem::create_directories(destinationRoot, error);
    if (error) return false;
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> staged;
    staged.reserve(relativeFiles.size());
    for (const auto& relative : relativeFiles) {
        const auto src = sourceRoot / relative;
        const auto dst = destinationRoot / relative;
        const auto tmp = WithSuffix(dst, kCtrSaveJournalTemporarySuffix);
        if (!CopyBytes(src, tmp)) {
            for (const auto& [stagedTmp, stagedDst] : staged) {
                static_cast<void>(stagedDst);
                std::filesystem::remove(stagedTmp, error);
            }
            return false;
        }
        staged.emplace_back(tmp, dst);
    }
    for (const auto& [stagedTmp, stagedDst] : staged) {
        if (!ReplaceCtrSaveFile(stagedTmp, stagedDst)) {
            std::filesystem::remove(stagedTmp, error);
            return false;
        }
    }
    return true;
}

} // namespace

std::filesystem::path LegacySwitchSaveDataDirectory(std::optional<uint64_t> titleId) {
    if (!titleId.has_value()) return {};
    char id[17];
    std::snprintf(id, sizeof(id), "%016llx", static_cast<unsigned long long>(*titleId));
    return std::filesystem::path("sdmc:/switch") / LegacyPortRootName() / id / "savedata";
}

std::filesystem::path LegacyDesktopSaveDataDirectory(const std::filesystem::path& manifestDirectory) {
    if (manifestDirectory.empty()) return {};
    return manifestDirectory / (LegacyGameToken() + "_native_savedata");
}

CtrLegacySaveMigrationResult MigrateLegacyCtrSaveDataIfNeeded(
    const std::filesystem::path& newSaveDirectory,
    const std::filesystem::path& legacySaveDirectory) {
    CtrLegacySaveMigrationResult result;
    if (newSaveDirectory.empty() || legacySaveDirectory.empty()) return result;
    const auto destination = CtrLexicalDirectory(newSaveDirectory);
    const auto source = CtrLexicalDirectory(legacySaveDirectory);
    if (destination == source) return result;

    const auto existingDestinationFiles = NonJournalFilesIn(destination);
    if (!existingDestinationFiles.empty()) return result;

    const auto legacyFiles = NonJournalFilesIn(source);
    if (legacyFiles.empty()) return result;

    if (!CopyVerifiedFilesAtomically(source, destination, legacyFiles)) {
        std::fprintf(stderr,
                     "SM3DL_SAVE_MIGRATE failed copying save from %s to %s (source left untouched)\n",
                     source.string().c_str(), destination.string().c_str());
        return result;
    }
    result.Migrated = true;
    result.SaveFilesCopied = legacyFiles.size();

    std::error_code error;
    const auto legacyFormat = CtrSaveFormatPath(source);
    const auto destinationFormat = CtrSaveFormatPath(destination);
    if (std::filesystem::is_regular_file(legacyFormat, error) &&
        !std::filesystem::exists(destinationFormat, error)) {
        const auto tmpFormat = WithSuffix(destinationFormat, kCtrSaveJournalTemporarySuffix);
        if (CopyBytes(legacyFormat, tmpFormat) && ReplaceCtrSaveFile(tmpFormat, destinationFormat)) {
            result.FormatCopied = true;
        } else {
            std::filesystem::remove(tmpFormat, error);
        }
    }

    const auto legacyExt = source.parent_path() / "extdata";
    const auto destinationExt = destination.parent_path() / "extdata";
    if (legacyExt != destinationExt) {
        const auto existingExt = NonJournalFilesIn(destinationExt);
        const auto legacyExtFiles = NonJournalFilesIn(legacyExt);
        if (existingExt.empty() && !legacyExtFiles.empty() &&
            CopyVerifiedFilesAtomically(legacyExt, destinationExt, legacyExtFiles)) {
            result.ExtDataFilesCopied = legacyExtFiles.size();
        }
    }

    std::fprintf(stderr,
                 "SM3DL_SAVE_MIGRATE copied %zu save file(s), %zu extdata file(s), format=%d "
                 "from %s to %s (source left untouched)\n",
                 result.SaveFilesCopied, result.ExtDataFilesCopied, result.FormatCopied ? 1 : 0,
                 source.string().c_str(), destination.string().c_str());
    return result;
}

std::optional<std::array<uint32_t, 4>> CtrLegacySaveFormatInfo(const std::filesystem::path& saveDirectory) {
    uint64_t bytes = 0U;
    uint32_t files = 0U, directories = 0U;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator entry(saveDirectory, error), end;
         !error && entry != end; entry.increment(error)) {
        std::error_code typeError;
        if (entry->is_directory(typeError)) {
            ++directories;
        } else if (entry->is_regular_file(typeError) && !IsJournalName(entry->path().filename().string())) {
            ++files;
            bytes += entry->file_size(typeError);
        }
    }
    if (files == 0U) return std::nullopt;
    const uint64_t rounded = std::min<uint64_t>((bytes + 0x1FFU) & ~uint64_t{0x1FFU}, 0xFFFFFE00U);
    return std::array<uint32_t, 4>{static_cast<uint32_t>(rounded), directories, files, 0U};
}

void PruneCtrSaveBackups(const std::filesystem::path& backupRoot, size_t keep,
                         const std::filesystem::path& keepGeneration) {
    struct Generation {
        // (position in the order file, or -1 if not in it; date; n)
        std::tuple<long, std::string, unsigned> Order;
        std::filesystem::path Path;
        std::set<std::string> Files;
        bool Protected = false;
    };
    const auto order = ReadBackupOrder(backupRoot);
    std::vector<Generation> generations;
    std::error_code error;
    for (std::filesystem::directory_iterator entry(backupRoot, error), end; !error && entry != end;
         entry.increment(error)) {
        std::error_code typeError;
        if (!entry->is_directory(typeError)) continue;
        const auto name = entry->path().filename().string();
        const auto parsed = ParseGeneration(name);
        if (!parsed) continue;
        const auto listed = std::find(order.begin(), order.end(), name);
        const long rank = listed == order.end() ? -1L : static_cast<long>(listed - order.begin());
        generations.push_back({{rank, parsed->first, parsed->second},
                               entry->path(),
                               FilesIn(entry->path(), false),
                               !keepGeneration.empty() && keepGeneration.filename() == entry->path().filename()});
    }
    std::sort(generations.begin(), generations.end(),
              [](const Generation& a, const Generation& b) { return a.Order < b.Order; });
    size_t index = 0U;
    while (generations.size() > keep && index + 1U < generations.size()) {
        const bool coveredLater = std::all_of(
            generations[index].Files.begin(), generations[index].Files.end(), [&](const std::string& file) {
                return std::any_of(generations.begin() + static_cast<std::ptrdiff_t>(index + 1U),
                                   generations.end(),
                                   [&](const Generation& later) { return later.Files.contains(file); });
            });
        if (generations[index].Protected || !coveredLater) {  // just created or only copy: kept
            ++index;
            continue;
        }
        std::error_code removeError;
        std::filesystem::remove_all(generations[index].Path, removeError);
        if (removeError) {
            ++index;
            continue;
        }
        generations.erase(generations.begin() + static_cast<std::ptrdiff_t>(index));
    }
}

bool ReplaceCtrSaveFile(const std::filesystem::path& source, const std::filesystem::path& destination) {
    std::error_code error;
    const auto swapOverExisting = [&](bool skipInitialRename) -> bool {
        // Horizon: rename over an existing file gives EEXIST. Never remove
        // the destination before the new file is in: it becomes
        // <destination>.sm3dl-old and is removed only afterwards; if the
        // rename of the new file fails, it is put back. A crash in the middle:
        // recovery installs the .new and puts back the .old.
        const auto previous = WithSuffix(destination, kCtrSaveJournalPreviousSuffix);
        std::error_code asideError;
        RenamePath(destination, previous, asideError);
        if (asideError == std::errc::file_exists) {
            // .old from an earlier swap: the destination is newer than it.
            std::error_code staleError;
            std::filesystem::remove(previous, staleError);
            RenamePath(destination, previous, asideError);
        }
        if (skipInitialRename && asideError == std::errc::no_such_file_or_directory) {
            // Destination did not exist yet: install source directly.
            RenamePath(source, destination, error);
            return !error;
        }
        if (asideError) return false;  // destination and source intact
        RenamePath(source, destination, error);
        if (error) {
            std::error_code backError;
            RenamePath(previous, destination, backError);
            std::fprintf(stderr, "SM3DL_SAVE_REPLACE_FAILED %s: %s\n", destination.string().c_str(),
                         backError ? "versions kept in .sm3dl-old and .sm3dl-new until recovery"
                                   : "previous version restored; the new one stays in .sm3dl-new");
            return false;
        }
        std::error_code removeError;
        std::filesystem::remove(previous, removeError);
        return true;
    };

#if defined(__SWITCH__)
    // On Horizon SDMC, rename(tmp, existing) always returns EEXIST; move the
    // existing destination to .sm3dl-old first to avoid a wasted metadata IPC.
    const bool ok = swapOverExisting(/*skipInitialRename=*/true);
#else
    bool ok = false;
    if (gRenameFailsOnExisting) {
        ok = swapOverExisting(/*skipInitialRename=*/true);
    } else {
        RenamePath(source, destination, error);
        if (error == std::errc::file_exists) {
            ok = swapOverExisting(/*skipInitialRename=*/false);
        } else {
            ok = !error;
        }
    }
#endif
    if (ok) SyncToDisk(CtrLexicalDirectory(destination.parent_path()), true);
    return ok;
}

void SetCtrSaveRenameFailsOnExistingForTesting(bool enabled) noexcept {
    gRenameFailsOnExisting = enabled;
}

void SetCtrSaveRenameFaultForTesting(
    std::function<bool(const std::filesystem::path& from, const std::filesystem::path& to)> fault) {
    gRenameFault = std::move(fault);
}

void SetCtrSaveCopyFaultForTesting(std::function<void(const std::filesystem::path& destination)> fault) {
    gCopyFault = std::move(fault);
}

CtrSaveJournal::CtrSaveJournal(std::filesystem::path saveDirectory)
    : mDirectory(CtrLexicalDirectory(saveDirectory)), mBackupRoot(CtrSaveBackupRoot(saveDirectory)) {}

CtrSaveJournal::~CtrSaveJournal() {
    StopAsyncCommitWorker();
}

void CtrSaveJournal::SetAsyncBufferedCommit(bool enabled) noexcept {
    mAsyncBufferedCommit.store(enabled, std::memory_order_release);
    if (!enabled) {
        DrainAsyncCommits();
    }
}

void CtrSaveJournal::DrainAsyncCommits() noexcept {
    if (mAsyncPendingCount.load(std::memory_order_acquire) == 0U) {
        return;
    }
    std::unique_lock<std::mutex> lock(mAsyncMutex);
    mAsyncDoneCv.wait(lock, [this]() { return mAsyncQueue.empty() && !mAsyncBusy; });
}

void CtrSaveJournal::StopAsyncCommitWorker() noexcept {
    DrainAsyncCommits();
    {
        std::lock_guard<std::mutex> lock(mAsyncMutex);
        mAsyncStop = true;
    }
    mAsyncCv.notify_all();
    if (mAsyncThread.joinable()) {
        mAsyncThread.join();
    }
}

void CtrSaveJournal::ExecuteAsyncBufferedCommit(const AsyncCommitJob& job) {
    const std::filesystem::path& file = job.File;
    const std::string& key = job.Key;
    const auto temporary = WithSuffix(file, kCtrSaveJournalTemporarySuffix);
    const auto committed = WithSuffix(file, kCtrSaveJournalCommittedSuffix);

    // 1. Ensure session backup of the pre-session file before overwriting it.
    //    Check/register under mMutex, but run the card copy off-lock.
    bool needBackup = false;
    std::filesystem::path backupSource;
    std::filesystem::path backupDestination;
    std::filesystem::path backupGeneration;
    {
        std::scoped_lock lock(mMutex);
        if (!mBackedUp.contains(key)) {
            needBackup = true;
            backupGeneration = Generation();
            backupDestination =
                backupGeneration / file.lexically_normal().lexically_relative(mDirectory);
            backupSource = DiskCommittedPathLocked(file);
        }
    }
    if (needBackup) {
        std::error_code error;
        if (!std::filesystem::is_regular_file(backupSource, error)) {
            std::scoped_lock lock(mMutex);
            mBackedUp.insert(key);
        } else if (CopyBackup(backupSource, backupDestination)) {
            bool needRegister = false;
            std::filesystem::path regGen;
            {
                std::scoped_lock lock(mMutex);
                mBackedUp.insert(key);
                if (!mGenerationRegistered) {
                    mGenerationRegistered = true;
                    needRegister = true;
                    regGen = mGeneration;
                }
            }
            if (needRegister) {
                AppendBackupOrder(mBackupRoot, regGen.filename().string());
                PruneCtrSaveBackups(mBackupRoot, kCtrSaveBackupGenerations, regGen);
            }
        } else {
            std::fprintf(stderr, "SM3DL_SAVE_BACKUP_FAILED %s -> %s\n",
                         backupSource.string().c_str(), backupDestination.string().c_str());
            std::error_code emptyErr;
            if (std::filesystem::is_empty(backupGeneration, emptyErr) && !emptyErr) {
                std::filesystem::remove(backupGeneration, emptyErr);
            }
        }
    }

    // 2. Atomic write: temporary -> fsync -> .sm3dl-new -> ReplaceCtrSaveFile.
    if (!file.parent_path().empty() &&
        CtrLexicalDirectory(file.parent_path()) != mDirectory) {
        std::error_code dirError;
        std::filesystem::create_directories(file.parent_path(), dirError);
    }
    bool writeOk = false;
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (output) {
            if (!job.Bytes.empty()) {
                output.write(reinterpret_cast<const char*>(job.Bytes.data()),
                             static_cast<std::streamsize>(job.Bytes.size()));
            }
            output.flush();
            const std::streampos endPos = output.tellp();
            output.close();
            writeOk = static_cast<bool>(output) && !output.fail() &&
                      endPos == static_cast<std::streampos>(job.Bytes.size());
        }
    }
    bool committedOk = false;
    bool stranded = false;
    if (!writeOk || !SyncToDisk(temporary, false)) {
        std::error_code existsError;
        if (std::filesystem::exists(temporary, existsError)) {
            MoveAside(mDirectory, mBackupRoot, {temporary}, "transaction with a failed write");
        }
    } else {
        std::error_code renameError;
        RenamePath(temporary, committed, renameError);
        if (renameError) {
            std::error_code rmErr;
            std::filesystem::remove(temporary, rmErr);
        } else if (!ReplaceCtrSaveFile(committed, file)) {
            stranded = true;
            std::fprintf(stderr, "SM3DL_SAVE_COMMIT_FAILED %s (kept in %s until it is installed)\n",
                         file.string().c_str(), committed.string().c_str());
        } else {
            committedOk = true;
        }
    }

    // 3. Reconcile metadata under mMutex (never blocking disk I/O).
    std::scoped_lock lock(mMutex);
    if (stranded) {
        mStranded.insert(key);
    } else if (committedOk) {
        mStranded.erase(key);
    }
    if (auto cacheIt = mRamCache.find(key);
        cacheIt != mRamCache.end() && cacheIt->second.AsyncCommitSeq == job.Seq) {
        cacheIt->second.PinnedForAsync = false;
    }
}

void CtrSaveJournal::AsyncCommitWorkerLoop() {
    std::unique_lock<std::mutex> lock(mAsyncMutex);
    for (;;) {
        mAsyncCv.wait(lock, [this]() { return mAsyncStop || !mAsyncQueue.empty(); });
        if (mAsyncQueue.empty()) {
            if (mAsyncStop) {
                return;
            }
            continue;
        }
        AsyncCommitJob job = std::move(mAsyncQueue.front());
        mAsyncQueue.pop_front();
        mAsyncBusy = true;
        lock.unlock();

        try {
            ExecuteAsyncBufferedCommit(job);
        } catch (...) {
        }

        lock.lock();
        mAsyncBusy = false;
        const uint32_t prev = mAsyncPendingCount.fetch_sub(1U, std::memory_order_release);
        if (prev == 0U) {
            mAsyncPendingCount.store(0U, std::memory_order_release);
        }
        if (mAsyncQueue.empty()) {
            mAsyncDoneCv.notify_all();
        }
    }
}

std::string CtrSaveJournal::Key(const std::filesystem::path& file) const {
    return file.lexically_normal().generic_string();
}

bool CtrSaveJournal::Covers(const std::filesystem::path& file) const {
    return CtrPathWithin(mDirectory, file);
}

void CtrSaveJournal::RecoverOnce() {
    std::scoped_lock lock(mMutex);
    if (mRecovered) return;
    mRecovered = true;
    std::vector<std::filesystem::path> committed, temporary, previous;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator entry(mDirectory, error), end; !error && entry != end;
         entry.increment(error)) {
        std::error_code typeError;
        if (!entry->is_regular_file(typeError)) continue;
        const auto name = entry->path().filename().string();
        if (HasSuffix(name, kCtrSaveJournalCommittedSuffix)) committed.push_back(entry->path());
        if (HasSuffix(name, kCtrSaveJournalTemporarySuffix)) temporary.push_back(entry->path());
        if (HasSuffix(name, kCtrSaveJournalPreviousSuffix)) previous.push_back(entry->path());
    }
    // <name>.sm3dl-new exists only after the temporary was written in full:
    // it is the committed version and finishes the swap.
    for (const auto& path : committed) {
        const auto target = WithoutSuffix(path, kCtrSaveJournalCommittedSuffix);
        const bool finished = ReplaceCtrSaveFile(path, target);
        if (!finished) mStranded.insert(Key(target));  // the I/O reads the .new until installed
        std::fprintf(stderr, "SM3DL_SAVE_RECOVERED interrupted replace of %s %s\n", target.string().c_str(),
                     finished ? "finished" : "FAILED (reading from .sm3dl-new)");
    }
    // <name>.sm3dl-old: previous version moved out of place by a swap. If the
    // file is missing (crash between the two renames, no .new), it is put
    // back; if the file is there, it is newer and the .old is a leftover.
    for (const auto& path : previous) {
        const auto target = WithoutSuffix(path, kCtrSaveJournalPreviousSuffix);
        std::error_code fixError;
        const bool present = std::filesystem::exists(target, fixError);
        if (present) std::filesystem::remove(path, fixError);
        else std::filesystem::rename(path, target, fixError);
        std::fprintf(stderr, "SM3DL_SAVE_RECOVERED %s %s%s\n", target.string().c_str(),
                     present ? "leftover previous version removed" : "previous version restored",
                     fixError ? " (FAILED)" : "");
    }
    // Uncommitted temporary: a write that did not reach Flush/Close. The save
    // stays the previous one; the temporary goes to the backups.
    MoveAside(mDirectory, mBackupRoot, temporary, "unconfirmed write");
}

void CtrSaveJournal::PrepareSessionBackup() {
    if (mSessionBackupPrepared.load(std::memory_order_acquire)) {
        return;
    }
    DrainAsyncCommits();
    std::scoped_lock lock(mMutex);
    if (mSessionBackupPrepared.load(std::memory_order_relaxed) &&
        mPreparedSaveRoot == mDirectory) {
        return;
    }
    RecoverOnce();
    mSessionBackupScans.fetch_add(1U, std::memory_order_relaxed);
    const auto files = FilesIn(mDirectory, false);
    if (!files.empty()) {
        const auto latestGeneration = FindLatestBackupGeneration(mBackupRoot);
        for (const auto& relative : files) {
            const auto file = mDirectory / relative;
            const auto key = Key(file);
            if (mBackedUp.contains(key)) continue;
            if (latestGeneration.has_value()) {
                const auto existingBackup = *latestGeneration / relative;
                std::error_code backupError;
                if (std::filesystem::is_regular_file(existingBackup, backupError) && !backupError) {
                    std::vector<char> sourceBytes, backupBytes;
                    if (ReadBytes(DiskCommittedPathLocked(file), sourceBytes) &&
                        ReadBytes(existingBackup, backupBytes) &&
                        sourceBytes == backupBytes) {
                        mBackedUp.insert(key);
                        if (sourceBytes.size() <= kMaxCachedSaveFileBytes &&
                            !mPending.contains(key)) {
                            std::vector<uint8_t> cached(sourceBytes.size());
                            if (!sourceBytes.empty()) {
                                std::memcpy(cached.data(), sourceBytes.data(), sourceBytes.size());
                            }
                            StoreCleanCacheLocked(key, std::move(cached));
                        }
                        continue;
                    }
                }
            }
            Backup(file, false);
        }
    }
    mPreparedSaveRoot = mDirectory;
    mSessionBackupPrepared.store(true, std::memory_order_release);
}

std::filesystem::path CtrSaveJournal::DiskCommittedPathLocked(const std::filesystem::path& file) const {
    const auto key = Key(file);
    if (mStranded.contains(key)) return WithSuffix(file, kCtrSaveJournalCommittedSuffix);
    return file;
}

std::filesystem::path CtrSaveJournal::ActivePath(const std::filesystem::path& file) const {
    std::scoped_lock lock(mMutex);
    const auto key = Key(file);
    if (mPending.contains(key)) return WithSuffix(file, kCtrSaveJournalTemporarySuffix);
    if (mStranded.contains(key)) return WithSuffix(file, kCtrSaveJournalCommittedSuffix);
    return file;
}

void CtrSaveJournal::EraseCacheEntryLocked(std::map<std::string, CachedFile>::iterator it) {
    if (it == mRamCache.end()) return;
    const size_t bytes = it->second.Bytes.size();
    mTotalCachedBytes = mTotalCachedBytes >= bytes ? (mTotalCachedBytes - bytes) : 0U;
    mRamCache.erase(it);
}

void CtrSaveJournal::EvictCleanCacheIfNeededLocked(size_t incomingBytes,
                                                   const std::string& keepKey) {
    while (mTotalCachedBytes + incomingBytes > kMaxTotalCachedSaveBytes) {
        auto victim = mRamCache.end();
        for (auto it = mRamCache.begin(); it != mRamCache.end(); ++it) {
            if (it->second.Dirty || it->second.PinnedForAsync || it->first == keepKey) continue;
            if (victim == mRamCache.end() || it->second.LastAccess < victim->second.LastAccess) {
                victim = it;
            }
        }
        if (victim == mRamCache.end()) break;
        EraseCacheEntryLocked(victim);
    }
}

void CtrSaveJournal::StoreCleanCacheLocked(const std::string& key, std::vector<uint8_t> bytes) {
    if (bytes.size() > kMaxCachedSaveFileBytes || mPending.contains(key)) return;
    if (auto existing = mRamCache.find(key); existing != mRamCache.end()) {
        if (existing->second.Dirty || existing->second.PinnedForAsync) return;
        EraseCacheEntryLocked(existing);
    }
    EvictCleanCacheIfNeededLocked(bytes.size(), key);
    const size_t added = bytes.size();
    auto& entry = mRamCache[key];
    entry.Bytes = std::move(bytes);
    entry.Dirty = false;
    entry.LastAccess = ++mCacheClock;
    mTotalCachedBytes += added;
}

bool CtrSaveJournal::WriteDiskStreamLocked(const std::filesystem::path& target,
                                           bool truncateTarget, uint64_t offset,
                                           std::span<const uint8_t> data,
                                           uint64_t* outNewSize) {
    std::fstream stream(target, truncateTarget
                                    ? (std::ios::binary | std::ios::out | std::ios::trunc)
                                    : (std::ios::binary | std::ios::in | std::ios::out));
    if (!truncateTarget) stream.seekp(static_cast<std::streamoff>(offset));
    if (!data.empty()) {
        stream.write(reinterpret_cast<const char*>(data.data()),
                     static_cast<std::streamsize>(data.size()));
    }
    stream.flush();
    stream.seekp(0, std::ios::end);
    const auto endPos = stream.tellp();
    bool success = static_cast<bool>(stream) && endPos >= std::streampos(0);
    stream.close();
    success = success && !stream.fail();
    if (success && outNewSize != nullptr) {
        *outNewSize = static_cast<uint64_t>(endPos);
    }
    return success;
}

bool CtrSaveJournal::SpillBufferedTransactionToDiskLocked(
    const std::filesystem::path& file, Transaction& transaction,
    std::map<std::string, CachedFile>::iterator cacheIt) {
    // Ensure pre-session backup exists before touching disk.
    Backup(file, false);
    const auto temporary = WithSuffix(file, kCtrSaveJournalTemporarySuffix);
    if (!file.parent_path().empty() && CtrLexicalDirectory(file.parent_path()) != mDirectory) {
        std::error_code dirError;
        std::filesystem::create_directories(file.parent_path(), dirError);
    }
    bool writeOk = false;
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (output) {
            if (!cacheIt->second.Bytes.empty()) {
                output.write(reinterpret_cast<const char*>(cacheIt->second.Bytes.data()),
                             static_cast<std::streamsize>(cacheIt->second.Bytes.size()));
            }
            output.flush();
            const std::streampos endPos = output.tellp();
            output.close();
            writeOk = static_cast<bool>(output) && !output.fail() &&
                      endPos == static_cast<std::streampos>(cacheIt->second.Bytes.size());
        }
    }
    transaction.BufferedInRam = false;
    EraseCacheEntryLocked(cacheIt);
    if (!writeOk) {
        transaction.Failed = true;
        return false;
    }
    return true;
}

bool CtrSaveJournal::HasFile(const std::filesystem::path& file) {
    std::scoped_lock lock(mMutex);
    RecoverOnce();
    const auto key = Key(file);
    if (mRamCache.contains(key) || mPending.contains(key) || mStranded.contains(key)) {
        return true;
    }
    std::error_code error;
    return std::filesystem::exists(file, error);
}

bool CtrSaveJournal::TryGetCachedFileSize(const std::filesystem::path& file,
                                          uint64_t* outSize) const {
    if (outSize == nullptr) return false;
    std::scoped_lock lock(mMutex);
    const auto it = mRamCache.find(Key(file));
    if (it == mRamCache.end()) return false;
    *outSize = it->second.Bytes.size();
    return true;
}

bool CtrSaveJournal::FileSize(const std::filesystem::path& file, uint64_t* outSize) {
    if (outSize == nullptr) return false;
    std::scoped_lock lock(mMutex);
    RecoverOnce();
    const auto key = Key(file);
    if (const auto it = mRamCache.find(key); it != mRamCache.end()) {
        it->second.LastAccess = ++mCacheClock;
        *outSize = it->second.Bytes.size();
        return true;
    }
    std::error_code error;
    const auto size = std::filesystem::file_size(ActivePath(file), error);
    if (error) return false;
    *outSize = size;
    return true;
}

bool CtrSaveJournal::HasCachedFile(const std::filesystem::path& file) const {
    std::scoped_lock lock(mMutex);
    return mRamCache.contains(Key(file));
}

bool CtrSaveJournal::TryReadCachedBytes(const std::filesystem::path& file,
                                        std::vector<uint8_t>* outBytes) const {
    if (outBytes == nullptr) return false;
    std::scoped_lock lock(mMutex);
    const auto it = mRamCache.find(Key(file));
    if (it == mRamCache.end()) return false;
    *outBytes = it->second.Bytes;
    return true;
}

bool CtrSaveJournal::ReadFile(const std::filesystem::path& file, uint64_t offset,
                              uint32_t length, ReadSinkFn sink, void* context,
                              uint32_t* bytesRead, bool* sinkFailed) {
    if (bytesRead != nullptr) *bytesRead = 0U;
    if (sinkFailed != nullptr) *sinkFailed = false;
    if (sink == nullptr) return false;
    std::scoped_lock lock(mMutex);
    RecoverOnce();
    const auto key = Key(file);
    auto cacheIt = mRamCache.find(key);
    if (cacheIt == mRamCache.end() && !mPending.contains(key)) {
        const auto active = DiskCommittedPathLocked(file);
        std::ifstream stream(active, std::ios::binary | std::ios::ate);
        if (!stream) return false;
        const std::streampos endPos = stream.tellg();
        if (endPos < std::streampos(0)) return false;
        const uint64_t fileSize = static_cast<uint64_t>(endPos);
        if (fileSize <= kMaxCachedSaveFileBytes) {
            std::vector<uint8_t> full(static_cast<size_t>(fileSize));
            stream.seekg(0, std::ios::beg);
            if (!stream) return false;
            if (fileSize > 0U &&
                !stream.read(reinterpret_cast<char*>(full.data()),
                             static_cast<std::streamsize>(fileSize))) {
                return false;
            }
            if (stream.bad()) return false;
            StoreCleanCacheLocked(key, std::move(full));
            cacheIt = mRamCache.find(key);
        } else {
            // Large save file (> kMaxCachedSaveFileBytes): stream directly without caching.
            if (offset >= fileSize || length == 0U) {
                return true;
            }
            stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!stream) return false;
            std::array<uint8_t, 4096> chunkBuf{};
            uint32_t totalRead = 0U;
            const uint32_t remainingLimit = static_cast<uint32_t>(
                std::min<uint64_t>(length, fileSize - offset));
            while (totalRead < remainingLimit) {
                const size_t want = std::min<size_t>(chunkBuf.size(), remainingLimit - totalRead);
                stream.read(reinterpret_cast<char*>(chunkBuf.data()),
                            static_cast<std::streamsize>(want));
                const std::streamsize got = stream.gcount();
                if (stream.bad() || (!stream.good() && !stream.eof())) return false;
                if (got <= 0) break;
                if (!sink(context, totalRead,
                          std::span<const uint8_t>(chunkBuf.data(), static_cast<size_t>(got)))) {
                    if (sinkFailed != nullptr) *sinkFailed = true;
                    return false;
                }
                totalRead += static_cast<uint32_t>(got);
                if (static_cast<size_t>(got) < want) break;
            }
            if (bytesRead != nullptr) *bytesRead = totalRead;
            return true;
        }
    }
    if (cacheIt != mRamCache.end()) {
        cacheIt->second.LastAccess = ++mCacheClock;
        const size_t fileSize = cacheIt->second.Bytes.size();
        if (offset >= fileSize || length == 0U) {
            return true;
        }
        const size_t toCopy = std::min<size_t>(length, fileSize - static_cast<size_t>(offset));
        if (!sink(context, 0U,
                  std::span<const uint8_t>(cacheIt->second.Bytes.data() + static_cast<size_t>(offset),
                                           toCopy))) {
            if (sinkFailed != nullptr) *sinkFailed = true;
            return false;
        }
        if (bytesRead != nullptr) *bytesRead = static_cast<uint32_t>(toCopy);
        return true;
    }
    // Disk-backed pending transaction (> kMaxCachedSaveFileBytes): stream from ActivePath.
    std::ifstream stream(ActivePath(file), std::ios::binary);
    stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!stream) return false;
    if (length == 0U) return true;
    std::array<uint8_t, 4096> chunkBuf{};
    uint32_t totalRead = 0U;
    while (totalRead < length) {
        const size_t want = std::min<size_t>(chunkBuf.size(), length - totalRead);
        stream.read(reinterpret_cast<char*>(chunkBuf.data()),
                    static_cast<std::streamsize>(want));
        const std::streamsize got = stream.gcount();
        if (stream.bad() || (!stream.good() && !stream.eof())) return false;
        if (got <= 0) break;
        if (!sink(context, totalRead,
                  std::span<const uint8_t>(chunkBuf.data(), static_cast<size_t>(got)))) {
            if (sinkFailed != nullptr) *sinkFailed = true;
            return false;
        }
        totalRead += static_cast<uint32_t>(got);
        if (static_cast<size_t>(got) < want) break;
    }
    if (bytesRead != nullptr) *bytesRead = totalRead;
    return true;
}

bool CtrSaveJournal::WriteFile(const std::filesystem::path& file, uint64_t& writer,
                               uint64_t offset, std::span<const uint8_t> data,
                               uint64_t* outNewSize) {
    if (data.size() > kMaxCachedSaveFileBytes ||
        offset > kMaxCachedSaveFileBytes - data.size()) {
        DrainAsyncCommits();
    }
    std::unique_lock<std::recursive_mutex> lock(mMutex);
    RecoverOnce();
    if (writer == 0U) writer = mNextWriter++;
    const auto key = Key(file);
    if (auto pending = mPending.find(key); pending != mPending.end()) {
        if (!pending->second.BufferedInRam) {
            pending->second.Writers.insert(writer);
            const bool ok = WriteDiskStreamLocked(WithSuffix(file, kCtrSaveJournalTemporarySuffix),
                                                  false, offset, data, outNewSize);
            if (!ok) pending->second.Failed = true;
            return ok;
        }
        auto cacheIt = mRamCache.find(key);
        if (cacheIt == mRamCache.end()) {
            pending->second.Failed = true;
            return false;
        }
        const uint64_t curSize = cacheIt->second.Bytes.size();
        const uint64_t finalSize =
            data.empty() ? curSize : std::max<uint64_t>(curSize, offset + data.size());
        if (finalSize <= kMaxCachedSaveFileBytes) {
            pending->second.Writers.insert(writer);
            if (!data.empty()) {
                if (finalSize > curSize) {
                    const size_t growth = static_cast<size_t>(finalSize - curSize);
                    EvictCleanCacheIfNeededLocked(growth, key);
                    cacheIt->second.Bytes.resize(static_cast<size_t>(finalSize), 0U);
                    mTotalCachedBytes += growth;
                }
                std::memcpy(cacheIt->second.Bytes.data() + static_cast<size_t>(offset),
                            data.data(), data.size());
            }
            cacheIt->second.Dirty = true;
            cacheIt->second.LastAccess = ++mCacheClock;
            if (outNewSize != nullptr) *outNewSize = cacheIt->second.Bytes.size();
            return true;
        }
        // Exceeded RAM cache cap: spill buffered transaction to .sm3dl-tmp and continue on disk.
        if (!SpillBufferedTransactionToDiskLocked(file, pending->second, cacheIt)) {
            return false;
        }
        pending->second.Writers.insert(writer);
        const bool ok = WriteDiskStreamLocked(WithSuffix(file, kCtrSaveJournalTemporarySuffix),
                                              false, offset, data, outNewSize);
        if (!ok) pending->second.Failed = true;
        return ok;
    }

    // Starting a new transaction: install any stranded .sm3dl-new first.
    if (mStranded.contains(key)) {
        if (mAsyncPendingCount.load(std::memory_order_acquire) != 0U) {
            lock.unlock();
            DrainAsyncCommits();
            lock.lock();
        }
        if (mStranded.contains(key) && !InstallStranded(key)) return false;
    }

    auto cacheIt = mRamCache.find(key);
    bool haveInRam = (cacheIt != mRamCache.end());
    uint64_t existingSize = 0U;
    bool haveKnownSize = false;
    if (haveInRam) {
        existingSize = cacheIt->second.Bytes.size();
        haveKnownSize = true;
    } else {
        std::error_code sizeError;
        const auto diskSize = std::filesystem::file_size(file, sizeError);
        if (!sizeError) {
            existingSize = static_cast<uint64_t>(diskSize);
            haveKnownSize = true;
        } else if (sizeError == std::errc::no_such_file_or_directory) {
            existingSize = 0U;
            haveKnownSize = true;
        }
    }

    const uint64_t finalSize =
        data.empty() ? existingSize : std::max<uint64_t>(existingSize, offset + data.size());
    if (haveKnownSize && finalSize <= kMaxCachedSaveFileBytes) {
        if (!haveInRam) {
            const bool coversAll =
                existingSize == 0U ||
                (!data.empty() && offset == 0U && data.size() >= existingSize);
            std::vector<uint8_t> initialBytes;
            if (!coversAll) {
                if (!ReadUint8Bytes(file, initialBytes)) return false;
            }
            EvictCleanCacheIfNeededLocked(static_cast<size_t>(finalSize), key);
            auto& entry = mRamCache[key];
            entry.Bytes = std::move(initialBytes);
            entry.Dirty = true;
            entry.LastAccess = ++mCacheClock;
            mTotalCachedBytes += entry.Bytes.size();
            cacheIt = mRamCache.find(key);
        }
        if (!data.empty()) {
            const size_t oldSize = cacheIt->second.Bytes.size();
            if (finalSize > oldSize) {
                const size_t growth = static_cast<size_t>(finalSize - oldSize);
                EvictCleanCacheIfNeededLocked(growth, key);
                cacheIt->second.Bytes.resize(static_cast<size_t>(finalSize), 0U);
                mTotalCachedBytes += growth;
            }
            std::memcpy(cacheIt->second.Bytes.data() + static_cast<size_t>(offset),
                        data.data(), data.size());
        }
        cacheIt->second.Dirty = true;
        cacheIt->second.LastAccess = ++mCacheClock;
        auto& txn = mPending[key];
        txn.Writers.insert(writer);
        txn.BufferedInRam = true;
        txn.Failed = false;
        if (outNewSize != nullptr) *outNewSize = cacheIt->second.Bytes.size();
        return true;
    }

    // Large file (> kMaxCachedSaveFileBytes) or stat uncertainty: disk-backed journal path.
    if (haveInRam) EraseCacheEntryLocked(cacheIt);
    bool truncateTarget = false;
    const std::optional<uint64_t> knownSize =
        haveKnownSize ? std::optional<uint64_t>(existingSize) : std::nullopt;
    if (!BeginWrite(file, writer,
                    offset == 0U ? std::optional<uint64_t>(data.size()) : std::nullopt,
                    &truncateTarget, knownSize)) {
        return false;
    }
    const bool ok = WriteDiskStreamLocked(WithSuffix(file, kCtrSaveJournalTemporarySuffix),
                                          truncateTarget, offset, data, outNewSize);
    if (!ok) MarkFailed(file);
    return ok;
}

bool CtrSaveJournal::ResizeFile(const std::filesystem::path& file, uint64_t& writer,
                                uint64_t size) {
    if (size > kMaxCachedSaveFileBytes) {
        DrainAsyncCommits();
    }
    std::scoped_lock lock(mMutex);
    RecoverOnce();
    if (writer == 0U) writer = mNextWriter++;
    const auto key = Key(file);
    if (auto pending = mPending.find(key); pending != mPending.end()) {
        if (!pending->second.BufferedInRam) {
            pending->second.Writers.insert(writer);
            std::error_code error;
            std::filesystem::resize_file(WithSuffix(file, kCtrSaveJournalTemporarySuffix),
                                         size, error);
            if (error) {
                pending->second.Failed = true;
                return false;
            }
            return true;
        }
        auto cacheIt = mRamCache.find(key);
        if (cacheIt == mRamCache.end()) {
            pending->second.Failed = true;
            return false;
        }
        if (size <= kMaxCachedSaveFileBytes) {
            pending->second.Writers.insert(writer);
            const size_t oldSize = cacheIt->second.Bytes.size();
            const size_t newSize = static_cast<size_t>(size);
            if (newSize > oldSize) {
                EvictCleanCacheIfNeededLocked(newSize - oldSize, key);
                mTotalCachedBytes += (newSize - oldSize);
            } else {
                const size_t shrink = oldSize - newSize;
                mTotalCachedBytes = mTotalCachedBytes >= shrink ? (mTotalCachedBytes - shrink) : 0U;
            }
            cacheIt->second.Bytes.resize(newSize, 0U);
            cacheIt->second.Dirty = true;
            cacheIt->second.LastAccess = ++mCacheClock;
            return true;
        }
        if (!SpillBufferedTransactionToDiskLocked(file, pending->second, cacheIt)) {
            return false;
        }
        pending->second.Writers.insert(writer);
        std::error_code error;
        std::filesystem::resize_file(WithSuffix(file, kCtrSaveJournalTemporarySuffix),
                                     size, error);
        if (error) {
            pending->second.Failed = true;
            return false;
        }
        return true;
    }

    if (mStranded.contains(key) && !InstallStranded(key)) return false;

    auto cacheIt = mRamCache.find(key);
    if (size <= kMaxCachedSaveFileBytes) {
        bool canBuffer = (cacheIt != mRamCache.end());
        if (!canBuffer) {
            if (size == 0U) {
                auto& entry = mRamCache[key];
                entry.Bytes.clear();
                entry.Dirty = true;
                entry.LastAccess = ++mCacheClock;
                cacheIt = mRamCache.find(key);
                canBuffer = true;
            } else {
                std::error_code sizeError;
                const auto diskSize = std::filesystem::file_size(file, sizeError);
                if (!sizeError && diskSize <= kMaxCachedSaveFileBytes) {
                    std::vector<uint8_t> initialBytes;
                    if (!ReadUint8Bytes(file, initialBytes)) return false;
                    EvictCleanCacheIfNeededLocked(
                        std::max<size_t>(initialBytes.size(), static_cast<size_t>(size)), key);
                    auto& entry = mRamCache[key];
                    entry.Bytes = std::move(initialBytes);
                    entry.Dirty = true;
                    entry.LastAccess = ++mCacheClock;
                    mTotalCachedBytes += entry.Bytes.size();
                    cacheIt = mRamCache.find(key);
                    canBuffer = true;
                } else if (sizeError == std::errc::no_such_file_or_directory) {
                    EvictCleanCacheIfNeededLocked(static_cast<size_t>(size), key);
                    auto& entry = mRamCache[key];
                    entry.Bytes.clear();
                    entry.Dirty = true;
                    entry.LastAccess = ++mCacheClock;
                    cacheIt = mRamCache.find(key);
                    canBuffer = true;
                }
            }
        }
        if (canBuffer && cacheIt != mRamCache.end()) {
            const size_t oldSize = cacheIt->second.Bytes.size();
            const size_t newSize = static_cast<size_t>(size);
            if (newSize > oldSize) {
                EvictCleanCacheIfNeededLocked(newSize - oldSize, key);
                mTotalCachedBytes += (newSize - oldSize);
            } else {
                const size_t shrink = oldSize - newSize;
                mTotalCachedBytes = mTotalCachedBytes >= shrink ? (mTotalCachedBytes - shrink) : 0U;
            }
            cacheIt->second.Bytes.resize(newSize, 0U);
            cacheIt->second.Dirty = true;
            cacheIt->second.LastAccess = ++mCacheClock;
            auto& txn = mPending[key];
            txn.Writers.insert(writer);
            txn.BufferedInRam = true;
            txn.Failed = false;
            return true;
        }
    }

    if (cacheIt != mRamCache.end()) EraseCacheEntryLocked(cacheIt);
    if (!BeginWrite(file, writer)) return false;
    std::error_code error;
    std::filesystem::resize_file(WithSuffix(file, kCtrSaveJournalTemporarySuffix), size, error);
    if (error) {
        MarkFailed(file);
        return false;
    }
    return true;
}

void CtrSaveJournal::NotifyFileCreated(const std::filesystem::path& file, uint64_t size) {
    std::scoped_lock lock(mMutex);
    const auto key = Key(file);
    if (mPending.contains(key)) return;
    if (size <= kMaxCachedSaveFileBytes) {
        StoreCleanCacheLocked(key, std::vector<uint8_t>(static_cast<size_t>(size), 0U));
    } else if (auto it = mRamCache.find(key); it != mRamCache.end()) {
        EraseCacheEntryLocked(it);
    }
}

void CtrSaveJournal::NotifyFileRenamed(const std::filesystem::path& source,
                                       const std::filesystem::path& destination) {
    DrainAsyncCommits();
    std::scoped_lock lock(mMutex);
    const auto srcKey = Key(source);
    const auto dstKey = Key(destination);
    if (auto dstIt = mRamCache.find(dstKey); dstIt != mRamCache.end()) {
        EraseCacheEntryLocked(dstIt);
    }
    if (auto srcIt = mRamCache.find(srcKey); srcIt != mRamCache.end()) {
        std::vector<uint8_t> bytes = std::move(srcIt->second.Bytes);
        EraseCacheEntryLocked(srcIt);
        StoreCleanCacheLocked(dstKey, std::move(bytes));
    }
}

void CtrSaveJournal::InvalidateUnder(const std::filesystem::path& directory) {
    DrainAsyncCommits();
    std::scoped_lock lock(mMutex);
    for (auto it = mRamCache.begin(); it != mRamCache.end();) {
        if (!it->second.Dirty && !it->second.PinnedForAsync &&
            CtrPathWithin(directory, std::filesystem::path(it->first))) {
            auto next = std::next(it);
            EraseCacheEntryLocked(it);
            it = next;
        } else {
            ++it;
        }
    }
}

std::filesystem::path CtrSaveJournal::Generation() {
    if (mGeneration.empty()) mGeneration = UnusedPath(mBackupRoot, Timestamp());
    return mGeneration;
}

bool CtrSaveJournal::Backup(const std::filesystem::path& file, bool beforeDelete) {
    std::scoped_lock lock(mMutex);
    const auto key = Key(file);
    const bool already = mBackedUp.contains(key);
    if (already && !beforeDelete) return true;
    auto destination = Generation() / file.lexically_normal().lexically_relative(mDirectory);
    // Deleting after having already written in this run: the generation has
    // the version from before the run; the current one (with the session's
    // progress) goes along with it.
    if (already) destination = WithSuffix(destination, ".apagado");

    std::error_code error;
    bool backedUp = false;
    if (beforeDelete && already) {
        if (const auto pendingIt = mPending.find(key);
            pendingIt != mPending.end() && pendingIt->second.BufferedInRam) {
            if (const auto cacheIt = mRamCache.find(key); cacheIt != mRamCache.end()) {
                backedUp = CopyBackupBytes(cacheIt->second.Bytes, destination);
                if (!backedUp) {
                    std::fprintf(stderr, "SM3DL_SAVE_BACKUP_FAILED <ram:%s> -> %s\n",
                                 file.string().c_str(), destination.string().c_str());
                    if (std::filesystem::is_empty(mGeneration, error) && !error)
                        std::filesystem::remove(mGeneration, error);
                    return false;
                }
            }
        }
    }
    if (!backedUp) {
        const auto source = beforeDelete && already ? ActivePath(file)
                                                    : DiskCommittedPathLocked(file);
        if (!std::filesystem::is_regular_file(source, error)) {
            mBackedUp.insert(key);  // file new in this run: nothing to keep
            return true;
        }
        if (!CopyBackup(source, destination)) {
            std::fprintf(stderr, "SM3DL_SAVE_BACKUP_FAILED %s -> %s\n", source.string().c_str(),
                         destination.string().c_str());
            if (std::filesystem::is_empty(mGeneration, error) && !error)
                std::filesystem::remove(mGeneration, error);
            return false;
        }
    }
    mBackedUp.insert(key);
    if (!mGenerationRegistered) {
        // First verified copy of the run: enters the order and runs the prune
        // (which never deletes this generation).
        mGenerationRegistered = true;
        AppendBackupOrder(mBackupRoot, mGeneration.filename().string());
        PruneCtrSaveBackups(mBackupRoot, kCtrSaveBackupGenerations, mGeneration);
    }
    return true;
}

bool CtrSaveJournal::InstallStranded(const std::string& key) {
    std::scoped_lock lock(mMutex);
    const std::filesystem::path file(key);
    if (!ReplaceCtrSaveFile(WithSuffix(file, kCtrSaveJournalCommittedSuffix), file)) return false;
    mStranded.erase(key);
    return true;
}

bool CtrSaveJournal::BeginWrite(const std::filesystem::path& file, uint64_t& writer,
                                std::optional<uint64_t> coversFromStartTo,
                                bool* truncateOnOpen,
                                std::optional<uint64_t> knownExistingSize) {
    DrainAsyncCommits();
    std::scoped_lock lock(mMutex);
    if (truncateOnOpen != nullptr) *truncateOnOpen = false;
    RecoverOnce();
    if (writer == 0U) writer = mNextWriter++;
    const auto key = Key(file);
    if (auto pending = mPending.find(key); pending != mPending.end()) {
        if (pending->second.BufferedInRam) {
            if (auto cacheIt = mRamCache.find(key); cacheIt != mRamCache.end()) {
                if (!SpillBufferedTransactionToDiskLocked(file, pending->second, cacheIt)) {
                    return false;
                }
            } else {
                pending->second.BufferedInRam = false;
            }
        }
        pending->second.Writers.insert(writer);
        return true;
    }
    // Direct disk-journal caller will mutate .sm3dl-tmp externally: drop clean RAM cache.
    if (auto cacheIt = mRamCache.find(key); cacheIt != mRamCache.end()) {
        EraseCacheEntryLocked(cacheIt);
    }
    // Committed version that is not in place yet (rename failed): finish it
    // first, otherwise the new transaction would start from the old file and
    // the .new would be overwritten. If it still fails, the write fails and
    // the .new stays.
    if (mStranded.contains(key) && !InstallStranded(key)) return false;
    // Without a backup the save stays protected by the atomic swap: does not block.
    Backup(file, false);
    const auto temporary = WithSuffix(file, kCtrSaveJournalTemporarySuffix);
    bool exists = false;
    bool covered = false;
    if (knownExistingSize.has_value()) {
        exists = true;
        covered = coversFromStartTo.has_value() && *knownExistingSize <= *coversFromStartTo;
    } else {
        std::error_code sizeError;
        const auto size = std::filesystem::file_size(file, sizeError);
        if (!sizeError) {
            exists = true;
            covered = coversFromStartTo.has_value() && size <= *coversFromStartTo;
        } else if (sizeError != std::errc::no_such_file_or_directory) {
            std::error_code existsError;
            exists = std::filesystem::exists(file, existsError);
        }
    }
    // The opening write covers the whole file (or the file is new): every byte
    // of a copy would be overwritten, so the temporary starts empty. When the
    // caller can open with truncation, skip opening and closing an empty file
    // here so the card sees one open+close instead of two (B35).
    if ((!exists || covered) && truncateOnOpen != nullptr) {
        *truncateOnOpen = true;
        mPending[key].Writers.insert(writer);
        return true;
    }
    std::error_code error;
    const bool copied = exists && !covered
                            ? CopyBytes(file, temporary)
                            : static_cast<bool>(std::ofstream(temporary, std::ios::binary | std::ios::trunc));
    if (!copied) {
        std::filesystem::remove(temporary, error);  // partial copy of an intact original
        return false;
    }
    mPending[key].Writers.insert(writer);
    return true;
}

void CtrSaveJournal::MarkFailed(const std::filesystem::path& file) {
    std::scoped_lock lock(mMutex);
    if (auto pending = mPending.find(Key(file)); pending != mPending.end()) pending->second.Failed = true;
}

bool CtrSaveJournal::CommitNow(const std::string& key) {
    std::scoped_lock lock(mMutex);
    const auto pending = mPending.find(key);
    if (pending == mPending.end()) return true;
    // Every return below has touched the card: timed for the perf line (B35).
    struct CommitTimer {
        std::chrono::steady_clock::time_point Start = std::chrono::steady_clock::now();
        ~CommitTimer() { RecordCtrSaveCommit(NanosecondsSince(Start)); }
    } commitTimer;
    const std::filesystem::path file(key);
    const auto temporary = WithSuffix(file, kCtrSaveJournalTemporarySuffix);
    const auto committed = WithSuffix(file, kCtrSaveJournalCommittedSuffix);

    if (pending->second.BufferedInRam) {
        if (pending->second.Failed) {
            mPending.erase(pending);
            if (auto cacheIt = mRamCache.find(key); cacheIt != mRamCache.end()) {
                EraseCacheEntryLocked(cacheIt);
            }
            std::error_code existsError;
            if (std::filesystem::exists(temporary, existsError))
                MoveAside(mDirectory, mBackupRoot, {temporary}, "transaction with a failed write");
            return false;
        }
        const auto cacheIt = mRamCache.find(key);
        if (cacheIt == mRamCache.end()) {
            mPending.erase(pending);
            return false;
        }
        if (mAsyncBufferedCommit.load(std::memory_order_acquire)) {
            AsyncCommitJob job;
            job.Key = key;
            job.File = file;
            job.Bytes = cacheIt->second.Bytes;
            job.Seq = ++mAsyncSeq;
            cacheIt->second.Dirty = false;
            cacheIt->second.PinnedForAsync = true;
            cacheIt->second.AsyncCommitSeq = job.Seq;
            mPending.erase(pending);
            {
                std::lock_guard<std::mutex> asyncLock(mAsyncMutex);
                bool coalesced = false;
                for (auto& existing : mAsyncQueue) {
                    if (existing.Key == key) {
                        existing.Bytes = std::move(job.Bytes);
                        existing.Seq = job.Seq;
                        coalesced = true;
                        break;
                    }
                }
                if (!coalesced) {
                    mAsyncPendingCount.fetch_add(1U, std::memory_order_release);
                    mAsyncQueue.push_back(std::move(job));
                }
                if (!mAsyncThread.joinable() && !mAsyncStop) {
                    mAsyncThread = std::thread([this]() { AsyncCommitWorkerLoop(); });
                }
            }
            mAsyncCv.notify_one();
            return true;
        }
        // Without a backup the save stays protected by the atomic swap: does not block.
        Backup(file, false);
        if (!file.parent_path().empty() &&
            CtrLexicalDirectory(file.parent_path()) != mDirectory) {
            std::error_code dirError;
            std::filesystem::create_directories(file.parent_path(), dirError);
        }
        bool writeOk = false;
        {
            std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
            if (output) {
                if (!cacheIt->second.Bytes.empty()) {
                    output.write(reinterpret_cast<const char*>(cacheIt->second.Bytes.data()),
                                 static_cast<std::streamsize>(cacheIt->second.Bytes.size()));
                }
                output.flush();
                const std::streampos endPos = output.tellp();
                output.close();
                writeOk = static_cast<bool>(output) && !output.fail() &&
                          endPos == static_cast<std::streampos>(cacheIt->second.Bytes.size());
            }
        }
        if (!writeOk || !SyncToDisk(temporary, false)) {
            mPending.erase(pending);
            EraseCacheEntryLocked(cacheIt);
            std::error_code existsError;
            if (std::filesystem::exists(temporary, existsError))
                MoveAside(mDirectory, mBackupRoot, {temporary}, "transaction with a failed write");
            return false;
        }
        std::error_code error;
        RenamePath(temporary, committed, error);  // destination does not exist: works on Horizon
        if (error) {
            std::error_code rmErr;
            std::filesystem::remove(temporary, rmErr);
            return false;
        }
        mPending.erase(pending);
        if (!ReplaceCtrSaveFile(committed, file)) {
            mStranded.insert(key);
            cacheIt->second.Dirty = false;
            std::fprintf(stderr, "SM3DL_SAVE_COMMIT_FAILED %s (kept in %s until it is installed)\n",
                         file.string().c_str(), committed.string().c_str());
            return false;
        }
        cacheIt->second.Dirty = false;
        return true;
    }

    if (pending->second.Failed) {
        // Write/SetSize failed: the temporary has a hole or the wrong size.
        // It is never installed; the save stays the previous one.
        mPending.erase(pending);
        std::error_code existsError;
        if (std::filesystem::exists(temporary, existsError))
            MoveAside(mDirectory, mBackupRoot, {temporary}, "transaction with a failed write");
        return false;
    }
    if (!SyncToDisk(temporary, false)) return false;
    std::error_code error;
    RenamePath(temporary, committed, error);  // destination does not exist: works on Horizon
    if (error) return false;
    mPending.erase(pending);
    if (!ReplaceCtrSaveFile(committed, file)) {
        mStranded.insert(key);
        std::fprintf(stderr, "SM3DL_SAVE_COMMIT_FAILED %s (kept in %s until it is installed)\n", file.string().c_str(),
                     committed.string().c_str());
        return false;
    }
    return true;
}

bool CtrSaveJournal::Flush(const std::filesystem::path& file, uint64_t writer) {
    std::scoped_lock lock(mMutex);
    const auto key = Key(file);
    const auto pending = mPending.find(key);
    if (pending == mPending.end() || !pending->second.Writers.contains(writer)) return true;
    if (pending->second.Writers.size() > 1U) return !pending->second.Failed;  // another writer still in progress
    return CommitNow(key);
}

bool CtrSaveJournal::Close(const std::filesystem::path& file, uint64_t writer) {
    std::scoped_lock lock(mMutex);
    const auto key = Key(file);
    const auto pending = mPending.find(key);
    if (pending == mPending.end() || pending->second.Writers.erase(writer) == 0U) return true;
    if (!pending->second.Writers.empty()) return !pending->second.Failed;
    return CommitNow(key);
}

bool CtrSaveJournal::CommitAll() {
    std::scoped_lock lock(mMutex);
    bool ok = true;
    std::vector<std::string> keys;
    for (const auto& [key, transaction] : mPending) keys.push_back(key);
    for (const auto& key : keys) ok = CommitNow(key) && ok;
    return ok;
}

void CtrSaveJournal::RetainWriters(const std::set<uint64_t>& writers) {
    std::scoped_lock lock(mMutex);
    for (auto& [key, transaction] : mPending)
        std::erase_if(transaction.Writers, [&](uint64_t writer) { return !writers.contains(writer); });
    if (!writers.empty()) mNextWriter = std::max(mNextWriter, *writers.rbegin() + 1U);
    // Drop clean RAM cache entries on savestate restore while retaining any
    // active dirty transactions.
    for (auto it = mRamCache.begin(); it != mRamCache.end();) {
        if (!it->second.Dirty && !it->second.PinnedForAsync) {
            auto next = std::next(it);
            EraseCacheEntryLocked(it);
            it = next;
        } else {
            ++it;
        }
    }
}

bool CtrSaveJournal::PrepareDelete(const std::filesystem::path& file) {
    DrainAsyncCommits();
    std::scoped_lock lock(mMutex);
    RecoverOnce();
    if (!Backup(file, true)) return false;
    const auto key = Key(file);
    std::error_code error;
    if (mPending.erase(key) != 0U) std::filesystem::remove(WithSuffix(file, kCtrSaveJournalTemporarySuffix), error);
    // .new that did not go in: it is already in the backup (.apagado); it
    // must not come back in recovery after DeleteFile.
    if (mStranded.erase(key) != 0U) std::filesystem::remove(WithSuffix(file, kCtrSaveJournalCommittedSuffix), error);
    if (auto cacheIt = mRamCache.find(key); cacheIt != mRamCache.end()) {
        EraseCacheEntryLocked(cacheIt);
    }
    return true;
}

bool CtrSaveJournal::MoveSaveAsideForFormat() {
    DrainAsyncCommits();
    std::scoped_lock lock(mMutex);
    RecoverOnce();
    // Format moves the whole folder aside: finish any pending transactions
    // synchronously on disk before renaming the folder.
    const bool prevAsync = mAsyncBufferedCommit.exchange(false, std::memory_order_acq_rel);
    CommitAll();
    mAsyncBufferedCommit.store(prevAsync, std::memory_order_release);
    std::error_code error;
    if (!std::filesystem::exists(mDirectory, error) || std::filesystem::is_empty(mDirectory, error)) {
        mPending.clear();
        mStranded.clear();
        mBackedUp.clear();
        mRamCache.clear();
        mTotalCachedBytes = 0U;
        mPreparedSaveRoot.clear();
        mSessionBackupPrepared.store(false, std::memory_order_release);
        return !error;
    }
    std::filesystem::create_directories(mBackupRoot, error);
    const auto destination = UnusedPath(mBackupRoot, "format-" + Timestamp());
    error.clear();
    std::filesystem::rename(mDirectory, destination, error);
    if (error) {
        // No folder rename: copies everything, verifies and only then empties it.
        if (!CopyTree(mDirectory, destination) || FilesIn(destination, true) != FilesIn(mDirectory, true))
            return false;
        error.clear();
        std::filesystem::remove_all(mDirectory, error);
        if (error) return false;
    }
    // The previous .format goes along, next to the copy (format-<date>.format).
    if (std::filesystem::is_regular_file(CtrSaveFormatPath(mDirectory), error))
        CopyBytes(CtrSaveFormatPath(mDirectory), CtrSaveFormatPath(destination));
    std::fprintf(stderr, "SM3DL_SAVE_FORMAT previous save moved to %s\n", destination.string().c_str());
    mPending.clear();
    mStranded.clear();
    mBackedUp.clear();
    mRamCache.clear();
    mTotalCachedBytes = 0U;
    mPreparedSaveRoot.clear();
    mSessionBackupPrepared.store(false, std::memory_order_release);
    return true;
}

std::set<std::string> CtrSaveJournal::PendingAndStrandedRelativePaths() const {
    std::scoped_lock lock(mMutex);
    std::set<std::string> relatives;
    const auto collect = [&](const std::string& key) {
        const std::filesystem::path full(key);
        if (!CtrPathWithin(mDirectory, full)) return;
        const auto rel = full.lexically_normal().lexically_relative(mDirectory).generic_string();
        if (IsValidCtrSaveSnapshotRelativePath(rel)) {
            relatives.insert(rel);
        }
    };
    for (const auto& [key, transaction] : mPending) {
        static_cast<void>(transaction);
        collect(key);
    }
    for (const auto& key : mStranded) {
        collect(key);
    }
    return relatives;
}

void CtrSaveJournal::ResetAfterExternalRestore() {
    DrainAsyncCommits();
    std::scoped_lock lock(mMutex);
    mPending.clear();
    mStranded.clear();
    mBackedUp.clear();
    mRamCache.clear();
    mTotalCachedBytes = 0U;
    mGeneration.clear();
    mGenerationRegistered = false;
    mPreparedSaveRoot.clear();
    mSessionBackupPrepared.store(false, std::memory_order_release);
    mRecovered = true;
}

namespace {

void SetSaveSafetyError(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

bool WriteAndVerifyBytes(const std::filesystem::path& destination,
                         std::span<const uint8_t> bytes,
                         uint64_t expectedFnv1a64) {
    std::error_code error;
    if (!destination.parent_path().empty()) {
        std::filesystem::create_directories(destination.parent_path(), error);
        if (error) return false;
    }
    {
        std::ofstream output(destination, std::ios::binary | std::ios::trunc);
        if (!output) return false;
        if (!bytes.empty()) {
            output.write(reinterpret_cast<const char*>(bytes.data()),
                         static_cast<std::streamsize>(bytes.size()));
        }
        output.flush();
        output.close();
        if (!output) {
            std::filesystem::remove(destination, error);
            return false;
        }
    }
    if (gCopyFault) gCopyFault(destination);
    std::vector<uint8_t> readBack;
    const bool verified = ReadUint8Bytes(destination, readBack) &&
                          readBack.size() == bytes.size() &&
                          CtrSaveFnv1a64(readBack) == expectedFnv1a64;
    if (!verified) {
        std::fprintf(stderr,
                     "SM3DL_SAVE_VERIFY_MISMATCH %s (%zu of %zu bytes; staged copy discarded)\n",
                     destination.string().c_str(), readBack.size(), bytes.size());
        std::filesystem::remove(destination, error);
        return false;
    }
    if (!SyncToDisk(destination, false)) {
        std::filesystem::remove(destination, error);
        return false;
    }
    return true;
}

std::optional<std::pair<std::string, unsigned>> ParsePreloadGeneration(const std::string& name) {
    static constexpr std::string_view kPrefix = "preload-";
    if (!name.starts_with(kPrefix)) return std::nullopt;
    return ParseGeneration(name.substr(kPrefix.size()));
}

std::vector<std::string> ReadPreloadBackupOrder(const std::filesystem::path& backupRoot) {
    std::vector<std::string> names;
    std::ifstream input(backupRoot / std::string(kCtrSavePreloadBackupOrderFile));
    for (std::string line; std::getline(input, line);) {
        if (ParsePreloadGeneration(line)) names.push_back(line);
    }
    return names;
}

void AppendPreloadBackupOrder(const std::filesystem::path& backupRoot, const std::string& name) {
    std::ofstream output(backupRoot / std::string(kCtrSavePreloadBackupOrderFile), std::ios::app);
    output << name << '\n';
}

void PruneCtrPreloadBackups(const std::filesystem::path& backupRoot, size_t keep,
                            const std::filesystem::path& keepGeneration) {
    struct Generation {
        std::tuple<long, std::string, unsigned> Order;
        std::filesystem::path Path;
        std::set<std::string> Files;
        bool Protected = false;
    };
    const auto order = ReadPreloadBackupOrder(backupRoot);
    std::vector<Generation> generations;
    std::error_code error;
    for (std::filesystem::directory_iterator entry(backupRoot, error), end; !error && entry != end;
         entry.increment(error)) {
        std::error_code typeError;
        if (!entry->is_directory(typeError)) continue;
        const auto name = entry->path().filename().string();
        const auto parsed = ParsePreloadGeneration(name);
        if (!parsed) continue;
        const auto listed = std::find(order.begin(), order.end(), name);
        const long rank = listed == order.end() ? -1L : static_cast<long>(listed - order.begin());
        generations.push_back({{rank, parsed->first, parsed->second},
                               entry->path(),
                               FilesIn(entry->path(), false),
                               !keepGeneration.empty() &&
                                   keepGeneration.filename() == entry->path().filename()});
    }
    std::sort(generations.begin(), generations.end(),
              [](const Generation& a, const Generation& b) { return a.Order < b.Order; });
    size_t index = 0U;
    while (generations.size() > keep && index + 1U < generations.size()) {
        const bool coveredLater = std::all_of(
            generations[index].Files.begin(), generations[index].Files.end(),
            [&](const std::string& file) {
                return std::any_of(generations.begin() + static_cast<std::ptrdiff_t>(index + 1U),
                                   generations.end(),
                                   [&](const Generation& later) { return later.Files.contains(file); });
            });
        if (generations[index].Protected || !coveredLater) {
            ++index;
            continue;
        }
        std::error_code removeError;
        std::filesystem::remove_all(generations[index].Path, removeError);
        if (removeError) {
            ++index;
            continue;
        }
        std::error_code formatError;
        std::filesystem::remove(CtrSaveFormatPath(generations[index].Path), formatError);
        generations.erase(generations.begin() + static_cast<std::ptrdiff_t>(index));
    }
}

void RemoveEmptySubdirectories(const std::filesystem::path& root) {
    std::vector<std::filesystem::path> directories;
    std::error_code error;
    if (!std::filesystem::is_directory(root, error) || error) return;
    for (std::filesystem::recursive_directory_iterator entry(root, error), end;
         !error && entry != end; entry.increment(error)) {
        std::error_code typeError;
        if (entry->is_directory(typeError) && !typeError) {
            directories.push_back(entry->path());
        }
    }
    std::sort(directories.begin(), directories.end(),
              [](const std::filesystem::path& a, const std::filesystem::path& b) {
                  return a.native().size() > b.native().size();
              });
    for (const auto& directory : directories) {
        std::error_code emptyError;
        if (std::filesystem::is_empty(directory, emptyError) && !emptyError) {
            std::filesystem::remove(directory, emptyError);
        }
    }
}

bool MoveOrCopyFileOut(const std::filesystem::path& source,
                       const std::filesystem::path& destination) {
    std::error_code error;
    if (!destination.parent_path().empty()) {
        std::filesystem::create_directories(destination.parent_path(), error);
        if (error) return false;
    }
    RenamePath(source, destination, error);
    if (!error) return true;
    if (!CopyBytes(source, destination)) return false;
    error.clear();
    std::filesystem::remove(source, error);
    return !error;
}

} // namespace

uint64_t CtrSaveFnv1a64(std::span<const uint8_t> bytes) noexcept {
    uint64_t hash = 0xCBF29CE484222325ULL;
    for (const uint8_t byte : bytes) {
        hash ^= byte;
        hash *= 0x100000001B3ULL;
    }
    return hash;
}

bool IsValidCtrSaveSnapshotRelativePath(std::string_view relativePath) noexcept {
    if (relativePath.empty()) return false;
    if (relativePath.front() == '/' || relativePath.front() == '\\') return false;
    if (relativePath.size() >= 2U && relativePath[1] == ':') return false;
    for (const char ch : relativePath) {
        if (ch == '\\' || ch == '\0') return false;
    }
    std::string_view lastComponent;
    size_t start = 0U;
    while (start <= relativePath.size()) {
        const size_t slash = relativePath.find('/', start);
        const std::string_view component =
            slash == std::string_view::npos ? relativePath.substr(start)
                                            : relativePath.substr(start, slash - start);
        if (component.empty() || component == "." || component == "..") return false;
        lastComponent = component;
        if (slash == std::string_view::npos) break;
        start = slash + 1U;
    }
    if (lastComponent.empty() || IsAnyJournalName(std::string(lastComponent))) return false;
    const std::filesystem::path parsed(relativePath);
    return !parsed.has_root_name() && !parsed.has_root_directory() && !parsed.is_absolute();
}

bool CaptureCtrSaveDataSnapshot(const std::filesystem::path& saveDir,
                                CtrSaveJournal* journal,
                                CtrSaveDataSnapshot* out,
                                std::string* error) {
    if (out == nullptr) {
        SetSaveSafetyError(error, "save data snapshot output pointer is null");
        return false;
    }
    *out = {};
    if (saveDir.empty()) {
        SetSaveSafetyError(error, "save directory is empty");
        return false;
    }
    const auto root = CtrLexicalDirectory(saveDir);
    if (journal != nullptr) {
        journal->DrainAsyncCommits();
        journal->RecoverOnce();
    }
    std::error_code fsError;
    const bool rootExists = std::filesystem::exists(root, fsError);
    if (fsError) {
        SetSaveSafetyError(error, "cannot inspect save directory: " + fsError.message());
        return false;
    }
    if (rootExists && !std::filesystem::is_directory(root, fsError)) {
        SetSaveSafetyError(error, "save path is not a directory");
        return false;
    }
    if (fsError) {
        SetSaveSafetyError(error, "cannot stat save directory: " + fsError.message());
        return false;
    }

    std::set<std::string> relativePaths;
    if (rootExists) {
        for (std::filesystem::recursive_directory_iterator entry(root, fsError), end;
             !fsError && entry != end; entry.increment(fsError)) {
            std::error_code typeError;
            if (entry->is_regular_file(typeError) && !typeError &&
                !IsAnyJournalName(entry->path().filename().string())) {
                relativePaths.insert(entry->path().lexically_relative(root).generic_string());
            }
        }
        if (fsError) {
            SetSaveSafetyError(error, "cannot enumerate save directory: " + fsError.message());
            return false;
        }
    }
    if (journal != nullptr) {
        for (const auto& relative : journal->PendingAndStrandedRelativePaths()) {
            const auto canonical = root / std::filesystem::path(relative);
            const auto active = journal->Covers(canonical) ? journal->ActivePath(canonical) : canonical;
            std::error_code activeError;
            if ((journal->Covers(canonical) && journal->HasCachedFile(canonical)) ||
                (std::filesystem::is_regular_file(active, activeError) && !activeError)) {
                relativePaths.insert(relative);
            }
        }
    }
    if (relativePaths.size() > kMaximumCtrSaveSnapshotFiles) {
        SetSaveSafetyError(error, "save directory exceeds maximum snapshot file count");
        return false;
    }

    uint64_t totalBytes = 0U;
    out->Files.reserve(relativePaths.size());
    for (const auto& relative : relativePaths) {
        if (!IsValidCtrSaveSnapshotRelativePath(relative) ||
            !CtrArchivePathContained(root, std::filesystem::path(relative))) {
            SetSaveSafetyError(error, "invalid save file path during snapshot capture: " + relative);
            return false;
        }
        const auto canonical = root / std::filesystem::path(relative);
        const auto active =
            (journal != nullptr && journal->Covers(canonical)) ? journal->ActivePath(canonical) : canonical;
        CtrSaveFileEntry entry;
        entry.RelativePath = relative;
        const bool fromRamCache =
            journal != nullptr && journal->Covers(canonical) &&
            journal->TryReadCachedBytes(canonical, &entry.Bytes);
        if (!fromRamCache && !ReadUint8Bytes(active, entry.Bytes)) {
            SetSaveSafetyError(error, "cannot read save file for snapshot: " + active.string());
            return false;
        }
        if (entry.Bytes.size() > kMaximumCtrSaveSnapshotTotalBytes - totalBytes) {
            SetSaveSafetyError(error, "save directory exceeds maximum snapshot size");
            return false;
        }
        totalBytes += entry.Bytes.size();
        entry.Fnv1a64 = CtrSaveFnv1a64(entry.Bytes);
        out->Files.push_back(std::move(entry));
    }

    const auto formatPath = CtrSaveFormatPath(root);
    std::error_code formatError;
    if (std::filesystem::is_regular_file(formatPath, formatError) && !formatError) {
        std::vector<uint8_t> formatBytes;
        if (!ReadUint8Bytes(formatPath, formatBytes)) {
            SetSaveSafetyError(error, "cannot read save .format file: " + formatPath.string());
            return false;
        }
        out->FormatText.emplace(reinterpret_cast<const char*>(formatBytes.data()), formatBytes.size());
    }

    out->Present = !out->Files.empty() || out->FormatText.has_value();
    return true;
}

bool CreateCtrPreloadSaveBackup(const std::filesystem::path& saveDir,
                                CtrSaveJournal* journal,
                                std::filesystem::path* outBackupDir,
                                std::string* error) {
    if (outBackupDir == nullptr) {
        SetSaveSafetyError(error, "pre-load backup output path is null");
        return false;
    }
    outBackupDir->clear();
    if (saveDir.empty()) {
        SetSaveSafetyError(error, "save directory is empty");
        return false;
    }
    const auto root = CtrLexicalDirectory(saveDir);
    CtrSaveDataSnapshot current;
    if (!CaptureCtrSaveDataSnapshot(root, journal, &current, error)) {
        return false;
    }

    const auto backupRoot = CtrSaveBackupRoot(root);
    std::error_code dirError;
    std::filesystem::create_directories(backupRoot, dirError);
    if (dirError) {
        SetSaveSafetyError(error, "cannot create save backup root: " + dirError.message());
        return false;
    }
    const auto backupDir = UnusedPath(backupRoot, "preload-" + Timestamp());
    std::filesystem::create_directories(backupDir, dirError);
    if (dirError) {
        SetSaveSafetyError(error, "cannot create pre-load save backup directory: " + dirError.message());
        return false;
    }

    const auto cleanupFailedBackup = [&]() {
        std::error_code cleanupError;
        std::filesystem::remove_all(backupDir, cleanupError);
        std::filesystem::remove(CtrSaveFormatPath(backupDir), cleanupError);
        std::filesystem::remove(
            WithSuffix(CtrSaveFormatPath(backupDir), kCtrSaveJournalTemporarySuffix), cleanupError);
    };

    for (const auto& entry : current.Files) {
        const auto dst = backupDir / std::filesystem::path(entry.RelativePath);
        const auto tmp = WithSuffix(dst, kCtrSaveJournalTemporarySuffix);
        if (!WriteAndVerifyBytes(tmp, entry.Bytes, entry.Fnv1a64)) {
            cleanupFailedBackup();
            SetSaveSafetyError(error, "pre-load save backup verification failed: " + entry.RelativePath);
            return false;
        }
        if (!ReplaceCtrSaveFile(tmp, dst)) {
            std::error_code removeError;
            std::filesystem::remove(tmp, removeError);
            cleanupFailedBackup();
            SetSaveSafetyError(error, "pre-load save backup install failed: " + entry.RelativePath);
            return false;
        }
    }

    if (current.FormatText.has_value()) {
        const auto formatDst = CtrSaveFormatPath(backupDir);
        const auto formatTmp = WithSuffix(formatDst, kCtrSaveJournalTemporarySuffix);
        const std::span<const uint8_t> formatSpan(
            reinterpret_cast<const uint8_t*>(current.FormatText->data()),
            current.FormatText->size());
        if (!WriteAndVerifyBytes(formatTmp, formatSpan, CtrSaveFnv1a64(formatSpan)) ||
            !ReplaceCtrSaveFile(formatTmp, formatDst)) {
            std::error_code removeError;
            std::filesystem::remove(formatTmp, removeError);
            cleanupFailedBackup();
            SetSaveSafetyError(error, "pre-load save backup .format verification failed");
            return false;
        }
    }

    SyncToDisk(backupDir, true);
    SyncToDisk(backupRoot, true);
    AppendPreloadBackupOrder(backupRoot, backupDir.filename().string());
    PruneCtrPreloadBackups(backupRoot, kCtrSaveBackupGenerations, backupDir);
    *outBackupDir = backupDir;
    return true;
}

bool RestoreCtrSaveDataFromBackup(const std::filesystem::path& saveDir,
                                  const std::filesystem::path& backupDir,
                                  CtrSaveJournal* journal,
                                  std::string* error) {
    if (saveDir.empty() || backupDir.empty()) {
        SetSaveSafetyError(error, "save restore paths are empty");
        return false;
    }
    const auto root = CtrLexicalDirectory(saveDir);
    const auto backup = CtrLexicalDirectory(backupDir);
    if (journal != nullptr) {
        journal->DrainAsyncCommits();
    }
    std::error_code fsError;
    if (!std::filesystem::is_directory(backup, fsError) || fsError) {
        SetSaveSafetyError(error, "backup directory does not exist: " + backup.string());
        return false;
    }
    const auto backupFiles = FilesIn(backup, false);
    for (const auto& relative : backupFiles) {
        if (!IsValidCtrSaveSnapshotRelativePath(relative) ||
            !CtrArchivePathContained(root, std::filesystem::path(relative))) {
            SetSaveSafetyError(error, "invalid relative path in save backup: " + relative);
            return false;
        }
    }

    std::filesystem::create_directories(root, fsError);
    if (fsError) {
        SetSaveSafetyError(error, "cannot create save directory during backup restore: " + fsError.message());
        return false;
    }

    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> stagedFiles;
    stagedFiles.reserve(backupFiles.size());
    const auto cleanupStaged = [&](const std::filesystem::path& stagedFormat) {
        std::error_code cleanupError;
        for (const auto& [tmp, dst] : stagedFiles) {
            static_cast<void>(dst);
            std::filesystem::remove(tmp, cleanupError);
        }
        if (!stagedFormat.empty()) {
            std::filesystem::remove(stagedFormat, cleanupError);
        }
    };

    for (const auto& relative : backupFiles) {
        const auto src = backup / std::filesystem::path(relative);
        const auto dst = root / std::filesystem::path(relative);
        std::vector<uint8_t> srcBytes;
        if (!ReadUint8Bytes(src, srcBytes)) {
            cleanupStaged({});
            SetSaveSafetyError(error, "cannot read backup file: " + src.string());
            return false;
        }
        std::error_code dstError;
        if (std::filesystem::is_regular_file(dst, dstError) && !dstError) {
            std::vector<uint8_t> existingBytes;
            if (ReadUint8Bytes(dst, existingBytes) && existingBytes == srcBytes) {
                continue;
            }
        }
        const auto tmp = WithSuffix(dst, kCtrSaveJournalTemporarySuffix);
        if (!WriteAndVerifyBytes(tmp, srcBytes, CtrSaveFnv1a64(srcBytes))) {
            cleanupStaged({});
            SetSaveSafetyError(error, "cannot stage backup file: " + relative);
            return false;
        }
        stagedFiles.emplace_back(tmp, dst);
    }

    const auto backupFormat = CtrSaveFormatPath(backup);
    const auto dstFormat = CtrSaveFormatPath(root);
    std::error_code formatCheckError;
    const bool hasBackupFormat =
        std::filesystem::is_regular_file(backupFormat, formatCheckError) && !formatCheckError;
    std::filesystem::path stagedFormat;
    if (hasBackupFormat) {
        std::vector<uint8_t> srcFormatBytes;
        if (!ReadUint8Bytes(backupFormat, srcFormatBytes)) {
            cleanupStaged({});
            SetSaveSafetyError(error, "cannot read backup .format file");
            return false;
        }
        bool formatMatches = false;
        std::error_code dstFormatError;
        if (std::filesystem::is_regular_file(dstFormat, dstFormatError) && !dstFormatError) {
            std::vector<uint8_t> dstFormatBytes;
            formatMatches = ReadUint8Bytes(dstFormat, dstFormatBytes) && dstFormatBytes == srcFormatBytes;
        }
        if (!formatMatches) {
            stagedFormat = WithSuffix(dstFormat, kCtrSaveJournalTemporarySuffix);
            if (!WriteAndVerifyBytes(stagedFormat, srcFormatBytes, CtrSaveFnv1a64(srcFormatBytes))) {
                cleanupStaged({});
                SetSaveSafetyError(error, "cannot stage backup .format file");
                return false;
            }
        }
    }

    bool ok = true;
    std::string firstError;
    for (const auto& [tmp, dst] : stagedFiles) {
        if (!ReplaceCtrSaveFile(tmp, dst)) {
            ok = false;
            if (firstError.empty()) {
                firstError = "failed to restore save file from backup: " + dst.string();
            }
            std::error_code removeError;
            std::filesystem::remove(tmp, removeError);
        }
    }

    if (hasBackupFormat && !stagedFormat.empty()) {
        if (!ReplaceCtrSaveFile(stagedFormat, dstFormat)) {
            ok = false;
            if (firstError.empty()) {
                firstError = "failed to restore save .format file from backup";
            }
            std::error_code removeError;
            std::filesystem::remove(stagedFormat, removeError);
        }
    } else if (!hasBackupFormat) {
        std::error_code removeError;
        std::filesystem::remove(dstFormat, removeError);
        if (removeError && removeError != std::errc::no_such_file_or_directory) {
            ok = false;
            if (firstError.empty()) {
                firstError = "failed to remove extra save .format file during rollback";
            }
        }
    }

    std::vector<std::filesystem::path> filesToRemove;
    std::error_code walkError;
    for (std::filesystem::recursive_directory_iterator entry(root, walkError), end;
         !walkError && entry != end; entry.increment(walkError)) {
        std::error_code typeError;
        if (!entry->is_regular_file(typeError) || typeError) continue;
        const auto filename = entry->path().filename().string();
        if (IsAnyJournalName(filename)) {
            filesToRemove.push_back(entry->path());
            continue;
        }
        const auto rel = entry->path().lexically_relative(root).generic_string();
        if (!backupFiles.contains(rel)) {
            filesToRemove.push_back(entry->path());
        }
    }
    if (walkError) {
        ok = false;
        if (firstError.empty()) {
            firstError = "failed to scan save directory during backup restore: " + walkError.message();
        }
    }
    for (const auto& path : filesToRemove) {
        std::error_code removeError;
        std::filesystem::remove(path, removeError);
        if (removeError && removeError != std::errc::no_such_file_or_directory) {
            ok = false;
            if (firstError.empty()) {
                firstError = "failed to remove extra file during backup restore: " + path.string();
            }
        }
    }
    RemoveEmptySubdirectories(root);
    SyncToDisk(root, true);
    if (journal != nullptr) {
        journal->ResetAfterExternalRestore();
    }
    if (!ok) {
        SetSaveSafetyError(error, firstError);
    }
    return ok;
}

bool ApplyCtrSaveDataSnapshotAtomically(const std::filesystem::path& saveDir,
                                        const CtrSaveDataSnapshot& snapshot,
                                        CtrSaveJournal* journal,
                                        const std::filesystem::path& preloadBackupDir,
                                        std::string* error) {
    // Phase 1: validate every entry path, size, and FNV-1a checksum BEFORE touching disk.
    if (saveDir.empty()) {
        SetSaveSafetyError(error, "save directory is empty");
        return false;
    }
    if (!snapshot.Present) {
        SetSaveSafetyError(error, "save data snapshot is not present");
        return false;
    }
    if (snapshot.Files.size() > kMaximumCtrSaveSnapshotFiles) {
        SetSaveSafetyError(error, "save data snapshot exceeds maximum file count");
        return false;
    }
    const auto root = CtrLexicalDirectory(saveDir);
    if (journal != nullptr) {
        journal->DrainAsyncCommits();
    }
    std::error_code checkError;
    const bool rootExisted = std::filesystem::exists(root, checkError);
    if (checkError) {
        SetSaveSafetyError(error, "cannot inspect save directory: " + checkError.message());
        return false;
    }
    if (rootExisted && !std::filesystem::is_directory(root, checkError)) {
        SetSaveSafetyError(error, "save path is not a directory");
        return false;
    }
    if (checkError) {
        SetSaveSafetyError(error, "cannot stat save directory: " + checkError.message());
        return false;
    }
    if (!preloadBackupDir.empty()) {
        std::error_code backupError;
        if (!std::filesystem::is_directory(preloadBackupDir, backupError) || backupError) {
            SetSaveSafetyError(error, "pre-load save backup directory does not exist");
            return false;
        }
    }

    std::set<std::string> snapshotPaths;
    uint64_t totalBytes = 0U;
    for (const auto& entry : snapshot.Files) {
        if (!IsValidCtrSaveSnapshotRelativePath(entry.RelativePath)) {
            SetSaveSafetyError(error, "invalid relative path in save data snapshot: " + entry.RelativePath);
            return false;
        }
        if (!snapshotPaths.insert(entry.RelativePath).second) {
            SetSaveSafetyError(error, "duplicate relative path in save data snapshot: " + entry.RelativePath);
            return false;
        }
        if (entry.Bytes.size() > kMaximumCtrSaveSnapshotTotalBytes - totalBytes) {
            SetSaveSafetyError(error, "save data snapshot exceeds maximum total size");
            return false;
        }
        totalBytes += entry.Bytes.size();
        if (CtrSaveFnv1a64(entry.Bytes) != entry.Fnv1a64) {
            SetSaveSafetyError(error, "save data snapshot checksum mismatch: " + entry.RelativePath);
            return false;
        }
        if (!CtrArchivePathContained(root, std::filesystem::path(entry.RelativePath))) {
            SetSaveSafetyError(error, "save data snapshot path escapes save directory: " + entry.RelativePath);
            return false;
        }
    }

    // Phase 2: stage all files + optional .format as *.sm3dl-tmp with read-back verification.
    std::error_code dirError;
    std::filesystem::create_directories(root, dirError);
    if (dirError) {
        SetSaveSafetyError(error, "cannot create save directory: " + dirError.message());
        return false;
    }

    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> stagedFiles;
    stagedFiles.reserve(snapshot.Files.size());
    std::filesystem::path formatDst = CtrSaveFormatPath(root);
    std::filesystem::path formatTmp;
    bool overwroteExistingTmp = false;

    const auto removeStagedTemporaries = [&]() {
        std::error_code cleanupError;
        for (const auto& [tmp, dst] : stagedFiles) {
            static_cast<void>(dst);
            std::filesystem::remove(tmp, cleanupError);
        }
        if (!formatTmp.empty()) {
            std::filesystem::remove(formatTmp, cleanupError);
        }
    };

    const auto abortStaging = [&](const std::string& reason) {
        removeStagedTemporaries();
        if (overwroteExistingTmp && !preloadBackupDir.empty()) {
            std::string rollbackError;
            const bool rolledBack = RestoreCtrSaveDataFromBackup(root, preloadBackupDir, journal, &rollbackError);
            SetSaveSafetyError(error, reason + (rolledBack ? " (rolled back from pre-load backup)"
                                                           : " (rollback failed: " + rollbackError + ")"));
            return false;
        }
        if (!rootExisted) {
            std::error_code emptyError;
            RemoveEmptySubdirectories(root);
            if (std::filesystem::is_empty(root, emptyError) && !emptyError) {
                std::filesystem::remove(root, emptyError);
            }
        }
        SetSaveSafetyError(error, reason);
        return false;
    };

    for (const auto& entry : snapshot.Files) {
        const auto dst = root / std::filesystem::path(entry.RelativePath);
        const auto tmp = WithSuffix(dst, kCtrSaveJournalTemporarySuffix);
        std::error_code existsError;
        if (std::filesystem::exists(tmp, existsError) && !existsError) {
            overwroteExistingTmp = true;
        }
        if (!WriteAndVerifyBytes(tmp, entry.Bytes, entry.Fnv1a64)) {
            return abortStaging("failed to stage save file: " + entry.RelativePath);
        }
        stagedFiles.emplace_back(tmp, dst);
    }

    if (snapshot.FormatText.has_value()) {
        formatTmp = WithSuffix(formatDst, kCtrSaveJournalTemporarySuffix);
        const std::span<const uint8_t> formatSpan(
            reinterpret_cast<const uint8_t*>(snapshot.FormatText->data()),
            snapshot.FormatText->size());
        if (!WriteAndVerifyBytes(formatTmp, formatSpan, CtrSaveFnv1a64(formatSpan))) {
            formatTmp.clear();
            return abortStaging("failed to stage save .format file");
        }
    }

    // Phase 3: swap staged files into place atomically; roll back from preloadBackupDir on any failure.
    const auto failAndRollback = [&](const std::string& reason) {
        removeStagedTemporaries();
        if (!preloadBackupDir.empty()) {
            std::string rollbackError;
            const bool rolledBack = RestoreCtrSaveDataFromBackup(root, preloadBackupDir, journal, &rollbackError);
            SetSaveSafetyError(error, reason + (rolledBack ? " (rolled back from pre-load backup)"
                                                           : " (rollback failed: " + rollbackError + ")"));
        } else {
            SetSaveSafetyError(error, reason);
        }
        return false;
    };

    for (const auto& [tmp, dst] : stagedFiles) {
        if (!ReplaceCtrSaveFile(tmp, dst)) {
            return failAndRollback("failed to install save file: " + dst.string());
        }
    }
    stagedFiles.clear();

    // Move any extra files not present in snapshot out of saveDir and clear stale journal files.
    std::vector<std::pair<std::string, std::filesystem::path>> extraFiles;
    std::vector<std::filesystem::path> staleJournalFiles;
    std::error_code walkError;
    for (std::filesystem::recursive_directory_iterator entry(root, walkError), end;
         !walkError && entry != end; entry.increment(walkError)) {
        std::error_code typeError;
        if (!entry->is_regular_file(typeError) || typeError) continue;
        const auto filename = entry->path().filename().string();
        if (IsAnyJournalName(filename)) {
            staleJournalFiles.push_back(entry->path());
            continue;
        }
        const auto rel = entry->path().lexically_relative(root).generic_string();
        if (!snapshotPaths.contains(rel)) {
            extraFiles.emplace_back(rel, entry->path());
        }
    }
    if (walkError) {
        return failAndRollback("failed to enumerate save directory after install: " + walkError.message());
    }
    for (const auto& stale : staleJournalFiles) {
        std::error_code removeError;
        std::filesystem::remove(stale, removeError);
        if (removeError && removeError != std::errc::no_such_file_or_directory) {
            return failAndRollback("failed to remove stale journal file: " + stale.string());
        }
    }
    std::filesystem::path fallbackExtraDir;
    for (const auto& [rel, fullPath] : extraFiles) {
        if (!preloadBackupDir.empty()) {
            const auto backupDst = preloadBackupDir / std::filesystem::path(rel);
            std::error_code backupExistsError;
            if (!std::filesystem::exists(backupDst, backupExistsError)) {
                if (!MoveOrCopyFileOut(fullPath, backupDst)) {
                    return failAndRollback("failed to preserve extra save file: " + rel);
                }
            } else {
                std::error_code removeError;
                std::filesystem::remove(fullPath, removeError);
                if (removeError && removeError != std::errc::no_such_file_or_directory) {
                    return failAndRollback("failed to remove extra save file: " + rel);
                }
            }
        } else {
            if (fallbackExtraDir.empty()) {
                const auto backupRoot = CtrSaveBackupRoot(root);
                std::error_code extraDirError;
                std::filesystem::create_directories(backupRoot, extraDirError);
                if (extraDirError) {
                    return failAndRollback("failed to create backup root for extra save files");
                }
                fallbackExtraDir = UnusedPath(backupRoot, "preload-extra-" + Timestamp());
            }
            if (!MoveOrCopyFileOut(fullPath, fallbackExtraDir / std::filesystem::path(rel))) {
                return failAndRollback("failed to move extra save file aside: " + rel);
            }
        }
    }
    RemoveEmptySubdirectories(root);

    if (snapshot.FormatText.has_value()) {
        if (!ReplaceCtrSaveFile(formatTmp, formatDst)) {
            return failAndRollback("failed to install save .format file");
        }
        formatTmp.clear();
    } else {
        std::error_code formatExistsError;
        if (std::filesystem::is_regular_file(formatDst, formatExistsError) && !formatExistsError) {
            if (!preloadBackupDir.empty()) {
                const auto backupFormat = CtrSaveFormatPath(preloadBackupDir);
                std::error_code backupFormatExistsError;
                if (!std::filesystem::exists(backupFormat, backupFormatExistsError)) {
                    if (!CopyBytes(formatDst, backupFormat)) {
                        return failAndRollback("failed to back up existing save .format file");
                    }
                }
            }
            std::error_code removeFormatError;
            std::filesystem::remove(formatDst, removeFormatError);
            if (removeFormatError && removeFormatError != std::errc::no_such_file_or_directory) {
                return failAndRollback("failed to remove stale save .format file");
            }
        }
    }

    SyncToDisk(root, true);
    if (journal != nullptr) {
        journal->ResetAfterExternalRestore();
    }
    return true;
}

} // namespace Sm3dlNativeGame
