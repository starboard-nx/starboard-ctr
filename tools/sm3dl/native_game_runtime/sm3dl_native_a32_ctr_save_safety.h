#pragma once

// Loss-proof saves in the folder backend (PC and the Switch NRO, which use the
// same code on top of the libnx devoptab). Decisions and rejected
// alternatives: docs/pesquisas/2026-11-05-saves-seguros.md.
//
// - Atomic write: the first write of a transaction copies the file to
//   <name>.sm3dl-tmp and all I/O goes to that copy. Commit rule (per
//   transaction and handle): a file's transaction is committed when the LAST
//   handle that wrote to it does a Flush or closes (FSFILE_Close or
//   svcCloseHandle), or on ControlArchive (commit of the whole archive, like
//   the 3DS journaled save commit). A read-only handle never commits. A
//   Write/SetSize that fails (SD full) marks the transaction as failed: it is
//   never installed; it goes to <save>-backups/incompleto-*.
//   Commit = tmp -> <name>.sm3dl-new -> <name>. The Horizon rename does not
//   overwrite (EEXIST): the destination becomes <name>.sm3dl-old, the new one
//   goes in, and only then is the .old removed; if the rename of the new one
//   fails, the .old is put back.
//   Recovery (first access to the save in the run: OpenArchive, OpenFile,
//   I/O, GetFormatInfo or savestate restore) installs the .new, puts back the
//   .old if the file is missing and moves the uncommitted temporary out of
//   the save (it goes to incompleto-*, it is never deleted).
// - Rotating backup: before the first write (or DeleteFile) of each file in a
//   run, the previous version goes to <save>-backups/<YYYYMMDD-HHMMSS>/. The
//   copy is written as <name>.sm3dl-tmp, verified (size + checksum against
//   the source) and only then renamed; a copy that does not match is
//   discarded and does not count as a copy. The order of the generations
//   comes from <save>-backups/.sm3dl-geracoes (creation order), not from the
//   date in the name (the console clock can go back). The last
//   kCtrSaveBackupGenerations are kept, without deleting a generation that
//   holds the only copy of a file or the one just created.
// - Lossless formatting: FormatSaveData moves the folder to
//   <save>-backups/format-<YYYYMMDD-HHMMSS>/ before recreating it.

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace Sm3dlNativeGame {

// Time spent on the card for the game's save (backlog B35): the game's
// writes into the journal copy (each one opens, writes and closes the file)
// and the commits that swap the copy in (CtrSaveJournal::CommitNow). Summed
// per perf window by the Switch build (fields save_write_ms, save_commit_ms
// and their longest single operation and count).
struct CtrSaveIoTotals {
    uint64_t WriteNanoseconds = 0U;
    uint64_t WriteMaxNanoseconds = 0U;
    uint64_t Writes = 0U;
    uint64_t CommitNanoseconds = 0U;
    uint64_t CommitMaxNanoseconds = 0U;
    uint64_t Commits = 0U;
};
void RecordCtrSaveWrite(uint64_t nanoseconds) noexcept;
void RecordCtrSaveCommit(uint64_t nanoseconds) noexcept;
// The totals since the previous call; they start again from zero.
CtrSaveIoTotals TakeCtrSaveIoTotals() noexcept;

inline constexpr std::string_view kCtrSaveJournalTemporarySuffix = ".sm3dl-tmp";
inline constexpr std::string_view kCtrSaveJournalCommittedSuffix = ".sm3dl-new";
inline constexpr std::string_view kCtrSaveJournalPreviousSuffix = ".sm3dl-old";
// Creation order of the generations (one name per line), inside <save>-backups.
inline constexpr std::string_view kCtrSaveBackupOrderFile = ".sm3dl-geracoes";
// Creation order of pre-load savestate backups (preload-<timestamp>[-n]).
inline constexpr std::string_view kCtrSavePreloadBackupOrderFile = ".sm3dl-preload-geracoes";
inline constexpr size_t kCtrSaveBackupGenerations = 20U;
inline constexpr size_t kMaximumCtrSaveSnapshotFiles = 512U;
inline constexpr uint64_t kMaximumCtrSaveSnapshotTotalBytes = 32ULL << 20U;

// Switch layout. SM3DL stays EXACTLY where it has always been (the default
// argv of sm3dl_native_game.cpp uses the same literal; guarded in
// test_bug_guards.py).
inline constexpr std::string_view kSm3dlSwitchSaveDataDirectory = "sdmc:/switch/sm3dl/savedata";
inline constexpr std::string_view kSm3dlSwitchTitlesRoot = "sdmc:/switch/sm3dl";

// sdmc:/switch/sm3dl/savedata for SM3DL; sdmc:/switch/sm3dl/<16-hex-digit
// id>/savedata for any other title.
std::filesystem::path CtrSwitchSaveDataDirectory(bool sm3dlTitle, std::optional<uint64_t> titleId);
// The requested folder, except when a title other than SM3DL would land in
// the SM3DL save folder (default NRO argv): then it goes to the title's folder.
std::filesystem::path ResolveCtrTitleSaveDataDirectory(const std::filesystem::path& requested,
                                                       bool sm3dlTitle,
                                                       std::optional<uint64_t> titleId);
// The same, with SM3DL told by the title id (IsSm3dlTitleId; a run without
// an id counts as SM3DL, as in SelectCtrTitleProfile). Another title's
// FormatSaveData would otherwise move the SM3DL save aside.
std::filesystem::path ResolveCtrTitleSaveDataDirectory(const std::filesystem::path& requested,
                                                       std::optional<uint64_t> titleId);

struct CtrLegacySaveMigrationResult {
    bool Migrated = false;
    size_t SaveFilesCopied = 0;
    size_t ExtDataFilesCopied = 0;
    bool FormatCopied = false;
};

// Pre-rename Switch save directory under sdmc:/switch/ for the given title ID
// (empty if titleId is absent). Kept solely for one-time non-destructive copy.
std::filesystem::path LegacySwitchSaveDataDirectory(std::optional<uint64_t> titleId);
// Pre-rename desktop default save directory beside a process manifest folder.
std::filesystem::path LegacyDesktopSaveDataDirectory(const std::filesystem::path& manifestDirectory);
// If newSaveDirectory contains no non-journal save files and legacySaveDirectory
// contains at least one, copy the save files (plus sibling .format and extdata/
// when present and absent at the destination) with checksum verification.
// Never modifies or deletes anything under legacySaveDirectory; logs to stderr.
CtrLegacySaveMigrationResult MigrateLegacyCtrSaveDataIfNeeded(
    const std::filesystem::path& newSaveDirectory,
    const std::filesystem::path& legacySaveDirectory);

// Folder without a trailing separator, normalized only lexically (works with
// "sdmc:/...", which the devkitA64 std::filesystem treats as relative).
std::filesystem::path CtrLexicalDirectory(const std::filesystem::path& directory);
// <folder>.format, next to the folder (never inside it, even with a trailing '/').
std::filesystem::path CtrSaveFormatPath(const std::filesystem::path& saveDirectory);
// <parent>/<folder name>-backups (savedata -> savedata-backups).
std::filesystem::path CtrSaveBackupRoot(const std::filesystem::path& saveDirectory);
// relative (already decoded, without '..' or a root) lies inside root, by
// lexical comparison; no intermediate component may be a symlink (on the PC
// a symlinked subdirectory pointing outside is refused). No
// absolute/canonical: with a "sdmc:/..." root they prepend the cwd on the Switch.
bool CtrArchivePathContained(const std::filesystem::path& root, const std::filesystem::path& relative);
// candidate (absolute or not) lies inside root, lexically.
bool CtrPathWithin(const std::filesystem::path& root, const std::filesystem::path& candidate);
// Moves directory to backupRoot/<name>-<date> (rename, or a checked copy and
// then removal), and each file <directory><suffix> to <destination><suffix>.
// The destination name is never reused. True with *destination empty when
// neither the directory nor any of those files exists.
bool CtrMoveDirectoryAside(const std::filesystem::path& directory, const std::filesystem::path& backupRoot,
                           const std::string& name, const std::vector<std::string>& siblingSuffixes,
                           std::filesystem::path* destination);
// Synthesized format of a legacy save (folder with files and without .format):
// {size, dirs, files, duplicate}. nullopt if the folder has no file.
std::optional<std::array<uint32_t, 4>> CtrLegacySaveFormatInfo(const std::filesystem::path& saveDirectory);
// Deletes the oldest generations beyond keep, without deleting a generation
// that holds the only copy of some file or keepGeneration (the one just
// created). Only touches YYYYMMDD-HHMMSS[-n] folders. Order: those not in
// kCtrSaveBackupOrderFile (older than the order file) by name, then those
// listed, in the file's order. Copy leftovers (*.sm3dl-tmp) do not count.
void PruneCtrSaveBackups(const std::filesystem::path& backupRoot, size_t keep,
                         const std::filesystem::path& keepGeneration = {});
// Replaces destination with source. Tries rename; if the destination exists
// and rename does not overwrite (Horizon: EEXIST), the destination becomes
// <destination>.sm3dl-old, the source goes in and the .old is removed; if the
// rename of the source fails, the .old is put back. destination is never left
// without one of the two versions on disk.
bool ReplaceCtrSaveFile(const std::filesystem::path& source, const std::filesystem::path& destination);

// 64-bit FNV-1a checksum used to verify save-data snapshots and pre-load backups.
uint64_t CtrSaveFnv1a64(std::span<const uint8_t> bytes) noexcept;
// Validates that relativePath is a clean generic POSIX relative path without
// root/drive prefixes, backslashes, empty/dot/".." segments, NUL bytes, or
// journal suffixes.
bool IsValidCtrSaveSnapshotRelativePath(std::string_view relativePath) noexcept;

struct CtrSaveFileEntry {
    std::string RelativePath; // generic posix relative path, no ".."
    std::vector<uint8_t> Bytes;
    uint64_t Fnv1a64 = 0U;
};

struct CtrSaveDataSnapshot {
    bool Present = false;
    std::optional<std::string> FormatText;
    std::vector<CtrSaveFileEntry> Files;
};

class CtrSaveJournal;

// Captures the active save files under saveDir (reading journal->ActivePath
// when journal is non-null, including newly written pending/stranded files)
// plus the optional sibling .format file, computing FNV-1a-64 for each entry.
bool CaptureCtrSaveDataSnapshot(const std::filesystem::path& saveDir,
                                CtrSaveJournal* journal,
                                CtrSaveDataSnapshot* out,
                                std::string* error = nullptr);

// Creates a read-back FNV-1a-verified pre-load backup of saveDir + optional
// sibling .format under <saveDir>-backups/preload-<timestamp>/, pruning older
// preload-* backups while keeping the newly created generation and any sole
// remaining copy of a file.
bool CreateCtrPreloadSaveBackup(const std::filesystem::path& saveDir,
                                CtrSaveJournal* journal,
                                std::filesystem::path* outBackupDir,
                                std::string* error = nullptr);

// Validates every entry path and FNV-1a checksum before touching disk, stages
// all files and optional .format as *.sm3dl-tmp with read-back verification,
// swaps them into saveDir via ReplaceCtrSaveFile(), moves extra files not in
// snapshot out of saveDir (into preloadBackupDir if not already backed up),
// and resets journal cleanly. On any mid-apply failure, rolls back saveDir
// from preloadBackupDir.
bool ApplyCtrSaveDataSnapshotAtomically(const std::filesystem::path& saveDir,
                                        const CtrSaveDataSnapshot& snapshot,
                                        CtrSaveJournal* journal,
                                        const std::filesystem::path& preloadBackupDir,
                                        std::string* error = nullptr);

// Restores saveDir and its optional sibling .format from a verified backup
// directory (such as a preload-* backup) atomically, removing extra files and
// journal leftovers, and resets journal cleanly.
bool RestoreCtrSaveDataFromBackup(const std::filesystem::path& saveDir,
                                  const std::filesystem::path& backupDir,
                                  CtrSaveJournal* journal,
                                  std::string* error = nullptr);
// Tests on the PC: simulates the Horizon rename (existing destination -> EEXIST).
void SetCtrSaveRenameFailsOnExistingForTesting(bool enabled) noexcept;
// Tests: renaming `from` to `to` fails (EIO) when fault returns true.
void SetCtrSaveRenameFaultForTesting(
    std::function<bool(const std::filesystem::path& from, const std::filesystem::path& to)> fault);
// Tests: called after writing each copy (backup or temporary), before the
// verification; allows corrupting the copy (an SD card that writes wrong data).
void SetCtrSaveCopyFaultForTesting(std::function<void(const std::filesystem::path& destination)> fault);

// State of one run on a save folder (survives a savestate restore: the host
// passes the same object on).
class CtrSaveJournal {
  public:
    static constexpr size_t kMaxCachedSaveFileBytes = 256U * 1024U;
    static constexpr size_t kMaxTotalCachedSaveBytes = 4U * 1024U * 1024U;

    using ReadSinkFn = bool (*)(void* context, size_t dstOffset,
                                std::span<const uint8_t> chunk);

    explicit CtrSaveJournal(std::filesystem::path saveDirectory);
    ~CtrSaveJournal();

    // When enabled, Flush/Close/CommitAll of RAM-buffered transactions hand off
    // the verified backup + atomic .tmp -> .new -> final disk swap to a
    // serialized background service thread while keeping the latest bytes pinned
    // in mRamCache (eliminating 50+ ms microSD save stalls on the game thread).
    // Destructor, delete, format, spill, and savestate snapshot/restore drain
    // all queued commits before touching disk.
    void SetAsyncBufferedCommit(bool enabled) noexcept;
    [[nodiscard]] bool AsyncBufferedCommitEnabled() const noexcept {
        return mAsyncBufferedCommit.load(std::memory_order_acquire);
    }
    void DrainAsyncCommits() noexcept;

    const std::filesystem::path& Directory() const noexcept { return mDirectory; }
    // Is file a save file (and not from extdata/RomFS)?
    bool Covers(const std::filesystem::path& file) const;
    // Once per run: finishes interrupted swaps and puts aside the uncommitted
    // temporaries. The host calls it when the journal is created, that is, on
    // the first access to the save in the run (including restore).
    void RecoverOnce();
    // Make the session's verified backup of existing save files before the
    // game's first write (e.g. at startup or when the save archive opens, B35),
    // skipping files whose exact bytes are already preserved in the latest
    // backup generation so read-only runs do not churn backup history.
    // Guarded once per save-root session so repeated OpenArchive calls do not
    // re-scan disk.
    void PrepareSessionBackup();
    bool IsSessionBackupPrepared() const noexcept {
        return mSessionBackupPrepared.load(std::memory_order_acquire);
    }
    uint64_t SessionBackupScanCount() const noexcept {
        return mSessionBackupScans.load(std::memory_order_acquire);
    }
    // Where to read/write now: the temporary if there is a pending write; the
    // .sm3dl-new if this run's swap could not install it.
    std::filesystem::path ActivePath(const std::filesystem::path& file) const;
    // True if file exists in the RAM mirror, active journal state, or on disk.
    bool HasFile(const std::filesystem::path& file);
    // Fast RAM-only size lookup (0 disk I/O); returns false on cache miss.
    bool TryGetCachedFileSize(const std::filesystem::path& file, uint64_t* outSize) const;
    // Returns the active file size, served from the RAM mirror when cached.
    bool FileSize(const std::filesystem::path& file, uint64_t* outSize);
    bool HasCachedFile(const std::filesystem::path& file) const;
    bool TryReadCachedBytes(const std::filesystem::path& file,
                            std::vector<uint8_t>* outBytes) const;
    // Zero-copy read into a caller sink. Populates the RAM mirror for files
    // <= kMaxCachedSaveFileBytes on first read so subsequent reads hit RAM.
    bool ReadFile(const std::filesystem::path& file, uint64_t offset, uint32_t length,
                  ReadSinkFn sink, void* context, uint32_t* bytesRead,
                  bool* sinkFailed = nullptr);
    // Coalesces writes in the RAM mirror for files <= kMaxCachedSaveFileBytes
    // and flushes atomically on Flush/Close/CommitAll; spills transparently to
    // the disk journal when a file exceeds kMaxCachedSaveFileBytes.
    bool WriteFile(const std::filesystem::path& file, uint64_t& writer, uint64_t offset,
                   std::span<const uint8_t> data, uint64_t* outNewSize);
    // Resizes in the RAM mirror when within kMaxCachedSaveFileBytes, or spills
    // to the disk journal when larger.
    bool ResizeFile(const std::filesystem::path& file, uint64_t& writer, uint64_t size);
    // Cache coherence notifications for host archive file operations.
    void NotifyFileCreated(const std::filesystem::path& file, uint64_t size);
    void NotifyFileRenamed(const std::filesystem::path& source,
                           const std::filesystem::path& destination);
    void InvalidateUnder(const std::filesystem::path& directory);
    // Before writing/resizing: backup (1x per run), copy to the temporary (1x
    // per transaction) and registration of the handle as a writer.
    // writer = handle identifier (0: the journal assigns a new one).
    // coversFromStartTo: the write that opens the transaction starts at offset
    // 0 and ends there. When the file on the card is no larger, that write
    // replaces every byte the copy would bring, so the temporary starts empty
    // (as for a new file) instead of as a verified copy: three card operations
    // fewer per save (B35, the lag when saving). When truncateOnOpen is
    // provided and the temporary starts empty, *truncateOnOpen is set to true
    // so the write opens and truncates the temporary directly instead of
    // opening and closing an empty file first.
    bool BeginWrite(const std::filesystem::path& file, uint64_t& writer,
                    std::optional<uint64_t> coversFromStartTo = std::nullopt,
                    bool* truncateOnOpen = nullptr,
                    std::optional<uint64_t> knownExistingSize = std::nullopt);
    // Write/SetSize failed after BeginWrite: the transaction is not installed.
    void MarkFailed(const std::filesystem::path& file);
    // FSFILE_Flush of handle writer: commits if it is the only writer.
    bool Flush(const std::filesystem::path& file, uint64_t writer);
    // FSFILE_Close/svcCloseHandle of handle writer: commits if it was the last.
    bool Close(const std::filesystem::path& file, uint64_t writer);
    // ControlArchive(commit): commits all (fails if any failed).
    bool CommitAll();
    // Savestate restore: forgets writers that no longer exist.
    void RetainWriters(const std::set<uint64_t>& writers);
    // DeleteFile: keeps the current version in the backups and discards the transaction.
    bool PrepareDelete(const std::filesystem::path& file);
    // FormatSaveData: commits what is pending and moves the folder (if it has
    // anything) to <save>-backups/format-<date>. False = do not format.
    bool MoveSaveAsideForFormat();
    // Relative generic paths of files currently tracked as pending (.sm3dl-tmp)
    // or stranded (.sm3dl-new) by this journal.
    std::set<std::string> PendingAndStrandedRelativePaths() const;
    // Clears in-memory pending/stranded/backup state after an external atomic
    // restore replaces saveDir on disk, while preserving monotonic writer IDs.
    void ResetAfterExternalRestore();

  private:
    struct Transaction {
        std::set<uint64_t> Writers;
        bool Failed = false;
        bool BufferedInRam = false;
    };
    struct CachedFile {
        std::vector<uint8_t> Bytes;
        uint64_t LastAccess = 0U;
        uint64_t AsyncCommitSeq = 0U;
        bool Dirty = false;
        bool PinnedForAsync = false;
    };
    struct AsyncCommitJob {
        std::string Key;
        std::filesystem::path File;
        std::vector<uint8_t> Bytes;
        uint64_t Seq = 0U;
    };
    void StopAsyncCommitWorker() noexcept;
    void AsyncCommitWorkerLoop();
    void ExecuteAsyncBufferedCommit(const AsyncCommitJob& job);
    std::string Key(const std::filesystem::path& file) const;
    std::filesystem::path DiskCommittedPathLocked(const std::filesystem::path& file) const;
    void EraseCacheEntryLocked(std::map<std::string, CachedFile>::iterator it);
    void EvictCleanCacheIfNeededLocked(size_t incomingBytes, const std::string& keepKey);
    void StoreCleanCacheLocked(const std::string& key, std::vector<uint8_t> bytes);
    bool SpillBufferedTransactionToDiskLocked(const std::filesystem::path& file,
                                              Transaction& transaction,
                                              std::map<std::string, CachedFile>::iterator cacheIt);
    bool WriteDiskStreamLocked(const std::filesystem::path& target, bool truncateTarget,
                               uint64_t offset, std::span<const uint8_t> data,
                               uint64_t* outNewSize);
    bool Backup(const std::filesystem::path& file, bool beforeDelete);
    std::filesystem::path Generation();
    // Commits the transaction (or, if it failed, puts the temporary aside).
    bool CommitNow(const std::string& key);
    // Finishes the installation of a .sm3dl-new that was left behind.
    bool InstallStranded(const std::string& key);

    mutable std::recursive_mutex mMutex;
    std::filesystem::path mDirectory;
    std::filesystem::path mBackupRoot;
    std::filesystem::path mGeneration;
    bool mGenerationRegistered = false;
    std::map<std::string, Transaction> mPending;
    std::set<std::string> mStranded;
    std::set<std::string> mBackedUp;
    std::map<std::string, CachedFile> mRamCache;
    size_t mTotalCachedBytes = 0U;
    uint64_t mCacheClock = 0U;
    uint64_t mNextWriter = 1U;
    bool mRecovered = false;
    std::atomic<bool> mSessionBackupPrepared{false};
    std::filesystem::path mPreparedSaveRoot;
    std::atomic<uint64_t> mSessionBackupScans{0U};

    // Background commit queue for RAM-buffered transactions. Lock ordering:
    // mMutex -> mAsyncMutex (never reversed); DrainAsyncCommits() is always
    // called without mMutex held.
    std::atomic<bool> mAsyncBufferedCommit{false};
    std::atomic<uint32_t> mAsyncPendingCount{0U};
    uint64_t mAsyncSeq = 0U;
    std::mutex mAsyncMutex;
    std::condition_variable mAsyncCv;
    std::condition_variable mAsyncDoneCv;
    std::deque<AsyncCommitJob> mAsyncQueue;
    bool mAsyncBusy = false;
    bool mAsyncStop = false;
    std::thread mAsyncThread;
};

} // namespace Sm3dlNativeGame
