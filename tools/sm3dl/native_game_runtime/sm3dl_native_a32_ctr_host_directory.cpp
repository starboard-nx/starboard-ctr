// fs:USER OpenDirectory and the directory session (Read/Close).
//
// Azahar semantics: SaveDataArchive::OpenDirectory (errors per path state),
// DiskDirectory::Read (0x228-byte entry, UTF-16 name + 8.3 name from
// FileUtil::SplitFilename83) and Service::FS::Directory (IPC). Only the
// folder backend (save and extdata); with NativeA32CtrFilesystem the request
// is a named failure.
//
// The directory is snapshotted once in name order when opened (or lazily on the
// first Read after a savestate restore), and FileOffset holds how many entries
// were already delivered: the savestate only needs the path and the cursor.
// Save journal files (sm3dl_native_a32_ctr_save_safety.h) belong to the host
// and do not appear; the size is that of the journal's active file (including
// RAM-coalesced writes), the same one that File:GetSize returns.

#include "sm3dl_native_a32_ctr_host.h"

#include "sm3dl_native_a32_ctr_host_internal.h"
#include "sm3dl_native_a32_ctr_save_safety.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <string>
#include <string_view>
#include <vector>

namespace Sm3dlNativeGame {

namespace {

constexpr size_t kDirectoryNameUnits = 0x106U;

struct DirectoryEntry {
    std::filesystem::path Name;
    bool Directory = false;
    uint64_t Size = 0;
};

class DirectorySnapshotBackend final : public NativeA32CtrFile {
  public:
    explicit DirectorySnapshotBackend(std::vector<DirectoryEntry> entries)
        : Entries(std::move(entries)) {}
    bool Read(uint64_t, std::span<uint8_t>, uint32_t*) override { return false; }
    bool Write(uint64_t, std::span<const uint8_t>, uint32_t*) override { return false; }
    bool Resize(uint64_t) override { return false; }
    uint64_t Size() const noexcept override { return Entries.size(); }

    std::vector<DirectoryEntry> Entries;
};

bool IsSaveJournalName(std::string_view name) {
    for (const auto suffix : {kCtrSaveJournalTemporarySuffix, kCtrSaveJournalCommittedSuffix,
                              kCtrSaveJournalPreviousSuffix}) {
        if (name.size() > suffix.size() && name.ends_with(suffix)) return true;
    }
    return false;
}

std::vector<DirectoryEntry> ListDirectory(const std::filesystem::path& directory,
                                          CtrSaveJournal* journal) {
    std::vector<DirectoryEntry> entries;
    std::error_code error;
    for (std::filesystem::directory_iterator it(directory, error), end; !error && it != end;
         it.increment(error)) {
        const auto name = it->path().filename();
        if (journal != nullptr && IsSaveJournalName(name.string())) continue;
        std::error_code typeError;
        const auto status = it->symlink_status(typeError);
        if (typeError) continue;
        DirectoryEntry entry{name, std::filesystem::is_directory(status), 0U};
        if (!entry.Directory) {
            if (!std::filesystem::is_regular_file(status)) continue;
            if (journal != nullptr) {
                if (!journal->FileSize(it->path(), &entry.Size)) continue;
            } else {
                entry.Size = std::filesystem::file_size(it->path(), typeError);
                if (typeError) continue;
            }
        }
        entries.push_back(std::move(entry));
    }
    std::sort(entries.begin(), entries.end(), [](const DirectoryEntry& a, const DirectoryEntry& b) {
        return a.Name.string() < b.Name.string();
    });
    return entries;
}

std::u16string NameUtf16(const std::filesystem::path& name) {
    try {
        return name.u16string();
    } catch (const std::exception&) {
        // Host name that is not valid UTF-8: byte by byte.
        const std::string bytes = name.string();
        return std::u16string(bytes.begin(), bytes.end());
    }
}

// FileUtil::SplitFilename83 do Azahar.
void SplitFilename83(const std::string& name, uint8_t* shortName, uint8_t* extension) {
    constexpr std::string_view forbidden = ".\"/\\[]:;=, ";
    std::fill_n(shortName, 8, static_cast<uint8_t>(' '));
    std::fill_n(extension, 3, static_cast<uint8_t>(' '));
    auto point = name.rfind('.');
    if (point == name.size() - 1U) point = name.rfind('.', point);
    size_t used = 0;
    for (const char letter : name.substr(0, point)) {
        if (forbidden.find(letter) != std::string_view::npos) continue;
        if (used == 8U) {
            shortName[6] = '~';
            shortName[7] = '1';
            break;
        }
        shortName[used++] = static_cast<uint8_t>(std::toupper(static_cast<unsigned char>(letter)));
    }
    if (point != std::string::npos) {
        used = 0;
        for (const char letter : name.substr(point + 1U, 3U))
            extension[used++] = static_cast<uint8_t>(std::toupper(static_cast<unsigned char>(letter)));
    }
}

std::array<uint8_t, kDirectoryEntrySize> EncodeEntry(const DirectoryEntry& entry) {
    std::array<uint8_t, kDirectoryEntrySize> raw{};
    const auto name = NameUtf16(entry.Name);
    const size_t units = std::min(name.size(), kDirectoryNameUnits - 1U);
    for (size_t i = 0; i < units; ++i) {
        raw[i * 2U] = static_cast<uint8_t>(name[i] & 0xFFU);
        raw[i * 2U + 1U] = static_cast<uint8_t>(name[i] >> 8U);
    }
    const std::string narrow = entry.Name.string();
    SplitFilename83(narrow, &raw[0x20C], &raw[0x216]);
    raw[0x21C] = entry.Directory ? 1U : 0U;
    raw[0x21D] = !narrow.empty() && narrow[0] == '.' ? 1U : 0U;
    raw[0x21E] = entry.Directory ? 0U : 1U;  // SD with the archive bit never cleared
    for (size_t i = 0; i < 8U; ++i) raw[0x220 + i] = static_cast<uint8_t>(entry.Size >> (i * 8U));
    return raw;
}

// A regular file stands at some component of relative (the last included):
// Azahar's PathParser FileInPath/FileFound, answered UnexpectedFileOrDirectory.
bool FileInArchivePath(const std::filesystem::path& root, const std::filesystem::path& relative) {
    auto prefix = root;
    for (const auto& part : relative) {
        prefix /= part;
        std::error_code error;
        if (std::filesystem::is_regular_file(prefix, error)) return true;
    }
    return false;
}

} // namespace

NativeA32HostResult NativeA32CtrHostServices::OpenFsDirectory(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    const std::optional<std::string>& sessionType, uint32_t commandBuffer,
    NativeA32CtrSvcEvent event) {
    uint64_t archiveHandle = 0;
    uint32_t pathType = 0, pathSize = 0, descriptor = 0, pathAddress = 0;
    if (!memory.Read64(commandBuffer + 4U, &archiveHandle, nullptr) ||
        !memory.Read32(commandBuffer + 12U, &pathType) ||
        !memory.Read32(commandBuffer + 16U, &pathSize) ||
        !memory.Read32(commandBuffer + 20U, &descriptor) ||
        !memory.Read32(commandBuffer + 24U, &pathAddress) ||
        (descriptor & 0x3FFU) != 2U || (descriptor >> 14U) != pathSize) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kFsInvalidPath, "open-directory-path-descriptor");
    }
    const auto archive = std::find_if(mArchives.begin(), mArchives.end(),
        [archiveHandle](const ArchiveRecord& record) { return record.Handle == archiveHandle; });
    const bool diskArchive = archive != mArchives.end() && mConfig.Filesystem == nullptr &&
                             !archive->Root.empty() &&
                             IsCtrFolderArchiveId(archive->Id);
    if (archive != mArchives.end() && !diskArchive) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kFsNotImplemented, "open-directory-archive-without-disk-backend");
    }
    const auto relative = DecodeArchiveRelativePath(memory, pathType, pathSize, pathAddress, true);
    uint32_t result = kFsInvalidArchiveHandle;
    uint32_t session = 0;
    if (archive != mArchives.end()) {
        result = kFsInvalidPath;
        // Without following symlinks: neither in the middle (CtrArchivePathContained)
        // nor at the end.
        if (relative && (relative->empty() || CtrArchivePathContained(archive->Root, *relative))) {
            const auto target = relative->empty() ? archive->Root : archive->Root / *relative;
            std::error_code error;
            const auto status = std::filesystem::symlink_status(target, error);
            if (std::filesystem::is_directory(status)) {
                auto directory = std::make_shared<KernelObject>();
                directory->Type = std::string(kFsDirectoryType);
                directory->FilePath = target;
                directory->FileOffset = 0;
                auto* journal = archive->Id == kFsSaveDataArchiveId ? SaveJournal() : nullptr;
                if (journal != nullptr &&
                    journal->Directory() != CtrLexicalDirectory(target) &&
                    !journal->Covers(target)) {
                    journal = nullptr;
                }
                directory->FileBackend =
                    std::make_shared<DirectorySnapshotBackend>(ListDirectory(target, journal));
                session = CreateHandle(directory);
                result = kResultSuccess;
            } else {
                // A file in place of (or in the middle of) the path: UnexpectedFileOrDirectory.
                result = FileInArchivePath(archive->Root, *relative) ? kFsUnexpectedFileOrDirectory
                                                                     : kFsPathNotFound;
            }
        }
    }
    if (!memory.Write32(commandBuffer, kFsOpenDirectoryResponse) ||
        !memory.Write32(commandBuffer + 4U, result) ||
        !memory.Write32(commandBuffer + 8U, kMoveHandleDescriptor) ||
        !memory.Write32(commandBuffer + 12U, session)) {
        if (session != 0U) CloseHandle(session);
        return {NativeA32HostAction::Fault, std::nullopt, 0U, "OpenDirectory reply write failed"};
    }
    state.r[0] = kResultSuccess;
    event.Name += ":OpenDirectory:" + DescribeLowPath(memory, pathType, pathSize, pathAddress);
    event.Detail = result;
    event.Handled = true;
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Resume};
}

// Azahar SaveDataArchive::CreateDirectory: an existing file or directory
// gives DirectoryAlreadyExists, a missing parent PathNotFound, a file in the
// path UnexpectedFileOrDirectory. Titles use this to create extdata folders.
NativeA32HostResult NativeA32CtrHostServices::CreateFsDirectory(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    const std::optional<std::string>& sessionType, uint32_t commandBuffer,
    NativeA32CtrSvcEvent event) {
    uint64_t archiveHandle = 0;
    uint32_t pathType = 0, pathSize = 0, attributes = 0, descriptor = 0, pathAddress = 0;
    if (!memory.Read64(commandBuffer + 8U, &archiveHandle, nullptr) ||
        !memory.Read32(commandBuffer + 16U, &pathType) ||
        !memory.Read32(commandBuffer + 20U, &pathSize) ||
        !memory.Read32(commandBuffer + 24U, &attributes) ||
        !memory.Read32(commandBuffer + 28U, &descriptor) ||
        !memory.Read32(commandBuffer + 32U, &pathAddress) ||
        (descriptor & 0x3FFU) != 2U || (descriptor >> 14U) != pathSize) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kFsInvalidPath, "create-directory-path-descriptor");
    }
    const auto archive = std::find_if(mArchives.begin(), mArchives.end(),
        [archiveHandle](const ArchiveRecord& record) { return record.Handle == archiveHandle; });
    const bool diskArchive = archive != mArchives.end() && mConfig.Filesystem == nullptr &&
                             !archive->Root.empty() &&
                             IsCtrFolderArchiveId(archive->Id);
    if (archive != mArchives.end() && !diskArchive) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kFsNotImplemented, "create-directory-archive-without-disk-backend");
    }
    const auto relative = DecodeArchiveRelativePath(memory, pathType, pathSize, pathAddress);
    uint32_t result = kFsInvalidArchiveHandle;
    if (archive != mArchives.end()) {
        result = kFsInvalidPath;
        if (relative && CtrArchivePathContained(archive->Root, *relative)) {
            const auto target = archive->Root / *relative;
            std::error_code error;
            const auto status = std::filesystem::symlink_status(target, error);
            if (status.type() != std::filesystem::file_type::not_found) {
                result = error ? kFsCommandNotAllowed : kFsDirectoryAlreadyExists;
            } else {
                std::error_code parentError;
                if (FileInArchivePath(archive->Root, *relative)) {
                    result = kFsUnexpectedFileOrDirectory;
                } else if (!std::filesystem::is_directory(target.parent_path(), parentError)) {
                    result = kFsPathNotFound;
                } else {
                    std::error_code createError;
                    result = std::filesystem::create_directory(target, createError) && !createError
                                 ? kResultSuccess : kFsCommandNotAllowed;
                }
            }
        }
    }
    if (!memory.Write32(commandBuffer, kFsCreateDirectoryResponse) ||
        !memory.Write32(commandBuffer + 4U, result)) {
        return {NativeA32HostAction::Fault, std::nullopt, 0U, "CreateDirectory reply write failed"};
    }
    state.r[0] = kResultSuccess;
    event.Name += ":CreateDirectory:" + DescribeLowPath(memory, pathType, pathSize, pathAddress);
    event.Detail = result;
    event.Handled = true;
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Resume};
}

// Azahar SaveDataArchive::DeleteDirectory: the root or a directory with
// entries gives DirectoryNotEmpty, a missing path PathNotFound, a file
// UnexpectedFileOrDirectory. A journal temporary counts as an entry.
NativeA32HostResult NativeA32CtrHostServices::DeleteFsDirectory(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    const std::optional<std::string>& sessionType, uint32_t commandBuffer,
    NativeA32CtrSvcEvent event) {
    uint64_t archiveHandle = 0;
    uint32_t pathType = 0, pathSize = 0, descriptor = 0, pathAddress = 0;
    if (!memory.Read64(commandBuffer + 8U, &archiveHandle, nullptr) ||
        !memory.Read32(commandBuffer + 16U, &pathType) ||
        !memory.Read32(commandBuffer + 20U, &pathSize) ||
        !memory.Read32(commandBuffer + 24U, &descriptor) ||
        !memory.Read32(commandBuffer + 28U, &pathAddress) ||
        (descriptor & 0x3FFU) != 2U || (descriptor >> 14U) != pathSize) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kFsInvalidPath, "delete-directory-path-descriptor");
    }
    const auto archive = std::find_if(mArchives.begin(), mArchives.end(),
        [archiveHandle](const ArchiveRecord& record) { return record.Handle == archiveHandle; });
    const bool diskArchive = archive != mArchives.end() && mConfig.Filesystem == nullptr &&
                             !archive->Root.empty() &&
                             IsCtrFolderArchiveId(archive->Id);
    if (archive != mArchives.end() && !diskArchive) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kFsNotImplemented, "delete-directory-archive-without-disk-backend");
    }
    const auto relative = DecodeArchiveRelativePath(memory, pathType, pathSize, pathAddress, true);
    uint32_t result = kFsInvalidArchiveHandle;
    if (archive != mArchives.end()) {
        result = kFsInvalidPath;
        if (relative && relative->empty()) {
            result = kFsDirectoryNotEmpty;
        } else if (relative && CtrArchivePathContained(archive->Root, *relative)) {
            const auto target = archive->Root / *relative;
            std::error_code error;
            const auto status = std::filesystem::symlink_status(target, error);
            if (status.type() == std::filesystem::file_type::not_found) {
                result = FileInArchivePath(archive->Root, *relative) ? kFsUnexpectedFileOrDirectory
                                                                     : kFsPathNotFound;
            } else if (error) {
                result = kFsCommandNotAllowed;
            } else if (!std::filesystem::is_directory(status)) {
                result = kFsUnexpectedFileOrDirectory;
            } else {
                std::error_code removeError;
                const bool removed = std::filesystem::remove(target, removeError);
                if (removed && !removeError && archive->Id == kFsSaveDataArchiveId) {
                    if (auto* journal = SaveJournal(); journal != nullptr) {
                        journal->InvalidateUnder(target);
                    }
                }
                result = removed && !removeError ? kResultSuccess : kFsDirectoryNotEmpty;
            }
        }
    }
    if (!memory.Write32(commandBuffer, kFsDeleteDirectoryResponse) ||
        !memory.Write32(commandBuffer + 4U, result)) {
        return {NativeA32HostAction::Fault, std::nullopt, 0U, "DeleteDirectory reply write failed"};
    }
    state.r[0] = kResultSuccess;
    event.Name += ":DeleteDirectory:" + DescribeLowPath(memory, pathType, pathSize, pathAddress);
    event.Detail = result;
    event.Handled = true;
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Resume};
}

// RenameFile inside one save or extdata archive on disk. Azahar answers every
// failure with one status code; here a missing source is FileNotFound, an
// existing destination FileAlreadyExists, a missing destination folder
// PathNotFound and a directory or file in the way UnexpectedFileOrDirectory.
// In the save, a file with a write not yet installed by the journal is not
// renamed (CommandNotAllowed): the game closes or commits it first.
NativeA32HostResult NativeA32CtrHostServices::RenameFsFile(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    const std::optional<std::string>& sessionType, uint32_t commandBuffer,
    NativeA32CtrSvcEvent event) {
    uint64_t sourceHandle = 0, destinationHandle = 0;
    uint32_t sourceType = 0, sourceSize = 0, destinationType = 0, destinationSize = 0;
    uint32_t sourceDescriptor = 0, sourceAddress = 0, destinationDescriptor = 0, destinationAddress = 0;
    if (!memory.Read64(commandBuffer + 8U, &sourceHandle, nullptr) ||
        !memory.Read32(commandBuffer + 16U, &sourceType) ||
        !memory.Read32(commandBuffer + 20U, &sourceSize) ||
        !memory.Read64(commandBuffer + 24U, &destinationHandle, nullptr) ||
        !memory.Read32(commandBuffer + 32U, &destinationType) ||
        !memory.Read32(commandBuffer + 36U, &destinationSize) ||
        !memory.Read32(commandBuffer + 40U, &sourceDescriptor) ||
        !memory.Read32(commandBuffer + 44U, &sourceAddress) ||
        !memory.Read32(commandBuffer + 48U, &destinationDescriptor) ||
        !memory.Read32(commandBuffer + 52U, &destinationAddress) ||
        (sourceDescriptor & 0x3FFU) != 2U || (sourceDescriptor >> 14U) != sourceSize ||
        (destinationDescriptor & 0x3FFU) != 2U || (destinationDescriptor >> 14U) != destinationSize) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kFsInvalidPath, "rename-file-path-descriptor");
    }
    const auto find = [this](uint64_t handle) {
        return std::find_if(mArchives.begin(), mArchives.end(),
                            [handle](const ArchiveRecord& record) { return record.Handle == handle; });
    };
    const auto archive = find(sourceHandle);
    uint32_t result = kFsInvalidArchiveHandle;
    if (archive != mArchives.end() && find(destinationHandle) != mArchives.end()) {
        if (destinationHandle != sourceHandle) {
            return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                 kFsNotImplemented, "rename-file-between-archives");
        }
        const bool diskArchive = mConfig.Filesystem == nullptr && !archive->Root.empty() &&
                                 IsCtrFolderArchiveId(archive->Id);
        if (!diskArchive) {
            return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                                 kFsNotImplemented, "rename-file-archive-without-disk-backend");
        }
        const auto from = DecodeArchiveRelativePath(memory, sourceType, sourceSize, sourceAddress);
        const auto to = DecodeArchiveRelativePath(memory, destinationType, destinationSize, destinationAddress);
        result = kFsInvalidPath;
        if (from && to && CtrArchivePathContained(archive->Root, *from) &&
            CtrArchivePathContained(archive->Root, *to)) {
            const auto source = archive->Root / *from;
            const auto destination = archive->Root / *to;
            std::error_code error, destinationError, parentError;
            const auto sourceStatus = std::filesystem::symlink_status(source, error);
            const auto destinationStatus = std::filesystem::symlink_status(destination, destinationError);
            auto* journal = archive->Id == kFsSaveDataArchiveId ? SaveJournal() : nullptr;
            if (sourceStatus.type() == std::filesystem::file_type::not_found) {
                result = FileInArchivePath(archive->Root, from->parent_path())
                             ? kFsUnexpectedFileOrDirectory : kFsFileNotFound;
            } else if (error || !std::filesystem::is_regular_file(sourceStatus)) {
                result = error ? kFsCommandNotAllowed : kFsUnexpectedFileOrDirectory;
            } else if (destinationStatus.type() != std::filesystem::file_type::not_found) {
                result = destinationError ? kFsCommandNotAllowed
                         : std::filesystem::is_regular_file(destinationStatus) ? kFsFileAlreadyExists
                                                                               : kFsUnexpectedFileOrDirectory;
            } else if (FileInArchivePath(archive->Root, to->parent_path())) {
                result = kFsUnexpectedFileOrDirectory;
            } else if (!std::filesystem::is_directory(destination.parent_path(), parentError)) {
                result = kFsPathNotFound;
            } else if (journal != nullptr &&
                       (journal->ActivePath(source) != source || journal->ActivePath(destination) != destination)) {
                result = kFsCommandNotAllowed;
            } else {
                std::error_code renameError;
                std::filesystem::rename(source, destination, renameError);
                if (!renameError) {
                    if (journal != nullptr) {
                        journal->NotifyFileRenamed(source, destination);
                    } else if (IsCtrExtDataArchiveId(archive->Id)) {
                        InvalidateExtDataCachePath(source);
                        InvalidateExtDataCachePath(destination);
                    }
                }
                result = renameError ? kFsCommandNotAllowed : kResultSuccess;
            }
        }
    }
    if (!memory.Write32(commandBuffer, kFsRenameFileResponse) || !memory.Write32(commandBuffer + 4U, result)) {
        return {NativeA32HostAction::Fault, std::nullopt, 0U, "RenameFile reply write failed"};
    }
    state.r[0] = kResultSuccess;
    event.Name += ":RenameFile:" + DescribeLowPath(memory, sourceType, sourceSize, sourceAddress) + "->" +
                  DescribeLowPath(memory, destinationType, destinationSize, destinationAddress);
    event.Detail = result;
    event.Handled = true;
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Resume};
}

NativeA32HostResult NativeA32CtrHostServices::HandleDirectoryRequest(
    sm3dl::recomp::a32::GuestState& state, NativeA32Memory& memory,
    const std::optional<std::string>& sessionType, uint32_t commandBuffer,
    NativeA32CtrSvcEvent event) {
    const auto* handle = LookupHandle(state.r[0]);
    if (handle == nullptr || handle->Object == nullptr) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kInvalidSessionHandle, "directory-handle");
    }
    auto& directory = *handle->Object;
    if (event.Detail == kDirectoryCloseRequest) {
        if (!memory.Write32(commandBuffer, kDirectoryCloseResponse) ||
            !memory.Write32(commandBuffer + 4U, kResultSuccess)) {
            return {NativeA32HostAction::Fault, std::nullopt, 0U, "Directory:Close reply write failed"};
        }
        directory.FileBackend.reset();
        directory.FileClosed = true;
        state.r[0] = kResultSuccess;
        event.Name += ":Directory:Close";
        event.Handled = true;
        mSvcEvents.push_back(std::move(event));
        return {NativeA32HostAction::Resume};
    }
    if (event.Detail != kDirectoryReadRequest) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kFsNotImplemented, "unsupported-directory-command");
    }
    uint32_t count = 0, descriptor = 0, address = 0;
    if (!memory.Read32(commandBuffer + 4U, &count) ||
        !memory.Read32(commandBuffer + 8U, &descriptor) ||
        !memory.Read32(commandBuffer + 12U, &address)) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kInvalidBufferDescriptor, "directory-read-unreadable");
    }
    const uint32_t permission = descriptor & 0xFU;
    const uint64_t bytes = static_cast<uint64_t>(count) * kDirectoryEntrySize;
    if ((permission != 0xCU && permission != 0xEU) || (descriptor >> 4U) < bytes ||
        (bytes != 0U && !memory.IsWritable(address, static_cast<uint32_t>(bytes)))) {
        return FailFsRequest(state, memory, commandBuffer, sessionType, event,
                             kInvalidBufferDescriptor, "directory-read-buffer");
    }
    if (!directory.FileBackend) {
        auto* journal = SaveJournal();
        // Covers() is only for what lies inside the save; the root also belongs to it.
        if (journal != nullptr && journal->Directory() != CtrLexicalDirectory(directory.FilePath) &&
            !journal->Covers(directory.FilePath))
            journal = nullptr;
        directory.FileBackend = std::make_shared<DirectorySnapshotBackend>(
            ListDirectory(directory.FilePath, journal));
    }
    const auto& entries =
        static_cast<const DirectorySnapshotBackend*>(directory.FileBackend.get())->Entries;
    uint32_t read = 0;
    for (uint64_t index = directory.FileOffset; index < entries.size() && read < count; ++index, ++read) {
        const auto raw = EncodeEntry(entries[index]);
        if (!memory.WriteBytes(address + read * kDirectoryEntrySize, raw)) {
            return {NativeA32HostAction::Fault, std::nullopt, 0U, "Directory:Read entry write failed"};
        }
    }
    directory.FileOffset += read;
    if (!memory.Write32(commandBuffer, kDirectoryReadResponse) ||
        !memory.Write32(commandBuffer + 4U, kResultSuccess) ||
        !memory.Write32(commandBuffer + 8U, read) ||
        !memory.Write32(commandBuffer + 12U, descriptor) ||
        !memory.Write32(commandBuffer + 16U, address)) {
        return {NativeA32HostAction::Fault, std::nullopt, 0U, "Directory:Read reply write failed"};
    }
    state.r[0] = kResultSuccess;
    event.Name += ":Directory:Read:" + std::to_string(read);
    event.Handled = true;
    mSvcEvents.push_back(std::move(event));
    return {NativeA32HostAction::Resume};
}

} // namespace Sm3dlNativeGame
