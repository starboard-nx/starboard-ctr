#include "sm3dl_switch_elf_loader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <new>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#if defined(__SWITCH__)
#include "sm3dl_whole_aot_asm_helpers.h"
#include <cxxabi.h>
#include <fcntl.h>
#include <switch.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__has_include)
#if __has_include(<zstd.h>)
#include <zstd.h>
#define SM3DL_ELF_LOADER_HAVE_ZSTD_HEADER 1
#endif
#endif
#if !defined(SM3DL_ELF_LOADER_HAVE_ZSTD_HEADER)
extern "C" {
struct ZSTD_DCtx_s;
typedef struct ZSTD_DCtx_s ZSTD_DCtx;
typedef ZSTD_DCtx ZSTD_DStream;
typedef struct ZSTD_inBuffer_s {
    const void* src;
    size_t size;
    size_t pos;
} ZSTD_inBuffer;
typedef struct ZSTD_outBuffer_s {
    void* dst;
    size_t size;
    size_t pos;
} ZSTD_outBuffer;
ZSTD_DCtx* ZSTD_createDCtx(void);
size_t ZSTD_freeDCtx(ZSTD_DCtx* dctx);
size_t ZSTD_decompressStream(ZSTD_DStream* zds, ZSTD_outBuffer* output, ZSTD_inBuffer* input);
unsigned ZSTD_isError(size_t code);
const char* ZSTD_getErrorName(size_t code);
unsigned long long ZSTD_getFrameContentSize(const void* src, size_t srcSize);
}
#endif

extern "C" {
const void* Sm3dlHostRustAotFindEntry(uint32_t pc) noexcept;
void __register_frame_info(const void* begin, void* ob) noexcept;
void* __deregister_frame_info(const void* begin) noexcept;
void __gxx_personality_v0();
void _Unwind_Resume(void*);
int __cxa_atexit(void (*func)(void*), void* arg, void* dso) noexcept;
int __cxa_guard_acquire(uint64_t* guard) noexcept;
void __cxa_guard_release(uint64_t* guard) noexcept;
void __cxa_guard_abort(uint64_t* guard) noexcept;
void* __cxa_allocate_exception(size_t thrown_size) noexcept;
void __cxa_free_exception(void* thrown_exception) noexcept;
[[noreturn]] void __cxa_throw(void* thrown_exception, void* tinfo, void (*dest)(void*));
[[noreturn]] void __cxa_rethrow();
void* __cxa_begin_catch(void* exc_obj_in) noexcept;
void __cxa_end_catch();
void __cxa_pure_virtual();
void __cxa_throw_bad_array_new_length();
void __assert_func(const char*, int, const char*, const char*);
extern const void* _ZTVN10__cxxabiv117__class_type_infoE[];
extern const void* _ZTVN10__cxxabiv120__si_class_type_infoE[];
extern const void* _ZTVN10__cxxabiv121__vmi_class_type_infoE[];
}

namespace std {
[[noreturn]] void __throw_bad_alloc();
[[noreturn]] void __throw_bad_array_new_length();
[[noreturn]] void __throw_bad_function_call();
[[noreturn]] void __throw_length_error(const char*);
[[noreturn]] void __throw_logic_error(const char*);
[[noreturn]] void __throw_out_of_range(const char*);
[[noreturn]] void __throw_out_of_range_fmt(const char*, ...);
[[noreturn]] void __throw_runtime_error(const char*);
[[noreturn]] void __throw_invalid_argument(const char*);
} // namespace std
#endif

namespace Sm3dlNativeGame {
namespace {

constexpr uint64_t kPageSize = 0x1000U;
constexpr uint64_t kMaxModuleBytes = 256ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMaxTlsBytes = 64ULL * 1024ULL;
constexpr size_t kMaxLoadSegments = 8U;

constexpr uint8_t kElfClass64 = 2U;
constexpr uint8_t kElfData2Lsb = 1U;
constexpr uint16_t kEtDyn = 3U;
constexpr uint16_t kEmAArch64 = 183U;

constexpr uint32_t kPtLoad = 1U;
constexpr uint32_t kPtDynamic = 2U;
constexpr uint32_t kPtTls = 7U;

constexpr uint32_t kShtDynSym = 11U;

constexpr uint64_t kDtNull = 0U;
constexpr uint64_t kDtPltRelSz = 2U;
constexpr uint64_t kDtStrTab = 5U;
constexpr uint64_t kDtSymTab = 6U;
constexpr uint64_t kDtRela = 7U;
constexpr uint64_t kDtRelaSz = 8U;
constexpr uint64_t kDtRelaEnt = 9U;
constexpr uint64_t kDtStrSz = 10U;
constexpr uint64_t kDtSymEnt = 11U;
constexpr uint64_t kDtPltRel = 20U;
constexpr uint64_t kDtJmpRel = 23U;
constexpr uint64_t kDtInitArray = 25U;
constexpr uint64_t kDtFiniArray = 26U;
constexpr uint64_t kDtInitArraySz = 27U;
constexpr uint64_t kDtFiniArraySz = 28U;

constexpr uint32_t kRAArch64None = 0U;
constexpr uint32_t kRAArch64Abs64 = 257U;
constexpr uint32_t kRAArch64GlobDat = 1025U;
constexpr uint32_t kRAArch64JumpSlot = 1026U;
constexpr uint32_t kRAArch64Relative = 1027U;

constexpr uint16_t kShnUndef = 0U;
constexpr uint8_t kStbWeak = 2U;

struct Elf64Ehdr {
    uint8_t e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};

struct Elf64Phdr {
    uint32_t p_type;
    uint32_t p_flags;
    uint64_t p_offset;
    uint64_t p_vaddr;
    uint64_t p_paddr;
    uint64_t p_filesz;
    uint64_t p_memsz;
    uint64_t p_align;
};

struct Elf64Shdr {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
};

struct Elf64Dyn {
    int64_t d_tag;
    uint64_t d_val;
};

struct Elf64Sym {
    uint32_t st_name;
    uint8_t st_info;
    uint8_t st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
};

struct Elf64Rela {
    uint64_t r_offset;
    uint64_t r_info;
    int64_t r_addend;
};

static_assert(sizeof(Elf64Ehdr) == 64U);
static_assert(sizeof(Elf64Phdr) == 56U);
static_assert(sizeof(Elf64Shdr) == 64U);
static_assert(sizeof(Elf64Dyn) == 16U);
static_assert(sizeof(Elf64Sym) == 24U);
static_assert(sizeof(Elf64Rela) == 24U);

bool SetError(std::string* error, std::string_view message) {
    if (error != nullptr) {
        *error = std::string(message);
    }
    return false;
}

template <typename T>
bool ReadStruct(std::span<const uint8_t> bytes, uint64_t offset, T& out) noexcept {
    if (offset > bytes.size() || sizeof(T) > bytes.size() - offset) {
        return false;
    }
    std::memcpy(&out, bytes.data() + offset, sizeof(T));
    return true;
}

uint64_t AlignDownPage(uint64_t value) noexcept {
    return value & ~(kPageSize - 1U);
}

bool AlignUpPage(uint64_t value, uint64_t& out) noexcept {
    if (value > std::numeric_limits<uint64_t>::max() - (kPageSize - 1U)) {
        return false;
    }
    out = (value + (kPageSize - 1U)) & ~(kPageSize - 1U);
    return true;
}

bool CheckSpanInRange(uint64_t offset, uint64_t size, uint64_t limit) noexcept {
    return offset <= limit && size <= limit - offset;
}

std::string_view ReadCString(std::span<const uint8_t> strTab, uint64_t offset) noexcept {
    if (offset >= strTab.size()) {
        return {};
    }
    const uint8_t* start = strTab.data() + offset;
    const size_t maxLen = strTab.size() - static_cast<size_t>(offset);
    const void* nul = std::memchr(start, '\0', maxLen);
    if (nul == nullptr) {
        return {};
    }
    return std::string_view(reinterpret_cast<const char*>(start),
                            static_cast<size_t>(static_cast<const uint8_t*>(nul) - start));
}

bool ResolveSymbolAddress(const SwitchElfLayout& layout,
                          std::span<const uint8_t> materializedImage,
                          uintptr_t runtimeLoadBias,
                          uint32_t symIndex,
                          std::span<const SwitchElfImport> imports,
                          const std::unordered_map<std::string_view, uintptr_t>* importMap,
                          uintptr_t& outAddr,
                          std::string* error) {
    if (layout.SymTabVaddr == 0U || layout.SymEnt < sizeof(Elf64Sym) ||
        layout.StrTabVaddr == 0U || layout.StrTabSize == 0U) {
        return SetError(error, "ELF relocation references symbol without valid DT_SYMTAB/DT_STRTAB");
    }
    if (layout.SymCount != 0U && symIndex >= layout.SymCount) {
        return SetError(error, "ELF relocation symbol index out of range");
    }
    const uint64_t symOffset = layout.SymTabVaddr + static_cast<uint64_t>(symIndex) * layout.SymEnt;
    Elf64Sym sym{};
    if (!ReadStruct(materializedImage, symOffset, sym)) {
        return SetError(error, "ELF relocation symbol entry out of bounds");
    }
    if (sym.st_shndx != kShnUndef) {
        if (sym.st_value > layout.TotalMemorySize) {
            return SetError(error, "ELF defined symbol value lies outside mapped image");
        }
        outAddr = runtimeLoadBias + static_cast<uintptr_t>(sym.st_value);
        return true;
    }
    if (!CheckSpanInRange(layout.StrTabVaddr, layout.StrTabSize, materializedImage.size())) {
        return SetError(error, "ELF DT_STRTAB lies outside mapped image");
    }
    const std::span<const uint8_t> strTab = materializedImage.subspan(
        static_cast<size_t>(layout.StrTabVaddr), static_cast<size_t>(layout.StrTabSize));
    const std::string_view name = ReadCString(strTab, sym.st_name);
    if (name.empty()) {
        return SetError(error, "ELF undefined symbol has invalid name");
    }
    if (importMap != nullptr) {
        if (const auto it = importMap->find(name); it != importMap->end()) {
            outAddr = it->second;
            return true;
        }
    } else {
        for (const SwitchElfImport& imp : imports) {
            if (imp.Name != nullptr && name == imp.Name) {
                outAddr = imp.Address;
                return true;
            }
        }
    }
    const uint8_t bind = static_cast<uint8_t>(sym.st_info >> 4U);
    if (bind == kStbWeak) {
        outAddr = 0U;
        return true;
    }
    return SetError(error, "unresolved ELF import symbol: " + std::string(name));
}

bool ApplyRelaTable(const SwitchElfLayout& layout,
                    std::span<uint8_t> materializedImage,
                    uintptr_t runtimeLoadBias,
                    uint64_t tableVaddr,
                    uint64_t tableSize,
                    uint64_t entrySize,
                    std::span<const SwitchElfImport> imports,
                    std::string* error) {
    if (tableSize == 0U) {
        return true;
    }
    if (entrySize < sizeof(Elf64Rela) || (tableSize % entrySize) != 0U) {
        return SetError(error, "invalid ELF relocation table entry size");
    }
    if (!CheckSpanInRange(tableVaddr, tableSize, materializedImage.size())) {
        return SetError(error, "ELF relocation table lies outside mapped image");
    }
    const size_t imageSize = materializedImage.size();
    if (imageSize < sizeof(uint64_t)) {
        return SetError(error, "ELF relocation target offset lies outside mapped image");
    }
    const uint64_t maxTargetOffset = static_cast<uint64_t>(imageSize - sizeof(uint64_t));
    const uint8_t* const tableBase = materializedImage.data() + static_cast<size_t>(tableVaddr);
    uint8_t* const imageBase = materializedImage.data();
    const uint64_t loadBiasU64 = static_cast<uint64_t>(runtimeLoadBias);
    const uint64_t count = tableSize / entrySize;
    std::unordered_map<std::string_view, uintptr_t> importMap;
    bool importMapBuilt = false;
    for (uint64_t i = 0U; i < count; ++i) {
        Elf64Rela rela{};
        std::memcpy(&rela, tableBase + static_cast<size_t>(i * entrySize), sizeof(rela));
        const uint32_t type = static_cast<uint32_t>(rela.r_info & 0xFFFFFFFFULL);
        if (type == kRAArch64None) {
            continue;
        }
        if (rela.r_offset > maxTargetOffset) {
            return SetError(error, "ELF relocation target offset lies outside mapped image");
        }
        uint64_t value = 0U;
        if (type == kRAArch64Relative) {
            value = loadBiasU64 + static_cast<uint64_t>(rela.r_addend);
        } else if (type == kRAArch64Abs64 || type == kRAArch64GlobDat || type == kRAArch64JumpSlot) {
            if (!importMapBuilt && imports.size() > 8U) {
                importMap.reserve(imports.size() * 2U);
                for (const SwitchElfImport& imp : imports) {
                    if (imp.Name != nullptr) {
                        importMap.try_emplace(std::string_view(imp.Name), imp.Address);
                    }
                }
                importMapBuilt = true;
            }
            const uint32_t symIndex = static_cast<uint32_t>(rela.r_info >> 32U);
            uintptr_t symAddr = 0U;
            if (!ResolveSymbolAddress(layout,
                                      std::span<const uint8_t>(imageBase, imageSize),
                                      runtimeLoadBias, symIndex, imports,
                                      importMapBuilt ? &importMap : nullptr,
                                      symAddr, error)) {
                return false;
            }
            value = static_cast<uint64_t>(symAddr) + static_cast<uint64_t>(rela.r_addend);
        } else {
            return SetError(error, "unsupported AArch64 ELF relocation type " + std::to_string(type));
        }
        std::memcpy(imageBase + static_cast<size_t>(rela.r_offset), &value, sizeof(value));
    }
    return true;
}

uintptr_t LookupExportFromTables(std::span<const uint8_t> symTab,
                                 uint64_t symEnt,
                                 std::span<const uint8_t> strTab,
                                 uint64_t totalMemorySize,
                                 uintptr_t runtimeLoadBias,
                                 std::string_view symbolName) noexcept {
    if (symTab.empty() || strTab.empty() || symEnt < sizeof(Elf64Sym) || symbolName.empty()) {
        return 0U;
    }
    const size_t count = symTab.size() / static_cast<size_t>(symEnt);
    for (size_t i = 0U; i < count; ++i) {
        Elf64Sym sym{};
        if (!ReadStruct(symTab, static_cast<uint64_t>(i) * symEnt, sym)) {
            break;
        }
        if (sym.st_shndx == kShnUndef || sym.st_value > totalMemorySize) {
            continue;
        }
        if (ReadCString(strTab, sym.st_name) == symbolName) {
            return runtimeLoadBias + static_cast<uintptr_t>(sym.st_value);
        }
    }
    return 0U;
}

bool StreamReadExactAt(std::istream& stream,
                       uint64_t fileSize,
                       uint64_t offset,
                       void* dst,
                       size_t len) {
    if (!CheckSpanInRange(offset, len, fileSize)) {
        return false;
    }
    if (len == 0U) {
        return true;
    }
    if (offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        len > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        return false;
    }
    stream.clear();
    stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!stream) {
        return false;
    }
    stream.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(len));
    return static_cast<bool>(stream) &&
           stream.gcount() == static_cast<std::streamsize>(len);
}

template <typename ReadAtFn>
bool ParseAArch64SharedElfImpl(uint64_t fileSize,
                               ReadAtFn&& readAt,
                               SwitchElfLayout& out,
                               std::string* error) {
    out = SwitchElfLayout{};
    auto readStruct = [&](uint64_t offset, auto& dst) -> bool {
        return readAt(offset, &dst, sizeof(dst));
    };

    Elf64Ehdr ehdr{};
    if (!readStruct(0U, ehdr)) {
        return SetError(error, "ELF image is smaller than ELF64 header");
    }
    if (ehdr.e_ident[0] != 0x7FU || ehdr.e_ident[1] != 'E' ||
        ehdr.e_ident[2] != 'L' || ehdr.e_ident[3] != 'F') {
        return SetError(error, "invalid ELF magic");
    }
    if (ehdr.e_ident[4] != kElfClass64 || ehdr.e_ident[5] != kElfData2Lsb) {
        return SetError(error, "ELF is not 64-bit little-endian");
    }
    if (ehdr.e_type != kEtDyn || ehdr.e_machine != kEmAArch64) {
        return SetError(error, "ELF is not an AArch64 ET_DYN shared object");
    }
    if (ehdr.e_phentsize < sizeof(Elf64Phdr) || ehdr.e_phnum == 0U) {
        return SetError(error, "ELF has invalid program header table");
    }
    const uint64_t phTableSize = static_cast<uint64_t>(ehdr.e_phnum) * ehdr.e_phentsize;
    if (!CheckSpanInRange(ehdr.e_phoff, phTableSize, fileSize)) {
        return SetError(error, "ELF program header table exceeds file size");
    }

    constexpr uint64_t kMaxBulkTableBytes = 256ULL * 1024ULL;
    std::vector<uint8_t> phBuf;
    if (phTableSize <= kMaxBulkTableBytes) {
        phBuf.resize(static_cast<size_t>(phTableSize));
        if (!readAt(ehdr.e_phoff, phBuf.data(), phBuf.size())) {
            return SetError(error, "failed to read ELF program header table");
        }
    }

    bool hasDynamic = false;
    uint64_t dynOffset = 0U;
    uint64_t dynFileSize = 0U;
    uint64_t maxPageEnd = 0U;

    for (uint16_t i = 0U; i < ehdr.e_phnum; ++i) {
        Elf64Phdr phdr{};
        const uint64_t relOff = static_cast<uint64_t>(i) * ehdr.e_phentsize;
        if (!phBuf.empty()) {
            std::memcpy(&phdr, phBuf.data() + relOff, sizeof(phdr));
        } else if (!readStruct(ehdr.e_phoff + relOff, phdr)) {
            return SetError(error, "failed to read ELF program header");
        }
        if (phdr.p_type == kPtDynamic) {
            hasDynamic = true;
            dynOffset = phdr.p_offset;
            dynFileSize = phdr.p_filesz;
            continue;
        }
        if (phdr.p_type == kPtTls) {
            if (out.HasTls) {
                return SetError(error, "ELF contains multiple PT_TLS segments");
            }
            if (phdr.p_filesz > phdr.p_memsz) {
                return SetError(error, "ELF PT_TLS segment has p_filesz > p_memsz");
            }
            if (phdr.p_memsz > kMaxTlsBytes) {
                return SetError(error, "ELF PT_TLS segment exceeds maximum TLS size");
            }
            if (!CheckSpanInRange(phdr.p_offset, phdr.p_filesz, fileSize)) {
                return SetError(error, "ELF PT_TLS segment exceeds file size");
            }
            const uint64_t align = phdr.p_align == 0U ? 1U : phdr.p_align;
            if ((align & (align - 1U)) != 0U || align > kPageSize) {
                return SetError(error, "ELF PT_TLS segment has invalid alignment");
            }
            out.HasTls = true;
            out.TlsFileOffset = phdr.p_offset;
            out.TlsFileSize = phdr.p_filesz;
            out.TlsMemSize = phdr.p_memsz;
            out.TlsAlign = align;
            continue;
        }
        if (phdr.p_type != kPtLoad || phdr.p_memsz == 0U) {
            continue;
        }
        if (out.Segments.size() >= kMaxLoadSegments) {
            return SetError(error, "ELF has too many PT_LOAD segments");
        }
        if (phdr.p_filesz > phdr.p_memsz) {
            return SetError(error, "ELF PT_LOAD segment has p_filesz > p_memsz");
        }
        if (!CheckSpanInRange(phdr.p_offset, phdr.p_filesz, fileSize)) {
            return SetError(error, "ELF PT_LOAD segment exceeds file size");
        }
        if ((phdr.p_flags & (SwitchElfLayout::kPfX | SwitchElfLayout::kPfW)) ==
            (SwitchElfLayout::kPfX | SwitchElfLayout::kPfW)) {
            return SetError(error, "ELF PT_LOAD segment requests W+X permissions");
        }
        if (phdr.p_vaddr > kMaxModuleBytes || phdr.p_memsz > kMaxModuleBytes - phdr.p_vaddr) {
            return SetError(error, "ELF PT_LOAD segment exceeds maximum module size");
        }
        const uint64_t pageStart = AlignDownPage(phdr.p_vaddr);
        uint64_t pageEnd = 0U;
        if (!AlignUpPage(phdr.p_vaddr + phdr.p_memsz, pageEnd) || pageEnd > kMaxModuleBytes) {
            return SetError(error, "ELF PT_LOAD segment overflows page boundary");
        }
        for (const SwitchElfSegment& existing : out.Segments) {
            if (pageStart < existing.PageEnd && existing.PageStart < pageEnd) {
                return SetError(error, "ELF PT_LOAD segments overlap on the same 4 KiB page");
            }
        }
        out.Segments.push_back(SwitchElfSegment{
            phdr.p_offset, phdr.p_vaddr, phdr.p_filesz, phdr.p_memsz,
            pageStart, pageEnd, phdr.p_flags});
        maxPageEnd = std::max(maxPageEnd, pageEnd);
    }

    if (out.Segments.empty()) {
        return SetError(error, "ELF has no PT_LOAD segments");
    }
    std::sort(out.Segments.begin(), out.Segments.end(),
              [](const SwitchElfSegment& a, const SwitchElfSegment& b) {
                  return a.PageStart < b.PageStart;
              });
    if (out.Segments.front().PageStart != 0U) {
        return SetError(error, "ELF first PT_LOAD segment does not start at page 0");
    }
    out.TotalMemorySize = maxPageEnd;

    // Check whether all non-writable (RX/R) pages form a contiguous prefix [0, RxSpan)
    // followed by writable (RW) pages [RxSpan, TotalMemorySize) for dual-CodeMemory mapping.
    uint64_t maxNonWritableEnd = 0U;
    uint64_t minWritableStart = maxPageEnd;
    bool hasExecutable = false;
    for (const SwitchElfSegment& seg : out.Segments) {
        if ((seg.Flags & SwitchElfLayout::kPfW) != 0U) {
            minWritableStart = std::min(minWritableStart, seg.PageStart);
        } else {
            maxNonWritableEnd = std::max(maxNonWritableEnd, seg.PageEnd);
            if ((seg.Flags & SwitchElfLayout::kPfX) != 0U) {
                hasExecutable = true;
            }
        }
    }
    if (!hasExecutable) {
        return SetError(error, "ELF has no executable PT_LOAD segment");
    }
    if (maxNonWritableEnd > 0U && maxNonWritableEnd <= minWritableStart) {
        out.RxSpan = minWritableStart;
        out.SplitRxRwValid = true;
    }

    if (hasDynamic) {
        if (!CheckSpanInRange(dynOffset, dynFileSize, fileSize) || (dynFileSize % sizeof(Elf64Dyn)) != 0U) {
            return SetError(error, "ELF PT_DYNAMIC segment is invalid");
        }
        std::vector<uint8_t> dynBuf;
        if (dynFileSize > 0U && dynFileSize <= kMaxBulkTableBytes) {
            dynBuf.resize(static_cast<size_t>(dynFileSize));
            if (!readAt(dynOffset, dynBuf.data(), dynBuf.size())) {
                return SetError(error, "failed to read ELF PT_DYNAMIC table");
            }
        }
        const uint64_t dynCount = dynFileSize / sizeof(Elf64Dyn);
        for (uint64_t i = 0U; i < dynCount; ++i) {
            Elf64Dyn dyn{};
            const uint64_t relOff = i * sizeof(Elf64Dyn);
            if (!dynBuf.empty()) {
                std::memcpy(&dyn, dynBuf.data() + relOff, sizeof(dyn));
            } else if (!readStruct(dynOffset + relOff, dyn)) {
                return SetError(error, "failed to read ELF PT_DYNAMIC entry");
            }
            if (dyn.d_tag == static_cast<int64_t>(kDtNull)) {
                break;
            }
            switch (static_cast<uint64_t>(dyn.d_tag)) {
                case kDtRela: out.RelaVaddr = dyn.d_val; break;
                case kDtRelaSz: out.RelaSize = dyn.d_val; break;
                case kDtRelaEnt: out.RelaEnt = dyn.d_val; break;
                case kDtJmpRel: out.JmpRelVaddr = dyn.d_val; break;
                case kDtPltRelSz: out.JmpRelSize = dyn.d_val; break;
                case kDtPltRel: out.PltRelType = dyn.d_val; break;
                case kDtSymTab: out.SymTabVaddr = dyn.d_val; break;
                case kDtSymEnt: out.SymEnt = dyn.d_val; break;
                case kDtStrTab: out.StrTabVaddr = dyn.d_val; break;
                case kDtStrSz: out.StrTabSize = dyn.d_val; break;
                case kDtInitArray: out.InitArrayVaddr = dyn.d_val; break;
                case kDtInitArraySz: out.InitArraySize = dyn.d_val; break;
                case kDtFiniArray: out.FiniArrayVaddr = dyn.d_val; break;
                case kDtFiniArraySz: out.FiniArraySize = dyn.d_val; break;
                default: break;
            }
        }
    }

    // Optional section headers: locate SHT_DYNSYM exact count and .eh_frame range.
    if (ehdr.e_shoff != 0U && ehdr.e_shnum != 0U && ehdr.e_shentsize >= sizeof(Elf64Shdr)) {
        const uint64_t shTableSize = static_cast<uint64_t>(ehdr.e_shnum) * ehdr.e_shentsize;
        if (CheckSpanInRange(ehdr.e_shoff, shTableSize, fileSize)) {
            std::vector<uint8_t> shBuf;
            if (shTableSize <= kMaxBulkTableBytes) {
                shBuf.resize(static_cast<size_t>(shTableSize));
                if (!readAt(ehdr.e_shoff, shBuf.data(), shBuf.size())) {
                    shBuf.clear();
                }
            }
            auto readShdr = [&](uint16_t idx, Elf64Shdr& dst) -> bool {
                const uint64_t relOff = static_cast<uint64_t>(idx) * ehdr.e_shentsize;
                if (!shBuf.empty()) {
                    std::memcpy(&dst, shBuf.data() + relOff, sizeof(dst));
                    return true;
                }
                return readStruct(ehdr.e_shoff + relOff, dst);
            };
            constexpr uint64_t kMaxShStrTabBytes = 4ULL * 1024ULL * 1024ULL;
            std::vector<uint8_t> shStrBuf;
            if (ehdr.e_shstrndx < ehdr.e_shnum) {
                Elf64Shdr shstr{};
                if (readShdr(ehdr.e_shstrndx, shstr) &&
                    shstr.sh_size > 0U && shstr.sh_size <= kMaxShStrTabBytes &&
                    CheckSpanInRange(shstr.sh_offset, shstr.sh_size, fileSize)) {
                    shStrBuf.resize(static_cast<size_t>(shstr.sh_size));
                    if (!readAt(shstr.sh_offset, shStrBuf.data(), shStrBuf.size())) {
                        shStrBuf.clear();
                    }
                }
            }
            const std::span<const uint8_t> shStrTab(shStrBuf);
            for (uint16_t i = 0U; i < ehdr.e_shnum; ++i) {
                Elf64Shdr shdr{};
                if (!readShdr(i, shdr)) {
                    break;
                }
                if (shdr.sh_type == kShtDynSym && shdr.sh_entsize >= sizeof(Elf64Sym)) {
                    out.SymCount = shdr.sh_size / shdr.sh_entsize;
                    if (out.SymTabVaddr == 0U) {
                        out.SymTabVaddr = shdr.sh_addr;
                        out.SymEnt = shdr.sh_entsize;
                    }
                }
                if (!shStrTab.empty() && shdr.sh_size != 0U &&
                    ReadCString(shStrTab, shdr.sh_name) == ".eh_frame" &&
                    CheckSpanInRange(shdr.sh_addr, shdr.sh_size, out.TotalMemorySize)) {
                    out.EhFrameVaddr = shdr.sh_addr;
                    out.EhFrameSize = shdr.sh_size;
                }
            }
        }
    }

    // Fallback dynamic symbol count when section headers are stripped: bound by DT_STRTAB.
    if (out.SymCount == 0U && out.SymTabVaddr != 0U && out.SymEnt >= sizeof(Elf64Sym) &&
        out.StrTabVaddr > out.SymTabVaddr) {
        out.SymCount = (out.StrTabVaddr - out.SymTabVaddr) / out.SymEnt;
    }

    return true;
}

} // namespace

bool ParseAArch64SharedElf(std::span<const uint8_t> image,
                           SwitchElfLayout& out,
                           std::string* error) {
    return ParseAArch64SharedElfImpl(
        image.size(),
        [&](uint64_t offset, void* dst, size_t len) noexcept {
            if (!CheckSpanInRange(offset, len, image.size())) {
                return false;
            }
            if (len != 0U) {
                std::memcpy(dst, image.data() + offset, len);
            }
            return true;
        },
        out, error);
}

bool ParseAArch64SharedElfStream(std::istream& stream,
                                 uint64_t fileSize,
                                 SwitchElfLayout& out,
                                 std::string* error) {
    if (fileSize > kMaxModuleBytes) {
        return SetError(error, "ELF stream exceeds maximum module size");
    }
    return ParseAArch64SharedElfImpl(
        fileSize,
        [&](uint64_t offset, void* dst, size_t len) {
            return StreamReadExactAt(stream, fileSize, offset, dst, len);
        },
        out, error);
}

// Zeroes all bytes in [0, layout.TotalMemorySize) that will NOT be overwritten
// by segment FileSize copies/reads, avoiding a redundant full-image memset of
// multi-dozen-MiB executable segments before streaming them from storage.
void ZeroMaterializeGaps(std::span<uint8_t> destImage, const SwitchElfLayout& layout) noexcept {
    bool sortedDisjoint = true;
    uint64_t prevEnd = 0U;
    for (const SwitchElfSegment& seg : layout.Segments) {
        if (seg.FileSize > seg.MemorySize || seg.VirtualAddress < prevEnd ||
            seg.VirtualAddress + seg.MemorySize > layout.TotalMemorySize) {
            sortedDisjoint = false;
            break;
        }
        prevEnd = seg.VirtualAddress + seg.MemorySize;
    }
    if (!sortedDisjoint) {
        std::memset(destImage.data(), 0, static_cast<size_t>(layout.TotalMemorySize));
        return;
    }
    uint64_t cursor = 0U;
    for (const SwitchElfSegment& seg : layout.Segments) {
        if (seg.VirtualAddress > cursor) {
            std::memset(destImage.data() + cursor, 0,
                        static_cast<size_t>(seg.VirtualAddress - cursor));
        }
        const uint64_t fileEnd = seg.VirtualAddress + seg.FileSize;
        const uint64_t memEnd = seg.VirtualAddress + seg.MemorySize;
        if (memEnd > fileEnd) {
            std::memset(destImage.data() + fileEnd, 0, static_cast<size_t>(memEnd - fileEnd));
        }
        cursor = memEnd;
    }
    if (layout.TotalMemorySize > cursor) {
        std::memset(destImage.data() + cursor, 0,
                    static_cast<size_t>(layout.TotalMemorySize - cursor));
    }
}

bool MaterializeAArch64ElfImage(std::span<const uint8_t> fileImage,
                                const SwitchElfLayout& layout,
                                std::span<uint8_t> destImage,
                                std::string* error) {
    if (layout.TotalMemorySize == 0U || destImage.size() < layout.TotalMemorySize) {
        return SetError(error, "destination buffer is smaller than ELF image size");
    }
    for (const SwitchElfSegment& seg : layout.Segments) {
        if (seg.FileSize > seg.MemorySize ||
            !CheckSpanInRange(seg.FileOffset, seg.FileSize, fileImage.size()) ||
            !CheckSpanInRange(seg.VirtualAddress, seg.MemorySize, layout.TotalMemorySize)) {
            return SetError(error, "ELF segment bounds check failed during materialization");
        }
    }
    ZeroMaterializeGaps(destImage, layout);
    for (const SwitchElfSegment& seg : layout.Segments) {
        if (seg.FileSize != 0U) {
            std::memcpy(destImage.data() + seg.VirtualAddress,
                        fileImage.data() + seg.FileOffset,
                        static_cast<size_t>(seg.FileSize));
        }
    }
    return true;
}

bool MaterializeAArch64ElfFromStream(std::istream& stream,
                                     uint64_t fileSize,
                                     const SwitchElfLayout& layout,
                                     std::span<uint8_t> destImage,
                                     std::string* error) {
    if (layout.TotalMemorySize == 0U || destImage.size() < layout.TotalMemorySize) {
        return SetError(error, "destination buffer is smaller than ELF image size");
    }
    if (fileSize > kMaxModuleBytes) {
        return SetError(error, "ELF stream exceeds maximum module size");
    }
    for (const SwitchElfSegment& seg : layout.Segments) {
        if (seg.FileSize > seg.MemorySize ||
            !CheckSpanInRange(seg.FileOffset, seg.FileSize, fileSize) ||
            !CheckSpanInRange(seg.VirtualAddress, seg.MemorySize, layout.TotalMemorySize)) {
            return SetError(error, "ELF segment bounds check failed during materialization");
        }
    }
    ZeroMaterializeGaps(destImage, layout);
    for (const SwitchElfSegment& seg : layout.Segments) {
        if (seg.FileSize != 0U) {
            if (!StreamReadExactAt(stream, fileSize, seg.FileOffset,
                                   destImage.data() + seg.VirtualAddress,
                                   static_cast<size_t>(seg.FileSize))) {
                return SetError(error, "failed reading ELF PT_LOAD segment from stream");
            }
        }
    }
    return true;
}

bool ApplyAArch64ElfRelocations(const SwitchElfLayout& layout,
                                std::span<uint8_t> materializedImage,
                                uintptr_t runtimeLoadBias,
                                std::span<const SwitchElfImport> imports,
                                std::string* error) {
    if (materializedImage.size() < layout.TotalMemorySize) {
        return SetError(error, "materialized buffer is smaller than ELF TotalMemorySize");
    }
    const uint64_t relaEnt = layout.RelaEnt != 0U ? layout.RelaEnt : sizeof(Elf64Rela);
    if (!ApplyRelaTable(layout, materializedImage, runtimeLoadBias,
                        layout.RelaVaddr, layout.RelaSize, relaEnt, imports, error)) {
        return false;
    }
    if (layout.JmpRelSize != 0U) {
        if (layout.PltRelType != 0U && layout.PltRelType != kDtRela) {
            return SetError(error, "unsupported PLT relocation table format (expected DT_RELA)");
        }
        if (!ApplyRelaTable(layout, materializedImage, runtimeLoadBias,
                            layout.JmpRelVaddr, layout.JmpRelSize, sizeof(Elf64Rela), imports, error)) {
            return false;
        }
    }
    return true;
}

uintptr_t LookupAArch64ElfExport(const SwitchElfLayout& layout,
                                 std::span<const uint8_t> materializedImage,
                                 uintptr_t runtimeLoadBias,
                                 std::string_view symbolName) noexcept {
    if (layout.SymTabVaddr == 0U || layout.SymCount == 0U || layout.SymEnt < sizeof(Elf64Sym) ||
        layout.StrTabVaddr == 0U || layout.StrTabSize == 0U) {
        return 0U;
    }
    const uint64_t symBytes = layout.SymCount * layout.SymEnt;
    if (!CheckSpanInRange(layout.SymTabVaddr, symBytes, materializedImage.size()) ||
        !CheckSpanInRange(layout.StrTabVaddr, layout.StrTabSize, materializedImage.size())) {
        return 0U;
    }
    return LookupExportFromTables(
        materializedImage.subspan(static_cast<size_t>(layout.SymTabVaddr), static_cast<size_t>(symBytes)),
        layout.SymEnt,
        materializedImage.subspan(static_cast<size_t>(layout.StrTabVaddr), static_cast<size_t>(layout.StrTabSize)),
        layout.TotalMemorySize, runtimeLoadBias, symbolName);
}

namespace {

inline uint32_t ReadPatchLe32(const uint8_t* p) noexcept {
    uint32_t v = 0U;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t ReadPatchLe64(const uint8_t* p) noexcept {
    uint64_t v = 0U;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void WritePatchLe32(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void WritePatchLe64(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

std::mutex gPendingProloguePatchMutex;
std::vector<SwitchElfAotProloguePatch> gPendingProloguePatches;
std::vector<SwitchElfAotImm32Patch> gPendingImm32Patches;
std::mutex gPostReadCallbackMutex;
std::function<void()> gPostReadCallback;

struct ParsedRustAotDispatchTable {
    uint32_t DispatchPageShift = 0U;
    uint32_t DispatchBasePage = 0U;
    uint32_t DispatchLastPage = 0U;
    uint64_t DispOff = 0U;
    uint64_t PageOff = 0U;
    uint64_t PageCount = 0U;
    uint32_t TotalEntries = 0U;
};

bool ParseRustAotDispatchTable(std::span<const uint8_t> materializedImage,
                               uintptr_t runtimeLoadBias,
                               uint64_t queryExportOffset,
                               ParsedRustAotDispatchTable& out) noexcept {
    constexpr uint32_t kRustPluginAbiV1 = 1U;
    constexpr uint32_t kRustPluginStructSize = 160U;
    if (queryExportOffset + 32U > materializedImage.size() || (queryExportOffset & 3U) != 0U) {
        return false;
    }

    // Decode `adrp x0, ...; add x0, x0, ...` in `sm3dl_title_rust_aot_query`
    // to locate the Sm3dlRustAotPluginV1 descriptor without executing plugin code.
    uint64_t descOffset = 0U;
    for (uint32_t idx = 0U; idx + 1U < 8U; ++idx) {
        const uint32_t w = ReadPatchLe32(materializedImage.data() + queryExportOffset + idx * 4U);
        if ((w & 0x9F00001FU) == 0x90000000U) { // ADRP x0, #imm
            const uint32_t immlo = (w >> 29U) & 3U;
            const uint32_t immhi = (w >> 5U) & 0x7FFFFU;
            int64_t imm = static_cast<int64_t>((immhi << 2U) | immlo);
            if ((imm & (1LL << 20U)) != 0) {
                imm -= (1LL << 21U);
            }
            const int64_t page =
                static_cast<int64_t>((queryExportOffset + idx * 4U) & ~uint64_t{0xFFFU}) +
                (imm << 12U);
            const uint32_t nw = ReadPatchLe32(materializedImage.data() + queryExportOffset + (idx + 1U) * 4U);
            if ((nw & 0xFFC003FFU) == 0x91000000U) { // ADD x0, x0, #imm12
                const uint64_t addImm = (nw >> 10U) & 0xFFFU;
                const int64_t target = page + static_cast<int64_t>(addImm);
                if (target > 0 &&
                    static_cast<uint64_t>(target) + kRustPluginStructSize <= materializedImage.size()) {
                    descOffset = static_cast<uint64_t>(target);
                }
                break;
            }
        }
    }
    if (descOffset == 0U) {
        return false;
    }

    const uint8_t* const desc = materializedImage.data() + descOffset;
    const uint32_t abiVersion = ReadPatchLe32(desc + 0U);
    const uint32_t structSize = ReadPatchLe32(desc + 4U);
    const uint32_t dispatchPageShift = ReadPatchLe32(desc + 20U);
    const uint32_t dispatchBasePage = ReadPatchLe32(desc + 24U);
    const uint32_t dispatchLastPage = ReadPatchLe32(desc + 28U);
    const uint64_t dispPtr = ReadPatchLe64(desc + 56U);
    const uint64_t pagePtr = ReadPatchLe64(desc + 64U);
    const uint64_t pageCount = ReadPatchLe64(desc + 72U);

    if (abiVersion != kRustPluginAbiV1 || structSize < kRustPluginStructSize ||
        dispatchPageShift >= 32U || pageCount < 2U) {
        return false;
    }
    const uint64_t biasU64 = static_cast<uint64_t>(runtimeLoadBias);
    if (dispPtr < biasU64 || pagePtr < biasU64) {
        return false;
    }
    const uint64_t dispOff = dispPtr - biasU64;
    const uint64_t pageOff = pagePtr - biasU64;
    const uint64_t pageBytes = pageCount * sizeof(uint32_t);
    if (pageOff > materializedImage.size() || pageBytes > materializedImage.size() - pageOff) {
        return false;
    }
    const uint32_t totalEntries =
        ReadPatchLe32(materializedImage.data() + pageOff + (pageCount - 1U) * sizeof(uint32_t));
    const uint64_t dispBytes = static_cast<uint64_t>(totalEntries) * 12U;
    if (dispOff > materializedImage.size() || dispBytes > materializedImage.size() - dispOff) {
        return false;
    }

    out.DispatchPageShift = dispatchPageShift;
    out.DispatchBasePage = dispatchBasePage;
    out.DispatchLastPage = dispatchLastPage;
    out.DispOff = dispOff;
    out.PageOff = pageOff;
    out.PageCount = pageCount;
    out.TotalEntries = totalEntries;
    return true;
}

bool LookupRustAotDispatchEntry(std::span<const uint8_t> materializedImage,
                                const ParsedRustAotDispatchTable& table,
                                uint32_t pc,
                                uint32_t& outOwner,
                                uint32_t& outExecOff) noexcept {
    const uint32_t page = pc >> table.DispatchPageShift;
    if (page < table.DispatchBasePage || page > table.DispatchLastPage) {
        return false;
    }
    const uint64_t pageIdx = static_cast<uint64_t>(page - table.DispatchBasePage);
    if (pageIdx + 1U >= table.PageCount) {
        return false;
    }
    const uint32_t lo = ReadPatchLe32(materializedImage.data() + table.PageOff + pageIdx * sizeof(uint32_t));
    const uint32_t hi = ReadPatchLe32(materializedImage.data() + table.PageOff + (pageIdx + 1U) * sizeof(uint32_t));
    if (lo > hi || hi > table.TotalEntries) {
        return false;
    }
    uint32_t l = lo;
    uint32_t r = hi;
    while (l < r) {
        const uint32_t mid = l + ((r - l) >> 1U);
        const uint8_t* const ep = materializedImage.data() + table.DispOff + static_cast<uint64_t>(mid) * 12U;
        const uint32_t entryPc = ReadPatchLe32(ep + 0U);
        if (entryPc < pc) {
            l = mid + 1U;
        } else if (entryPc > pc) {
            r = mid;
        } else {
            outOwner = ReadPatchLe32(ep + 4U);
            outExecOff = ReadPatchLe32(ep + 8U);
            return true;
        }
    }
    return false;
}

struct DispatchScanBounds {
    std::vector<uint64_t> SortedQueryOffs;
    std::vector<uint64_t> NextExecOffs;

    [[nodiscard]] uint64_t NextAfter(uint64_t fnOff, uint64_t fallback) const noexcept {
        const auto it = std::lower_bound(SortedQueryOffs.begin(), SortedQueryOffs.end(), fnOff);
        if (it == SortedQueryOffs.end() || *it != fnOff) {
            return fallback;
        }
        const size_t idx = static_cast<size_t>(it - SortedQueryOffs.begin());
        return std::min(NextExecOffs[idx], fallback);
    }
};

DispatchScanBounds ComputeNextExecuteOffsets(
    std::span<const uint8_t> materializedImage,
    const ParsedRustAotDispatchTable& table,
    std::vector<uint64_t> queryFnOffs,
    const std::unordered_set<uint32_t>* patchEntryOwners = nullptr,
    uint32_t minPatchPc = 0U,
    uint32_t maxPatchPc = 0U,
    std::unordered_set<uint32_t>* outOwnersWithSubEntries = nullptr) {
    DispatchScanBounds bounds{};
    std::sort(queryFnOffs.begin(), queryFnOffs.end());
    queryFnOffs.erase(std::unique(queryFnOffs.begin(), queryFnOffs.end()), queryFnOffs.end());
    bounds.SortedQueryOffs = std::move(queryFnOffs);
    bounds.NextExecOffs.assign(bounds.SortedQueryOffs.size(), materializedImage.size());
    const bool checkOffsets = !bounds.SortedQueryOffs.empty();
    const bool checkOwners =
        patchEntryOwners != nullptr && !patchEntryOwners->empty() && outOwnersWithSubEntries != nullptr;
    if (!checkOffsets && !checkOwners) {
        return bounds;
    }
    const uint64_t minQueryOff = checkOffsets ? bounds.SortedQueryOffs.front() : UINT64_MAX;
    const uint8_t* const dispBase = materializedImage.data() + table.DispOff;
    for (uint32_t entryIdx = 0U; entryIdx < table.TotalEntries; ++entryIdx) {
        const uint8_t* const ep = dispBase + static_cast<uint64_t>(entryIdx) * 12U;
        if (checkOwners) {
            const uint32_t entryPc = ReadPatchLe32(ep + 0U);
            const uint32_t entryOwner = ReadPatchLe32(ep + 4U);
            if (entryPc != entryOwner && entryOwner >= minPatchPc && entryOwner <= maxPatchPc &&
                patchEntryOwners->contains(entryOwner)) {
                outOwnersWithSubEntries->insert(entryOwner);
            }
        }
        if (checkOffsets) {
            const uint64_t candOff = ReadPatchLe32(ep + 8U);
            if (candOff > minQueryOff) {
                const auto it = std::lower_bound(
                    bounds.SortedQueryOffs.begin(), bounds.SortedQueryOffs.end(), candOff);
                const size_t q = static_cast<size_t>(it - bounds.SortedQueryOffs.begin()) - 1U;
                if (candOff < bounds.NextExecOffs[q]) {
                    bounds.NextExecOffs[q] = candOff;
                }
            }
        }
    }
    for (size_t q = bounds.NextExecOffs.size(); q > 1U; --q) {
        if (bounds.NextExecOffs[q - 1U] < bounds.NextExecOffs[q - 2U]) {
            bounds.NextExecOffs[q - 2U] = bounds.NextExecOffs[q - 1U];
        }
    }
    return bounds;
}

size_t ApplySwitchElfAotProloguePatchesWithTable(
    std::span<uint8_t> materializedImage,
    const ParsedRustAotDispatchTable& table,
    std::span<const SwitchElfAotProloguePatch> patches,
    const DispatchScanBounds* precomputedBounds,
    const std::unordered_set<uint32_t>* precomputedOwnersWithSubEntries) noexcept {
    try {
        if (patches.empty()) {
            return 0U;
        }
        struct ResolvedPatchEntry {
            bool Found = false;
            uint32_t OwnerEntry = 0U;
            uint32_t ExecOff = 0U;
        };
        std::vector<ResolvedPatchEntry> resolved(patches.size());
        std::unordered_set<uint32_t> patchEntryOwners;
        std::vector<uint64_t> queryFnOffs;
        uint32_t minPatchPc = std::numeric_limits<uint32_t>::max();
        uint32_t maxPatchPc = 0U;
        const bool needLocalScan =
            precomputedBounds == nullptr || precomputedOwnersWithSubEntries == nullptr;
        for (size_t pIdx = 0U; pIdx < patches.size(); ++pIdx) {
            const SwitchElfAotProloguePatch& patch = patches[pIdx];
            if (patch.GuestPc == 0U || patch.TargetHostAddress == 0U) {
                continue;
            }
            uint32_t ownerEntry = 0U;
            uint32_t execOff = 0U;
            if (!LookupRustAotDispatchEntry(materializedImage, table, patch.GuestPc, ownerEntry, execOff)) {
                continue;
            }
            resolved[pIdx] = {true, ownerEntry, execOff};
            if (needLocalScan && patch.PatchAtEntry) {
                patchEntryOwners.insert(patch.GuestPc);
                if (patch.GuestPc < minPatchPc) minPatchPc = patch.GuestPc;
                if (patch.GuestPc > maxPatchPc) maxPatchPc = patch.GuestPc;
                if (ownerEntry == patch.GuestPc && (execOff & 3U) == 0U &&
                    static_cast<uint64_t>(execOff) + 64U <= materializedImage.size()) {
                    queryFnOffs.push_back(execOff);
                }
            }
        }

        // Precompute which patched GuestPcs own mid-function dispatch entries
        // (`OwnerEntry == patch.GuestPc && Pc != patch.GuestPc`) and the next
        // distinct ExecuteOffset after each PatchAtEntry function in one fused
        // dispatch-table pass.
        DispatchScanBounds localBounds{};
        std::unordered_set<uint32_t> localOwnersWithSubEntries;
        const DispatchScanBounds* activeBounds = precomputedBounds;
        const std::unordered_set<uint32_t>* activeOwnersWithSubEntries = precomputedOwnersWithSubEntries;
        if (needLocalScan) {
            localOwnersWithSubEntries.reserve(patchEntryOwners.size());
            localBounds = ComputeNextExecuteOffsets(
                materializedImage, table, std::move(queryFnOffs),
                &patchEntryOwners, minPatchPc, maxPatchPc, &localOwnersWithSubEntries);
            activeBounds = &localBounds;
            activeOwnersWithSubEntries = &localOwnersWithSubEntries;
        }
        std::vector<uint8_t> hasSubEntries(patches.size(), 0U);
        if (activeOwnersWithSubEntries != nullptr && !activeOwnersWithSubEntries->empty()) {
            for (size_t pIdx = 0U; pIdx < patches.size(); ++pIdx) {
                if (patches[pIdx].PatchAtEntry &&
                    activeOwnersWithSubEntries->contains(patches[pIdx].GuestPc)) {
                    hasSubEntries[pIdx] = 1U;
                }
            }
        }

        const auto decodePcRelBranchTargetWord = [](int64_t wordIdx, uint32_t w, int64_t& outTarget) noexcept -> bool {
            const uint32_t op26 = w >> 26U;
            if (op26 == 0x05U || op26 == 0x25U) { // b, bl
                int32_t imm = static_cast<int32_t>(w & 0x03FFFFFFU);
                if ((imm & 0x02000000) != 0) {
                    imm |= static_cast<int32_t>(0xFC000000U);
                }
                outTarget = wordIdx + static_cast<int64_t>(imm);
                return true;
            }
            const uint32_t op24 = w >> 24U;
            if (op24 == 0x54U || op24 == 0x34U || op24 == 0x35U ||
                op24 == 0xB4U || op24 == 0xB5U) { // b.cond, cbz, cbnz
                int32_t imm = static_cast<int32_t>((w >> 5U) & 0x7FFFFU);
                if ((imm & 0x40000) != 0) {
                    imm |= static_cast<int32_t>(0xFFF80000U);
                }
                outTarget = wordIdx + static_cast<int64_t>(imm);
                return true;
            }
            if (op24 == 0x36U || op24 == 0x37U || op24 == 0xB6U || op24 == 0xB7U) { // tbz, tbnz
                int32_t imm = static_cast<int32_t>((w >> 5U) & 0x3FFFU);
                if ((imm & 0x2000) != 0) {
                    imm |= static_cast<int32_t>(0xFFFFC000U);
                }
                outTarget = wordIdx + static_cast<int64_t>(imm);
                return true;
            }
            return false;
        };

        const auto isPositionIndependentPrologueWord = [](uint32_t w) noexcept -> bool {
            // Reject adr/adrp, literal ldr/ldrsw/prfm, and PC-relative branches.
            if ((w & 0x1F000000U) == 0x10000000U) {
                return false;
            }
            if ((w & 0x3B000000U) == 0x18000000U) {
                return false;
            }
            if ((w & 0x1C000000U) == 0x14000000U) {
                return false;
            }
            // The multi-entry stub tests `w0 & 1` BEFORE running the relocated
            // prologue, so reject any instruction that could write `x0`/`w0`
            // (including LDP with Rt2==0 or writeback stores targeting Rn==0).
            const bool isStorePair = (w & 0x3B400000U) == 0x28000000U;
            const bool isLoadPair = (w & 0x3B400000U) == 0x28400000U;
            const bool isSingleStore = (w & 0x3B400000U) == 0x38000000U;
            if (isStorePair || isSingleStore) {
                // Pure stores only read Rt (bits 4..0); reject base writeback on x0.
                const uint32_t rn = (w >> 5U) & 0x1FU;
                if (rn == 0U) {
                    return false;
                }
                return true;
            }
            if ((w & 0x1FU) == 0U) {
                return false;
            }
            if (isLoadPair && (((w >> 10U) & 0x1FU) == 0U || ((w >> 5U) & 0x1FU) == 0U)) {
                return false;
            }
            return true;
        };

        size_t applied = 0U;
        for (size_t patchIdx = 0U; patchIdx < patches.size(); ++patchIdx) {
            const SwitchElfAotProloguePatch& patch = patches[patchIdx];
            if (!resolved[patchIdx].Found) {
                continue;
            }
            const uint32_t ownerEntry = resolved[patchIdx].OwnerEntry;
            const uint32_t execOff = resolved[patchIdx].ExecOff;
            const bool isSubEntryPatch = !patch.PatchAtEntry && ownerEntry != patch.GuestPc &&
                                         patch.GuestPc > ownerEntry;
            if (ownerEntry != patch.GuestPc && !isSubEntryPatch) {
                continue;
            }
            const uint64_t fnOff = execOff;
            if ((fnOff & 3U) != 0U || fnOff + 64U > materializedImage.size()) {
                continue;
            }
            const auto fnWord = [&](uint32_t idx) noexcept -> uint32_t {
                return ReadPatchLe32(materializedImage.data() + fnOff + static_cast<uint64_t>(idx) * 4U);
            };
            if (isSubEntryPatch) {
                // Mid-function resume sub-entry patch (e.g. KclCollisionInit + 0x8C
                // after operator new[] returns across BlockLimit/SVC): validate the
                // owner function's 48-byte prologue and binary-search resume jump
                // table, resolve the exact target block for delta = GuestPc - ownerEntry,
                // verify the target block header and clearance, and emit the 16-byte
                // trampoline directly at tgtOff.
                if (fnWord(0U) != 0xA9BD63F7U ||
                    fnWord(1U) != 0xA9016BF9U ||
                    fnWord(2U) != 0xA90273FBU) {
                    continue;
                }
                uint32_t subTbnzIdx = 0U;
                for (uint32_t idx = 3U; idx <= 12U; ++idx) {
                    if ((fnWord(idx) & 0xFFF8001FU) == 0x37000000U) {
                        subTbnzIdx = idx;
                        break;
                    }
                }
                if (subTbnzIdx == 0U) {
                    continue;
                }
                int64_t subResumeWord = 0;
                if (!decodePcRelBranchTargetWord(static_cast<int64_t>(subTbnzIdx),
                                                 fnWord(subTbnzIdx), subResumeWord) ||
                    subResumeWord <= static_cast<int64_t>(subTbnzIdx + 4U)) {
                    continue;
                }
                const uint64_t maxWordsInImage = (materializedImage.size() - fnOff) / 4U;
                const uint64_t resumeScanEnd = std::min<uint64_t>(
                    static_cast<uint64_t>(subResumeWord) + 32U, maxWordsInImage);
                int64_t jumpTableOff = -1;
                uint32_t jumpTableCount = 0U;
                for (uint64_t idx = static_cast<uint64_t>(subResumeWord);
                     idx + 3U < resumeScanEnd; ++idx) {
                    const uint32_t w0 = fnWord(static_cast<uint32_t>(idx));
                    const uint32_t w1 = fnWord(static_cast<uint32_t>(idx + 1U));
                    const uint32_t w2 = fnWord(static_cast<uint32_t>(idx + 2U));
                    const uint32_t w3 = fnWord(static_cast<uint32_t>(idx + 3U));
                    if ((w0 & 0x9F00001FU) == 0x1000000CU && // adr x12, #imm21
                        w1 == 0x2A1F03EAU &&                 // mov w10, wzr
                        (w2 & 0xFFE0001FU) == 0x5280000BU && // movz w11, #imm16
                        w3 == 0x6B0B015FU) {                 // cmp w10, w11
                        const uint32_t immlo = (w0 >> 29U) & 0x3U;
                        const uint32_t immhi = (w0 >> 5U) & 0x7FFFFU;
                        int32_t imm = static_cast<int32_t>((immhi << 2U) | immlo);
                        if ((imm & (1 << 20)) != 0) {
                            imm |= static_cast<int32_t>(0xFFE00000U);
                        }
                        jumpTableOff =
                            static_cast<int64_t>(fnOff + idx * 4U) + static_cast<int64_t>(imm);
                        jumpTableCount = (w2 >> 5U) & 0xFFFFU;
                        break;
                    }
                }
                if (jumpTableOff < 0 || jumpTableCount == 0U) {
                    continue;
                }
                const uint64_t tblOff = static_cast<uint64_t>(jumpTableOff);
                if (tblOff > materializedImage.size() ||
                    static_cast<uint64_t>(jumpTableCount) * 8U > materializedImage.size() - tblOff) {
                    continue;
                }
                const uint32_t wantDelta = patch.GuestPc - ownerEntry;
                int64_t targetOff = -1;
                for (uint32_t j = 0U; j < jumpTableCount; ++j) {
                    const uint32_t delta = ReadPatchLe32(
                        materializedImage.data() + tblOff + static_cast<uint64_t>(j) * 8U);
                    if (delta == wantDelta) {
                        const int32_t rel = static_cast<int32_t>(ReadPatchLe32(
                            materializedImage.data() + tblOff + static_cast<uint64_t>(j) * 8U + 4U));
                        targetOff = jumpTableOff + static_cast<int64_t>(rel);
                        break;
                    }
                }
                const uint64_t minSubOff = fnOff + static_cast<uint64_t>(subTbnzIdx + 5U) * 4U;
                if (targetOff < static_cast<int64_t>(minSubOff) ||
                    (static_cast<uint64_t>(targetOff) & 3U) != 0U ||
                    static_cast<uint64_t>(targetOff) + 16U > materializedImage.size()) {
                    continue;
                }
                const uint64_t tgtOff = static_cast<uint64_t>(targetOff);
                const uint64_t resumeByteOff = fnOff + static_cast<uint64_t>(subResumeWord) * 4U;
                if (resumeByteOff >= tgtOff && resumeByteOff < tgtOff + 16U) {
                    continue;
                }
                bool overlapOtherTarget = false;
                for (uint32_t j = 0U; j < jumpTableCount; ++j) {
                    const int32_t rel = static_cast<int32_t>(ReadPatchLe32(
                        materializedImage.data() + tblOff + static_cast<uint64_t>(j) * 8U + 4U));
                    const int64_t otherOff = jumpTableOff + static_cast<int64_t>(rel);
                    if (otherOff > targetOff && otherOff < targetOff + 16) {
                        overlapOtherTarget = true;
                        break;
                    }
                }
                if (overlapOtherTarget) {
                    continue;
                }
                const uint32_t bw0 = ReadPatchLe32(materializedImage.data() + tgtOff + 0U);
                const uint32_t bw1 = ReadPatchLe32(materializedImage.data() + tgtOff + 4U);
                const uint32_t bw2 = ReadPatchLe32(materializedImage.data() + tgtOff + 8U);
                const uint32_t bw3 = ReadPatchLe32(materializedImage.data() + tgtOff + 12U);
                const bool hdrDirect =
                    (bw0 & 0xFF00001FU) == 0x34000004U && bw1 == 0x51000484U;
                const bool hdrWithLdur =
                    bw0 == 0xF85E02C3U && (bw1 & 0xFF00001FU) == 0x34000004U &&
                    bw2 == 0x51000484U;
                if (!hdrDirect && !hdrWithLdur) {
                    continue;
                }
                const uint32_t tailStart = hdrWithLdur ? 3U : 2U;
                const std::array<uint32_t, 4> blockWords{bw0, bw1, bw2, bw3};
                bool blockBodySafe = true;
                for (uint32_t wIdx = tailStart; wIdx < 4U; ++wIdx) {
                    const uint32_t w = blockWords[wIdx];
                    if ((w >> 26U) == 0x05U || (w & 0xFE1F0000U) == 0xD61F0000U) {
                        blockBodySafe = false;
                        break;
                    }
                    if ((w & 0xFF00001FU) == 0x34000004U && wIdx + 1U < 4U &&
                        blockWords[wIdx + 1U] == 0x51000484U) {
                        blockBodySafe = false;
                        break;
                    }
                }
                if (!blockBodySafe) {
                    continue;
                }
                uint8_t* const site = materializedImage.data() + tgtOff;
                WritePatchLe32(site + 0U, 0x58000050U);
                WritePatchLe32(site + 4U, 0xD61F0200U);
                WritePatchLe64(site + 8U, static_cast<uint64_t>(patch.TargetHostAddress));
                ++applied;
                continue;
            }
            if (patch.PatchAtEntry) {
                // Validate that fnOff is a genuine fast-ABI compiled guest function
                // entry (either contains `tbnz w0, #0, <resume_disp>` within words
                // [1..14] for multi-block functions, or the exact single-block entry
                // sequence `ldur x3, [x22, #-32]; cbz w4, ...; sub w4, w4, #1`
                // within words [0..14]).
                uint32_t entryTbnzIdx = 0U;
                for (uint32_t idx = 1U; idx <= 14U; ++idx) {
                    if ((fnWord(idx) & 0xFFF8001FU) == 0x37000000U) {
                        entryTbnzIdx = idx;
                        break;
                    }
                }
                bool validSingleBlock = false;
                if (entryTbnzIdx == 0U) {
                    for (uint32_t idx = 0U; idx <= 12U; ++idx) {
                        if (fnWord(idx) == 0xF85E02C3U &&
                            (fnWord(idx + 1U) & 0xFF00001FU) == 0x34000004U &&
                            fnWord(idx + 2U) == 0x51000484U) {
                            validSingleBlock = true;
                            break;
                        }
                    }
                }
                if (entryTbnzIdx == 0U && !validSingleBlock) {
                    continue;
                }
                if (entryTbnzIdx != 0U && hasSubEntries[patchIdx] != 0U) {
                    // Multi-block function with mid-function dispatch sub-entries:
                    // emit a mid-function-safe entry stub that tests `w0 & 1` first
                    // and runs the relocated original prologue before branching to
                    // the original resume dispatcher when resuming mid-function:
                    //   +0:            tbnz w0, #0, #20
                    //   +4:            ldr  x16, #8
                    //   +8:            br   x16
                    //   +12:           .quad TargetHostAddress
                    //   +20:           <original fnWord(0..entryTbnzIdx-1)>
                    //   +20+4*tbnzIdx: b    resumeTarget
                    int64_t resumeWord = 0;
                    if (!decodePcRelBranchTargetWord(static_cast<int64_t>(entryTbnzIdx),
                                                     fnWord(entryTbnzIdx), resumeWord)) {
                        continue;
                    }
                    const uint32_t needWords = 5U + entryTbnzIdx + 1U;
                    const uint64_t maxWordsInImage = (materializedImage.size() - fnOff) / 4U;
                    if (resumeWord < static_cast<int64_t>(needWords) ||
                        static_cast<uint64_t>(needWords) > maxWordsInImage) {
                        continue;
                    }
                    bool proOk = true;
                    std::array<uint32_t, 16> origPrologue{};
                    for (uint32_t idx = 0U; idx < entryTbnzIdx; ++idx) {
                        const uint32_t w = fnWord(idx);
                        if (!isPositionIndependentPrologueWord(w)) {
                            proOk = false;
                            break;
                        }
                        origPrologue[idx] = w;
                    }
                    if (!proOk) {
                        continue;
                    }
                    // Verify block 0 runs at least through [0..needWords-1] without
                    // hitting an unconditional terminator or the next block's header.
                    uint32_t bodyStart = entryTbnzIdx + 1U;
                    if (bodyStart < maxWordsInImage && fnWord(bodyStart) == 0xF85E02C3U) {
                        ++bodyStart;
                    }
                    if (bodyStart + 1U < maxWordsInImage &&
                        (fnWord(bodyStart) & 0xFF00001FU) == 0x34000004U &&
                        fnWord(bodyStart + 1U) == 0x51000484U) {
                        bodyStart += 2U;
                    }
                    bool block0Safe = true;
                    for (uint32_t idx = bodyStart; idx < needWords; ++idx) {
                        const uint32_t w = fnWord(idx);
                        if ((w >> 26U) == 0x05U || (w & 0xFE1F0000U) == 0xD61F0000U) {
                            block0Safe = false;
                            break;
                        }
                        if ((w & 0xFF00001FU) == 0x34000004U &&
                            idx + 1U < maxWordsInImage &&
                            fnWord(idx + 1U) == 0x51000484U) {
                            block0Safe = false;
                            break;
                        }
                    }
                    if (!block0Safe) {
                        std::fprintf(stderr,
                                     "SM3DL_SWITCH_ELF skipped multi-entry patch %s (pc=0x%08X): block 0 shorter than safe stub\n",
                                     patch.Label != nullptr ? patch.Label : "unknown", patch.GuestPc);
                        continue;
                    }
                    // Look up the tight upper bound of this function body from
                    // the fused single-pass dispatch-table bounds table.
                    const uint64_t stubEndOff = fnOff + static_cast<uint64_t>(needWords) * 4U;
                    const uint64_t nextFnOff = activeBounds->NextAfter(fnOff, materializedImage.size());
                    bool hasIncoming = nextFnOff < stubEndOff;
                    const uint64_t fnMaxWords =
                        std::min<uint64_t>((nextFnOff - fnOff) / 4U, maxWordsInImage);
                    const uint64_t scanEnd = std::min<uint64_t>(
                        std::max<uint64_t>(static_cast<uint64_t>(resumeWord) + 256U, fnMaxWords),
                        maxWordsInImage);
                    for (uint64_t idx = static_cast<uint64_t>(entryTbnzIdx) + 1U;
                         !hasIncoming && idx < scanEnd; ++idx) {
                        int64_t targetWord = 0;
                        if (decodePcRelBranchTargetWord(static_cast<int64_t>(idx),
                                                        fnWord(static_cast<uint32_t>(idx)),
                                                        targetWord) &&
                            targetWord >= 0 &&
                            targetWord < static_cast<int64_t>(needWords)) {
                            hasIncoming = true;
                            break;
                        }
                    }
                    // Inspect the resume dispatcher's exact binary-search header
                    // emitted by starboard-recomp (`adr x12, <tbl>; mov w10, wzr;
                    // movz w11, #count; cmp w10, w11`, followed by 8-byte
                    // `{u32 delta, i32 rel}` entries resolved via `tbl + rel`) so
                    // no indirect `br x12` resume target lands inside the
                    // overwritten [0..needWords*4) stub. Requiring the exact 4-word
                    // header automatically fails closed on `movk w11` (>65535
                    // entries), `adrp+add`, or any unrecognized dispatcher layout.
                    if (!hasIncoming) {
                        const uint64_t resumeScanEnd = std::min<uint64_t>(
                            static_cast<uint64_t>(resumeWord) + 32U, maxWordsInImage);
                        int64_t jumpTableOff = -1;
                        uint32_t jumpTableCount = 0U;
                        for (uint64_t idx = static_cast<uint64_t>(resumeWord);
                             idx + 3U < resumeScanEnd; ++idx) {
                            const uint32_t w0 = fnWord(static_cast<uint32_t>(idx));
                            const uint32_t w1 = fnWord(static_cast<uint32_t>(idx + 1U));
                            const uint32_t w2 = fnWord(static_cast<uint32_t>(idx + 2U));
                            const uint32_t w3 = fnWord(static_cast<uint32_t>(idx + 3U));
                            if ((w0 & 0x9F00001FU) == 0x1000000CU && // adr x12, #imm21
                                w1 == 0x2A1F03EAU &&                 // mov w10, wzr
                                (w2 & 0xFFE0001FU) == 0x5280000BU && // movz w11, #imm16
                                w3 == 0x6B0B015FU) {                 // cmp w10, w11
                                const uint32_t immlo = (w0 >> 29U) & 0x3U;
                                const uint32_t immhi = (w0 >> 5U) & 0x7FFFFU;
                                int32_t imm = static_cast<int32_t>((immhi << 2U) | immlo);
                                if ((imm & (1 << 20)) != 0) {
                                    imm |= static_cast<int32_t>(0xFFE00000U);
                                }
                                jumpTableOff =
                                    static_cast<int64_t>(fnOff + idx * 4U) + static_cast<int64_t>(imm);
                                jumpTableCount = (w2 >> 5U) & 0xFFFFU;
                                break;
                            }
                        }
                        if (jumpTableOff < 0 || jumpTableCount == 0U) {
                            hasIncoming = true;
                        } else {
                            const uint64_t tblOff = static_cast<uint64_t>(jumpTableOff);
                            if (tblOff > materializedImage.size() ||
                                static_cast<uint64_t>(jumpTableCount) * 8U > materializedImage.size() - tblOff) {
                                hasIncoming = true;
                            } else {
                                const int64_t stubStart = static_cast<int64_t>(fnOff);
                                const int64_t stubEnd = stubStart + static_cast<int64_t>(needWords) * 4;
                                for (uint32_t j = 0U; j < jumpTableCount; ++j) {
                                    const int32_t rel = static_cast<int32_t>(
                                        ReadPatchLe32(materializedImage.data() + tblOff +
                                                      static_cast<uint64_t>(j) * 8U + 4U));
                                    const int64_t tgtOff = jumpTableOff + static_cast<int64_t>(rel);
                                    if (tgtOff >= stubStart && tgtOff < stubEnd) {
                                        hasIncoming = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (hasIncoming) {
                        std::fprintf(stderr,
                                     "SM3DL_SWITCH_ELF skipped multi-entry patch %s (pc=0x%08X): resume target overlaps stub\n",
                                     patch.Label != nullptr ? patch.Label : "unknown", patch.GuestPc);
                        continue;
                    }
                    const int64_t branchDisp = resumeWord - static_cast<int64_t>(5U + entryTbnzIdx);
                    if (branchDisp < -(1LL << 25) || branchDisp >= (1LL << 25)) {
                        continue;
                    }
                    uint8_t* const site = materializedImage.data() + fnOff;
                    WritePatchLe32(site + 0U, 0x370000A0U); // tbnz w0, #0, #20
                    WritePatchLe32(site + 4U, 0x58000050U); // ldr  x16, #8
                    WritePatchLe32(site + 8U, 0xD61F0200U); // br   x16
                    WritePatchLe64(site + 12U, static_cast<uint64_t>(patch.TargetHostAddress));
                    for (uint32_t idx = 0U; idx < entryTbnzIdx; ++idx) {
                        WritePatchLe32(site + 20U + static_cast<uint64_t>(idx) * 4U, origPrologue[idx]);
                    }
                    const uint32_t branchWord =
                        0x14000000U | (static_cast<uint32_t>(branchDisp) & 0x03FFFFFFU);
                    WritePatchLe32(site + 20U + static_cast<uint64_t>(entryTbnzIdx) * 4U, branchWord);
                    ++applied;
                    continue;
                }
                uint8_t* const site = materializedImage.data() + fnOff;
                WritePatchLe32(site + 0U, 0x58000050U);
                WritePatchLe32(site + 4U, 0xD61F0200U);
                WritePatchLe64(site + 8U, static_cast<uint64_t>(patch.TargetHostAddress));
                ++applied;
                continue;
            }
            // Strict AArch64 fast-ABI prologue check:
            //   +0: stp x23, x24, [sp, #-48]! (0xA9BD63F7)
            //   +4: stp x25, x26, [sp, #16]   (0xA9016BF9)
            //   +8: stp x27, x28, [sp, #32]   (0xA90273FB)
            if (fnWord(0U) != 0xA9BD63F7U ||
                fnWord(1U) != 0xA9016BF9U ||
                fnWord(2U) != 0xA90273FBU) {
                continue;
            }
            // Locate `tbnz w0, #0, <resume_disp>` within words [3..12].
            uint32_t tbnzIdx = 0U;
            for (uint32_t idx = 3U; idx <= 12U; ++idx) {
                if ((fnWord(idx) & 0xFFF8001FU) == 0x37000000U) {
                    tbnzIdx = idx;
                    break;
                }
            }
            if (tbnzIdx == 0U || fnOff + static_cast<uint64_t>(tbnzIdx + 5U) * 4U > materializedImage.size()) {
                continue;
            }
            // Verify exact non-loop entry sequence right after `tbnz`:
            //   +4:  ldur x3, [x22, #-32]  (0xF85E02C3)
            //   +8:  cbz  w4, <blim>       ((w & 0xFF00001F) == 0x34000004)
            //   +12: sub  w4, w4, #1       (0x51000484)
            if (fnWord(tbnzIdx + 1U) != 0xF85E02C3U ||
                (fnWord(tbnzIdx + 2U) & 0xFF00001FU) != 0x34000004U ||
                fnWord(tbnzIdx + 3U) != 0x51000484U) {
                continue;
            }
            // Emit 16-byte trampoline at `tbnz_off + 4` so mid-function resume (`w0 != 0`)
            // continues executing original compiled code untouched:
            //   ldr x16, #8            (0x58000050)
            //   br  x16                (0xD61F0200)
            //   .quad TargetHostAddress
            uint8_t* const site = materializedImage.data() + fnOff + static_cast<uint64_t>(tbnzIdx + 1U) * 4U;
            WritePatchLe32(site + 0U, 0x58000050U);
            WritePatchLe32(site + 4U, 0xD61F0200U);
            WritePatchLe64(site + 8U, static_cast<uint64_t>(patch.TargetHostAddress));
            ++applied;
        }
        return applied;
    } catch (...) {
        return 0U;
    }
}

size_t ApplySwitchElfAotImm32PatchesWithTable(
    std::span<uint8_t> materializedImage,
    const ParsedRustAotDispatchTable& table,
    std::span<const SwitchElfAotImm32Patch> patches,
    size_t* outSitesPatched,
    const DispatchScanBounds* precomputedBounds) noexcept {
    if (outSitesPatched != nullptr) {
        *outSitesPatched = 0U;
    }
    try {
        if (patches.empty()) {
            return 0U;
        }
        // Single-instruction AArch64 `movz wRd, #imm16{, lsl #16}` encoder:
        // accepts any 32-bit value expressible in one `movz` (either low-16 only
        // or high-16 only; rejects values with both halves non-zero).
        const auto encodeMovzW = [](uint32_t imm32, uint32_t& outOpcode, uint32_t& outImm16) noexcept -> bool {
            if ((imm32 & 0xFFFF0000U) == 0U) {
                outOpcode = 0x52800000U; // movz wRd, #imm16, lsl #0
                outImm16 = imm32;
                return true;
            }
            if ((imm32 & 0x0000FFFFU) == 0U) {
                outOpcode = 0x52A00000U; // movz wRd, #imm16, lsl #16
                outImm16 = imm32 >> 16U;
                return true;
            }
            return false;
        };

        struct ResolvedImm32Patch {
            bool Valid = false;
            uint32_t OldOpcode = 0U;
            uint32_t OldImm16 = 0U;
            uint32_t NewOpcode = 0U;
            uint32_t NewImm16 = 0U;
            uint64_t FnOff = 0U;
        };
        std::vector<ResolvedImm32Patch> resolved(patches.size());
        std::vector<uint64_t> queryFnOffs;
        for (size_t idx = 0U; idx < patches.size(); ++idx) {
            const SwitchElfAotImm32Patch& patch = patches[idx];
            uint32_t oldOpcode = 0U;
            uint32_t oldImm16 = 0U;
            uint32_t newOpcode = 0U;
            uint32_t newImm16 = 0U;
            if (patch.OwnerGuestPc == 0U || patch.MaxMatches == 0U ||
                patch.OldImm32 == patch.NewImm32 ||
                !encodeMovzW(patch.OldImm32, oldOpcode, oldImm16) ||
                !encodeMovzW(patch.NewImm32, newOpcode, newImm16)) {
                continue;
            }
            uint32_t ownerEntry = 0U;
            uint32_t execOff = 0U;
            if (!LookupRustAotDispatchEntry(materializedImage, table, patch.OwnerGuestPc, ownerEntry, execOff) ||
                ownerEntry != patch.OwnerGuestPc) {
                continue;
            }
            const uint64_t fnOff = execOff;
            if ((fnOff & 3U) != 0U || fnOff + 4U > materializedImage.size()) {
                continue;
            }
            resolved[idx] = {true, oldOpcode, oldImm16, newOpcode, newImm16, fnOff};
            if (precomputedBounds == nullptr) {
                queryFnOffs.push_back(fnOff);
            }
        }

        DispatchScanBounds localBounds{};
        const DispatchScanBounds* activeBounds = precomputedBounds;
        if (activeBounds == nullptr) {
            localBounds = ComputeNextExecuteOffsets(materializedImage, table, std::move(queryFnOffs));
            activeBounds = &localBounds;
        }

        constexpr uint32_t kMovzWOpcodeMask = 0xFFE00000U;
        size_t appliedSpecs = 0U;
        size_t totalSitesPatched = 0U;
        for (size_t idx = 0U; idx < patches.size(); ++idx) {
            const ResolvedImm32Patch& rp = resolved[idx];
            if (!rp.Valid) {
                continue;
            }
            const SwitchElfAotImm32Patch& patch = patches[idx];
            const uint64_t fnOff = rp.FnOff;
            uint64_t fnEnd = activeBounds->NextAfter(fnOff, materializedImage.size());
            if (table.DispOff > fnOff && table.DispOff < fnEnd) {
                fnEnd = table.DispOff;
            }
            if (table.PageOff > fnOff && table.PageOff < fnEnd) {
                fnEnd = table.PageOff;
            }
            fnEnd &= ~uint64_t{3U};
            if (fnEnd <= fnOff) {
                continue;
            }

            // First pass: validate exact match count before mutating any instruction.
            uint32_t matchCount = 0U;
            for (uint64_t off = fnOff; off + 4U <= fnEnd; off += 4U) {
                const uint32_t w = ReadPatchLe32(materializedImage.data() + off);
                if ((w & kMovzWOpcodeMask) == rp.OldOpcode &&
                    ((w >> 5U) & 0xFFFFU) == rp.OldImm16) {
                    ++matchCount;
                    if (matchCount > patch.MaxMatches) {
                        break;
                    }
                }
            }
            if (matchCount == 0U || matchCount > patch.MaxMatches) {
                continue;
            }

            // Second pass: rewrite opcode shift + 16-bit immediate while preserving Rd.
            for (uint64_t off = fnOff; off + 4U <= fnEnd; off += 4U) {
                const uint32_t w = ReadPatchLe32(materializedImage.data() + off);
                if ((w & kMovzWOpcodeMask) == rp.OldOpcode &&
                    ((w >> 5U) & 0xFFFFU) == rp.OldImm16) {
                    const uint32_t patched = rp.NewOpcode | (rp.NewImm16 << 5U) | (w & 0x1FU);
                    WritePatchLe32(materializedImage.data() + off, patched);
                    ++totalSitesPatched;
                }
            }
            ++appliedSpecs;
        }
        if (outSitesPatched != nullptr) {
            *outSitesPatched = totalSitesPatched;
        }
        return appliedSpecs;
    } catch (...) {
        if (outSitesPatched != nullptr) {
            *outSitesPatched = 0U;
        }
        return 0U;
    }
}

} // namespace

void SetSwitchElfAotProloguePatches(std::span<const SwitchElfAotProloguePatch> patches) {
    std::lock_guard<std::mutex> lock(gPendingProloguePatchMutex);
    gPendingProloguePatches.assign(patches.begin(), patches.end());
}

void SetSwitchElfAotImm32Patches(std::span<const SwitchElfAotImm32Patch> patches) {
    std::lock_guard<std::mutex> lock(gPendingProloguePatchMutex);
    gPendingImm32Patches.assign(patches.begin(), patches.end());
}

void SetSwitchElfPostReadCallback(std::function<void()> callback) {
    std::lock_guard<std::mutex> lock(gPostReadCallbackMutex);
    gPostReadCallback = std::move(callback);
}

bool InvokeSwitchElfPostReadCallbackOnce() noexcept {
    std::function<void()> callback;
    {
        std::lock_guard<std::mutex> lock(gPostReadCallbackMutex);
        callback = std::move(gPostReadCallback);
        gPostReadCallback = nullptr;
    }
    if (!callback) {
        return false;
    }
    try {
        callback();
    } catch (...) {
    }
    return true;
}

size_t ApplySwitchElfAotProloguePatches(
    std::span<uint8_t> materializedImage,
    uintptr_t runtimeLoadBias,
    uint64_t queryExportOffset,
    std::span<const SwitchElfAotProloguePatch> patches) noexcept {
    ParsedRustAotDispatchTable table{};
    if (patches.empty() || !ParseRustAotDispatchTable(materializedImage, runtimeLoadBias, queryExportOffset, table)) {
        return 0U;
    }
    return ApplySwitchElfAotProloguePatchesWithTable(materializedImage, table, patches, nullptr, nullptr);
}

size_t ApplySwitchElfAotImm32Patches(
    std::span<uint8_t> materializedImage,
    uintptr_t runtimeLoadBias,
    uint64_t queryExportOffset,
    std::span<const SwitchElfAotImm32Patch> patches,
    size_t* outSitesPatched) noexcept {
    if (outSitesPatched != nullptr) {
        *outSitesPatched = 0U;
    }
    ParsedRustAotDispatchTable table{};
    if (patches.empty() || !ParseRustAotDispatchTable(materializedImage, runtimeLoadBias, queryExportOffset, table)) {
        return 0U;
    }
    return ApplySwitchElfAotImm32PatchesWithTable(materializedImage, table, patches, outSitesPatched, nullptr);
}

std::vector<SwitchElfUnmapSpan> PlanSwitchElfUnmapSpans(
    const SwitchElfLayout& layout,
    uint64_t totalSize) {
    std::vector<SwitchElfUnmapSpan> spans;
    if (totalSize == 0U) {
        return spans;
    }
    struct SegRange {
        uint64_t Start = 0U;
        uint64_t End = 0U;
    };
    std::vector<SegRange> segs;
    segs.reserve(layout.Segments.size());
    for (const SwitchElfSegment& seg : layout.Segments) {
        if (seg.PageStart >= totalSize || seg.PageEnd <= seg.PageStart) {
            continue;
        }
        const uint64_t clampedEnd = std::min(seg.PageEnd, totalSize);
        if (clampedEnd > seg.PageStart) {
            segs.push_back(SegRange{seg.PageStart, clampedEnd});
        }
    }
    std::sort(segs.begin(), segs.end(), [](const SegRange& a, const SegRange& b) {
        return a.Start < b.Start || (a.Start == b.Start && a.End < b.End);
    });
    uint64_t cursor = 0U;
    for (const SegRange& seg : segs) {
        if (seg.End <= cursor) {
            continue;
        }
        const uint64_t start = std::max(seg.Start, cursor);
        if (start > cursor) {
            spans.push_back(SwitchElfUnmapSpan{cursor, start - cursor});
        }
        spans.push_back(SwitchElfUnmapSpan{start, seg.End - start});
        cursor = seg.End;
    }
    if (cursor < totalSize) {
        spans.push_back(SwitchElfUnmapSpan{cursor, totalSize - cursor});
    }
    return spans;
}

#if defined(__SWITCH__)
namespace {

template <typename Fn>
uintptr_t FnAddr(Fn fn) noexcept {
    return reinterpret_cast<uintptr_t>(fn);
}

void* HostOpNew(std::size_t n) { return ::operator new(n); }
void HostOpDelete(void* p) noexcept { ::operator delete(p); }
void HostOpDeleteSized(void* p, std::size_t n) noexcept { ::operator delete(p, n); }
void* HostOpNewArr(std::size_t n) { return ::operator new[](n); }
void HostOpDeleteArr(void* p) noexcept { ::operator delete[](p); }
void HostOpDeleteArrSized(void* p, std::size_t n) noexcept { ::operator delete[](p, n); }

struct PluginTlsDescriptor {
    std::mutex Mutex;
    bool Active = false;
    uint64_t Generation = 0U;
    uint64_t DataOffset = 16U;
    uint64_t MemSize = 0U;
    uint64_t Align = 16U;
    std::vector<uint8_t> InitData;
};

PluginTlsDescriptor& ActivePluginTls() noexcept {
    static PluginTlsDescriptor desc;
    return desc;
}

struct SwitchPluginTlsFastSlot {
    uint64_t Generation;
    uint8_t* BasePtr;
};
static_assert(std::is_trivially_constructible_v<SwitchPluginTlsFastSlot>);
static_assert(std::is_trivially_destructible_v<SwitchPluginTlsFastSlot>);
static_assert(offsetof(SwitchPluginTlsFastSlot, Generation) == 0U);
static_assert(offsetof(SwitchPluginTlsFastSlot, BasePtr) == 8U);

} // namespace

extern "C" {
void* __aarch64_read_tp() noexcept;

__attribute__((used, visibility("hidden")))
alignas(8) std::atomic<uint64_t> gSwitchPluginActiveTlsGen{0U};

__attribute__((used, visibility("hidden")))
thread_local SwitchPluginTlsFastSlot gSwitchPluginTlsFastSlot{0U, nullptr};
}
static_assert(sizeof(gSwitchPluginActiveTlsGen) == 8U);
static_assert(alignof(gSwitchPluginActiveTlsGen) == 8U);
static_assert(std::atomic<uint64_t>::is_always_lock_free);

namespace {

struct ThreadPluginTlsBlock {
    static constexpr size_t kInlineCapacity = 4096U;
    uint64_t Generation = 0U;
    uint8_t* BasePtr = nullptr;
    void* HeapAlloc = nullptr;
    alignas(64) uint8_t InlineBuf[kInlineCapacity]{};

    ~ThreadPluginTlsBlock() noexcept {
        std::free(HeapAlloc);
        HeapAlloc = nullptr;
    }
};

void RefreshThreadPluginTls(ThreadPluginTlsBlock& slot, uint64_t gen) noexcept {
    auto& desc = ActivePluginTls();
    std::lock_guard<std::mutex> lock(desc.Mutex);
    const size_t dataOffset = static_cast<size_t>(desc.DataOffset);
    const size_t totalBytes = dataOffset + static_cast<size_t>(desc.MemSize);
    const size_t align = std::max<size_t>(64U, static_cast<size_t>(desc.Align));
    if (totalBytes <= ThreadPluginTlsBlock::kInlineCapacity && align <= 64U) {
        if (slot.HeapAlloc != nullptr) {
            std::free(slot.HeapAlloc);
            slot.HeapAlloc = nullptr;
        }
        slot.BasePtr = slot.InlineBuf;
    } else {
        std::free(slot.HeapAlloc);
        const size_t rounded = (totalBytes + align - 1U) & ~(align - 1U);
        slot.HeapAlloc = aligned_alloc(align, rounded);
        slot.BasePtr = slot.HeapAlloc != nullptr
                           ? static_cast<uint8_t*>(slot.HeapAlloc)
                           : slot.InlineBuf;
    }
    const size_t zeroBytes = slot.BasePtr == slot.InlineBuf
                                 ? std::min(totalBytes, ThreadPluginTlsBlock::kInlineCapacity)
                                 : totalBytes;
    std::memset(slot.BasePtr, 0, zeroBytes);
    if (!desc.InitData.empty() && dataOffset + desc.InitData.size() <= zeroBytes) {
        std::memcpy(slot.BasePtr + dataOffset, desc.InitData.data(), desc.InitData.size());
    }
    slot.Generation = gen;
}

extern "C" __attribute__((used)) void* SwitchPluginReadTpImpl() noexcept {
    thread_local ThreadPluginTlsBlock slot{};
    const uint64_t gen = gSwitchPluginActiveTlsGen.load(std::memory_order_acquire);
    if (slot.Generation != gen || slot.BasePtr == nullptr) [[unlikely]] {
        RefreshThreadPluginTls(slot, gen);
    }
    // Verify libnx's ThreadVars TLS-TP slot at tpidrro_el0 + 504 matches the
    // host __aarch64_read_tp() before arming the zero-spill assembly fast path.
    const auto* tlsRegion = static_cast<const uint8_t*>(armGetTls());
    void* tlsSlotTp = nullptr;
    if (tlsRegion != nullptr) {
        std::memcpy(&tlsSlotTp, tlsRegion + 504U, sizeof(tlsSlotTp));
    }
    if (tlsSlotTp != nullptr && tlsSlotTp == __aarch64_read_tp()) {
        gSwitchPluginTlsFastSlot.Generation = slot.Generation;
        gSwitchPluginTlsFastSlot.BasePtr = slot.BasePtr;
    }
    return slot.BasePtr;
}

extern "C" void* SwitchPluginReadTpThunk() noexcept;

// GCC -mtp=soft treats __aarch64_read_tp as a special runtime helper that
// preserves x1-x15, x18, NZCV, and all SIMD/FP registers (only x0, x16, x17,
// and LR may be clobbered). Fast path loads this thread's cached plugin TLS
// base from the host ThreadVars TLS-TP slot (tpidrro_el0 + 504) using only
// x0/x16/x17 with zero stack traffic and zero NZCV modification (eor+cbnz);
// cold path (once per thread per plugin load) saves all registers and calls
// SwitchPluginReadTpImpl.
__asm__(
    ".text\n"
    ".align 2\n"
    ".globl SwitchPluginReadTpThunk\n"
    ".hidden SwitchPluginReadTpThunk\n"
    ".type SwitchPluginReadTpThunk, %function\n"
    "SwitchPluginReadTpThunk:\n"
    "    mrs  x16, tpidrro_el0\n"
    "    ldr  x16, [x16, #504]\n"
    "    cbz  x16, .L_switch_plugin_tp_slow\n"
    "    add  x16, x16, #:tprel_hi12:gSwitchPluginTlsFastSlot, lsl #12\n"
    "    add  x16, x16, #:tprel_lo12_nc:gSwitchPluginTlsFastSlot\n"
    "    ldp  x17, x0, [x16]\n"
    "    cbz  x0, .L_switch_plugin_tp_slow\n"
    "    adrp x16, gSwitchPluginActiveTlsGen\n"
    "    add  x16, x16, :lo12:gSwitchPluginActiveTlsGen\n"
    "    ldar x16, [x16]\n"
    "    eor  x16, x16, x17\n"
    "    cbnz x16, .L_switch_plugin_tp_slow\n"
    "    ret\n"
    ".L_switch_plugin_tp_slow:\n"
    "    sub sp, sp, #688\n"
    "    stp x29, x30, [sp, #0]\n"
    "    mov x29, sp\n"
    "    stp x1,  x2,  [sp, #16]\n"
    "    stp x3,  x4,  [sp, #32]\n"
    "    stp x5,  x6,  [sp, #48]\n"
    "    stp x7,  x8,  [sp, #64]\n"
    "    stp x9,  x10, [sp, #80]\n"
    "    stp x11, x12, [sp, #96]\n"
    "    stp x13, x14, [sp, #112]\n"
    "    stp x15, x18, [sp, #128]\n"
    "    mrs x9, nzcv\n"
    "    str x9, [sp, #144]\n"
    "    stp q0,  q1,  [sp, #160]\n"
    "    stp q2,  q3,  [sp, #192]\n"
    "    stp q4,  q5,  [sp, #224]\n"
    "    stp q6,  q7,  [sp, #256]\n"
    "    stp q8,  q9,  [sp, #288]\n"
    "    stp q10, q11, [sp, #320]\n"
    "    stp q12, q13, [sp, #352]\n"
    "    stp q14, q15, [sp, #384]\n"
    "    stp q16, q17, [sp, #416]\n"
    "    stp q18, q19, [sp, #448]\n"
    "    stp q20, q21, [sp, #480]\n"
    "    stp q22, q23, [sp, #512]\n"
    "    stp q24, q25, [sp, #544]\n"
    "    stp q26, q27, [sp, #576]\n"
    "    stp q28, q29, [sp, #608]\n"
    "    stp q30, q31, [sp, #640]\n"
    "    bl SwitchPluginReadTpImpl\n"
    "    ldp q30, q31, [sp, #640]\n"
    "    ldp q28, q29, [sp, #608]\n"
    "    ldp q26, q27, [sp, #576]\n"
    "    ldp q24, q25, [sp, #544]\n"
    "    ldp q22, q23, [sp, #512]\n"
    "    ldp q20, q21, [sp, #480]\n"
    "    ldp q18, q19, [sp, #448]\n"
    "    ldp q16, q17, [sp, #416]\n"
    "    ldp q14, q15, [sp, #384]\n"
    "    ldp q12, q13, [sp, #352]\n"
    "    ldp q10, q11, [sp, #320]\n"
    "    ldp q8,  q9,  [sp, #288]\n"
    "    ldp q6,  q7,  [sp, #256]\n"
    "    ldp q4,  q5,  [sp, #224]\n"
    "    ldp q2,  q3,  [sp, #192]\n"
    "    ldp q0,  q1,  [sp, #160]\n"
    "    ldr x9, [sp, #144]\n"
    "    msr nzcv, x9\n"
    "    ldp x15, x18, [sp, #128]\n"
    "    ldp x13, x14, [sp, #112]\n"
    "    ldp x11, x12, [sp, #96]\n"
    "    ldp x9,  x10, [sp, #80]\n"
    "    ldp x7,  x8,  [sp, #64]\n"
    "    ldp x5,  x6,  [sp, #48]\n"
    "    ldp x3,  x4,  [sp, #32]\n"
    "    ldp x1,  x2,  [sp, #16]\n"
    "    ldp x29, x30, [sp, #0]\n"
    "    add sp, sp, #688\n"
    "    ret\n"
    ".size SwitchPluginReadTpThunk, .-SwitchPluginReadTpThunk\n");

} // namespace

std::span<const SwitchElfImport> DefaultSwitchElfHostImports() noexcept {
    static const SwitchElfImport kImports[] = {
        {"memcpy", FnAddr(&std::memcpy)},
        {"memmove", FnAddr(&std::memmove)},
        {"memset", FnAddr(&std::memset)},
        {"memcmp", FnAddr(&std::memcmp)},
        {"strlen", FnAddr(&std::strlen)},
        {"strcmp", FnAddr(&std::strcmp)},
        {"snprintf", FnAddr(&std::snprintf)},
        {"vsnprintf", FnAddr(&std::vsnprintf)},
        {"malloc", FnAddr(&std::malloc)},
        {"calloc", FnAddr(&std::calloc)},
        {"realloc", FnAddr(&std::realloc)},
        {"free", FnAddr(&std::free)},
        {"abort", FnAddr(&std::abort)},
        {"__assert_func", FnAddr(&__assert_func)},
        {"fegetround", FnAddr(&std::fegetround)},
        {"fesetround", FnAddr(&std::fesetround)},
        {"sqrt", FnAddr(static_cast<double (*)(double)>(&std::sqrt))},
        {"sqrtf", FnAddr(static_cast<float (*)(float)>(&std::sqrt))},
        {"fma", FnAddr(static_cast<double (*)(double, double, double)>(&std::fma))},
        {"fmaf", FnAddr(static_cast<float (*)(float, float, float)>(&std::fma))},
        {"fmod", FnAddr(static_cast<double (*)(double, double)>(&std::fmod))},
        {"fmodf", FnAddr(static_cast<float (*)(float, float)>(&std::fmod))},
        {"floor", FnAddr(static_cast<double (*)(double)>(&std::floor))},
        {"floorf", FnAddr(static_cast<float (*)(float)>(&std::floor))},
        {"ceil", FnAddr(static_cast<double (*)(double)>(&std::ceil))},
        {"ceilf", FnAddr(static_cast<float (*)(float)>(&std::ceil))},
        {"trunc", FnAddr(static_cast<double (*)(double)>(&std::trunc))},
        {"truncf", FnAddr(static_cast<float (*)(float)>(&std::trunc))},
        {"round", FnAddr(static_cast<double (*)(double)>(&std::round))},
        {"roundf", FnAddr(static_cast<float (*)(float)>(&std::round))},
        {"rint", FnAddr(static_cast<double (*)(double)>(&std::rint))},
        {"rintf", FnAddr(static_cast<float (*)(float)>(&std::rint))},
        {"nearbyint", FnAddr(static_cast<double (*)(double)>(&std::nearbyint))},
        {"nearbyintf", FnAddr(static_cast<float (*)(float)>(&std::nearbyint))},
        {"copysign", FnAddr(static_cast<double (*)(double, double)>(&std::copysign))},
        {"copysignf", FnAddr(static_cast<float (*)(float, float)>(&std::copysign))},
        {"ldexp", FnAddr(static_cast<double (*)(double, int)>(&std::ldexp))},
        {"ldexpf", FnAddr(static_cast<float (*)(float, int)>(&std::ldexp))},
        {"frexp", FnAddr(static_cast<double (*)(double, int*)>(&std::frexp))},
        {"frexpf", FnAddr(static_cast<float (*)(float, int*)>(&std::frexp))},
        // Route plugin -mtp=soft -ftls-model=local-exec TLS accesses into an
        // isolated per-thread block instead of colliding with the host NRO TLS.
        {"__aarch64_read_tp", FnAddr(&SwitchPluginReadTpThunk)},
        {"_Znwm", FnAddr(&HostOpNew)},
        {"_ZdlPv", FnAddr(&HostOpDelete)},
        {"_ZdlPvm", FnAddr(&HostOpDeleteSized)},
        {"_Znam", FnAddr(&HostOpNewArr)},
        {"_ZdaPv", FnAddr(&HostOpDeleteArr)},
        {"_ZdaPvm", FnAddr(&HostOpDeleteArrSized)},
        {"_ZSt9terminatev", FnAddr(&std::terminate)},
        {"_ZSt17__throw_bad_allocv", FnAddr(&std::__throw_bad_alloc)},
        {"_ZSt28__throw_bad_array_new_lengthv", FnAddr(&std::__throw_bad_array_new_length)},
        {"_ZSt25__throw_bad_function_callv", FnAddr(&std::__throw_bad_function_call)},
        {"_ZSt20__throw_length_errorPKc", FnAddr(&std::__throw_length_error)},
        {"_ZSt19__throw_logic_errorPKc", FnAddr(&std::__throw_logic_error)},
        {"_ZSt20__throw_out_of_rangePKc", FnAddr(&std::__throw_out_of_range)},
        {"_ZSt24__throw_out_of_range_fmtPKcz", FnAddr(&std::__throw_out_of_range_fmt)},
        {"_ZSt21__throw_runtime_errorPKc", FnAddr(&std::__throw_runtime_error)},
        {"_ZSt24__throw_invalid_argumentPKc", FnAddr(&std::__throw_invalid_argument)},
        {"__cxa_allocate_exception", FnAddr(&__cxa_allocate_exception)},
        {"__cxa_free_exception", FnAddr(&__cxa_free_exception)},
        {"__cxa_throw", FnAddr(&__cxa_throw)},
        {"__cxa_rethrow", FnAddr(&__cxa_rethrow)},
        {"__cxa_begin_catch", FnAddr(&__cxa_begin_catch)},
        {"__cxa_end_catch", FnAddr(&__cxa_end_catch)},
        {"__cxa_guard_acquire", FnAddr(&__cxa_guard_acquire)},
        {"__cxa_guard_release", FnAddr(&__cxa_guard_release)},
        {"__cxa_guard_abort", FnAddr(&__cxa_guard_abort)},
        {"__cxa_pure_virtual", FnAddr(&__cxa_pure_virtual)},
        {"__cxa_throw_bad_array_new_length", FnAddr(&__cxa_throw_bad_array_new_length)},
        {"__cxa_atexit", FnAddr(&__cxa_atexit)},
        {"__gxx_personality_v0", FnAddr(&__gxx_personality_v0)},
        {"_Unwind_Resume", FnAddr(&_Unwind_Resume)},
        {"_ZTVN10__cxxabiv117__class_type_infoE", reinterpret_cast<uintptr_t>(_ZTVN10__cxxabiv117__class_type_infoE)},
        {"_ZTVN10__cxxabiv120__si_class_type_infoE", reinterpret_cast<uintptr_t>(_ZTVN10__cxxabiv120__si_class_type_infoE)},
        {"_ZTVN10__cxxabiv121__vmi_class_type_infoE", reinterpret_cast<uintptr_t>(_ZTVN10__cxxabiv121__vmi_class_type_infoE)},
        // Pure-Rust ET_DYN AOT title plugin host helpers (zero C++ runtime in plugin).
        {"sm3dl_afast_find_entry", FnAddr(&Sm3dlHostRustAotFindEntry)},
        {"sm3dl_asm_read8", FnAddr(&sm3dl_asm_read8)},
        {"sm3dl_asm_read16", FnAddr(&sm3dl_asm_read16)},
        {"sm3dl_asm_read32", FnAddr(&sm3dl_asm_read32)},
        {"sm3dl_asm_read64", FnAddr(&sm3dl_asm_read64)},
        {"sm3dl_asm_write8", FnAddr(&sm3dl_asm_write8)},
        {"sm3dl_asm_write16", FnAddr(&sm3dl_asm_write16)},
        {"sm3dl_asm_write32", FnAddr(&sm3dl_asm_write32)},
        {"sm3dl_asm_write64", FnAddr(&sm3dl_asm_write64)},
        {"sm3dl_asm_ldm", FnAddr(&sm3dl_asm_ldm)},
        {"sm3dl_asm_stm", FnAddr(&sm3dl_asm_stm)},
        {"sm3dl_asm_shift_reg", FnAddr(&sm3dl_asm_shift_reg)},
        {"sm3dl_asm_block_limit", FnAddr(&sm3dl_asm_block_limit)},
        {"sm3dl_asm_memory_fault", FnAddr(&sm3dl_asm_memory_fault)},
        {"sm3dl_asm_svc", FnAddr(&sm3dl_asm_svc)},
        {"sm3dl_asm_call_external", FnAddr(&sm3dl_asm_call_external)},
        {"sm3dl_asm_run_block_hook", FnAddr(&sm3dl_asm_run_block_hook)},
        {"sm3dl_asm_exec_vfp", FnAddr(&sm3dl_asm_exec_vfp)},
        {"sm3dl_asm_exec_misc", FnAddr(&sm3dl_asm_exec_misc)},
    };
    return std::span<const SwitchElfImport>(kImports);
}

SwitchElfModule::~SwitchElfModule() noexcept {
    Unload();
}

bool SwitchElfModule::LoadFromFile(const char* path,
                                   std::span<const SwitchElfImport> imports,
                                   std::string* error) {
    Unload();
    if (path == nullptr || path[0] == '\0') {
        return SetError(error, "empty module path");
    }
    // Use direct POSIX file descriptors (open/fstat/lseek/read) so small random
    // header/phdr/shdr reads never discard 512 KiB ifstream buffers on microSD,
    // and PT_LOAD segments stream directly into `backing` in 2 MiB chunks.
    std::string openedPath(path);
    int fd = ::open(openedPath.c_str(), O_RDONLY);
    if (fd < 0) {
        const std::string_view sv(openedPath);
        if (!sv.ends_with(".zst")) {
            const std::string zstPath = openedPath + ".zst";
            fd = ::open(zstPath.c_str(), O_RDONLY);
            if (fd >= 0) {
                openedPath = zstPath;
            }
        }
    }
    if (fd < 0) {
        return SetError(error, std::string("could not open module: ") + path);
    }
    struct FdGuard {
        int Fd = -1;
        ~FdGuard() {
            if (Fd >= 0) {
                ::close(Fd);
            }
        }
        void Close() noexcept {
            if (Fd >= 0) {
                ::close(Fd);
                Fd = -1;
            }
        }
    } fdGuard{fd};

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0 ||
        static_cast<uint64_t>(st.st_size) > kMaxModuleBytes) {
        return SetError(error, "module file is empty or exceeds size limit");
    }
    const uint64_t fileSize = static_cast<uint64_t>(st.st_size);

    auto fdReadExactAt = [&](uint64_t offset, void* dst, size_t len) -> bool {
        if (!CheckSpanInRange(offset, len, fileSize)) {
            return false;
        }
        if (len == 0U) {
            return true;
        }
        if (::lseek(fd, static_cast<off_t>(offset), SEEK_SET) != static_cast<off_t>(offset)) {
            return false;
        }
        auto* outPtr = static_cast<uint8_t*>(dst);
        size_t done = 0U;
        constexpr size_t kChunkBytes = 2U * 1024U * 1024U;
        while (done < len) {
            const size_t toRead = std::min(kChunkBytes, len - done);
            const ssize_t got = ::read(fd, outPtr + done, toRead);
            if (got <= 0) {
                return false;
            }
            done += static_cast<size_t>(got);
        }
        return true;
    };

    // Transparent ZSTD support: detect ZSTD frame magic (0xFD2FB528 LE) on
    // either an in-place compressed .so or a sibling .so.zst file, decompress
    // via ZSTD_decompressStream, and load the resulting ELF image.
    constexpr uint32_t kZstdFrameMagic = 0xFD2FB528U;
    std::array<uint8_t, 18> probeBytes{};
    const size_t probeLen = static_cast<size_t>(std::min<uint64_t>(fileSize, probeBytes.size()));
    if (!fdReadExactAt(0U, probeBytes.data(), probeLen)) {
        return SetError(error, std::string("could not read module header: ") + openedPath);
    }
    uint32_t magicLe = 0U;
    if (probeLen >= 4U) {
        magicLe = static_cast<uint32_t>(probeBytes[0]) |
                  (static_cast<uint32_t>(probeBytes[1]) << 8U) |
                  (static_cast<uint32_t>(probeBytes[2]) << 16U) |
                  (static_cast<uint32_t>(probeBytes[3]) << 24U);
    }
    if (magicLe == kZstdFrameMagic) {
        constexpr unsigned long long kZstdContentSizeUnknown = 0ULL - 1ULL;
        constexpr unsigned long long kZstdContentSizeError = 0ULL - 2ULL;
        const unsigned long long contentSize =
            ZSTD_getFrameContentSize(probeBytes.data(), probeLen);
        if (contentSize == kZstdContentSizeError) {
            return SetError(error, std::string("invalid ZSTD module frame header: ") + openedPath);
        }
        const bool hasKnownSize = contentSize != kZstdContentSizeUnknown;
        if (hasKnownSize && (contentSize == 0ULL || contentSize > kMaxModuleBytes)) {
            return SetError(error, "decompressed ZSTD module is empty or exceeds size limit");
        }
        ZSTD_DCtx* const dctx = ZSTD_createDCtx();
        if (dctx == nullptr) {
            return SetError(error, "could not allocate ZSTD decompression context");
        }
        struct DctxGuard {
            ZSTD_DCtx* Ctx = nullptr;
            ~DctxGuard() {
                if (Ctx != nullptr) {
                    ZSTD_freeDCtx(Ctx);
                }
            }
        } dctxGuard{dctx};

        if (::lseek(fd, 0, SEEK_SET) != 0) {
            return SetError(error, std::string("could not rewind ZSTD module: ") + openedPath);
        }
        constexpr size_t kZstdInChunk = 1024U * 1024U;
        constexpr size_t kZstdOutChunk = 512U * 1024U;
        std::vector<uint8_t> inChunk(kZstdInChunk);
        std::vector<uint8_t> decompressed;
        size_t decompressedPos = 0U;
        if (hasKnownSize) {
            decompressed.resize(static_cast<size_t>(contentSize));
        } else {
            decompressed.reserve(static_cast<size_t>(
                std::min<uint64_t>(fileSize * 2ULL, kMaxModuleBytes)));
        }
        std::vector<uint8_t> outScratch(hasKnownSize ? 0U : kZstdOutChunk);

        uint64_t bytesRead = 0U;
        ZSTD_inBuffer inBuf{inChunk.data(), 0U, 0U};
        bool finishedFrame = false;
        while (bytesRead < fileSize || inBuf.pos < inBuf.size || !finishedFrame) {
            if (inBuf.pos == inBuf.size && bytesRead < fileSize) {
                const size_t toRead = static_cast<size_t>(
                    std::min<uint64_t>(inChunk.size(), fileSize - bytesRead));
                size_t chunkGot = 0U;
                while (chunkGot < toRead) {
                    const ssize_t n = ::read(fd, inChunk.data() + chunkGot, toRead - chunkGot);
                    if (n <= 0) {
                        return SetError(error, std::string("could not read ZSTD module: ") + openedPath);
                    }
                    chunkGot += static_cast<size_t>(n);
                }
                inBuf.src = inChunk.data();
                inBuf.size = toRead;
                inBuf.pos = 0U;
                bytesRead += toRead;
            }
            const size_t prevInPos = inBuf.pos;
            size_t outProduced = 0U;
            size_t ret = 0U;
            if (hasKnownSize) {
                ZSTD_outBuffer outBuf{decompressed.data(), decompressed.size(), decompressedPos};
                ret = ZSTD_decompressStream(dctx, &outBuf, &inBuf);
                if (ZSTD_isError(ret) != 0U) {
                    return SetError(error, std::string("ZSTD module decompression failed: ") +
                                               ZSTD_getErrorName(ret));
                }
                outProduced = outBuf.pos - decompressedPos;
                decompressedPos = outBuf.pos;
                if (ret != 0U && decompressedPos == decompressed.size() &&
                    inBuf.pos == prevInPos && outProduced == 0U) {
                    return SetError(error, "ZSTD module exceeded declared content size");
                }
            } else {
                ZSTD_outBuffer outBuf{outScratch.data(), outScratch.size(), 0U};
                ret = ZSTD_decompressStream(dctx, &outBuf, &inBuf);
                if (ZSTD_isError(ret) != 0U) {
                    return SetError(error, std::string("ZSTD module decompression failed: ") +
                                               ZSTD_getErrorName(ret));
                }
                outProduced = outBuf.pos;
                if (outProduced > 0U) {
                    if (outProduced > kMaxModuleBytes - decompressed.size()) {
                        return SetError(error, "decompressed ZSTD module exceeds size limit");
                    }
                    decompressed.insert(decompressed.end(), outScratch.data(),
                                        outScratch.data() + outProduced);
                    decompressedPos = decompressed.size();
                }
            }
            finishedFrame = (ret == 0U);
            if (!finishedFrame && inBuf.pos == prevInPos && outProduced == 0U) {
                return SetError(error, "ZSTD module stream is truncated");
            }
        }
        if (!finishedFrame || decompressedPos == 0U ||
            (hasKnownSize && decompressedPos != static_cast<size_t>(contentSize))) {
            return SetError(error, "ZSTD module decompression ended incomplete");
        }
        fdGuard.Close();
        (void)InvokeSwitchElfPostReadCallbackOnce();
        std::vector<uint8_t>().swap(inChunk);
        std::vector<uint8_t>().swap(outScratch);
        return LoadFromBytes(
            std::span<const uint8_t>(decompressed.data(), decompressedPos),
            imports, error);
    }

    SwitchElfLayout layout{};
    if (!ParseAArch64SharedElfImpl(fileSize, fdReadExactAt, layout, error)) {
        return false;
    }

    std::vector<uint8_t> tlsInitData;
    if (layout.HasTls && layout.TlsFileSize != 0U) {
        tlsInitData.resize(static_cast<size_t>(layout.TlsFileSize));
        if (!fdReadExactAt(layout.TlsFileOffset, tlsInitData.data(), tlsInitData.size())) {
            return SetError(error, std::string("could not read PT_TLS init data: ") + path);
        }
    }

    const size_t totalSize = static_cast<size_t>(layout.TotalMemorySize);
    void* backing = aligned_alloc(kPageSize, totalSize);
    if (backing == nullptr) {
        return SetError(error, "aligned_alloc failed for module backing");
    }
    std::span<uint8_t> backingSpan(static_cast<uint8_t*>(backing), totalSize);
    for (const SwitchElfSegment& seg : layout.Segments) {
        if (seg.FileSize > seg.MemorySize ||
            !CheckSpanInRange(seg.FileOffset, seg.FileSize, fileSize) ||
            !CheckSpanInRange(seg.VirtualAddress, seg.MemorySize, layout.TotalMemorySize)) {
            std::free(backing);
            return SetError(error, "ELF segment bounds check failed during materialization");
        }
    }
    ZeroMaterializeGaps(backingSpan, layout);
    for (const SwitchElfSegment& seg : layout.Segments) {
        if (seg.FileSize != 0U) {
            if (!fdReadExactAt(seg.FileOffset,
                               backingSpan.data() + seg.VirtualAddress,
                               static_cast<size_t>(seg.FileSize))) {
                std::free(backing);
                return SetError(error, "failed reading ELF PT_LOAD segment from file");
            }
        }
    }
    fdGuard.Close();
    (void)InvokeSwitchElfPostReadCallbackOnce();
    return MapAndFinalizeModule(std::move(layout), backing, std::move(tlsInitData), imports, error);
}

bool SwitchElfModule::LoadFromBytes(std::span<const uint8_t> fileBytes,
                                    std::span<const SwitchElfImport> imports,
                                    std::string* error) {
    Unload();
    SwitchElfLayout layout{};
    if (!ParseAArch64SharedElf(fileBytes, layout, error)) {
        return false;
    }
    std::vector<uint8_t> tlsInitData;
    if (layout.HasTls && layout.TlsFileSize != 0U) {
        tlsInitData.assign(
            fileBytes.begin() + static_cast<std::ptrdiff_t>(layout.TlsFileOffset),
            fileBytes.begin() + static_cast<std::ptrdiff_t>(layout.TlsFileOffset + layout.TlsFileSize));
    }
    const size_t totalSize = static_cast<size_t>(layout.TotalMemorySize);
    void* backing = aligned_alloc(kPageSize, totalSize);
    if (backing == nullptr) {
        return SetError(error, "aligned_alloc failed for module backing");
    }
    std::span<uint8_t> backingSpan(static_cast<uint8_t*>(backing), totalSize);
    if (!MaterializeAArch64ElfImage(fileBytes, layout, backingSpan, error)) {
        std::free(backing);
        return false;
    }
    return MapAndFinalizeModule(std::move(layout), backing, std::move(tlsInitData), imports, error);
}

bool SwitchElfModule::MapAndFinalizeModule(SwitchElfLayout&& layout,
                                           void* backing,
                                           std::vector<uint8_t>&& tlsInitData,
                                           std::span<const SwitchElfImport> imports,
                                           std::string* error) {
    // Reserve the isolated plugin TLS slot before mapping if the module uses PT_TLS.
    bool acquiredTlsSlot = false;
    if (layout.HasTls) {
        auto& desc = ActivePluginTls();
        std::lock_guard<std::mutex> lock(desc.Mutex);
        if (desc.Active) {
            std::free(backing);
            return SetError(error, "another SwitchElfModule already owns the isolated TLS slot");
        }
        desc.Active = true;
        desc.DataOffset = layout.TlsDataOffset();
        desc.MemSize = layout.TlsMemSize;
        desc.Align = layout.TlsAlign;
        desc.InitData = std::move(tlsInitData);
        ++desc.Generation;
        gSwitchPluginActiveTlsGen.store(desc.Generation, std::memory_order_release);
        acquiredTlsSlot = true;
    }
    auto releaseTlsSlot = [&]() {
        if (!acquiredTlsSlot) {
            return;
        }
        auto& desc = ActivePluginTls();
        std::lock_guard<std::mutex> lock(desc.Mutex);
        desc.Active = false;
        desc.InitData.clear();
        ++desc.Generation;
        gSwitchPluginActiveTlsGen.store(desc.Generation, std::memory_order_release);
        acquiredTlsSlot = false;
    };

    const size_t totalSize = static_cast<size_t>(layout.TotalMemorySize);
    const bool hasProcessCodeMem =
        envGetOwnProcessHandle() != INVALID_HANDLE &&
        envIsSyscallHinted(0x73) && envIsSyscallHinted(0x77) && envIsSyscallHinted(0x78);
    const bool hasCodeMemory =
        envIsSyscallHinted(0x4B) && envIsSyscallHinted(0x4C) && layout.SplitRxRwValid;

    if (!hasProcessCodeMem && !hasCodeMemory) {
        std::free(backing);
        releaseTlsSlot();
        return SetError(error, "neither svcMapProcessCodeMemory nor svcCreateCodeMemory is available");
    }

    // Reserve one contiguous virtual address span in CodeMemory space so all
    // PC-relative AArch64 ADRP/LDR offsets between .text and .data stay exact.
    virtmemLock();
    void* const reservedAddr = virtmemFindCodeMemory(totalSize, kPageSize);
    VirtmemReservation* const reservation =
        reservedAddr != nullptr ? virtmemAddReservation(reservedAddr, totalSize) : nullptr;
    virtmemUnlock();
    if (reservedAddr == nullptr || reservation == nullptr) {
        std::free(backing);
        releaseTlsSlot();
        return SetError(error, "virtmemFindCodeMemory reservation failed");
    }
    const uintptr_t loadBias = reinterpret_cast<uintptr_t>(reservedAddr);

    auto cleanupReservation = [&]() {
        virtmemLock();
        virtmemRemoveReservation(reservation);
        virtmemUnlock();
        releaseTlsSlot();
    };

    auto copySymbolTables = [&](std::span<const uint8_t> image,
                                std::vector<uint8_t>& symOut,
                                std::vector<uint8_t>& strOut) {
        if (layout.SymTabVaddr != 0U && layout.SymCount != 0U && layout.SymEnt >= sizeof(Elf64Sym) &&
            layout.StrTabVaddr != 0U && layout.StrTabSize != 0U) {
            const uint64_t symBytes = layout.SymCount * layout.SymEnt;
            if (CheckSpanInRange(layout.SymTabVaddr, symBytes, image.size()) &&
                CheckSpanInRange(layout.StrTabVaddr, layout.StrTabSize, image.size())) {
                symOut.assign(image.begin() + static_cast<std::ptrdiff_t>(layout.SymTabVaddr),
                              image.begin() + static_cast<std::ptrdiff_t>(layout.SymTabVaddr + symBytes));
                strOut.assign(image.begin() + static_cast<std::ptrdiff_t>(layout.StrTabVaddr),
                              image.begin() + static_cast<std::ptrdiff_t>(layout.StrTabVaddr + layout.StrTabSize));
            }
        }
    };

    std::vector<uint8_t> symCopy;
    std::vector<uint8_t> strCopy;

    std::span<uint8_t> backingSpan(static_cast<uint8_t*>(backing), totalSize);
    if (!ApplyAArch64ElfRelocations(layout, backingSpan, loadBias, imports, error)) {
        std::free(backing);
        cleanupReservation();
        return false;
    }
    copySymbolTables(backingSpan, symCopy, strCopy);

    {
        std::vector<SwitchElfAotProloguePatch> pendingPatches;
        std::vector<SwitchElfAotImm32Patch> pendingImm32Patches;
        {
            std::lock_guard<std::mutex> lock(gPendingProloguePatchMutex);
            pendingPatches = gPendingProloguePatches;
            pendingImm32Patches = gPendingImm32Patches;
        }
        if (!pendingPatches.empty() || !pendingImm32Patches.empty()) {
            const uintptr_t queryAddr =
                LookupAArch64ElfExport(layout, backingSpan, loadBias, "sm3dl_title_rust_aot_query");
            if (queryAddr >= loadBias) {
                const uint64_t queryOff = static_cast<uint64_t>(queryAddr - loadBias);
                ParsedRustAotDispatchTable table{};
                if (ParseRustAotDispatchTable(backingSpan, loadBias, queryOff, table)) {
                    std::unordered_set<uint32_t> patchEntryOwners;
                    std::vector<uint64_t> queryFnOffs;
                    uint32_t minPatchPc = std::numeric_limits<uint32_t>::max();
                    uint32_t maxPatchPc = 0U;
                    for (const SwitchElfAotProloguePatch& patch : pendingPatches) {
                        if (!patch.PatchAtEntry || patch.GuestPc == 0U || patch.TargetHostAddress == 0U) {
                            continue;
                        }
                        patchEntryOwners.insert(patch.GuestPc);
                        if (patch.GuestPc < minPatchPc) minPatchPc = patch.GuestPc;
                        if (patch.GuestPc > maxPatchPc) maxPatchPc = patch.GuestPc;
                        uint32_t ownerEntry = 0U;
                        uint32_t execOff = 0U;
                        if (LookupRustAotDispatchEntry(backingSpan, table, patch.GuestPc, ownerEntry, execOff) &&
                            ownerEntry == patch.GuestPc && (execOff & 3U) == 0U &&
                            static_cast<uint64_t>(execOff) + 64U <= backingSpan.size()) {
                            queryFnOffs.push_back(execOff);
                        }
                    }
                    for (const SwitchElfAotImm32Patch& patch : pendingImm32Patches) {
                        if (patch.OwnerGuestPc == 0U || patch.MaxMatches == 0U ||
                            patch.OldImm32 == patch.NewImm32) {
                            continue;
                        }
                        uint32_t ownerEntry = 0U;
                        uint32_t execOff = 0U;
                        if (LookupRustAotDispatchEntry(backingSpan, table, patch.OwnerGuestPc, ownerEntry, execOff) &&
                            ownerEntry == patch.OwnerGuestPc && (execOff & 3U) == 0U &&
                            static_cast<uint64_t>(execOff) + 4U <= backingSpan.size()) {
                            queryFnOffs.push_back(execOff);
                        }
                    }
                    std::unordered_set<uint32_t> ownersWithSubEntries;
                    ownersWithSubEntries.reserve(patchEntryOwners.size());
                    const DispatchScanBounds bounds = ComputeNextExecuteOffsets(
                        backingSpan, table, std::move(queryFnOffs),
                        &patchEntryOwners, minPatchPc, maxPatchPc, &ownersWithSubEntries);
                    if (!pendingPatches.empty()) {
                        const size_t applied = ApplySwitchElfAotProloguePatchesWithTable(
                            backingSpan, table, pendingPatches, &bounds, &ownersWithSubEntries);
                        std::fprintf(stderr, "SM3DL_SWITCH_ELF applied %zu/%zu native AOT prologue patches\n",
                                     applied, pendingPatches.size());
                    }
                    if (!pendingImm32Patches.empty()) {
                        size_t sitesPatched = 0U;
                        const size_t appliedImm = ApplySwitchElfAotImm32PatchesWithTable(
                            backingSpan, table, pendingImm32Patches, &sitesPatched, &bounds);
                        std::fprintf(stderr, "SM3DL_SWITCH_ELF applied %zu/%zu native AOT imm32 patches (sites=%zu)\n",
                                     appliedImm, pendingImm32Patches.size(), sitesPatched);
                    }
                }
            }
        }
    }

    bool mappedProcessCodeMem = false;
    if (hasProcessCodeMem) {
        armDCacheFlush(backing, totalSize);
        const Handle ownProc = envGetOwnProcessHandle();
        Result rc = svcMapProcessCodeMemory(ownProc, static_cast<u64>(loadBias),
                                            reinterpret_cast<u64>(backing), totalSize);
        if (R_SUCCEEDED(rc)) {
            bool permsOk = true;
            bool allRollbackUnmapped = true;
            for (const SwitchElfSegment& seg : layout.Segments) {
                u32 perm = Perm_R;
                if ((seg.Flags & SwitchElfLayout::kPfX) != 0U) {
                    perm = Perm_Rx;
                } else if ((seg.Flags & SwitchElfLayout::kPfW) != 0U) {
                    perm = Perm_Rw;
                }
                rc = svcSetProcessMemoryPermission(ownProc,
                                                   static_cast<u64>(loadBias + seg.PageStart),
                                                   seg.PageEnd - seg.PageStart, perm);
                if (R_FAILED(rc)) {
                    const auto unmapSpans = PlanSwitchElfUnmapSpans(layout, totalSize);
                    for (auto it = unmapSpans.rbegin(); it != unmapSpans.rend(); ++it) {
                        const Result unmapRc = svcUnmapProcessCodeMemory(
                            ownProc,
                            static_cast<u64>(loadBias + it->Offset),
                            reinterpret_cast<u64>(static_cast<uint8_t*>(backing) + it->Offset),
                            it->Size);
                        if (R_FAILED(unmapRc)) {
                            allRollbackUnmapped = false;
                            std::fprintf(
                                stderr,
                                "SM3DL_SWITCH_ELF rollback svcUnmapProcessCodeMemory off=0x%llx size=0x%llx rc=0x%x\n",
                                static_cast<unsigned long long>(it->Offset),
                                static_cast<unsigned long long>(it->Size),
                                static_cast<unsigned>(unmapRc));
                        }
                    }
                    permsOk = false;
                    break;
                }
            }
            if (permsOk) {
                armICacheInvalidate(reservedAddr, totalSize);
                mRxBacking = backing;
                mRxSize = totalSize;
                mUsedProcessCodeMem = true;
                mMappingMode = "process-code-memory";
                backing = nullptr;
                mappedProcessCodeMem = true;
            } else if (!allRollbackUnmapped) {
                // Keep backing and the code-region reservation pinned rather than
                // freeing still-mapped pages or reusing the same loadBias.
                char buf[128];
                std::snprintf(
                    buf, sizeof(buf),
                    "svcSetProcessMemoryPermission failed rc=0x%x and rollback unmap was incomplete",
                    static_cast<unsigned>(rc));
                return SetError(error, buf);
            } else if (!hasCodeMemory) {
                std::free(backing);
                cleanupReservation();
                char buf[96];
                std::snprintf(buf, sizeof(buf), "svcSetProcessMemoryPermission failed rc=0x%x",
                              static_cast<unsigned>(rc));
                return SetError(error, buf);
            } else {
                std::fprintf(stderr,
                             "SM3DL_SWITCH_ELF svcSetProcessMemoryPermission rc=0x%x; falling back to CodeMemory\n",
                             static_cast<unsigned>(rc));
            }
        } else if (!hasCodeMemory) {
            std::free(backing);
            cleanupReservation();
            char buf[96];
            std::snprintf(buf, sizeof(buf), "svcMapProcessCodeMemory failed rc=0x%x", static_cast<unsigned>(rc));
            return SetError(error, buf);
        } else {
            std::fprintf(stderr,
                         "SM3DL_SWITCH_ELF svcMapProcessCodeMemory rc=0x%x; falling back to CodeMemory\n",
                         static_cast<unsigned>(rc));
        }
    }

    if (!mappedProcessCodeMem) {
        const auto* stagedData = static_cast<const uint8_t*>(backing);
        const size_t rxSize = static_cast<size_t>(layout.RxSpan);
        const size_t rwSize = totalSize - rxSize;
        void* rxBacking = aligned_alloc(kPageSize, rxSize);
        void* rwBacking = rwSize > 0U ? aligned_alloc(kPageSize, rwSize) : nullptr;
        if (rxBacking == nullptr || (rwSize > 0U && rwBacking == nullptr)) {
            std::free(rxBacking);
            std::free(rwBacking);
            std::free(backing);
            cleanupReservation();
            return SetError(error, "aligned_alloc failed for split RX/RW code memory");
        }
        Handle rxHandle = INVALID_HANDLE;
        Handle rwHandle = INVALID_HANDLE;
        bool rxMappedSlave = false;
        bool rwMappedOwner = false;
        Result rc = svcCreateCodeMemory(&rxHandle, rxBacking, rxSize);
        if (R_SUCCEEDED(rc)) {
            // Horizon OS zeroes backing memory inside svcCreateCodeMemory; populate
            // the RX CodeMemory through a temporary MapOwner alias before MapSlave.
            virtmemLock();
            void* const tempOwner = virtmemFindCodeMemory(rxSize, kPageSize);
            VirtmemReservation* const tempRes =
                tempOwner != nullptr ? virtmemAddReservation(tempOwner, rxSize) : nullptr;
            virtmemUnlock();
            if (tempOwner == nullptr || tempRes == nullptr) {
                rc = MAKERESULT(Module_Libnx, LibnxError_OutOfMemory);
            } else {
                rc = svcControlCodeMemory(rxHandle, CodeMapOperation_MapOwner,
                                          tempOwner, rxSize, Perm_Rw);
                if (R_SUCCEEDED(rc)) {
                    std::memcpy(tempOwner, stagedData, rxSize);
                    armDCacheFlush(tempOwner, rxSize);
                    rc = svcControlCodeMemory(rxHandle, CodeMapOperation_UnmapOwner,
                                              tempOwner, rxSize, 0);
                }
                virtmemLock();
                virtmemRemoveReservation(tempRes);
                virtmemUnlock();
            }
        }
        if (R_SUCCEEDED(rc)) {
            rc = svcControlCodeMemory(rxHandle, CodeMapOperation_MapSlave,
                                      reservedAddr, rxSize, Perm_Rx);
            if (R_SUCCEEDED(rc)) {
                rxMappedSlave = true;
            }
        }
        if (R_SUCCEEDED(rc) && rwSize > 0U) {
            rc = svcCreateCodeMemory(&rwHandle, rwBacking, rwSize);
            if (R_SUCCEEDED(rc)) {
                void* const rwDest = static_cast<uint8_t*>(reservedAddr) + rxSize;
                rc = svcControlCodeMemory(rwHandle, CodeMapOperation_MapOwner,
                                          rwDest, rwSize, Perm_Rw);
                if (R_SUCCEEDED(rc)) {
                    rwMappedOwner = true;
                    std::memcpy(rwDest, stagedData + rxSize, rwSize);
                }
            }
        }
        std::free(backing);
        backing = nullptr;
        if (R_FAILED(rc)) {
            if (rwHandle != INVALID_HANDLE) {
                if (rwMappedOwner) {
                    svcControlCodeMemory(rwHandle, CodeMapOperation_UnmapOwner,
                                         static_cast<uint8_t*>(reservedAddr) + rxSize, rwSize, 0);
                }
                svcCloseHandle(rwHandle);
            }
            if (rxHandle != INVALID_HANDLE) {
                if (rxMappedSlave) {
                    svcControlCodeMemory(rxHandle, CodeMapOperation_UnmapSlave,
                                         reservedAddr, rxSize, 0);
                }
                svcCloseHandle(rxHandle);
            }
            std::free(rwBacking);
            std::free(rxBacking);
            cleanupReservation();
            char buf[96];
            std::snprintf(buf, sizeof(buf), "svcCreate/ControlCodeMemory failed rc=0x%x",
                          static_cast<unsigned>(rc));
            return SetError(error, buf);
        }
        armICacheInvalidate(reservedAddr, rxSize);
        mRxBacking = rxBacking;
        mRwBacking = rwBacking;
        mRxSize = rxSize;
        mRwSize = rwSize;
        mRxHandle = rxHandle;
        mRwHandle = rwHandle;
        mUsedProcessCodeMem = false;
        mMappingMode = "code-memory-split";
    }

    mLayout = std::move(layout);
    mBase = loadBias;
    mReservation = reservation;
    mOwnsTlsSlot = acquiredTlsSlot;
    acquiredTlsSlot = false;
    mSymTabCopy = std::move(symCopy);
    mStrTabCopy = std::move(strCopy);

    // Register .eh_frame with libgcc's unwinder so C++ exceptions inside the
    // loaded module unwind cleanly (using the host's patched unwind-dw2-nogcs.o).
    // Require a 4-byte zero CIE terminator at the tail of .eh_frame so the
    // unwinder never reads past the section boundary.
    if (mLayout.EhFrameVaddr != 0U && mLayout.EhFrameSize >= 8U &&
        CheckSpanInRange(mLayout.EhFrameVaddr, mLayout.EhFrameSize, mLayout.TotalMemorySize)) {
        const auto* ehStart = reinterpret_cast<const uint8_t*>(
            mBase + static_cast<uintptr_t>(mLayout.EhFrameVaddr));
        uint32_t terminator = 1U;
        std::memcpy(&terminator, ehStart + mLayout.EhFrameSize - sizeof(uint32_t), sizeof(uint32_t));
        if (terminator == 0U) {
            mEhFramePtr = ehStart;
            std::memset(mEhObjectStorage, 0, sizeof(mEhObjectStorage));
            __register_frame_info(mEhFramePtr, mEhObjectStorage);
            mEhRegistered = true;
        }
    }

    // Run static constructors (DT_INIT_ARRAY) if present.
    if (mLayout.InitArrayVaddr != 0U && mLayout.InitArraySize != 0U &&
        (mLayout.InitArraySize % sizeof(uintptr_t)) == 0U &&
        CheckSpanInRange(mLayout.InitArrayVaddr, mLayout.InitArraySize, mLayout.TotalMemorySize)) {
        const size_t count = static_cast<size_t>(mLayout.InitArraySize / sizeof(uintptr_t));
        const auto* initArray = reinterpret_cast<const uintptr_t*>(
            mBase + static_cast<uintptr_t>(mLayout.InitArrayVaddr));
        for (size_t i = 0U; i < count; ++i) {
            if (initArray[i] != 0U && initArray[i] != ~uintptr_t{0}) {
                reinterpret_cast<void (*)()>(initArray[i])();
            }
        }
    }

    return true;
}

void SwitchElfModule::Unload() noexcept {
    if (mBase == 0U) {
        return;
    }
    if (mLayout.FiniArrayVaddr != 0U && mLayout.FiniArraySize != 0U &&
        (mLayout.FiniArraySize % sizeof(uintptr_t)) == 0U &&
        CheckSpanInRange(mLayout.FiniArrayVaddr, mLayout.FiniArraySize, mLayout.TotalMemorySize)) {
        const size_t count = static_cast<size_t>(mLayout.FiniArraySize / sizeof(uintptr_t));
        const auto* finiArray = reinterpret_cast<const uintptr_t*>(
            mBase + static_cast<uintptr_t>(mLayout.FiniArrayVaddr));
        for (size_t i = count; i > 0U; --i) {
            const uintptr_t fn = finiArray[i - 1U];
            if (fn != 0U && fn != ~uintptr_t{0}) {
                reinterpret_cast<void (*)()>(fn)();
            }
        }
    }
    if (mEhRegistered && mEhFramePtr != nullptr) {
        __deregister_frame_info(mEhFramePtr);
        mEhRegistered = false;
        mEhFramePtr = nullptr;
    }
    if (mUsedProcessCodeMem) {
        const Handle ownProc = envGetOwnProcessHandle();
        const auto unmapSpans = PlanSwitchElfUnmapSpans(mLayout, mRxSize);
        bool allUnmapped = !unmapSpans.empty();
        // Unmap each segment/gap individually in reverse order so no call
        // crosses Horizon OS's Code vs CodeData memory-state boundary (0xD401).
        for (auto it = unmapSpans.rbegin(); it != unmapSpans.rend(); ++it) {
            const Result rc = svcUnmapProcessCodeMemory(
                ownProc,
                static_cast<u64>(mBase + it->Offset),
                reinterpret_cast<u64>(static_cast<uint8_t*>(mRxBacking) + it->Offset),
                it->Size);
            if (R_FAILED(rc)) {
                allUnmapped = false;
                std::fprintf(stderr,
                             "SM3DL_SWITCH_ELF unload svcUnmapProcessCodeMemory off=0x%llx size=0x%llx rc=0x%x\n",
                             static_cast<unsigned long long>(it->Offset),
                             static_cast<unsigned long long>(it->Size),
                             static_cast<unsigned>(rc));
            }
        }
        if (allUnmapped) {
            std::free(mRxBacking);
        }
    } else {
        if (mRwHandle != 0U && mRwHandle != INVALID_HANDLE) {
            svcControlCodeMemory(mRwHandle, CodeMapOperation_UnmapOwner,
                                 reinterpret_cast<uint8_t*>(mBase) + mRxSize, mRwSize, 0);
            svcCloseHandle(mRwHandle);
        }
        if (mRxHandle != 0U && mRxHandle != INVALID_HANDLE) {
            svcControlCodeMemory(mRxHandle, CodeMapOperation_UnmapSlave,
                                 reinterpret_cast<void*>(mBase), mRxSize, 0);
            svcCloseHandle(mRxHandle);
        }
        std::free(mRwBacking);
        std::free(mRxBacking);
    }
    if (mReservation != nullptr) {
        virtmemLock();
        virtmemRemoveReservation(static_cast<VirtmemReservation*>(mReservation));
        virtmemUnlock();
    }
    if (mOwnsTlsSlot) {
        auto& desc = ActivePluginTls();
        std::lock_guard<std::mutex> lock(desc.Mutex);
        desc.Active = false;
        desc.InitData.clear();
        ++desc.Generation;
        gSwitchPluginActiveTlsGen.store(desc.Generation, std::memory_order_release);
        mOwnsTlsSlot = false;
    }
    mBase = 0U;
    mReservation = nullptr;
    mRxBacking = nullptr;
    mRwBacking = nullptr;
    mRxSize = 0U;
    mRwSize = 0U;
    mRxHandle = 0U;
    mRwHandle = 0U;
    mUsedProcessCodeMem = false;
    mMappingMode = "unloaded";
    mSymTabCopy.clear();
    mStrTabCopy.clear();
    mLayout = SwitchElfLayout{};
}

void* SwitchElfModule::FindSymbol(std::string_view symbolName) const noexcept {
    if (mBase == 0U || mSymTabCopy.empty() || mStrTabCopy.empty()) {
        return nullptr;
    }
    const uintptr_t addr = LookupExportFromTables(
        mSymTabCopy, mLayout.SymEnt, mStrTabCopy, mLayout.TotalMemorySize, mBase, symbolName);
    return reinterpret_cast<void*>(addr);
}
#endif

} // namespace Sm3dlNativeGame
