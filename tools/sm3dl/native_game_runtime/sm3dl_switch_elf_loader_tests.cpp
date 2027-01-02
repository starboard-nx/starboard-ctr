// Host tests for sm3dl_switch_elf_loader.{h,cpp}: AArch64 ELF64 ET_DYN
// validation, materialization, relocation math, symbol lookup, and error paths.
#include "sm3dl_boot_fast_cache.h"
#include "sm3dl_session_log_rotation.h"
#include "sm3dl_switch_elf_loader.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace Sm3dlNativeGame;

int gChecks = 0;

void Require(bool condition, const std::string& message) {
    ++gChecks;
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void WriteU16(std::vector<uint8_t>& buf, size_t off, uint16_t v) {
    std::memcpy(buf.data() + off, &v, sizeof(v));
}
void WriteU32(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
    std::memcpy(buf.data() + off, &v, sizeof(v));
}
void WriteU64(std::vector<uint8_t>& buf, size_t off, uint64_t v) {
    std::memcpy(buf.data() + off, &v, sizeof(v));
}
void WriteI64(std::vector<uint8_t>& buf, size_t off, int64_t v) {
    std::memcpy(buf.data() + off, &v, sizeof(v));
}
uint64_t ReadU64(std::span<const uint8_t> buf, size_t off) {
    uint64_t v = 0U;
    std::memcpy(&v, buf.data() + off, sizeof(v));
    return v;
}

// Builds a minimal valid 2-page AArch64 ET_DYN ELF64:
//   Page 0 [0x0000..0x1000) R E : header, phdrs, dynsym, dynstr, rela.dyn, rela.plt, .eh_frame
//   Page 1 [0x1000..0x2000) R W : .dynamic, .got, .data (+ 0x200 bytes .bss -> memsz 0x1200)
//   File tail [0x1400..]        : shstrtab + 3 section headers (null, .dynsym, .eh_frame, .shstrtab)
std::vector<uint8_t> BuildSyntheticAArch64Elf(bool overlappingPages = false,
                                              bool wxSegment = false,
                                              uint32_t badRelocType = 0U,
                                              bool withTls = false,
                                              uint64_t tlsFileSz = 8U,
                                              uint64_t tlsMemSz = 240U,
                                              uint64_t tlsAlign = 32U) {
    std::vector<uint8_t> elf(0x1800, 0U);

    // ELF64 header
    elf[0] = 0x7FU; elf[1] = 'E'; elf[2] = 'L'; elf[3] = 'F';
    elf[4] = 2U;  // ELFCLASS64
    elf[5] = 1U;  // ELFDATA2LSB
    elf[6] = 1U;  // EV_CURRENT
    WriteU16(elf, 16, 3U);     // ET_DYN
    WriteU16(elf, 18, 183U);   // EM_AARCH64
    WriteU32(elf, 20, 1U);     // EV_CURRENT
    WriteU64(elf, 32, 64U);    // e_phoff
    WriteU64(elf, 40, 0x1500); // e_shoff
    WriteU16(elf, 52, 64U);    // e_ehsize
    WriteU16(elf, 54, 56U);    // e_phentsize
    WriteU16(elf, 56, withTls ? 4U : 3U); // 2 PT_LOAD + 1 PT_DYNAMIC [+ 1 PT_TLS]
    WriteU16(elf, 58, 64U);    // e_shentsize
    WriteU16(elf, 60, 4U);     // e_shnum
    WriteU16(elf, 62, 3U);     // e_shstrndx

    // Program header 0: PT_LOAD RX [0x0000..0x0E00)
    const size_t ph0 = 64U;
    WriteU32(elf, ph0 + 0, 1U);                      // PT_LOAD
    WriteU32(elf, ph0 + 4, wxSegment ? 7U : 5U);     // PF_R|PF_X (or W+X)
    WriteU64(elf, ph0 + 8, 0U);                      // p_offset
    WriteU64(elf, ph0 + 16, 0U);                     // p_vaddr
    WriteU64(elf, ph0 + 24, 0U);                     // p_paddr
    WriteU64(elf, ph0 + 32, 0x0E00U);                // p_filesz
    WriteU64(elf, ph0 + 40, 0x0E00U);                // p_memsz
    WriteU64(elf, ph0 + 48, 0x1000U);                // p_align

    // Program header 1: PT_LOAD RW [0x1000..0x1400) (+ 0x400 BSS)
    const uint64_t rwVaddr = overlappingPages ? 0x0E00U : 0x1000U;
    const size_t ph1 = ph0 + 56U;
    WriteU32(elf, ph1 + 0, 1U);                      // PT_LOAD
    WriteU32(elf, ph1 + 4, 6U);                      // PF_R|PF_W
    WriteU64(elf, ph1 + 8, 0x1000U);                 // p_offset
    WriteU64(elf, ph1 + 16, rwVaddr);                // p_vaddr
    WriteU64(elf, ph1 + 24, rwVaddr);                // p_paddr
    WriteU64(elf, ph1 + 32, 0x0400U);                // p_filesz
    WriteU64(elf, ph1 + 40, 0x0800U);                // p_memsz
    WriteU64(elf, ph1 + 48, 0x1000U);                // p_align

    // Program header 2: PT_DYNAMIC at 0x1000
    const size_t ph2 = ph1 + 56U;
    WriteU32(elf, ph2 + 0, 2U);                      // PT_DYNAMIC
    WriteU32(elf, ph2 + 4, 6U);
    WriteU64(elf, ph2 + 8, 0x1000U);
    WriteU64(elf, ph2 + 16, rwVaddr);
    WriteU64(elf, ph2 + 24, rwVaddr);
    WriteU64(elf, ph2 + 32, 16U * 14U);
    WriteU64(elf, ph2 + 40, 16U * 14U);
    WriteU64(elf, ph2 + 48, 8U);

    if (withTls) {
        const size_t ph3 = ph2 + 56U;
        WriteU32(elf, ph3 + 0, 7U);                  // PT_TLS
        WriteU32(elf, ph3 + 4, 4U);                  // PF_R
        WriteU64(elf, ph3 + 8, 0x1300U);             // p_offset
        WriteU64(elf, ph3 + 16, 0x1300U);            // p_vaddr
        WriteU64(elf, ph3 + 24, 0x1300U);            // p_paddr
        WriteU64(elf, ph3 + 32, tlsFileSz);          // p_filesz
        WriteU64(elf, ph3 + 40, tlsMemSz);           // p_memsz
        WriteU64(elf, ph3 + 48, tlsAlign);           // p_align
    }

    // .dynstr at 0x200
    const char dynstr[] = "\0sm3dl_title_whole_aot_query\0memcpy\0weak_opt\0";
    std::memcpy(elf.data() + 0x200, dynstr, sizeof(dynstr));
    const uint32_t offQuery = 1U;
    const uint32_t offMemcpy = 29U;
    const uint32_t offWeak = 36U;

    // .dynsym at 0x300 (4 entries: null, query [defined @ 0x600], memcpy [undef global], weak_opt [undef weak])
    const size_t symBase = 0x300U;
    // sym 1: sm3dl_title_whole_aot_query (STB_GLOBAL=1, STT_FUNC=2, shndx=1, st_value=0x600)
    WriteU32(elf, symBase + 24 * 1 + 0, offQuery);
    elf[symBase + 24 * 1 + 4] = (1U << 4U) | 2U;
    WriteU16(elf, symBase + 24 * 1 + 6, 1U);
    WriteU64(elf, symBase + 24 * 1 + 8, 0x600U);
    // sym 2: memcpy (STB_GLOBAL=1, shndx=0 UNDEF)
    WriteU32(elf, symBase + 24 * 2 + 0, offMemcpy);
    elf[symBase + 24 * 2 + 4] = (1U << 4U) | 2U;
    WriteU16(elf, symBase + 24 * 2 + 6, 0U);
    // sym 3: weak_opt (STB_WEAK=2, shndx=0 UNDEF)
    WriteU32(elf, symBase + 24 * 3 + 0, offWeak);
    elf[symBase + 24 * 3 + 4] = (2U << 4U) | 2U;
    WriteU16(elf, symBase + 24 * 3 + 6, 0U);

    // .rela.dyn at 0x400 (3 entries -> targets in RW at 0x1200, 0x1208, 0x1210)
    const size_t relaBase = 0x400U;
    // [0] R_AARCH64_RELATIVE (1027): *0x1200 = bias + 0x600
    WriteU64(elf, relaBase + 24 * 0 + 0, rwVaddr + 0x200U);
    WriteU64(elf, relaBase + 24 * 0 + 8, badRelocType != 0U ? badRelocType : 1027ULL);
    WriteI64(elf, relaBase + 24 * 0 + 16, 0x600);
    // [1] R_AARCH64_ABS64 (257) sym 1 + 0x10: *0x1208 = (bias + 0x600) + 0x10
    WriteU64(elf, relaBase + 24 * 1 + 0, rwVaddr + 0x208U);
    WriteU64(elf, relaBase + 24 * 1 + 8, (1ULL << 32U) | 257ULL);
    WriteI64(elf, relaBase + 24 * 1 + 16, 0x10);
    // [2] R_AARCH64_GLOB_DAT (1025) sym 3 (weak undef -> 0): *0x1210 = 0
    WriteU64(elf, relaBase + 24 * 2 + 0, rwVaddr + 0x210U);
    WriteU64(elf, relaBase + 24 * 2 + 8, (3ULL << 32U) | 1025ULL);
    WriteI64(elf, relaBase + 24 * 2 + 16, 0);

    // .rela.plt at 0x480 (1 entry -> target in RW at 0x1218)
    const size_t pltBase = 0x480U;
    // [0] R_AARCH64_JUMP_SLOT (1026) sym 2 (memcpy): *0x1218 = host memcpy
    WriteU64(elf, pltBase + 0, rwVaddr + 0x218U);
    WriteU64(elf, pltBase + 8, (2ULL << 32U) | 1026ULL);
    WriteI64(elf, pltBase + 16, 0);

    // .eh_frame at 0x700 (16 bytes zero-terminated)
    WriteU32(elf, 0x700, 8U);

    // .dynamic at 0x1000
    const std::array<std::pair<int64_t, uint64_t>, 12> dyns{{
        {5, 0x200U},         // DT_STRTAB
        {10, sizeof(dynstr)},// DT_STRSZ
        {6, 0x300U},         // DT_SYMTAB
        {11, 24U},           // DT_SYMENT
        {7, 0x400U},         // DT_RELA
        {8, 24U * 3U},       // DT_RELASZ
        {9, 24U},            // DT_RELAENT
        {23, 0x480U},        // DT_JMPREL
        {2, 24U},            // DT_PLTRELSZ
        {20, 7U},            // DT_PLTREL = DT_RELA
        {25, rwVaddr + 0x280U}, // DT_INIT_ARRAY
        {0, 0U},             // DT_NULL
    }};
    for (size_t i = 0U; i < dyns.size(); ++i) {
        WriteI64(elf, 0x1000U + i * 16U + 0U, dyns[i].first);
        WriteU64(elf, 0x1000U + i * 16U + 8U, dyns[i].second);
    }

    // .shstrtab at 0x1400
    const char shstr[] = "\0.dynsym\0.eh_frame\0.shstrtab\0";
    std::memcpy(elf.data() + 0x1400U, shstr, sizeof(shstr));

    // Section headers at 0x1500
    const size_t shBase = 0x1500U;
    // [1] .dynsym
    WriteU32(elf, shBase + 64 * 1 + 0, 1U);      // sh_name
    WriteU32(elf, shBase + 64 * 1 + 4, 11U);     // SHT_DYNSYM
    WriteU64(elf, shBase + 64 * 1 + 16, 0x300U); // sh_addr
    WriteU64(elf, shBase + 64 * 1 + 24, 0x300U); // sh_offset
    WriteU64(elf, shBase + 64 * 1 + 32, 24U * 4U); // sh_size
    WriteU64(elf, shBase + 64 * 1 + 56, 24U);    // sh_entsize
    // [2] .eh_frame
    WriteU32(elf, shBase + 64 * 2 + 0, 9U);      // sh_name
    WriteU32(elf, shBase + 64 * 2 + 4, 1U);      // SHT_PROGBITS
    WriteU64(elf, shBase + 64 * 2 + 16, 0x700U);
    WriteU64(elf, shBase + 64 * 2 + 24, 0x700U);
    WriteU64(elf, shBase + 64 * 2 + 32, 16U);
    // [3] .shstrtab
    WriteU32(elf, shBase + 64 * 3 + 0, 19U);
    WriteU32(elf, shBase + 64 * 3 + 4, 3U);      // SHT_STRTAB
    WriteU64(elf, shBase + 64 * 3 + 24, 0x1400U);
    WriteU64(elf, shBase + 64 * 3 + 32, sizeof(shstr));

    return elf;
}

} // namespace

int main(int argc, char** argv) {
    try {
        // 1. Valid synthetic AArch64 ET_DYN ELF: parse, materialize, relocate, export lookup.
        const auto elf = BuildSyntheticAArch64Elf();
        SwitchElfLayout layout{};
        std::string error;
        Require(ParseAArch64SharedElf(elf, layout, &error), "parse valid ELF: " + error);
        Require(layout.Segments.size() == 2U, "expected 2 PT_LOAD segments");
        Require(layout.TotalMemorySize == 0x2000U, "expected 2-page total size");
        Require(layout.SplitRxRwValid && layout.RxSpan == 0x1000U, "expected clean RX/RW split at 0x1000");
        Require(layout.SymCount == 4U, "expected 4 dynamic symbols");
        Require(layout.EhFrameVaddr == 0x700U && layout.EhFrameSize == 16U, "expected .eh_frame discovery");

        std::vector<uint8_t> image(static_cast<size_t>(layout.TotalMemorySize), 0xAAU);
        Require(MaterializeAArch64ElfImage(elf, layout, image, &error), "materialize: " + error);
        // Verify BSS zero-fill
        Require(image[0x1500U] == 0U && image[0x17FFU] == 0U, "BSS must be zeroed");

        constexpr uintptr_t kBias = 0x7100000000ULL;
        constexpr uintptr_t kMockMemcpy = 0x7200001234ULL;
        const std::array<SwitchElfImport, 1> imports{{{"memcpy", kMockMemcpy}}};
        Require(ApplyAArch64ElfRelocations(layout, image, kBias, imports, &error),
                "apply relocations: " + error);

        Require(ReadU64(image, 0x1200U) == kBias + 0x600U, "R_AARCH64_RELATIVE mismatch");
        Require(ReadU64(image, 0x1208U) == kBias + 0x610U, "R_AARCH64_ABS64 mismatch");
        Require(ReadU64(image, 0x1210U) == 0U, "weak undefined R_AARCH64_GLOB_DAT should resolve to 0");
        Require(ReadU64(image, 0x1218U) == kMockMemcpy, "R_AARCH64_JUMP_SLOT mismatch");

        const uintptr_t queryAddr = LookupAArch64ElfExport(layout, image, kBias, "sm3dl_title_whole_aot_query");
        Require(queryAddr == kBias + 0x600U, "export lookup failed");
        Require(LookupAArch64ElfExport(layout, image, kBias, "memcpy") == 0U,
                "undefined symbol must not resolve as export");
        Require(LookupAArch64ElfExport(layout, image, kBias, "missing") == 0U,
                "absent symbol must return 0");

        // 2. Missing required import fails cleanly with symbol name.
        std::vector<uint8_t> image2(static_cast<size_t>(layout.TotalMemorySize), 0U);
        Require(MaterializeAArch64ElfImage(elf, layout, image2, &error), "materialize 2");
        Require(!ApplyAArch64ElfRelocations(layout, image2, kBias, {}, &error),
                "missing import must fail");
        Require(error.find("memcpy") != std::string::npos, "error should name missing symbol: " + error);

        // 3. Reject overlapping pages, W+X segment, unsupported reloc, truncated/bad magic.
        SwitchElfLayout badLayout{};
        Require(!ParseAArch64SharedElf(BuildSyntheticAArch64Elf(true, false, 0U), badLayout, &error),
                "overlapping 4 KiB page segments must be rejected");
        Require(!ParseAArch64SharedElf(BuildSyntheticAArch64Elf(false, true, 0U), badLayout, &error),
                "W+X PT_LOAD segment must be rejected");
        const auto badRelElf = BuildSyntheticAArch64Elf(false, false, 999U);
        Require(ParseAArch64SharedElf(badRelElf, badLayout, &error), "parse badRelElf");
        std::vector<uint8_t> image3(static_cast<size_t>(badLayout.TotalMemorySize), 0U);
        Require(MaterializeAArch64ElfImage(badRelElf, badLayout, image3, &error), "materialize badRelElf");
        Require(!ApplyAArch64ElfRelocations(badLayout, image3, kBias, imports, &error),
                "unsupported relocation type must fail");

        std::vector<uint8_t> truncated(32, 0U);
        Require(!ParseAArch64SharedElf(truncated, badLayout, &error), "truncated header rejected");
        auto badMagic = elf;
        badMagic[0] = 0U;
        Require(!ParseAArch64SharedElf(badMagic, badLayout, &error), "bad magic rejected");
        auto wrongArch = elf;
        WriteU16(wrongArch, 18, 62U); // EM_X86_64
        Require(!ParseAArch64SharedElf(wrongArch, badLayout, &error), "non-AArch64 rejected");

        // 4. PT_TLS parsing, Variant I offset alignment, and invalid PT_TLS rejection.
        Require(!layout.HasTls, "baseline ELF should not report HasTls");
        SwitchElfLayout tlsLayout{};
        Require(ParseAArch64SharedElf(
                    BuildSyntheticAArch64Elf(false, false, 0U, true, 8U, 240U, 8U),
                    tlsLayout, &error),
                "parse ELF with align-8 PT_TLS: " + error);
        Require(tlsLayout.HasTls && tlsLayout.TlsFileSize == 8U && tlsLayout.TlsMemSize == 240U,
                "PT_TLS sizes mismatch");
        Require(tlsLayout.TlsDataOffset() == 16U, "align-8 Variant I TLS offset must be 16");
        Require(ParseAArch64SharedElf(
                    BuildSyntheticAArch64Elf(false, false, 0U, true, 8U, 240U, 32U),
                    tlsLayout, &error),
                "parse ELF with align-32 PT_TLS: " + error);
        Require(tlsLayout.TlsDataOffset() == 32U, "align-32 Variant I TLS offset must be 32");
        Require(!ParseAArch64SharedElf(
                    BuildSyntheticAArch64Elf(false, false, 0U, true, 300U, 240U, 8U),
                    badLayout, &error),
                "PT_TLS with filesz > memsz must be rejected");
        Require(!ParseAArch64SharedElf(
                    BuildSyntheticAArch64Elf(false, false, 0U, true, 0U, 240U, 24U),
                    badLayout, &error),
                "PT_TLS with non-power-of-two alignment must be rejected");

        // 5. Streaming ELF parser and materializer match span path byte-for-byte.
        auto makeStream = [](const std::vector<uint8_t>& bytes) {
            return std::istringstream(
                std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()),
                std::ios::binary);
        };
        {
            const auto tlsElf = BuildSyntheticAArch64Elf(false, false, 0U, true, 8U, 240U, 32U);
            SwitchElfLayout spanLayout{};
            SwitchElfLayout streamLayout{};
            Require(ParseAArch64SharedElf(tlsElf, spanLayout, &error), "span parse TLS ELF: " + error);
            auto stream = makeStream(tlsElf);
            Require(ParseAArch64SharedElfStream(stream, tlsElf.size(), streamLayout, &error),
                    "stream parse TLS ELF: " + error);
            Require(streamLayout.TotalMemorySize == spanLayout.TotalMemorySize &&
                        streamLayout.RxSpan == spanLayout.RxSpan &&
                        streamLayout.SplitRxRwValid == spanLayout.SplitRxRwValid &&
                        streamLayout.Segments.size() == spanLayout.Segments.size() &&
                        streamLayout.RelaVaddr == spanLayout.RelaVaddr &&
                        streamLayout.RelaSize == spanLayout.RelaSize &&
                        streamLayout.JmpRelVaddr == spanLayout.JmpRelVaddr &&
                        streamLayout.SymTabVaddr == spanLayout.SymTabVaddr &&
                        streamLayout.SymCount == spanLayout.SymCount &&
                        streamLayout.StrTabVaddr == spanLayout.StrTabVaddr &&
                        streamLayout.EhFrameVaddr == spanLayout.EhFrameVaddr &&
                        streamLayout.EhFrameSize == spanLayout.EhFrameSize &&
                        streamLayout.HasTls == spanLayout.HasTls &&
                        streamLayout.TlsFileOffset == spanLayout.TlsFileOffset &&
                        streamLayout.TlsFileSize == spanLayout.TlsFileSize &&
                        streamLayout.TlsMemSize == spanLayout.TlsMemSize &&
                        streamLayout.TlsAlign == spanLayout.TlsAlign,
                    "stream layout must match span layout identically");

            std::vector<uint8_t> spanImg(static_cast<size_t>(spanLayout.TotalMemorySize), 0xCC);
            std::vector<uint8_t> streamImg(static_cast<size_t>(streamLayout.TotalMemorySize), 0xDD);
            Require(MaterializeAArch64ElfImage(tlsElf, spanLayout, spanImg, &error),
                    "span materialize: " + error);
            Require(MaterializeAArch64ElfFromStream(stream, tlsElf.size(), streamLayout, streamImg, &error),
                    "stream materialize: " + error);
            Require(spanImg == streamImg, "stream materialized image must match span byte-for-byte");
            // Verify every inter-segment gap, BSS byte, and trailing page pad is zeroed cleanly.
            for (size_t off = 0x0E00U; off < 0x1000U; ++off) {
                Require(streamImg[off] == 0U && spanImg[off] == 0U, "inter-segment gap must be zero");
            }
            for (size_t off = 0x1400U; off < 0x2000U; ++off) {
                Require(streamImg[off] == 0U && spanImg[off] == 0U, "BSS and trailing page pad must be zero");
            }

            // Bulk header parsing must avoid per-entry seeks/reads over storage.
            struct CountingBuf final : public std::streambuf {
                const std::vector<uint8_t>& Data;
                size_t Pos = 0U;
                size_t SeekCount = 0U;
                size_t ReadCount = 0U;
                explicit CountingBuf(const std::vector<uint8_t>& d) : Data(d) {}
                pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode) override {
                    ++SeekCount;
                    off_type base = dir == std::ios_base::beg ? 0
                                    : dir == std::ios_base::cur ? static_cast<off_type>(Pos)
                                                                : static_cast<off_type>(Data.size());
                    const off_type next = base + off;
                    if (next < 0 || static_cast<size_t>(next) > Data.size()) {
                        return pos_type(off_type(-1));
                    }
                    Pos = static_cast<size_t>(next);
                    return pos_type(next);
                }
                pos_type seekpos(pos_type sp, std::ios_base::openmode m) override {
                    return seekoff(off_type(sp), std::ios_base::beg, m);
                }
                std::streamsize xsgetn(char* s, std::streamsize n) override {
                    ++ReadCount;
                    const size_t avail = Data.size() - Pos;
                    const size_t take = std::min(avail, static_cast<size_t>(n));
                    if (take != 0U) {
                        std::memcpy(s, Data.data() + Pos, take);
                        Pos += take;
                    }
                    return static_cast<std::streamsize>(take);
                }
            };
            CountingBuf countBuf(tlsElf);
            std::istream countStream(&countBuf);
            SwitchElfLayout countedLayout{};
            Require(ParseAArch64SharedElfStream(countStream, tlsElf.size(), countedLayout, &error),
                    "counted bulk stream parse: " + error);
            Require(countBuf.ReadCount <= 6U && countBuf.SeekCount <= 6U,
                    "bulk table parsing should use <= 6 stream reads/seeks (got reads=" +
                        std::to_string(countBuf.ReadCount) + " seeks=" +
                        std::to_string(countBuf.SeekCount) + ")");

            // Truncated stream (actual stream shorter than declared fileSize) fails cleanly.
            std::vector<uint8_t> shortBytes(tlsElf.begin(), tlsElf.begin() + 0x1100);
            auto truncStream = makeStream(shortBytes);
            Require(!MaterializeAArch64ElfFromStream(truncStream, tlsElf.size(), streamLayout, streamImg, &error),
                    "truncated stream materialize must fail");

            // Oversized fileSize rejected cleanly.
            auto okStream = makeStream(tlsElf);
            Require(!ParseAArch64SharedElfStream(okStream, 512ULL * 1024ULL * 1024ULL, badLayout, &error),
                    "oversized ELF stream must be rejected");
            Require(!MaterializeAArch64ElfFromStream(okStream, 512ULL * 1024ULL * 1024ULL, streamLayout, streamImg, &error),
                    "oversized ELF stream materialize must be rejected");

            // Bad magic & overlapping pages rejected identically via stream.
            auto badMagicStream = makeStream(badMagic);
            Require(!ParseAArch64SharedElfStream(badMagicStream, badMagic.size(), badLayout, &error),
                    "stream bad magic rejected");
            const auto overlapElf = BuildSyntheticAArch64Elf(true, false, 0U);
            auto overlapStream = makeStream(overlapElf);
            Require(!ParseAArch64SharedElfStream(overlapStream, overlapElf.size(), badLayout, &error),
                    "stream overlapping pages rejected");
        }

        // 6. Optional end-to-end validation of a real pure-Rust ET_DYN Switch title plugin.
        if (argc >= 2 && argv[1] != nullptr && argv[1][0] != '\0') {
            std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
            Require(static_cast<bool>(f), std::string("open plugin failed: ") + argv[1]);
            const auto fsz = static_cast<uint64_t>(f.tellg());
            SwitchElfLayout pLayout{};
            Require(ParseAArch64SharedElfStream(f, fsz, pLayout, &error),
                    "parse real Rust plugin failed: " + error);
            Require(pLayout.SplitRxRwValid && pLayout.RxSpan > 0U, "real plugin RX/RW split invalid");
            Require(!pLayout.HasTls, "real Rust plugin must have zero PT_TLS");
            Require(pLayout.EhFrameVaddr != 0U && pLayout.EhFrameSize >= 8U, "real plugin missing .eh_frame");
            std::vector<uint8_t> pImg(static_cast<size_t>(pLayout.TotalMemorySize), 0U);
            Require(MaterializeAArch64ElfFromStream(f, fsz, pLayout, pImg, &error),
                    "materialize real plugin failed: " + error);
            uint32_t ehTerm = 1U;
            std::memcpy(&ehTerm, pImg.data() + pLayout.EhFrameVaddr + pLayout.EhFrameSize - 4U, 4U);
            Require(ehTerm == 0U, "real plugin .eh_frame missing 4-byte zero terminator");
            const std::array<SwitchElfImport, 19> mockHostImports{{
                {"sm3dl_afast_find_entry", 0x7200001000ULL},
                {"sm3dl_asm_read8", 0x7200001010ULL},
                {"sm3dl_asm_read16", 0x7200001020ULL},
                {"sm3dl_asm_read32", 0x7200001030ULL},
                {"sm3dl_asm_read64", 0x7200001040ULL},
                {"sm3dl_asm_write8", 0x7200001050ULL},
                {"sm3dl_asm_write16", 0x7200001060ULL},
                {"sm3dl_asm_write32", 0x7200001070ULL},
                {"sm3dl_asm_write64", 0x7200001080ULL},
                {"sm3dl_asm_ldm", 0x7200001090ULL},
                {"sm3dl_asm_stm", 0x72000010A0ULL},
                {"sm3dl_asm_shift_reg", 0x72000010B0ULL},
                {"sm3dl_asm_block_limit", 0x72000010C0ULL},
                {"sm3dl_asm_memory_fault", 0x72000010D0ULL},
                {"sm3dl_asm_svc", 0x72000010E0ULL},
                {"sm3dl_asm_call_external", 0x72000010F0ULL},
                {"sm3dl_asm_run_block_hook", 0x7200001100ULL},
                {"sm3dl_asm_exec_vfp", 0x7200001110ULL},
                {"sm3dl_asm_exec_misc", 0x7200001120ULL},
            }};
            Require(ApplyAArch64ElfRelocations(pLayout, pImg, kBias, mockHostImports, &error),
                    "relocate real Rust plugin failed: " + error);
            const uintptr_t rustQuery =
                LookupAArch64ElfExport(pLayout, pImg, kBias, "sm3dl_title_rust_aot_query");
            Require(rustQuery >= kBias && rustQuery < kBias + pLayout.RxSpan,
                    "sm3dl_title_rust_aot_query export lookup failed on real plugin");
        }

        // 7. Load-time AArch64 fast-ABI prologue patch verifier & emitter.
        {
            std::vector<uint8_t> synth(0x4000U, 0U);
            constexpr uintptr_t kSynthBias = 0x7100000000ULL;
            constexpr uint64_t kQueryOff = 0x0100U;
            constexpr uint64_t kDescOff = 0x2080U; // page delta = +2 pages from 0x0000, addImm = 0x80
            constexpr uint64_t kDispOff = 0x2200U;
            constexpr uint64_t kPageOff = 0x2300U;
            constexpr uint64_t kFnGoodOff = 0x0400U;
            constexpr uint64_t kFnBadOff = 0x0500U;

            // sm3dl_title_rust_aot_query: adrp x0, #0x2000; add x0, x0, #0x80; ret
            WriteU32(synth, kQueryOff + 0U, 0x90000000U | (2U << 29U)); // immlo=2 -> +2 pages = 0x2000
            WriteU32(synth, kQueryOff + 4U, 0x91000000U | (0x80U << 10U)); // add x0, x0, #0x80
            WriteU32(synth, kQueryOff + 8U, 0xD65F03C0U); // ret

            // Sm3dlRustAotPluginV1 at kDescOff (160 bytes).
            WriteU32(synth, kDescOff + 0U, 1U);   // AbiVersion
            WriteU32(synth, kDescOff + 4U, 160U); // StructSize
            WriteU32(synth, kDescOff + 20U, 12U); // DispatchPageShift
            WriteU32(synth, kDescOff + 24U, 0x100U); // DispatchBasePage
            WriteU32(synth, kDescOff + 28U, 0x100U); // DispatchLastPage
            WriteU64(synth, kDescOff + 56U, kSynthBias + kDispOff);
            WriteU64(synth, kDescOff + 64U, kSynthBias + kPageOff);
            WriteU64(synth, kDescOff + 72U, 2U);  // DispatchPageOffsetCount

            // Page offsets [0, 2]
            WriteU32(synth, kPageOff + 0U, 0U);
            WriteU32(synth, kPageOff + 4U, 2U);

            // Dispatch entries: 0x00100100 -> kFnGoodOff, 0x00100200 -> kFnBadOff
            WriteU32(synth, kDispOff + 0U, 0x00100100U);
            WriteU32(synth, kDispOff + 4U, 0x00100100U);
            WriteU32(synth, kDispOff + 8U, static_cast<uint32_t>(kFnGoodOff));
            WriteU32(synth, kDispOff + 12U, 0x00100200U);
            WriteU32(synth, kDispOff + 16U, 0x00100200U);
            WriteU32(synth, kDispOff + 20U, static_cast<uint32_t>(kFnBadOff));

            // Valid fast-ABI prologue at kFnGoodOff.
            WriteU32(synth, kFnGoodOff + 0U, 0xA9BD63F7U);  // stp x23, x24, [sp, #-48]!
            WriteU32(synth, kFnGoodOff + 4U, 0xA9016BF9U);  // stp x25, x26, [sp, #16]
            WriteU32(synth, kFnGoodOff + 8U, 0xA90273FBU);  // stp x27, x28, [sp, #32]
            WriteU32(synth, kFnGoodOff + 12U, 0x29406AA6U); // ldp w6, w26, [x21]
            WriteU32(synth, kFnGoodOff + 16U, 0x370008E0U); // tbnz w0, #0, #284
            WriteU32(synth, kFnGoodOff + 20U, 0xF85E02C3U); // ldur x3, [x22, #-32]
            WriteU32(synth, kFnGoodOff + 24U, 0x34000BE4U); // cbz w4, #380
            WriteU32(synth, kFnGoodOff + 28U, 0x51000484U); // sub w4, w4, #1
            WriteU32(synth, kFnGoodOff + 32U, 0xB94036A9U); // ldr w9, [x21, #52]

            // Unexpected prologue at kFnBadOff must NOT be patched.
            WriteU32(synth, kFnBadOff + 0U, 0xD503201FU); // nop

            constexpr uintptr_t kFakeTarget = 0x7212345678ULL;
            const std::array<SwitchElfAotProloguePatch, 2> patches{{
                {0x00100100U, kFakeTarget, "good"},
                {0x00100200U, kFakeTarget, "bad"},
            }};
            const size_t applied =
                ApplySwitchElfAotProloguePatches(synth, kSynthBias, kQueryOff, patches);
            Require(applied == 1U, "expected exactly 1 validated prologue patch");
            // Prologue + tbnz untouched; patch lands at +20..+35.
            const auto readU32 = [&](size_t off) {
                uint32_t v = 0U;
                std::memcpy(&v, synth.data() + off, sizeof(v));
                return v;
            };
            const auto readU64 = [&](size_t off) {
                uint64_t v = 0U;
                std::memcpy(&v, synth.data() + off, sizeof(v));
                return v;
            };
            Require(readU32(kFnGoodOff + 0U) == 0xA9BD63F7U &&
                        readU32(kFnGoodOff + 16U) == 0x370008E0U,
                    "prologue and tbnz w0, #0 must stay untouched for mid-function resume");
            Require(readU32(kFnGoodOff + 20U) == 0x58000050U &&
                        readU32(kFnGoodOff + 24U) == 0xD61F0200U &&
                        readU64(kFnGoodOff + 28U) == kFakeTarget,
                    "16-byte AArch64 trampoline mismatch at tbnz+4");
            Require(readU32(kFnBadOff + 0U) == 0xD503201FU,
                    "unrecognized prologue must remain untouched");

            // Entry-patching (PatchAtEntry=true) for lightweight leaf prologues
            // without a 48-byte stp x23..x28 frame.
            WriteU32(synth, kFnBadOff + 0U, 0x29401EA6U); // ldp w6, w7, [x21]
            WriteU32(synth, kFnBadOff + 4U, 0x37000E80U); // tbnz w0, #0, #464
            WriteU32(synth, kFnBadOff + 8U, 0x71000884U);
            WriteU32(synth, kFnBadOff + 12U, 0x54001323U);
            constexpr uintptr_t kEntryTarget = 0x72ABCDEF00ULL;
            const std::array<SwitchElfAotProloguePatch, 1> entryPatches{{
                {0x00100200U, kEntryTarget, "leaf_entry", true},
            }};
            const size_t appliedEntry =
                ApplySwitchElfAotProloguePatches(synth, kSynthBias, kQueryOff, entryPatches);
            Require(appliedEntry == 1U, "expected 1 validated PatchAtEntry patch");
            Require(readU32(kFnBadOff + 0U) == 0x58000050U &&
                        readU32(kFnBadOff + 4U) == 0xD61F0200U &&
                        readU64(kFnBadOff + 8U) == kEntryTarget,
                    "16-byte AArch64 entry trampoline mismatch at fnOff+0");

            // Entry-patching (PatchAtEntry=true) for single-block fast-ABI
            // functions that have no `tbnz w0, #0` resume branch, validated by
            // `ldur x3, [x22, #-32]; cbz w4, ...; sub w4, w4, #1`.
            WriteU32(synth, kFnBadOff + 0U, 0xA9BE7BFDU);  // stp x29, x30, [sp, #-32]!
            WriteU32(synth, kFnBadOff + 4U, 0x910003FDU);  // mov x29, sp
            WriteU32(synth, kFnBadOff + 8U, 0xB94002A6U);  // ldr w6, [x21]
            WriteU32(synth, kFnBadOff + 12U, 0xF85E02C3U); // ldur x3, [x22, #-32]
            WriteU32(synth, kFnBadOff + 16U, 0x340008A4U); // cbz w4, ...
            WriteU32(synth, kFnBadOff + 20U, 0x51000484U); // sub w4, w4, #1
            constexpr uintptr_t kSingleBlockTarget = 0x72FEDCBA00ULL;
            const std::array<SwitchElfAotProloguePatch, 1> singleBlockPatches{{
                {0x00100200U, kSingleBlockTarget, "single_block_entry", true},
            }};
            const size_t appliedSingle =
                ApplySwitchElfAotProloguePatches(synth, kSynthBias, kQueryOff, singleBlockPatches);
            Require(appliedSingle == 1U, "expected 1 validated single-block PatchAtEntry patch");
            Require(readU32(kFnBadOff + 0U) == 0x58000050U &&
                        readU32(kFnBadOff + 4U) == 0xD61F0200U &&
                        readU64(kFnBadOff + 8U) == kSingleBlockTarget,
                    "16-byte AArch64 single-block entry trampoline mismatch");

            // Entry-patching (PatchAtEntry=true) on a multi-block function that
            // owns mid-function dispatch sub-entries (e.g., shared tail blocks)
            // must preserve `w0 & 1` resume by relocating the original prologue
            // after `tbnz w0, #0, #20` and branching to the resume dispatcher.
            {
                constexpr uint64_t kFnMultiOff = 0x0600U;
                constexpr uint64_t kFnShortOff = 0x0800U;
                // Expand dispatch table from 2 entries to 6 entries:
                // 0x100100 (good), 0x100200 (bad),
                // 0x100300 (multi owner) + 0x100350 (multi sub-entry),
                // 0x100400 (short owner) + 0x100410 (short sub-entry).
                WriteU32(synth, kPageOff + 4U, 6U);
                WriteU32(synth, kDispOff + 24U, 0x00100300U);
                WriteU32(synth, kDispOff + 28U, 0x00100300U);
                WriteU32(synth, kDispOff + 32U, static_cast<uint32_t>(kFnMultiOff));
                WriteU32(synth, kDispOff + 36U, 0x00100350U);
                WriteU32(synth, kDispOff + 40U, 0x00100300U);
                WriteU32(synth, kDispOff + 44U, static_cast<uint32_t>(kFnMultiOff));
                WriteU32(synth, kDispOff + 48U, 0x00100400U);
                WriteU32(synth, kDispOff + 52U, 0x00100400U);
                WriteU32(synth, kDispOff + 56U, static_cast<uint32_t>(kFnShortOff));
                WriteU32(synth, kDispOff + 60U, 0x00100410U);
                WriteU32(synth, kDispOff + 64U, 0x00100400U);
                WriteU32(synth, kDispOff + 68U, static_cast<uint32_t>(kFnShortOff));

                // Multi-block function with long block 0 (tbnz at word 2 -> +30 words -> +128B)
                // and a valid resume jump table whose target (+40B) clears the 32-byte stub.
                WriteU32(synth, kFnMultiOff + 0U, 0xF81F0FF8U);  // str x24, [sp, #-16]!
                WriteU32(synth, kFnMultiOff + 4U, 0x29401EA8U);  // ldp w8, w7, [x21]
                WriteU32(synth, kFnMultiOff + 8U, 0x370003C0U);  // tbnz w0, #0, +30 words (+120B -> +128B)
                WriteU32(synth, kFnMultiOff + 12U, 0xF85E02C3U); // ldur x3, [x22, #-32]
                WriteU32(synth, kFnMultiOff + 16U, 0x34000504U); // cbz w4, +40 words
                WriteU32(synth, kFnMultiOff + 20U, 0x51000484U); // sub w4, w4, #1
                WriteU32(synth, kFnMultiOff + 24U, 0x2A1F03E6U); // mov w6, wzr
                WriteU32(synth, kFnMultiOff + 28U, 0x53027D0AU); // lsr w10, w8, #2
                WriteU32(synth, kFnMultiOff + 32U, 0x6B070145U); // subs w5, w10, w7
                // Resume dispatcher at +128B: adr x12, +16B (table at +144B);
                // mov w10, wzr; movz w11, #1; cmp w10, w11
                WriteU32(synth, kFnMultiOff + 128U, 0x1000008CU); // adr x12, #16
                WriteU32(synth, kFnMultiOff + 132U, 0x2A1F03EAU); // mov w10, wzr
                WriteU32(synth, kFnMultiOff + 136U, 0x5280002BU); // movz w11, #1
                WriteU32(synth, kFnMultiOff + 140U, 0x6B0B015FU); // cmp w10, w11
                // Table at +144B: {delta=0x50, rel = +40 - 144 = -104} (clears 32-byte stub!)
                WriteU32(synth, kFnMultiOff + 144U, 0x50U);
                WriteU32(synth, kFnMultiOff + 148U, static_cast<uint32_t>(-104));

                // Short block 0 function (unconditional branch at word 6 < needWords=8).
                WriteU32(synth, kFnShortOff + 0U, 0xF81F0FF8U);  // str x24, [sp, #-16]!
                WriteU32(synth, kFnShortOff + 4U, 0x29401EA8U);  // ldp w8, w7, [x21]
                WriteU32(synth, kFnShortOff + 8U, 0x370003C0U);  // tbnz w0, #0, +30 words
                WriteU32(synth, kFnShortOff + 12U, 0x34000504U); // cbz w4, +40 words
                WriteU32(synth, kFnShortOff + 16U, 0x51000484U); // sub w4, w4, #1
                WriteU32(synth, kFnShortOff + 20U, 0x11000511U); // add w17, w8, #1
                WriteU32(synth, kFnShortOff + 24U, 0x14000004U); // b +4 words (end of block 0)
                WriteU32(synth, kFnShortOff + 28U, 0x340004C4U); // block 1: cbz w4, ...

                constexpr uintptr_t kMultiTarget = 0x7211223344ULL;
                const std::array<SwitchElfAotProloguePatch, 2> subEntryPatches{{
                    {0x00100300U, kMultiTarget, "multi_safe", true},
                    {0x00100400U, kMultiTarget, "short_skip", true},
                }};
                const size_t appliedSub =
                    ApplySwitchElfAotProloguePatches(synth, kSynthBias, kQueryOff, subEntryPatches);
                Require(appliedSub == 1U, "expected safe multi-block patch applied and short block skipped");
                // Verify relocated prologue + branch to resume word 32 (disp = 32 - 7 = +25).
                Require(readU32(kFnMultiOff + 0U) == 0x370000A0U &&
                            readU32(kFnMultiOff + 4U) == 0x58000050U &&
                            readU32(kFnMultiOff + 8U) == 0xD61F0200U &&
                            readU64(kFnMultiOff + 12U) == kMultiTarget &&
                            readU32(kFnMultiOff + 20U) == 0xF81F0FF8U &&
                            readU32(kFnMultiOff + 24U) == 0x29401EA8U &&
                            readU32(kFnMultiOff + 28U) == (0x14000000U | 25U),
                        "mid-function-safe entry stub mismatch");
                // Short block 0 function must remain completely untouched.
                Require(readU32(kFnShortOff + 0U) == 0xF81F0FF8U &&
                            readU32(kFnShortOff + 28U) == 0x340004C4U,
                        "short block 0 multi-entry function must remain untouched");

                // Multi-block function whose resume jump table (`adr x12` + `movz w11`)
                // has an entry landing inside [0..needWords*4) (e.g., nop-prefixed
                // function resumed at +4) must be skipped to prevent infinite loops.
                constexpr uint64_t kFnJumpTblOff = 0x0A00U;
                WriteU32(synth, kPageOff + 4U, 8U);
                WriteU32(synth, kDispOff + 72U, 0x00100500U);
                WriteU32(synth, kDispOff + 76U, 0x00100500U);
                WriteU32(synth, kDispOff + 80U, static_cast<uint32_t>(kFnJumpTblOff));
                WriteU32(synth, kDispOff + 84U, 0x00100504U);
                WriteU32(synth, kDispOff + 88U, 0x00100500U);
                WriteU32(synth, kDispOff + 92U, static_cast<uint32_t>(kFnJumpTblOff));
                WriteU32(synth, kFnJumpTblOff + 0U, 0xF81F0FF8U);  // str x24, [sp, #-16]!
                WriteU32(synth, kFnJumpTblOff + 4U, 0x29401EA8U);  // ldp w8, w7, [x21]
                WriteU32(synth, kFnJumpTblOff + 8U, 0x37000280U);  // tbnz w0, #0, +20 words (+80B -> +88B)
                WriteU32(synth, kFnJumpTblOff + 12U, 0x34000504U); // cbz w4, ...
                WriteU32(synth, kFnJumpTblOff + 16U, 0x51000484U); // sub w4, w4, #1
                WriteU32(synth, kFnJumpTblOff + 20U, 0x2A1F03E6U); // mov w6, wzr (resumed target +20B < 32B!)
                WriteU32(synth, kFnJumpTblOff + 24U, 0x53027D0AU); // lsr w10, w8, #2
                WriteU32(synth, kFnJumpTblOff + 28U, 0x6B070145U); // subs w5, w10, w7
                // Resume dispatcher at +88B: adr x12, +16B (table at +104B);
                // mov w10, wzr; movz w11, #1; cmp w10, w11
                WriteU32(synth, kFnJumpTblOff + 88U, 0x1000008CU); // adr x12, #16
                WriteU32(synth, kFnJumpTblOff + 92U, 0x2A1F03EAU); // mov w10, wzr
                WriteU32(synth, kFnJumpTblOff + 96U, 0x5280002BU); // movz w11, #1
                WriteU32(synth, kFnJumpTblOff + 100U, 0x6B0B015FU); // cmp w10, w11
                // Table at +104B: {delta=4, rel = +20 - 104 = -84}
                WriteU32(synth, kFnJumpTblOff + 104U, 4U);
                WriteU32(synth, kFnJumpTblOff + 108U, static_cast<uint32_t>(-84));
                const std::array<SwitchElfAotProloguePatch, 1> jtPatches{{
                    {0x00100500U, kMultiTarget, "jt_collision", true},
                }};
                Require(ApplySwitchElfAotProloguePatches(synth, kSynthBias, kQueryOff, jtPatches) == 0U &&
                            readU32(kFnJumpTblOff + 0U) == 0xF81F0FF8U,
                        "multi-entry function with jump-table target inside stub must be skipped");

                // Unrecognized resume dispatcher (movk w11 instead of cmp w10, w11) must fail CLOSED.
                WriteU32(synth, kFnJumpTblOff + 100U, 0x72A0002BU); // movk w11, #1, lsl #16
                WriteU32(synth, kFnJumpTblOff + 108U, static_cast<uint32_t>(-40)); // clean target if parsed
                Require(ApplySwitchElfAotProloguePatches(synth, kSynthBias, kQueryOff, jtPatches) == 0U &&
                            readU32(kFnJumpTblOff + 0U) == 0xF81F0FF8U,
                        "multi-entry function with movk w11 resume count must fail closed");
                // Restore cmp w10, w11 and verify prologue writing w0 is rejected (stub reorders tbnz w0).
                WriteU32(synth, kFnJumpTblOff + 100U, 0x6B0B015FU); // cmp w10, w11
                WriteU32(synth, kFnJumpTblOff + 4U, 0x52800020U);   // movz w0, #1 (clobbers w0!)
                Require(ApplySwitchElfAotProloguePatches(synth, kSynthBias, kQueryOff, jtPatches) == 0U &&
                            readU32(kFnJumpTblOff + 0U) == 0xF81F0FF8U,
                        "multi-entry prologue writing w0 must be rejected");
                // Restore clean prologue and verify another dispatch ExecuteOffset inside stub is rejected.
                WriteU32(synth, kFnJumpTblOff + 4U, 0x29401EA8U);
                WriteU32(synth, kDispOff + 92U, static_cast<uint32_t>(kFnJumpTblOff + 16U));
                Require(ApplySwitchElfAotProloguePatches(synth, kSynthBias, kQueryOff, jtPatches) == 0U &&
                            readU32(kFnJumpTblOff + 0U) == 0xF81F0FF8U,
                        "dispatch entry pointing inside multi-entry stub must be rejected");
                // Restore 2-entry dispatch table for subsequent imm32 tests.
                WriteU32(synth, kPageOff + 4U, 2U);

                // Mid-function sub-entry jump-table patch (KclCollisionInitPc + 0x8C):
                // owner function at kFnSubOwnerOff has 48-byte stp x23..x28 prologue,
                // tbnz w0, #0 -> resume dispatcher with {delta=0x8C, rel} pointing to
                // target block starting with cbz w4; sub w4, w4, #1.
                constexpr uint64_t kFnSubOwnerOff = 0x0C00U;
                constexpr uint64_t kSubBlockOff = kFnSubOwnerOff + 0x40U;
                constexpr uint64_t kSubResumeOff = kFnSubOwnerOff + 0x80U;
                constexpr uint64_t kSubTblOff = kFnSubOwnerOff + 0x90U;
                WriteU32(synth, kPageOff + 4U, 4U);
                WriteU32(synth, kDispOff + 24U, 0x00100600U);
                WriteU32(synth, kDispOff + 28U, 0x00100600U);
                WriteU32(synth, kDispOff + 32U, static_cast<uint32_t>(kFnSubOwnerOff));
                WriteU32(synth, kDispOff + 36U, 0x0010068CU);
                WriteU32(synth, kDispOff + 40U, 0x00100600U);
                WriteU32(synth, kDispOff + 44U, static_cast<uint32_t>(kFnSubOwnerOff));
                // Owner prologue + tbnz to +0x80 (+28 words from +16B -> +128B)
                WriteU32(synth, kFnSubOwnerOff + 0U, 0xA9BD63F7U);  // stp x23, x24, [sp, #-48]!
                WriteU32(synth, kFnSubOwnerOff + 4U, 0xA9016BF9U);  // stp x25, x26, [sp, #16]
                WriteU32(synth, kFnSubOwnerOff + 8U, 0xA90273FBU);  // stp x27, x28, [sp, #32]
                WriteU32(synth, kFnSubOwnerOff + 12U, 0x29406AA6U); // ldp w6, w26, [x21]
                WriteU32(synth, kFnSubOwnerOff + 16U, 0x37000380U); // tbnz w0, #0, +28 words (+112B -> +0x80)
                WriteU32(synth, kFnSubOwnerOff + 20U, 0xF85E02C3U); // ldur x3, [x22, #-32]
                WriteU32(synth, kFnSubOwnerOff + 24U, 0x34000BE4U); // cbz w4, ...
                WriteU32(synth, kFnSubOwnerOff + 28U, 0x51000484U); // sub w4, w4, #1
                WriteU32(synth, kFnSubOwnerOff + 32U, 0xB94036A9U); // ldr w9, [x21, #52]
                // Target block at +0x40: cbz w4; sub w4; body words
                WriteU32(synth, kSubBlockOff + 0U, 0x340008A4U);    // cbz w4, ...
                WriteU32(synth, kSubBlockOff + 4U, 0x51000484U);    // sub w4, w4, #1
                WriteU32(synth, kSubBlockOff + 8U, 0xB94002A6U);    // ldr w6, [x21]
                WriteU32(synth, kSubBlockOff + 12U, 0x710000DFU);   // cmp w6, #0
                // Resume dispatcher at +0x80: adr x12, #16 (+0x90); mov w10, wzr; movz w11, #1; cmp w10, w11
                WriteU32(synth, kSubResumeOff + 0U, 0x1000008CU);
                WriteU32(synth, kSubResumeOff + 4U, 0x2A1F03EAU);
                WriteU32(synth, kSubResumeOff + 8U, 0x5280002BU);
                WriteU32(synth, kSubResumeOff + 12U, 0x6B0B015FU);
                // Jump table at +0x90: {delta=0x8C, rel = +0x40 - +0x90 = -0x50}
                WriteU32(synth, kSubTblOff + 0U, 0x8CU);
                WriteU32(synth, kSubTblOff + 4U, static_cast<uint32_t>(-0x50));
                constexpr uintptr_t kOwnerTarget = 0x7222334455ULL;
                constexpr uintptr_t kResumeTarget = 0x7266778899ULL;
                const std::array<SwitchElfAotProloguePatch, 2> kclPairPatches{{
                    {0x00100600U, kOwnerTarget, "kcl_init", false},
                    {0x0010068CU, kResumeTarget, "kcl_init_resume", false},
                }};
                Require(ApplySwitchElfAotProloguePatches(synth, kSynthBias, kQueryOff, kclPairPatches) == 2U,
                        "both owner entry and mid-function sub-entry resume patch must apply");
                Require(readU32(kFnSubOwnerOff + 20U) == 0x58000050U &&
                            readU32(kFnSubOwnerOff + 24U) == 0xD61F0200U &&
                            readU64(kFnSubOwnerOff + 28U) == kOwnerTarget &&
                            readU32(kSubBlockOff + 0U) == 0x58000050U &&
                            readU32(kSubBlockOff + 4U) == 0xD61F0200U &&
                            readU64(kSubBlockOff + 8U) == kResumeTarget,
                        "mid-function sub-entry trampoline mismatch at jump-table target");
                // Restore 2-entry dispatch table for subsequent imm32 tests.
                WriteU32(synth, kPageOff + 4U, 2U);
            }

            // Load-time AOT immediate-constant patching (ApplySwitchElfAotImm32Patches):
            // patches both fastpath and slowpath `movz wRd, #0x01A6, lsl #16` inside
            // function 0x00100100 while leaving the same instruction in neighbouring
            // function 0x00100200 untouched.
            WriteU32(synth, kFnGoodOff + 40U, 0x52A034D9U); // movz w25, #0x1a6, lsl #16
            WriteU32(synth, kFnGoodOff + 44U, 0x52A034CCU); // movz w12, #0x1a6, lsl #16
            WriteU32(synth, kFnBadOff + 24U, 0x52A034D9U);  // movz w25, #0x1a6, lsl #16 in next fn

            // Reject when match count exceeds MaxMatches (leaves image untouched).
            size_t sitesPatched = 99U;
            const std::array<SwitchElfAotImm32Patch, 1> tooStrict{{
                {0x00100100U, 0x01A60000U, 0x02E60000U, 1U},
            }};
            Require(ApplySwitchElfAotImm32Patches(synth, kSynthBias, kQueryOff, tooStrict, &sitesPatched) == 0U &&
                        sitesPatched == 0U &&
                        readU32(kFnGoodOff + 40U) == 0x52A034D9U &&
                        readU32(kFnGoodOff + 44U) == 0x52A034CCU,
                    "imm32 patch exceeding MaxMatches must leave image untouched");

            // Reject non-high-16 immediates (low 16 bits != 0).
            const std::array<SwitchElfAotImm32Patch, 1> badLowBits{{
                {0x00100100U, 0x01A60004U, 0x02E60000U, 4U},
            }};
            Require(ApplySwitchElfAotImm32Patches(synth, kSynthBias, kQueryOff, badLowBits, &sitesPatched) == 0U &&
                        sitesPatched == 0U,
                    "imm32 patch with nonzero low 16 bits must be rejected");

            // Apply valid patch to 0x00100100 only.
            const std::array<SwitchElfAotImm32Patch, 1> validImm{{
                {0x00100100U, 0x01A60000U, 0x02E60000U, 4U},
            }};
            Require(ApplySwitchElfAotImm32Patches(synth, kSynthBias, kQueryOff, validImm, &sitesPatched) == 1U &&
                        sitesPatched == 2U,
                    "expected 1 imm32 patch spec applied across 2 sites");
            Require(readU32(kFnGoodOff + 40U) == 0x52A05CD9U,
                    "expected movz w25, #0x2e6, lsl #16 at site 1");
            Require(readU32(kFnGoodOff + 44U) == 0x52A05CCCU,
                    "expected movz w12, #0x2e6, lsl #16 at site 2 (Rd preserved)");
            Require(readU32(kFnBadOff + 24U) == 0x52A034D9U,
                    "neighbouring function movz must remain untouched");

            // Cross-shift patch: movz w25, #0x8000 (lsl #0) -> movz w25, #0x1, lsl #16 (0x10000).
            WriteU32(synth, kFnGoodOff + 48U, 0x52900019U); // movz w25, #0x8000
            const std::array<SwitchElfAotImm32Patch, 1> shiftCrossImm{{
                {0x00100100U, 0x00008000U, 0x00010000U, 2U},
            }};
            Require(ApplySwitchElfAotImm32Patches(synth, kSynthBias, kQueryOff, shiftCrossImm, &sitesPatched) == 1U &&
                        sitesPatched == 1U,
                    "expected 1 cross-shift imm32 patch spec applied at 1 site");
            Require(readU32(kFnGoodOff + 48U) == 0x52A00039U,
                    "expected movz w25, #1, lsl #16 (0x10000) preserving w25");

            // Fused single-pass dispatch-bounds verification across multiple
            // PatchAtEntry owners (adjacent safe owner + overlapping stub
            // target owner) paired with multi-function imm32 patching.
            {
                constexpr uint64_t kFnFusedA = 0x0600U;
                constexpr uint64_t kFnFusedB = 0x0800U;
                constexpr uint64_t kFnFusedImm = 0x0A00U;
                constexpr uint64_t kFnFusedNext = 0x0A80U;
                // 7 dispatch entries sorted by guest PC:
                //   0x100100 (good), 0x100200 (bad),
                //   0x100300 (fusedA owner) + 0x100340 (fusedA sub),
                //   0x100400 (fusedB owner) + 0x100410 (fusedB sub with incoming execOff inside stub),
                //   0x100500 (fusedImm owner), 0x100600 (fusedNext boundary).
                WriteU32(synth, kPageOff + 4U, 8U);
                WriteU32(synth, kDispOff + 24U, 0x00100300U);
                WriteU32(synth, kDispOff + 28U, 0x00100300U);
                WriteU32(synth, kDispOff + 32U, static_cast<uint32_t>(kFnFusedA));
                WriteU32(synth, kDispOff + 36U, 0x00100340U);
                WriteU32(synth, kDispOff + 40U, 0x00100300U);
                WriteU32(synth, kDispOff + 44U, static_cast<uint32_t>(kFnFusedA));
                WriteU32(synth, kDispOff + 48U, 0x00100400U);
                WriteU32(synth, kDispOff + 52U, 0x00100400U);
                WriteU32(synth, kDispOff + 56U, static_cast<uint32_t>(kFnFusedB));
                WriteU32(synth, kDispOff + 60U, 0x00100410U);
                WriteU32(synth, kDispOff + 64U, 0x00100400U);
                WriteU32(synth, kDispOff + 68U, static_cast<uint32_t>(kFnFusedB + 16U)); // overlaps 32B stub!
                WriteU32(synth, kDispOff + 72U, 0x00100500U);
                WriteU32(synth, kDispOff + 76U, 0x00100500U);
                WriteU32(synth, kDispOff + 80U, static_cast<uint32_t>(kFnFusedImm));
                WriteU32(synth, kDispOff + 84U, 0x00100600U);
                WriteU32(synth, kDispOff + 88U, 0x00100600U);
                WriteU32(synth, kDispOff + 92U, static_cast<uint32_t>(kFnFusedNext));

                // Safe multi-entry owner at kFnFusedA (32B stub, resume target at +40B).
                WriteU32(synth, kFnFusedA + 0U, 0xF81F0FF8U);
                WriteU32(synth, kFnFusedA + 4U, 0x29401EA8U);
                WriteU32(synth, kFnFusedA + 8U, 0x370003C0U); // tbnz w0, #0, +30 words (+128B)
                WriteU32(synth, kFnFusedA + 12U, 0xF85E02C3U);
                WriteU32(synth, kFnFusedA + 16U, 0x34000504U);
                WriteU32(synth, kFnFusedA + 20U, 0x51000484U);
                WriteU32(synth, kFnFusedA + 24U, 0x2A1F03E6U);
                WriteU32(synth, kFnFusedA + 28U, 0x53027D0AU);
                WriteU32(synth, kFnFusedA + 128U, 0x1000008CU);
                WriteU32(synth, kFnFusedA + 132U, 0x2A1F03EAU);
                WriteU32(synth, kFnFusedA + 136U, 0x5280002BU);
                WriteU32(synth, kFnFusedA + 140U, 0x6B0B015FU);
                WriteU32(synth, kFnFusedA + 144U, 0x40U);
                WriteU32(synth, kFnFusedA + 148U, static_cast<uint32_t>(-104));

                // Overlapping-stub multi-entry owner at kFnFusedB (must be skipped via bounds.NextAfter).
                WriteU32(synth, kFnFusedB + 0U, 0xF81F0FF8U);
                WriteU32(synth, kFnFusedB + 4U, 0x29401EA8U);
                WriteU32(synth, kFnFusedB + 8U, 0x370003C0U);
                WriteU32(synth, kFnFusedB + 12U, 0xF85E02C3U);
                WriteU32(synth, kFnFusedB + 16U, 0x34000504U);
                WriteU32(synth, kFnFusedB + 20U, 0x51000484U);
                WriteU32(synth, kFnFusedB + 24U, 0x2A1F03E6U);
                WriteU32(synth, kFnFusedB + 28U, 0x53027D0AU);
                WriteU32(synth, kFnFusedB + 128U, 0x1000008CU);
                WriteU32(synth, kFnFusedB + 132U, 0x2A1F03EAU);
                WriteU32(synth, kFnFusedB + 136U, 0x5280002BU);
                WriteU32(synth, kFnFusedB + 140U, 0x6B0B015FU);
                WriteU32(synth, kFnFusedB + 144U, 0x10U);
                WriteU32(synth, kFnFusedB + 148U, static_cast<uint32_t>(-104));

                // Adjacent imm32 target functions kFnFusedImm and kFnFusedNext.
                WriteU32(synth, kFnFusedImm + 8U, 0x52A044C9U);   // movz w9, #0x226, lsl #16
                WriteU32(synth, kFnFusedNext + 8U, 0x52A044C9U);  // identical instruction in next fn

                constexpr uintptr_t kFusedTarget = 0x7255667788ULL;
                const std::array<SwitchElfAotProloguePatch, 2> fusedPrologues{{
                    {0x00100300U, kFusedTarget, "fused_safe", true},
                    {0x00100400U, kFusedTarget, "fused_overlap_skip", true},
                }};
                Require(ApplySwitchElfAotProloguePatches(synth, kSynthBias, kQueryOff, fusedPrologues) == 1U,
                        "fused scan applies safe multi-entry owner and skips overlapping stub target");
                Require(readU32(kFnFusedA + 0U) == 0x370000A0U &&
                            readU64(kFnFusedA + 12U) == kFusedTarget,
                        "fused safe multi-entry owner stub written cleanly");
                Require(readU32(kFnFusedB + 0U) == 0xF81F0FF8U,
                        "fused overlapping-stub multi-entry owner left untouched");

                const std::array<SwitchElfAotImm32Patch, 1> fusedImm{{
                    {0x00100500U, 0x02260000U, 0x03370000U, 2U},
                }};
                size_t fusedSites = 0U;
                Require(ApplySwitchElfAotImm32Patches(synth, kSynthBias, kQueryOff, fusedImm, &fusedSites) == 1U &&
                            fusedSites == 1U,
                        "fused imm32 patch bounded cleanly by adjacent function offset");
                Require(readU32(kFnFusedImm + 8U) == 0x52A066E9U &&
                            readU32(kFnFusedNext + 8U) == 0x52A044C9U,
                        "fused imm32 patch rewrote target function without touching adjacent function");
                WriteU32(synth, kPageOff + 4U, 2U);
            }

            // One-shot post-read callback registration, invocation, and cancellation.
            {
                SetSwitchElfPostReadCallback({});
                Require(!InvokeSwitchElfPostReadCallbackOnce(),
                        "empty post-read callback returns false");
                int calls = 0;
                SetSwitchElfPostReadCallback([&]() { ++calls; });
                Require(InvokeSwitchElfPostReadCallbackOnce() && calls == 1,
                        "post-read callback invokes once and returns true");
                Require(!InvokeSwitchElfPostReadCallbackOnce() && calls == 1,
                        "second InvokeSwitchElfPostReadCallbackOnce is a no-op returning false");
                SetSwitchElfPostReadCallback([&]() { ++calls; });
                SetSwitchElfPostReadCallback({});
                Require(!InvokeSwitchElfPostReadCallbackOnce() && calls == 1,
                        "SetSwitchElfPostReadCallback({}) cancels callback before firing");
            }
        }

        // 8. Cold-boot prologue patch cache, code.bin single-read handoff, and
        //    single-scan session log rotation.
        {
            const std::filesystem::path tmpDir =
                std::filesystem::temp_directory_path() / "starboard_boot_fast_cache_test";
            std::error_code ec;
            std::filesystem::remove_all(tmpDir, ec);
            std::filesystem::create_directories(tmpDir, ec);

            // Build a 256 KiB synthetic code.bin (> 3x 64 KiB sample windows).
            const std::filesystem::path codePath = tmpDir / "code.bin";
            std::vector<uint8_t> rawCode(256U * 1024U, 0U);
            for (size_t i = 0U; i < rawCode.size(); ++i) {
                rawCode[i] = static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
            }
            {
                std::ofstream out(codePath, std::ios::binary | std::ios::trunc);
                out.write(reinterpret_cast<const char*>(rawCode.data()),
                          static_cast<std::streamsize>(rawCode.size()));
            }
            uint64_t diskSize = 0U;
            uint64_t diskFp = 0U;
            Require(ComputeFastCodeBinFingerprint(codePath, diskSize, diskFp),
                    "ComputeFastCodeBinFingerprint failed");
            Require(diskSize == rawCode.size(), "fingerprint size mismatch");
            const uint64_t memFp =
                ComputeFastCodeBinFingerprintFromBytes(rawCode.data(), rawCode.size());
            Require(diskFp == memFp, "disk vs memory fingerprint mismatch");

            CtrYaz0Functions yaz0{};
            yaz0.DecompPc = 0x00123456U;
            yaz0.StreamDecompPc = 0x00123490U;
            CtrFastLibcFunctions libc{};
            libc.MemcpyPc = 0x00200010U;
            libc.StrlenPc = 0x00200080U;
            libc.Vec3AddPcs.Pcs[0] = 0x00300100U;
            libc.Vec3AddPcs.Count = 1U;

            const std::filesystem::path cachePath = tmpDir / "aot_patches.v1.cache";
            Require(SaveBootProloguePatchCache(cachePath, diskSize, diskFp, true, true, yaz0, libc),
                    "SaveBootProloguePatchCache failed");

            CtrYaz0Functions loadedYaz0{};
            CtrFastLibcFunctions loadedLibc{};
            Require(LoadBootProloguePatchCache(cachePath, diskSize, diskFp, true, true, loadedYaz0, loadedLibc),
                    "LoadBootProloguePatchCache hit failed");
            Require(loadedYaz0.DecompPc == yaz0.DecompPc &&
                        loadedYaz0.StreamDecompPc == yaz0.StreamDecompPc &&
                        loadedLibc.MemcpyPc == libc.MemcpyPc &&
                        loadedLibc.StrlenPc == libc.StrlenPc &&
                        loadedLibc.Vec3AddPcs.First() == 0x00300100U,
                    "cached patch payload mismatch");

            // Invalidate on wrong size, fingerprint, or toggle flags.
            Require(!LoadBootProloguePatchCache(cachePath, diskSize + 4U, diskFp, true, true, loadedYaz0, loadedLibc),
                    "size mismatch must invalidate cache");
            Require(!LoadBootProloguePatchCache(cachePath, diskSize, diskFp ^ 1ULL, true, true, loadedYaz0, loadedLibc),
                    "fingerprint mismatch must invalidate cache");
            Require(!LoadBootProloguePatchCache(cachePath, diskSize, diskFp, false, true, loadedYaz0, loadedLibc),
                    "yaz0 toggle mismatch must invalidate cache");

            // Corrupt 1 byte inside payload and verify checksum rejects it.
            {
                std::fstream f(cachePath, std::ios::binary | std::ios::in | std::ios::out);
                f.seekp(48);
                char b = 0;
                f.read(&b, 1);
                b = static_cast<char>(b ^ 0x5AU);
                f.seekp(48);
                f.write(&b, 1);
            }
            Require(!LoadBootProloguePatchCache(cachePath, diskSize, diskFp, true, true, loadedYaz0, loadedLibc),
                    "corrupted cache checksum must fail");

            // Preloaded code.bin sync + async handoff and path-mismatch rejection.
            SetPreloadedCodeBin(codePath, rawCode);
            std::vector<uint8_t> taken;
            Require(!TakePreloadedCodeBin(tmpDir / "other" / "code.bin", taken),
                    "mismatched path must not take preloaded code.bin");
            Require(TakePreloadedCodeBin(codePath, taken) && taken == rawCode,
                    "sync TakePreloadedCodeBin failed");
            Require(!TakePreloadedCodeBin(codePath, taken),
                    "second TakePreloadedCodeBin must return false");

            BeginAsyncPreloadCodeBin(codePath);
            Require(TakePreloadedCodeBin(codePath, taken) && taken == rawCode,
                    "async BeginAsyncPreloadCodeBin + TakePreloadedCodeBin failed");
            ClearPreloadedCodeBin();

            // Single-scan session log rotation (RotateSessionLogsAtStartup).
            const std::filesystem::path logsDir = tmpDir / "logs";
            std::filesystem::create_directories(logsDir, ec);
            {
                std::ofstream(logsDir / "stderr.log") << "run1";
                std::ofstream(tmpDir / "boot-status.txt") << "status=completed\n";
            }
            RotateSessionLogsAtStartup(logsDir, tmpDir / "boot-status.txt", "app.log", 3U);
            Require(!std::filesystem::exists(logsDir / "stderr.log"),
                    "stderr.log should be rotated to stderr.1.log");
            Require(std::filesystem::exists(logsDir / "stderr.1.log"),
                    "stderr.1.log should exist after rotation");
            Require(std::filesystem::exists(logsDir / "boot-status.1.txt"),
                    "boot-status.1.txt should exist after rotation");
            {
                std::ofstream(logsDir / "stderr.log") << "run2";
            }
            RotateSessionLogsAtStartup(logsDir, tmpDir / "boot-status.txt", "app.log", 3U);
            Require(std::filesystem::exists(logsDir / "stderr.1.log") &&
                        std::filesystem::exists(logsDir / "stderr.2.log"),
                    "second rotation should shift stderr.1.log -> stderr.2.log");
            std::filesystem::remove_all(tmpDir, ec);
        }

        // Per-segment Horizon svcUnmapProcessCodeMemory span planner (prevents 0xD401 on mixed Code/CodeData).
        {
            SwitchElfLayout unmapLayout{};
            unmapLayout.Segments.push_back(SwitchElfSegment{0U, 0U, 0U, 0U, 0x0000U, 0x4000U, SwitchElfLayout::kPfR | SwitchElfLayout::kPfX});
            unmapLayout.Segments.push_back(SwitchElfSegment{0U, 0U, 0U, 0U, 0x4000U, 0x6000U, SwitchElfLayout::kPfR});
            unmapLayout.Segments.push_back(SwitchElfSegment{0U, 0U, 0U, 0U, 0x8000U, 0xB000U, SwitchElfLayout::kPfR | SwitchElfLayout::kPfW});
            const auto spans = PlanSwitchElfUnmapSpans(unmapLayout, 0xC000U);
            Require(spans.size() == 5U, "expected 3 segments + 1 middle gap + 1 tail gap");
            Require(spans[0].Offset == 0x0000U && spans[0].Size == 0x4000U &&
                        spans[1].Offset == 0x4000U && spans[1].Size == 0x2000U &&
                        spans[2].Offset == 0x6000U && spans[2].Size == 0x2000U &&
                        spans[3].Offset == 0x8000U && spans[3].Size == 0x3000U &&
                        spans[4].Offset == 0xB000U && spans[4].Size == 0x1000U,
                    "unmap spans must partition [0, totalSize) without crossing segment boundaries");
            Require(PlanSwitchElfUnmapSpans(unmapLayout, 0U).empty(),
                    "zero totalSize produces empty unmap span list");
        }
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << '\n';
        return 1;
    }
    std::cout << "sm3dl_switch_elf_loader_tests: " << gChecks << " checks ok\n";
    return 0;
}
