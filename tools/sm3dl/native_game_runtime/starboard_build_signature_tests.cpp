#include "starboard_build_signature.h"
#include "starboard_config_defaults.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <unordered_map>

namespace {

using namespace StarboardCtr;

void Require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "starboard_build_signature_tests: FAIL: " << msg << '\n';
        std::exit(1);
    }
}

enum class DemoRegion : uint8_t {
    Unknown = 0U,
    RegionA = 1U,
    RegionB = 2U,
    RegionC = 3U,
};

struct DemoBuildWithSegmentMap {
    DemoRegion Region = DemoRegion::Unknown;
    CodeSegmentMap Segments{};
    std::array<SignatureWord, 10U> Words{};
    uint32_t HookSlot = 0U;
    uint32_t HookOrigPc = 0U;
};

struct DemoBuildWithFlatSegments {
    DemoRegion Region = DemoRegion::Unknown;
    std::array<std::array<uint32_t, 2>, 10U> Words{};
    uint32_t TextAddress = 0U;
    uint32_t TextSize = 0U;
    uint32_t RodataAddress = 0U;
    uint32_t RodataSize = 0U;
    uint32_t DataAddress = 0U;
    uint32_t DataSize = 0U;
};

inline constexpr CodeSegmentMap kDemoSegs{
    0x00100000U, 0x00300000U, // .text   [0x00100000 .. 0x00400000)
    0x00400000U, 0x00080000U, // .rodata [0x00400000 .. 0x00480000)
    0x00480000U, 0x00040000U, // .data   [0x00480000 .. 0x004C0000)
};

inline constexpr std::array<DemoBuildWithSegmentMap, 3U> kDemoBuilds{{
    {
        DemoRegion::RegionA,
        kDemoSegs,
        {{
            {0x00100010U, 0xE92D4010U},
            {0x00120000U, 0xE3A00001U},
            {0x00160000U, 0xE5901004U},
            {0x001A0000U, 0xEB001234U},
            {0x001E0000U, 0xE1A00002U},
            {0x00220000U, 0xE2800008U},
            {0x00260000U, 0xE8BD8010U},
            {0x00300000U, 0xE3500000U},
            {0x00401000U, 0x00123456U},
            {0x00420000U, 0x00234567U},
        }},
        0x00410020U,
        0x00240100U,
    },
    {
        DemoRegion::RegionB,
        kDemoSegs,
        {{
            {0x00100010U, 0xE92D4010U},
            {0x00120000U, 0xE3A00002U},
            {0x00160000U, 0xE5901008U},
            {0x001A0000U, 0xEB001238U},
            {0x001E0000U, 0xE1A00003U},
            {0x00220000U, 0xE280000CU},
            {0x00260000U, 0xE8BD8010U},
            {0x00300000U, 0xE3500001U},
            {0x00401000U, 0x00123456U},
            {0x00420000U, 0x00234567U},
        }},
        0x00410020U,
        0x00240108U,
    },
    {
        DemoRegion::RegionC,
        kDemoSegs,
        {{
            {0x00100020U, 0xE92D4FF0U},
            {0x00120040U, 0xE3A00003U},
            {0x00160040U, 0xE5901010U},
            {0x001A0040U, 0xEB002234U},
            {0x001E0040U, 0xE1A00004U},
            {0x00220040U, 0xE2800010U},
            {0x00260040U, 0xE8BD8FF0U},
            {0x00300040U, 0xE3500002U},
            {0x00401040U, 0x00345678U},
            {0x00420040U, 0x00456789U},
        }},
        0x00410040U,
        0x00240200U,
    },
}};

static_assert(ValidateBuildSignatureTable(kDemoBuilds, 6U, true),
              "kDemoBuilds must pass compile-time immutable signature invariants");

struct MockGuestMemory {
    std::unordered_map<uint32_t, uint32_t> Words;
    std::unordered_map<uint32_t, bool> GuestReadOnly;
    bool DropHostWrites = false;
    bool FailGuestWrites = false;
    uint32_t HostWriteCount = 0U;
    uint32_t GuestWriteCount = 0U;

    [[nodiscard]] bool IsMapped(uint32_t addr, size_t size) const noexcept {
        if ((addr & 3U) != 0U || size == 0U || (size & 3U) != 0U) {
            return false;
        }
        for (size_t off = 0U; off < size; off += 4U) {
            if (!Words.contains(addr + static_cast<uint32_t>(off))) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool Read32(uint32_t addr, uint32_t* out) const noexcept {
        if (out == nullptr || (addr & 3U) != 0U) {
            return false;
        }
        const auto it = Words.find(addr);
        if (it == Words.end()) {
            return false;
        }
        *out = it->second;
        return true;
    }

    [[nodiscard]] bool Write32(uint32_t addr, uint32_t value) noexcept {
        if (FailGuestWrites || (addr & 3U) != 0U || !Words.contains(addr)) {
            return false;
        }
        if (GuestReadOnly.contains(addr) && GuestReadOnly[addr]) {
            return false;
        }
        Words[addr] = value;
        ++GuestWriteCount;
        return true;
    }

    [[nodiscard]] bool WriteHostBytes(uint32_t addr, std::span<const uint8_t> bytes) noexcept {
        if ((addr & 3U) != 0U || bytes.size() != 4U || !Words.contains(addr)) {
            return false;
        }
        ++HostWriteCount;
        if (!DropHostWrites) {
            Words[addr] = ReadLe32(bytes.data());
        }
        return true;
    }
};

void PopulateBuildWords(MockGuestMemory& mem, const DemoBuildWithSegmentMap& build) {
    for (const SignatureWord& w : build.Words) {
        mem.Words[w.Address] = w.Value;
        mem.GuestReadOnly[w.Address] = true;
    }
    mem.Words[build.HookSlot] = build.HookOrigPc;
    mem.GuestReadOnly[build.HookSlot] = true;
}

void TestLeCodecsAndSegmentChecks() {
    uint8_t buf[4]{};
    WriteLe16(buf, 0xBEEFU);
    Require(buf[0] == 0xEFU && buf[1] == 0xBEU && ReadLe16(buf) == 0xBEEFU,
            "LE16 round-trip");
    WriteLe32(buf, 0x12345678U);
    Require(buf[0] == 0x78U && buf[1] == 0x56U && buf[2] == 0x34U && buf[3] == 0x12U &&
                ReadLe32(buf) == 0x12345678U,
            "LE32 round-trip");

    Require(kDemoSegs.HasValidSegments(), "valid segments accepted");
    Require(kDemoSegs.IsTextAddress(0x00100000U), "text start accepted");
    Require(kDemoSegs.IsTextAddress(0x003FFFFCU), "text last word accepted");
    Require(!kDemoSegs.IsTextAddress(0x00400000U), "text end exclusive");
    Require(!kDemoSegs.IsTextAddress(0x00100002U), "unaligned text rejected");
    Require(kDemoSegs.IsRodataAddress(0x00400000U), "rodata start accepted");
    Require(kDemoSegs.IsImmutableAddress(0x0047FFFCU), "rodata last word is immutable");
    Require(!kDemoSegs.IsImmutableAddress(0x00480000U), "mutable .data start rejected as immutable");
    Require(kDemoSegs.IsDataAddress(0x00480000U), ".data start accepted by IsDataAddress");
    Require(!kDemoSegs.IsDataAddress(0x004C0000U), ".data end exclusive");

    // Overlapping .data / .rodata segment map must be rejected.
    const CodeSegmentMap overlapping{
        0x00100000U, 0x00100000U,
        0x00200000U, 0x00020000U,
        0x00210000U, 0x00020000U,
    };
    Require(!overlapping.HasValidSegments(), "overlapping .rodata/.data rejected");

    // Mutable-segment signature word must fail AreSignatureWordsImmutable and ValidateBuildSignatureTable.
    auto badMutable = kDemoBuilds;
    badMutable[0].Words[9].Address = 0x00480010U; // inside .data
    Require(!AreSignatureWordsImmutable(badMutable[0].Words, badMutable[0].Segments),
            "mutable .data signature word rejected");
    Require(!ValidateBuildSignatureTable(badMutable, 1U),
            "table with mutable .data word rejected");

    // Non-ascending or duplicate addresses must be rejected when requireAscending = true.
    auto badOrder = kDemoBuilds;
    badOrder[0].Words[5].Address = badOrder[0].Words[4].Address;
    Require(!ValidateBuildSignatureTable(badOrder, 1U, true),
            "duplicate/non-ascending signature address rejected");

    // Trivial word values (0x00000000 or 0xFFFFFFFF) must be rejected.
    auto badZero = kDemoBuilds;
    badZero[0].Words[2].Value = 0U;
    Require(!ValidateBuildSignatureTable(badZero, 1U), "zero word value rejected");
    auto badOnes = kDemoBuilds;
    badOnes[0].Words[2].Value = 0xFFFFFFFFU;
    Require(!ValidateBuildSignatureTable(badOnes, 1U), "0xFFFFFFFF word value rejected");

    // Pairwise collision check (minDiffs enforcement).
    Require(ValidateBuildSignatureTable(kDemoBuilds, 6U), "kDemoBuilds has >= 6 pairwise diffs");
    Require(!ValidateBuildSignatureTable(kDemoBuilds, 7U), "RegionA vs RegionB differs on 6 words, not 7");

    // Flat-segment + std::array<uint32_t, 2> legacy build struct compatibility.
    std::array<DemoBuildWithFlatSegments, 2U> flatBuilds{{
        {DemoRegion::RegionA,
         {{{0x00100010U, 0x11111111U}, {0x00110000U, 0x11111112U}, {0x00120000U, 0x11111113U},
           {0x00130000U, 0x11111114U}, {0x00140000U, 0x11111115U}, {0x00150000U, 0x11111116U},
           {0x00160000U, 0x11111117U}, {0x00170000U, 0x11111118U}, {0x00400010U, 0x11111119U},
           {0x00400020U, 0x1111111AU}}},
         0x00100000U, 0x00300000U, 0x00400000U, 0x00080000U, 0x00480000U, 0x00040000U},
        {DemoRegion::RegionB,
         {{{0x00100010U, 0x22222221U}, {0x00110000U, 0x22222222U}, {0x00120000U, 0x22222223U},
           {0x00130000U, 0x22222224U}, {0x00140000U, 0x22222225U}, {0x00150000U, 0x22222226U},
           {0x00160000U, 0x22222227U}, {0x00170000U, 0x22222228U}, {0x00400010U, 0x22222229U},
           {0x00400020U, 0x2222222AU}}},
         0x00100000U, 0x00300000U, 0x00400000U, 0x00080000U, 0x00480000U, 0x00040000U},
    }};
    Require(ValidateBuildSignatureTable(flatBuilds, 10U),
            "flat segment + array<uint32_t, 2> table validates");
    flatBuilds[1].Words[9][0] = 0x00480004U; // mutable .data
    Require(!ValidateBuildSignatureTable(flatBuilds, 10U),
            "flat segment table rejects mutable .data word");
}

void TestThreeWayBuildProbeAndLatch() {
    MockGuestMemory mem;
    BuildSignatureLatch<DemoBuildWithSegmentMap> latch;

    // 1. Unmapped guest memory retries cleanly without latching Mismatch.
    bool settled = false;
    Require(!latch.Probe(mem, kDemoBuilds, 0U, &settled), "unmapped returns false");
    Require(!settled && !latch.Checked() && latch.ShouldUpdate() && latch.UnreadableChecks() == 1U,
            "unmapped does not latch checked");

    // 2. Zero-initialized pages still treat as Unreadable and retry.
    for (const auto& build : kDemoBuilds) {
        for (const auto& w : build.Words) {
            mem.Words[w.Address] = 0U;
        }
    }
    Require(!latch.Probe(mem, kDemoBuilds, 0U, &settled), "all-zero returns false");
    Require(!settled && !latch.Checked() && latch.UnreadableChecks() == 2U,
            "all-zero does not latch checked");

    // 3. Populate RegionC (which uses different addresses than RegionA/RegionB!)
    //    while RegionA's addresses remain unreadable: RegionC must still match!
    mem.Words.clear();
    PopulateBuildWords(mem, kDemoBuilds[2]);
    Require(latch.Probe(mem, kDemoBuilds, 0U, &settled), "RegionC matches even when RegionA unmapped");
    Require(settled && latch.Checked() && latch.Matched() && latch.Build() == &kDemoBuilds[2],
            "RegionC latched cleanly on exact transition");

    // Subsequent call stays matched and reports settledNow == false.
    Require(latch.Probe(mem, kDemoBuilds, 0U, &settled) && !settled,
            "subsequent probe is cached and does not re-settle");

    // 4. Reset (e.g. savestate restore) allows re-detecting another region cleanly.
    latch.Reset();
    mem.Words.clear();
    PopulateBuildWords(mem, kDemoBuilds[1]);
    // Also verify lambda word-reader callback overload.
    const auto readerFn = [&mem](uint32_t addr, uint32_t& out) noexcept {
        return mem.Read32(addr, &out);
    };
    Require(latch.Probe(readerFn, kDemoBuilds, 0U, &settled), "lambda reader matches RegionB");
    Require(settled && latch.Build() == &kDemoBuilds[1], "RegionB matched via lambda");

    // 5. Cross-region / unknown-build mismatch (1 word mutated) latches Mismatch
    //    and disables ShouldUpdate().
    latch.Reset();
    mem.Words.clear();
    for (const auto& build : kDemoBuilds) {
        for (const auto& w : build.Words) {
            mem.Words[w.Address] = 0xDEADBEEFU;
        }
    }
    Require(!latch.Probe(mem, kDemoBuilds, 0U, &settled), "unknown build returns false");
    Require(settled && latch.Checked() && !latch.Matched() && !latch.ShouldUpdate(),
            "unknown build latches Mismatch and stops updating");

    // 6. Bounded unreadable cap settles after exactly maxUnreadableChecks retries.
    latch.Reset();
    mem.Words.clear();
    for (uint32_t i = 0U; i < 2U; ++i) {
        Require(!latch.Probe(mem, kDemoBuilds, 3U, &settled) && !settled && !latch.Checked(),
                "retries while below unreadable cap");
    }
    Require(!latch.Probe(mem, kDemoBuilds, 3U, &settled), "fails on cap");
    Require(settled && latch.Checked() && !latch.Matched() && latch.UnreadableChecks() == 3U,
            "latches Mismatch exactly at maxUnreadableChecks");
}

void TestVtablePatcherAndScopedHelpers() {
    MockGuestMemory mem;
    PopulateBuildWords(mem, kDemoBuilds[0]);
    const VtableSlotSpec spec{kDemoBuilds[0].HookSlot, kDemoBuilds[0].HookOrigPc, 0xFFFF0110U};

    // Invalid spec never touches memory.
    bool patched = true;
    uint64_t writes = 0U;
    Require(PatchVtableSlot(mem, VtableSlotSpec{0U, 0x100U, 0x200U}, patched, &writes) ==
                VtableSlotState::Mismatch,
            "null slot address rejected");
    Require(!patched && writes == 0U && mem.HostWriteCount == 0U, "no writes on invalid spec");

    // Patching an unpatched slot in read-only .rodata uses WriteHostBytes and verifies readback.
    Require(ReadVtableSlotState(mem, spec) == VtableSlotState::Unpatched, "starts unpatched");
    Require(PatchVtableSlot(mem, spec, patched, &writes) == VtableSlotState::Patched,
            "patch succeeds");
    Require(patched && writes == 1U && mem.HostWriteCount == 1U &&
                mem.Words[spec.SlotAddr] == spec.HookPc,
            "slot updated via host write");

    // Second patch is idempotent (0 extra writes).
    Require(PatchVtableSlot(mem, spec, patched, &writes) == VtableSlotState::Patched,
            "second patch idempotent");
    Require(patched && writes == 1U && mem.HostWriteCount == 1U, "idempotent patch performs 0 writes");

    // Reverting restores OrigPc cleanly and is also idempotent.
    Require(RevertVtableSlot(mem, spec, patched, &writes) == VtableSlotState::Unpatched,
            "revert succeeds");
    Require(!patched && writes == 2U && mem.Words[spec.SlotAddr] == spec.OrigPc,
            "slot reverted to original PC");
    Require(RevertVtableSlot(mem, spec, patched, &writes) == VtableSlotState::Unpatched,
            "second revert idempotent");
    Require(!patched && writes == 2U, "idempotent revert performs 0 writes");

    // Unexpected word (another build / mod) is NEVER overwritten.
    mem.Words[spec.SlotAddr] = 0x00399999U;
    Require(PatchVtableSlot(mem, spec, patched, &writes) == VtableSlotState::Mismatch,
            "mismatched slot rejected");
    Require(!patched && writes == 2U && mem.Words[spec.SlotAddr] == 0x00399999U,
            "mismatched slot left untouched");

    // Silently dropped host write fails readback verification and never reports Patched.
    mem.Words[spec.SlotAddr] = spec.OrigPc;
    mem.DropHostWrites = true;
    Require(PatchVtableSlot(mem, spec, patched, &writes) == VtableSlotState::Unpatched,
            "dropped host write detected by readback verification");
    Require(!patched && writes == 2U, "dropped write does not set patchedFlag or increment writes");
    mem.DropHostWrites = false;

    // Compare-before-write restore.
    constexpr uint32_t kFieldAddr = 0x08001000U;
    mem.Words[kFieldAddr] = 0x3F800000U;
    uint32_t skipped = 0U;
    Require(RestoreGuestWordIfUnchanged(mem, kFieldAddr, 0x3F800000U, 0x3F000000U, &skipped),
            "matching word restored");
    Require(mem.Words[kFieldAddr] == 0x3F000000U && skipped == 0U, "original value written");
    Require(!RestoreGuestWordIfUnchanged(mem, kFieldAddr, 0x3F800000U, 0x11111111U, &skipped),
            "modified word not clobbered");
    Require(mem.Words[kFieldAddr] == 0x3F000000U && skipped == 1U, "skipped write counted");
    Require(!RestoreGuestWordIfUnchanged(mem, 0x08002000U, 0U, 0U, &skipped),
            "unmapped address skipped");
    Require(skipped == 2U, "unmapped skip counted");

    // ScopedTwoWordHookState savestate round-trip and validation.
    constexpr uint32_t kMagic = 0x54455354U; // "TEST"
    constexpr uint32_t kVersion = 1U;
    ScopedTwoWordHookState saved{};
    uint8_t blob[ScopedTwoWordHookState::kSerializedSize]{};
    Require(saved.Serialize(kMagic, kVersion, blob, sizeof(blob)) == 0U,
            "inactive state serializes 0 bytes");

    saved.Active = true;
    saved.TargetPtr = 0x08123400U;
    saved.OrigWord0 = 0x3F100000U;
    saved.OrigWord1 = 0x3F200000U;
    saved.PatchedWord0 = 0x3F900000U;
    saved.PatchedWord1 = 0x3FA00000U;
    saved.OrigLr = 0x00180044U;
    saved.EntrySp = 0x0FFFFE80U;
    Require(saved.Serialize(kMagic, kVersion, blob, 20U) == 0U, "short buffer rejected");
    Require(saved.Serialize(kMagic, kVersion, blob, sizeof(blob)) == sizeof(blob),
            "active state serializes 40 bytes");

    ScopedTwoWordHookState restored{};
    Require(!restored.Deserialize(kMagic + 1U, kVersion, blob, sizeof(blob)), "wrong magic rejected");
    Require(!restored.Deserialize(kMagic, kVersion + 1U, blob, sizeof(blob)), "wrong version rejected");
    Require(!restored.Deserialize(kMagic, kVersion, blob, 12U), "truncated blob rejected");
    Require(restored.Deserialize(kMagic, kVersion, blob, sizeof(blob)), "valid blob deserialized");
    Require(restored.Active && restored.TargetPtr == saved.TargetPtr &&
                restored.OrigWord0 == saved.OrigWord0 && restored.OrigWord1 == saved.OrigWord1 &&
                restored.PatchedWord0 == saved.PatchedWord0 &&
                restored.PatchedWord1 == saved.PatchedWord1 &&
                restored.OrigLr == saved.OrigLr && restored.EntrySp == saved.EntrySp,
            "all 7 fields match after round-trip");
}

std::string ReadWholeFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void TestConfigDefaultsSeeding() {
    Require(IsValidConfigFilename("post_tune"), "valid plain filename");
    Require(IsValidConfigFilename("gl_texture_budget_mb"), "valid underscore filename");
    Require(!IsValidConfigFilename(""), "empty filename rejected");
    Require(!IsValidConfigFilename("."), "dot rejected");
    Require(!IsValidConfigFilename(".."), "dotdot rejected");
    Require(!IsValidConfigFilename("../escape"), "parent traversal rejected");
    Require(!IsValidConfigFilename("sub/file"), "slash rejected");
    Require(!IsValidConfigFilename("sub\\file"), "backslash rejected");
    Require(!IsValidConfigFilename("sdmc:file"), "colon rejected");
    Require(!IsValidConfigFilename(std::string_view("a\0b", 3U)), "embedded NUL rejected");

    const std::filesystem::path tempRoot =
        std::filesystem::temp_directory_path() / "starboard_config_defaults_unit_test";
    std::error_code ec;
    std::filesystem::remove_all(tempRoot, ec);
    const std::filesystem::path cfgDir = tempRoot / "config";

    static constexpr std::array<TitleDefaultConfigFile, 3U> kDefaults{{
        {"post_tune", "look=neutral cas=0.55\n"},
        {"texture_budget", "256\n"},
        {"empty_flag", ""},
    }};

    // Missing config/ directory must fail cleanly without creating directories.
    const ConfigSeedResult missingDirRes = SeedMissingConfigFiles(cfgDir, kDefaults);
    Require(missingDirRes.Written == 0U && missingDirRes.Failed == 3U &&
                !std::filesystem::exists(cfgDir),
            "missing config dir fails cleanly without creating it");

    Require(std::filesystem::create_directories(cfgDir, ec) && !ec, "create temp config dir");

    // Pre-existing user files (both non-empty and 0-byte) must NEVER be overwritten!
    {
        std::ofstream userTune(cfgDir / "post_tune", std::ios::binary);
        userTune << "look=custom ev=0.25\n";
    }
    {
        std::ofstream emptyFlag(cfgDir / "empty_flag", std::ios::binary);
        // Intentionally 0 bytes (e.g. a user flag file).
    }

    // Seed defaults + invalid entries in one batch.
    static constexpr std::array<TitleDefaultConfigFile, 5U> kMixed{{
        {"post_tune", "look=neutral cas=0.55\n"},
        {"texture_budget", "256\n"},
        {"empty_flag", "should_not_overwrite"},
        {"../evil", "nope"},
        {"nested/bad", "nope"},
    }};
    const ConfigSeedResult first = SeedMissingConfigFiles(cfgDir, kMixed);
    Require(first.Written == 1U, "only missing valid file written");
    Require(first.SkippedExisting == 2U, "both existing files (non-empty and 0-byte) skipped");
    Require(first.SkippedInvalid == 2U, "both traversal filenames skipped");
    Require(first.Failed == 0U, "zero I/O failures");
    Require(ReadWholeFile(cfgDir / "post_tune") == "look=custom ev=0.25\n",
            "existing user post_tune preserved verbatim");
    Require(ReadWholeFile(cfgDir / "empty_flag").empty(),
            "existing 0-byte user flag file preserved verbatim");
    Require(ReadWholeFile(cfgDir / "texture_budget") == "256\n",
            "missing default file written verbatim");
    Require(!std::filesystem::exists(tempRoot / "evil"), "traversal file never created");

    // Second boot pass is a 100% no-op (Written == 0).
    const ConfigSeedResult second = SeedMissingConfigFiles(cfgDir, kMixed);
    Require(second.Written == 0U && second.SkippedExisting == 3U &&
                second.SkippedInvalid == 2U && second.Failed == 0U,
            "second boot is idempotent no-op");

    // Single-file helper can also seed a brand-new 0-byte flag file.
    const ConfigSeedResult flagRes = SeedMissingConfigFileOnce(cfgDir, "new_flag", "");
    Require(flagRes.Written == 1U && std::filesystem::exists(cfgDir / "new_flag") &&
                ReadWholeFile(cfgDir / "new_flag").empty(),
            "single-file helper seeds empty flag cleanly");

    // TitleHooks integration check: DefaultConfigFiles defaults empty and binds cleanly.
    TitleHooks hooks{};
    Require(hooks.DefaultConfigFiles.empty(), "TitleHooks::DefaultConfigFiles defaults empty");
    hooks.DefaultConfigFiles = kDefaults;
    Require(hooks.DefaultConfigFiles.size() == 3U, "TitleHooks::DefaultConfigFiles binds span");

    std::filesystem::remove_all(tempRoot, ec);
}

void TestTitleCheatMemoryBridgeIntegration() {
    MockGuestMemory backing;
    PopulateBuildWords(backing, kDemoBuilds[0]);
    backing.Words[0x08003000U] = 0x3FA00000U;

    TitleCheatMemory bridge{};
    bridge.Context = &backing;
    bridge.IsMappedFn = [](void* ctx, uint32_t addr, size_t size) noexcept {
        return static_cast<const MockGuestMemory*>(ctx)->IsMapped(addr, size);
    };
    bridge.Read32Fn = [](void* ctx, uint32_t addr, uint32_t* out) noexcept {
        return static_cast<const MockGuestMemory*>(ctx)->Read32(addr, out);
    };
    bridge.Write32Fn = [](void* ctx, uint32_t addr, uint32_t value) noexcept {
        return static_cast<MockGuestMemory*>(ctx)->Write32(addr, value);
    };
    bridge.WriteHostBytesFn = [](void* ctx, uint32_t addr, std::span<const uint8_t> bytes) noexcept {
        return static_cast<MockGuestMemory*>(ctx)->WriteHostBytes(addr, bytes);
    };

    const TitleCheatMemory& constBridge = bridge;
    BuildSignatureLatch<DemoBuildWithSegmentMap> latch;
    bool settled = false;
    Require(latch.Probe(constBridge, kDemoBuilds, 0U, &settled) && settled &&
                latch.Build() == &kDemoBuilds[0],
            "const TitleCheatMemory matches RegionA");

    const VtableSlotSpec spec{kDemoBuilds[0].HookSlot, kDemoBuilds[0].HookOrigPc, 0xFFFF0120U};
    bool patched = false;
    uint64_t writes = 0U;
    Require(PatchVtableSlot(constBridge, spec, patched, &writes) == VtableSlotState::Patched &&
                patched && writes == 1U,
            "const TitleCheatMemory patches vtable via WriteHostBytes");
    Require(RevertVtableSlot(constBridge, spec, patched, &writes) == VtableSlotState::Unpatched &&
                !patched && writes == 2U,
            "const TitleCheatMemory reverts vtable via WriteHostBytes");
    Require(RestoreGuestWordIfUnchanged(constBridge, 0x08003000U, 0x3FA00000U, 0x3F800000U) &&
                backing.Words[0x08003000U] == 0x3F800000U,
            "const TitleCheatMemory restores unchanged guest word");
}

// TitleCheatMemory::ReadBytes: the Read32/Read8 fallback (whole words where
// aligned), Read8-only and Read32-only bridges, the wired ReadBytesFn path
// with ReadGuestBytesByPage never crossing a page, and unmapped-tail safety.
struct ByteGuestMemory {
    static constexpr uint32_t kBase = 0x00400000U;
    std::array<uint8_t, 0x2000> Bytes{}; // two mapped pages; kBase + 0x2000 is unmapped
    uint32_t Read8Calls = 0U;
    uint32_t Read32Calls = 0U;
    uint32_t Slices = 0U;
    bool SliceCrossedPage = false;
    [[nodiscard]] bool Mapped(uint32_t addr, size_t size) const noexcept {
        return addr >= kBase && size <= Bytes.size() && addr - kBase <= Bytes.size() - size;
    }
};

void TestTitleCheatMemoryReadBytes() {
    ByteGuestMemory mem;
    for (size_t i = 0U; i < mem.Bytes.size(); ++i) {
        mem.Bytes[i] = static_cast<uint8_t>(i * 13U + 7U);
    }
    const auto read8 = [](void* ctx, uint32_t addr, uint8_t* out) noexcept {
        auto* m = static_cast<ByteGuestMemory*>(ctx);
        ++m->Read8Calls;
        if (!m->Mapped(addr, 1U)) return false;
        *out = m->Bytes[addr - ByteGuestMemory::kBase];
        return true;
    };
    const auto read32 = [](void* ctx, uint32_t addr, uint32_t* out) noexcept {
        auto* m = static_cast<ByteGuestMemory*>(ctx);
        ++m->Read32Calls;
        if (!m->Mapped(addr, 4U)) return false;
        const size_t o = addr - ByteGuestMemory::kBase;
        *out = static_cast<uint32_t>(m->Bytes[o]) | (static_cast<uint32_t>(m->Bytes[o + 1U]) << 8U) |
               (static_cast<uint32_t>(m->Bytes[o + 2U]) << 16U) |
               (static_cast<uint32_t>(m->Bytes[o + 3U]) << 24U);
        return true;
    };
    const auto matches = [&](uint32_t addr, const uint8_t* got, size_t len) {
        return std::equal(got, got + len, mem.Bytes.begin() + (addr - ByteGuestMemory::kBase));
    };
    std::array<uint8_t, 0x240> out{};

    TitleCheatMemory both{};
    both.Context = &mem;
    both.Read8Fn = read8;
    both.Read32Fn = read32;
    mem.Read8Calls = mem.Read32Calls = 0U;
    Require(both.ReadBytes(ByteGuestMemory::kBase + 0x100U, out.data(), 0x220U) &&
                matches(ByteGuestMemory::kBase + 0x100U, out.data(), 0x220U) &&
                mem.Read32Calls == 0x88U && mem.Read8Calls == 0U,
            "ReadBytes fallback reads an aligned 0x220-byte struct as 136 words");
    mem.Read8Calls = mem.Read32Calls = 0U;
    Require(both.ReadBytes(ByteGuestMemory::kBase + 0x101U, out.data(), 11U) &&
                matches(ByteGuestMemory::kBase + 0x101U, out.data(), 11U) &&
                mem.Read8Calls == 3U && mem.Read32Calls == 2U,
            "ReadBytes fallback: byte head to alignment, whole words, byte tail");
    Require(both.ReadBytes(ByteGuestMemory::kBase + 0xFFDU, out.data(), 9U) &&
                matches(ByteGuestMemory::kBase + 0xFFDU, out.data(), 9U),
            "ReadBytes fallback crosses a page");
    Require(!both.ReadBytes(ByteGuestMemory::kBase + 0x1FFCU, out.data(), 8U),
            "ReadBytes fallback fails on an unmapped tail");

    TitleCheatMemory bytesOnly{};
    bytesOnly.Context = &mem;
    bytesOnly.Read8Fn = read8;
    Require(bytesOnly.ReadBytes(ByteGuestMemory::kBase + 0x3U, out.data(), 10U) &&
                matches(ByteGuestMemory::kBase + 0x3U, out.data(), 10U),
            "ReadBytes with a Read8-only bridge");
    TitleCheatMemory wordsOnly{};
    wordsOnly.Context = &mem;
    wordsOnly.Read32Fn = read32;
    Require(wordsOnly.ReadBytes(ByteGuestMemory::kBase + 0x3U, out.data(), 10U) &&
                matches(ByteGuestMemory::kBase + 0x3U, out.data(), 10U),
            "ReadBytes with a Read32-only bridge (unaligned head and tail)");
    TitleCheatMemory none{};
    none.Context = &mem;
    Require(!none.ReadBytes(ByteGuestMemory::kBase, out.data(), 4U) && none.ReadBytes(0U, nullptr, 0U),
            "ReadBytes without readers fails; zero bytes succeed");
    Require(!both.ReadBytes(0xFFFFFFFEU, out.data(), 4U) && !both.ReadBytes(ByteGuestMemory::kBase, nullptr, 4U),
            "ReadBytes rejects a wrapping range and a null destination");

    TitleCheatMemory paged{};
    paged.Context = &mem;
    paged.Read32Fn = read32; // must not be used once ReadBytesFn is wired
    paged.ReadBytesFn = [](void* ctx, uint32_t addr, void* dst, size_t len) noexcept {
        auto* m = static_cast<ByteGuestMemory*>(ctx);
        return ReadGuestBytesByPage(addr, dst, len, [m](uint32_t at, uint8_t* to, size_t count) noexcept {
            ++m->Slices;
            if ((at & ~(kGuestReadPageSize - 1U)) != ((at + static_cast<uint32_t>(count) - 1U) &
                                                       ~(kGuestReadPageSize - 1U))) {
                m->SliceCrossedPage = true;
            }
            if (!m->Mapped(at, count)) return false;
            std::memcpy(to, m->Bytes.data() + (at - ByteGuestMemory::kBase), count);
            return true;
        });
    };
    mem.Read32Calls = mem.Slices = 0U;
    Require(paged.ReadBytes(ByteGuestMemory::kBase + 0x100U, out.data(), 0x220U) &&
                matches(ByteGuestMemory::kBase + 0x100U, out.data(), 0x220U) && mem.Slices == 1U &&
                mem.Read32Calls == 0U,
            "ReadBytesFn reads a struct inside one page in one slice");
    mem.Slices = 0U;
    Require(paged.ReadBytes(ByteGuestMemory::kBase + 0xFF3U, out.data(), 0x21U) &&
                matches(ByteGuestMemory::kBase + 0xFF3U, out.data(), 0x21U) && mem.Slices == 2U &&
                !mem.SliceCrossedPage,
            "ReadGuestBytesByPage splits at the page boundary");
    mem.Slices = 0U;
    Require(!paged.ReadBytes(ByteGuestMemory::kBase + 0x1FF0U, out.data(), 0x20U) && mem.Slices == 2U &&
                !mem.SliceCrossedPage,
            "ReadGuestBytesByPage fails on the unmapped page without reading across it");
}

} // namespace

int main() {
    TestLeCodecsAndSegmentChecks();
    TestThreeWayBuildProbeAndLatch();
    TestVtablePatcherAndScopedHelpers();
    TestConfigDefaultsSeeding();
    TestTitleCheatMemoryBridgeIntegration();
    TestTitleCheatMemoryReadBytes();
    std::cout << "starboard_build_signature_tests: all passed\n";
    return 0;
}
