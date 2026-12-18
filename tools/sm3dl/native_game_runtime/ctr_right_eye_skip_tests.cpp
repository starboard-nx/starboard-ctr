// Tests of the right-eye draw list switch (ctr_right_eye_skip.h) on a
// made-up memory: the game build's signature, finding the framework object
// at its usual place and by a scan, the flags written and put back, and
// every case in which nothing may be written.
#include "ctr_right_eye_skip.h"

#include <cstdio>
#include <cstdlib>
#include <unordered_map>

using Sm3dlNativeGame::CtrRightEyeSkip;

namespace {
int gFailures = 0;
void Require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++gFailures;
    }
}

struct FakeMemory {
    std::unordered_map<uint32_t, uint32_t> Words;
    unsigned Writes = 0;
    bool Read32(uint32_t address, uint32_t* value) const {
        const auto found = Words.find(address);
        if (found == Words.end()) return false;
        *value = found->second;
        return true;
    }
    bool Write32(uint32_t address, uint32_t value) {
        if (Words.find(address) == Words.end()) return false;
        Words[address] = value;
        ++Writes;
        return true;
    }
};

constexpr uint32_t kDirector = 0x15922C70U;

FakeMemory Game(uint32_t framework) {
    FakeMemory memory;
    for (const auto& [address, word] : CtrRightEyeSkip::kSignature) memory.Words[address] = word;
    memory.Words[framework] = CtrRightEyeSkip::kFrameworkVtable;
    memory.Words[framework + CtrRightEyeSkip::kDirectorOffset] = kDirector;
    for (uint32_t list : {CtrRightEyeSkip::kLeftListOffset, CtrRightEyeSkip::kLowerListOffset,
                          CtrRightEyeSkip::kRightListOffset}) {
        memory.Words[kDirector + list + CtrRightEyeSkip::kListFlagsOffset] = 0U;
    }
    return memory;
}

uint32_t RightFlags(const FakeMemory& memory) {
    return memory.Words.at(kDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset);
}
} // namespace

int main() {
    const auto noScan = [](uint32_t) { return 0U; };

    // The usual address: found without a scan, the two bits set once.
    {
        FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        CtrRightEyeSkip skip;
        unsigned scans = 0;
        const auto countingScan = [&](uint32_t) {
            ++scans;
            return 0U;
        };
        skip.Update(memory, 1, true, countingScan);
        Require(RightFlags(memory) == 3U && memory.Writes == 1U && scans == 0U, "the right list is not switched off");
        Require(skip.GetStats().Skipping && skip.GetStats().Director == kDirector, "the state is not reported");
        skip.Update(memory, 2, true, countingScan);
        Require(memory.Writes == 1U, "an unchanged flag is written again");
        // The game clears it (a new scene): set again.
        memory.Words[kDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
        skip.Update(memory, 3, true, countingScan);
        Require(RightFlags(memory) == 3U, "the flag is not set again");
        // Turned off (the title's sway, the comparison cycle): put back.
        skip.Update(memory, 4, false, countingScan);
        Require(RightFlags(memory) == 0U && !skip.GetStats().Skipping, "the flag is not put back");
        // Left and lower lists untouched throughout.
        Require(memory.Words.at(kDirector + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kListFlagsOffset) == 0U &&
                    memory.Words.at(kDirector + CtrRightEyeSkip::kLowerListOffset + CtrRightEyeSkip::kListFlagsOffset) == 0U,
                "another list was written");
    }

    // Never asked to skip: nothing is looked for or written.
    {
        FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        CtrRightEyeSkip skip;
        skip.Update(memory, 1, false, noScan);
        Require(memory.Writes == 0U && skip.GetStats().Framework == 0U, "work without a request");
    }

    // Another address: found by the scan, which is not repeated every frame.
    {
        constexpr uint32_t kElsewhere = 0x15A00000U;
        FakeMemory memory = Game(kElsewhere);
        CtrRightEyeSkip skip;
        unsigned scans = 0;
        bool present = false;
        const auto scan = [&](uint32_t word) {
            ++scans;
            return present && word == CtrRightEyeSkip::kFrameworkVtable ? kElsewhere : 0U;
        };
        skip.Update(memory, 1, true, scan);
        skip.Update(memory, 2, true, scan);
        Require(scans == 1U && memory.Writes == 0U, "a failed scan is repeated at once");
        present = true;
        skip.Update(memory, 1U + CtrRightEyeSkip::kFramesBetweenScans, true, scan);
        Require(scans == 2U && RightFlags(memory) == 3U, "the object is not found by the later scan");
    }

    // Another build of the game: nothing is written.
    {
        FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        memory.Words[0x001CF4C4U] = 0xEB000000U;
        CtrRightEyeSkip skip;
        skip.Update(memory, 1, true, noScan);
        Require(memory.Writes == 0U && !skip.GetStats().SignatureMatches, "written into another build");
    }

    // A list that must draw has a skip bit, or a list has unknown bits: not
    // the layout this was read from.
    {
        FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        memory.Words[kDirector + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kListFlagsOffset] = 1U;
        CtrRightEyeSkip skip;
        skip.Update(memory, 1, true, noScan);
        Require(memory.Writes == 0U, "written although the left list is off");
        FakeMemory other = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        other.Words[kDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0x12345678U;
        CtrRightEyeSkip second;
        second.Update(other, 1, true, noScan);
        Require(other.Writes == 0U, "written over a value that is no flags word");
    }

    // A director pointer outside the title's heaps: nothing is written.
    {
        FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        memory.Words[CtrRightEyeSkip::kUsualFrameworkAddress + CtrRightEyeSkip::kDirectorOffset] = 0x00000010U;
        CtrRightEyeSkip skip;
        skip.Update(memory, 1, true, noScan);
        Require(memory.Writes == 0U && skip.GetStats().Framework == 0U, "written through a bad pointer");
    }

    // Savestate loaded with skip bits already set in guest memory while skip is
    // off in this session (Writes == 0): NoteStateRestored clears them back.
    {
        FakeMemory saved = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
        saved.Words[kDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 3U;
        CtrRightEyeSkip skip;
        skip.NoteStateRestored();
        skip.Update(saved, 250, false, noScan);
        Require(RightFlags(saved) == 0U && saved.Writes == 1U && !skip.GetStats().Skipping,
                "restored skip bits were left behind when skip is off");
        skip.Update(saved, 251, false, noScan);
        Require(saved.Writes == 1U, "restored undo checked or wrote twice");
    }

    // Frame counter jumping backwards (savestate rewind) resets scan cooldown
    // and stale cached framework address.
    {
        constexpr uint32_t kOldPlace = 0x15A00000U;
        constexpr uint32_t kNewPlace = 0x15B00000U;
        FakeMemory memory = Game(kOldPlace);
        CtrRightEyeSkip skip;
        skip.Update(memory, 5000, true, [&](uint32_t) { return kOldPlace; });
        Require(RightFlags(memory) == 3U && skip.GetStats().Framework == kOldPlace, "initial skip");

        FakeMemory rewound = Game(kNewPlace);
        unsigned scans = 0;
        skip.Update(rewound, 10, true, [&](uint32_t) {
            ++scans;
            return kNewPlace;
        });
        Require(scans == 1U && RightFlags(rewound) == 3U && skip.GetStats().Framework == kNewPlace,
                "backwards frame did not reset scan cooldown and stale framework");
    }

    // False-positive vtable words earlier in memory (null/bad director or bad
    // list flags) are rejected by LooksLikeFramework and never wedge Framework.
    {
        constexpr uint32_t kFalseVtable1 = 0x14001000U;
        constexpr uint32_t kFalseVtable2 = 0x14002000U;
        constexpr uint32_t kBadDirector = 0x14003000U;
        constexpr uint32_t kRealFramework = 0x15A00000U;
        FakeMemory memory = Game(kRealFramework);
        // Candidate 1: matching vtable word, null director.
        memory.Words[kFalseVtable1] = CtrRightEyeSkip::kFrameworkVtable;
        memory.Words[kFalseVtable1 + CtrRightEyeSkip::kDirectorOffset] = 0U;
        // Candidate 2: matching vtable word, aligned heap director, garbage list flags.
        memory.Words[kFalseVtable2] = CtrRightEyeSkip::kFrameworkVtable;
        memory.Words[kFalseVtable2 + CtrRightEyeSkip::kDirectorOffset] = kBadDirector;
        memory.Words[kBadDirector + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0x999U;
        memory.Words[kBadDirector + CtrRightEyeSkip::kLowerListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
        memory.Words[kBadDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;

        Require(!CtrRightEyeSkip::LooksLikeFramework(memory, kFalseVtable1) &&
                    !CtrRightEyeSkip::LooksLikeFramework(memory, kFalseVtable2) &&
                    CtrRightEyeSkip::LooksLikeFramework(memory, kRealFramework),
                "LooksLikeFramework accepted a false positive or rejected a valid framework");

        CtrRightEyeSkip skip;
        // Even if a naive caller returned kFalseVtable1 on scan 1, Framework is
        // cleared so a later scan finds kRealFramework instead of wedging.
        bool returnReal = false;
        skip.Update(memory, 1, true, [&](uint32_t) { return returnReal ? kRealFramework : kFalseVtable1; });
        Require(skip.GetStats().Framework == 0U && RightFlags(memory) == 0U,
                "false-positive scan hit wedged Framework");
        returnReal = true;
        skip.Update(memory, 1U + CtrRightEyeSkip::kFramesBetweenScans, true,
                    [&](uint32_t) { return kRealFramework; });
        Require(skip.GetStats().Framework == kRealFramework && RightFlags(memory) == 3U,
                "real framework not found after false-positive scan hit");
    }

    // North America v0.3.0: its own signature (the same words 8 bytes lower)
    // switches the list off; half of one build and half of the other does not.
    {
        const auto build = [](const CtrRightEyeSkip::Signature& signature) {
            FakeMemory memory = Game(CtrRightEyeSkip::kUsualFrameworkAddress);
            for (const auto& [address, word] : CtrRightEyeSkip::kSignature) memory.Words.erase(address);
            for (const auto& [address, word] : signature) memory.Words[address] = word;
            return memory;
        };
        const auto& us = CtrRightEyeSkip::kSignatures[1];
        for (size_t i = 0; i < us.size(); ++i) {
            Require(us[i][1] == CtrRightEyeSkip::kSignature[i][1] &&
                        us[i][0] + 8U == CtrRightEyeSkip::kSignature[i][0],
                    "the North America signature is not Europe's 8 bytes lower");
        }
        FakeMemory american = build(us);
        CtrRightEyeSkip skip;
        skip.Update(american, 1, true, noScan);
        Require(skip.GetStats().SignatureMatches && RightFlags(american) == 3U,
                "the North America build is not switched off");

        CtrRightEyeSkip::Signature mixed = CtrRightEyeSkip::kSignature;
        mixed[2] = us[2];
        mixed[3] = us[3];
        FakeMemory neither = build(mixed);
        CtrRightEyeSkip other;
        other.Update(neither, 1, true, noScan);
        Require(!other.GetStats().SignatureMatches && neither.Writes == 0U,
                "written into a build that matches neither signature");

        // Korea / Taiwan: uses its own signature and framework vtable (0x003D595C).
        const auto& krTw = CtrRightEyeSkip::kSignatures[2];
        FakeMemory korean = build(krTw);
        korean.Words[CtrRightEyeSkip::kUsualFrameworkAddress] = CtrRightEyeSkip::kFrameworkVtables[2];
        CtrRightEyeSkip krSkip;
        uint32_t scannedVtable = 0U;
        krSkip.Update(korean, 1, true, [&](uint32_t vt) {
            scannedVtable = vt;
            return 0U;
        });
        Require(krSkip.GetStats().SignatureMatches && scannedVtable == 0U && RightFlags(korean) == 3U,
                "Korea/Taiwan build was not switched off using its matched framework vtable");
    }

    // Generic sead::DualScreenMethodTreeMgr discovery (any CTR sead title without
    // a hardcoded build signature): validates vtable + all four static node name
    // pointers, skips right-eye draws, re-applies if cleared, and restores cleanly.
    {
        constexpr uint32_t kSeadDirector = 0x16201000U;
        constexpr uint32_t kSeadVtable = 0x004D1234U;
        const CtrRightEyeSkip::SeadMethodTreeNames names{
            0x00501000U, // sead::TopRootDraw
            0x00501020U, // sead::BtmRootDraw
            0x00501040U, // sead::RightRootDraw
            0x00501060U, // sead::RightSysDraw
        };
        const auto makeSeadMemory = [&](uint32_t director) {
            FakeMemory memory;
            memory.Words[director] = kSeadVtable;
            memory.Words[director + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kNodeNameOffset] =
                names.TopRootDraw;
            memory.Words[director + CtrRightEyeSkip::kLowerListOffset + CtrRightEyeSkip::kNodeNameOffset] =
                names.BtmRootDraw;
            memory.Words[director + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kNodeNameOffset] =
                names.RightRootDraw;
            memory.Words[director + CtrRightEyeSkip::kRightSysListOffset + CtrRightEyeSkip::kNodeNameOffset] =
                names.RightSysDraw;
            memory.Words[director + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
            memory.Words[director + CtrRightEyeSkip::kLowerListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
            memory.Words[director + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
            return memory;
        };

        FakeMemory memory = makeSeadMemory(kSeadDirector);
        Require(CtrRightEyeSkip::LooksLikeSeadDirector(memory, kSeadDirector, names),
                "LooksLikeSeadDirector rejected a valid sead director");

        // False-positive rejection: bad vtable, wrong RightSysDraw pointer, or nonzero top flags.
        {
            FakeMemory badVt = makeSeadMemory(kSeadDirector);
            badVt.Words[kSeadDirector] = 0x14000000U;
            Require(!CtrRightEyeSkip::LooksLikeSeadDirector(badVt, kSeadDirector, names),
                    "LooksLikeSeadDirector accepted a heap vtable");

            FakeMemory badSys = makeSeadMemory(kSeadDirector);
            badSys.Words[kSeadDirector + CtrRightEyeSkip::kRightSysListOffset + CtrRightEyeSkip::kNodeNameOffset] =
                0x00509999U;
            Require(!CtrRightEyeSkip::LooksLikeSeadDirector(badSys, kSeadDirector, names),
                    "LooksLikeSeadDirector accepted a mismatched RightSysDraw pointer");

            FakeMemory badFlags = makeSeadMemory(kSeadDirector);
            badFlags.Words[kSeadDirector + CtrRightEyeSkip::kLeftListOffset + CtrRightEyeSkip::kListFlagsOffset] = 1U;
            Require(!CtrRightEyeSkip::LooksLikeSeadDirector(badFlags, kSeadDirector, names),
                    "LooksLikeSeadDirector accepted nonzero TopRootDraw skip bits");
        }

        CtrRightEyeSkip skip;
        skip.SetSeadMethodTreeNames(names);
        unsigned scans = 0U;
        uint32_t scannedWord = 0U;
        const auto scan = [&](uint32_t word) {
            ++scans;
            scannedWord = word;
            return word == names.RightRootDraw ? kSeadDirector : 0U;
        };
        const auto seadRightFlags = [&]() {
            return memory.Words.at(kSeadDirector + CtrRightEyeSkip::kRightListOffset +
                                   CtrRightEyeSkip::kListFlagsOffset);
        };
        skip.Update(memory, 1, true, scan);
        Require(skip.UsingSeadDirect() && skip.GetStats().SignatureMatches && skip.GetStats().Skipping &&
                    skip.GetStats().Director == kSeadDirector && scans == 1U &&
                    scannedWord == names.RightRootDraw && seadRightFlags() == 3U && memory.Writes == 1U,
                "generic sead director was not found and skipped");

        // Steady frame: no extra scan or write.
        skip.Update(memory, 2, true, scan);
        Require(scans == 1U && memory.Writes == 1U, "generic sead path rescanned or rewrote unchanged flags");

        // Scene reset clears flags: re-applied without rescanning.
        memory.Words[kSeadDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 0U;
        skip.Update(memory, 3, true, scan);
        Require(scans == 1U && seadRightFlags() == 3U && memory.Writes == 2U,
                "generic sead path did not re-apply cleared right-eye flags");

        // Turn skip off: restores original flags cleanly.
        skip.Update(memory, 4, false, scan);
        Require(seadRightFlags() == 0U && !skip.GetStats().Skipping && memory.Writes == 3U,
                "generic sead path did not restore right-eye flags");

        // Savestate load with skip bits already set while skip is off clears them.
        FakeMemory restored = makeSeadMemory(kSeadDirector);
        restored.Words[kSeadDirector + CtrRightEyeSkip::kRightListOffset + CtrRightEyeSkip::kListFlagsOffset] = 3U;
        CtrRightEyeSkip restoredSkip;
        restoredSkip.SetSeadMethodTreeNames(names);
        restoredSkip.NoteStateRestored();
        restoredSkip.Update(restored, 50, false, scan);
        Require(restored.Words.at(kSeadDirector + CtrRightEyeSkip::kRightListOffset +
                                  CtrRightEyeSkip::kListFlagsOffset) == 0U &&
                    restored.Writes == 1U && !restoredSkip.GetStats().Skipping,
                "generic sead path did not undo restored skip bits when skip is off");
    }

    if (gFailures == 0) std::printf("ctr_right_eye_skip_tests: all passed\n");
    return gFailures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
