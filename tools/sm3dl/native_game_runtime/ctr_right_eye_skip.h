#pragma once

// Super Mario 3D Land draws the upper screen twice in every frame, once per
// eye, also with the 3D slider at 0: its frame function (0x1CF3F8) runs the
// left-eye draw list, sends the picture to the left display, runs the
// right-eye list, sends that to the right display, then the lower screen's
// list, without any condition. This port shows one picture and threw the
// right eye's draws away after the game and the PICA frontend had produced
// them (on the world map 155 of 355 draws).
//
// Each list is an object inside the game's draw director (left +0x110, lower
// +0x250, right +0x394) and its runner (0x221AE4) reads a flags word at
// +0x44 of the list: bit 0 skips the list's functor, bit 1 skips its
// executors. With both bits set on the right-eye list the game itself draws
// nothing for the right eye; the pass's clear and its display transfer still
// happen, so a frame keeps its three transfers.
//
// The director is the object at +0x20 of the game's framework object, which
// is found by its vtable (0x003D6724). The code addresses belong to known
// builds of the game: five words of its code are compared first (Europe v0
// and Japan v0, which have this code at the same addresses, or North America
// v0.3.0, the same words 8 bytes lower; the vtable and the objects are where
// they are in Europe v0), and with any other build nothing is written.
//
// Measured on the laptop (2026-12-02, World 3-2, Linux Vulkan with the
// console's thread arrangement): graphics worker 7.3 -> 2.7 ms per step,
// 13 -> 8.3 requests per frame, the same draws per frame reach the renderer.
// config/skip_right_eye (desktop SM3DL_SKIP_RIGHT_EYE); comparison-cycle
// variant "righteye". Not while the title demo's sway is on: it takes the
// right eye's camera from that pass.

#include <array>
#include <cstdint>

namespace Sm3dlNativeGame {

class CtrRightEyeSkip {
  public:
    static constexpr uint32_t kFrameworkVtable = 0x003D6724U;
    // Where the framework object was on the laptop and in the emulator; a
    // scan of the title's memory finds it elsewhere.
    static constexpr uint32_t kUsualFrameworkAddress = 0x15916840U;
    static constexpr uint32_t kDirectorOffset = 0x20U;
    static constexpr uint32_t kLeftListOffset = 0x110U;
    static constexpr uint32_t kLowerListOffset = 0x250U;
    static constexpr uint32_t kRightListOffset = 0x394U;
    static constexpr uint32_t kRightSysListOffset = 0x3E4U;
    static constexpr uint32_t kNodeNameOffset = 0x28U;
    static constexpr uint32_t kListFlagsOffset = 0x44U;
    static constexpr uint32_t kSkipBits = 3U;
    static constexpr uint32_t kMaximumScans = 20U;
    static constexpr uint64_t kFramesBetweenScans = 120U;

    // Generic Nintendo sead::DualScreenMethodTreeMgr string-pointer signature:
    // any CTR title linking sead stores these four static ASCII node names in
    // its code/rodata image and writes their addresses into each node's mName
    // field (+0x28) inside the DualScreenMethodTreeMgr object on the heap.
    struct SeadMethodTreeNames {
        uint32_t TopRootDraw = 0U;
        uint32_t BtmRootDraw = 0U;
        uint32_t RightRootDraw = 0U;
        uint32_t RightSysDraw = 0U;

        [[nodiscard]] constexpr bool Valid() const noexcept {
            return TopRootDraw != 0U && BtmRootDraw != 0U &&
                   RightRootDraw != 0U && RightSysDraw != 0U;
        }
    };

    // The game's code this was read from, per build: {address, word}.
    using Signature = std::array<std::array<uint32_t, 2>, 5>;
    static constexpr std::array<Signature, 3> kSignatures{{
        // Europe (CTR-P-AREP) and Japan (CTR-P-AREJ).
        {{
            {0x001CF4C0U, 0xE1A00005U}, // mov r0, r5 (the director)
            {0x001CF4C4U, 0xEB014984U}, // bl 0x221ADC (the right-eye list)
            {0x00221AFCU, 0xE3100001U}, // tst r0, #1 (flags bit 0)
            {0x00221B20U, 0xE5950044U}, // ldr r0, [r5, #0x44] (the flags)
            {0x00221B24U, 0xE1B00F00U}, // lsls r0, r0, #30 (flags bit 1)
        }},
        // North America (CTR-P-AREE): the same words 8 bytes lower.
        {{
            {0x001CF4B8U, 0xE1A00005U},
            {0x001CF4BCU, 0xEB014984U}, // bl 0x221AD4
            {0x00221AF4U, 0xE3100001U},
            {0x00221B18U, 0xE5950044U},
            {0x00221B1CU, 0xE1B00F00U},
        }},
        // Korea (CTR-P-AREK), Taiwan (CTR-P-AREW) and China (CTR-N-JREC).
        {{
            {0x001CFAF4U, 0xE1A00005U}, // mov r0, r5 (the director)
            {0x001CFAF8U, 0xEB0145F9U}, // bl 0x2212E4 (the right-eye list)
            {0x00221304U, 0xE3100001U}, // tst r0, #1 (flags bit 0)
            {0x00221328U, 0xE5950044U}, // ldr r0, [r5, #0x44] (the flags)
            {0x0022132CU, 0xE1B00F00U}, // lsls r0, r0, #30 (flags bit 1)
        }},
    }};
    static constexpr std::array<uint32_t, 3> kFrameworkVtables{{
        0x003D6724U, // Europe / Japan
        0x003D6724U, // North America
        0x003D595CU, // Korea / Taiwan
    }};
    static constexpr const Signature& kSignature = kSignatures[0];

    // Returns the matching build's framework vtable, or 0 if no known build matches.
    template <typename Memory>
    [[nodiscard]] static uint32_t MatchFrameworkVtable(Memory& memory) {
        for (std::size_t idx = 0U; idx < kSignatures.size(); ++idx) {
            bool matches = true;
            for (const auto& [address, expected] : kSignatures[idx]) {
                uint32_t word = 0;
                if (!memory.Read32(address, &word) || word != expected) {
                    matches = false;
                    break;
                }
            }
            if (matches) {
                return kFrameworkVtables[idx];
            }
        }
        return 0U;
    }

    // Whether every word of one of the known builds' signatures is in memory.
    template <typename Memory>
    [[nodiscard]] static bool MatchesKnownBuild(Memory& memory) {
        return MatchFrameworkVtable(memory) != 0U;
    }

    struct Stats {
        bool SignatureChecked = false;
        bool SignatureMatches = false;
        uint32_t Framework = 0;
        uint32_t Director = 0;
        uint32_t Scans = 0;
        uint64_t Writes = 0;
        bool Skipping = false;
    };

    template <typename Memory>
    [[nodiscard]] static bool ReadValidatedLists(
        Memory& memory, uint32_t framework, uint32_t& director,
        uint32_t& left, uint32_t& lower, uint32_t& right) {
        if (!memory.Read32(framework + kDirectorOffset, &director) ||
            director < 0x08000000U || director >= 0x1C000000U ||
            (director & 3U) != 0U) {
            return false;
        }
        if (!memory.Read32(director + kLeftListOffset + kListFlagsOffset, &left) ||
            !memory.Read32(director + kLowerListOffset + kListFlagsOffset, &lower) ||
            !memory.Read32(director + kRightListOffset + kListFlagsOffset, &right)) {
            return false;
        }
        // The lists as they were read: the two that must draw have neither
        // bit, and no list has a bit this code does not know.
        if ((left & kSkipBits) != 0U || (lower & kSkipBits) != 0U ||
            left > 0xFFU || lower > 0xFFU || right > 0xFFU) {
            return false;
        }
        return true;
    }

    template <typename Memory>
    [[nodiscard]] static bool LooksLikeFramework(
        Memory& memory, uint32_t framework,
        uint32_t expectedVtable = kFrameworkVtable) {
        uint32_t vtable = 0U;
        if (framework == 0U || (framework & 3U) != 0U ||
            !memory.Read32(framework, &vtable) || vtable != expectedVtable) {
            return false;
        }
        uint32_t director = 0U;
        uint32_t left = 0U;
        uint32_t lower = 0U;
        uint32_t right = 0U;
        return ReadValidatedLists(memory, framework, director, left, lower, right);
    }

    template <typename Memory>
    [[nodiscard]] static bool LooksLikeSeadDirector(
        Memory& memory, uint32_t director,
        const SeadMethodTreeNames& names) {
        if (!names.Valid() || director < 0x08000000U || director >= 0x1C000000U ||
            (director & 3U) != 0U) {
            return false;
        }
        uint32_t vtable = 0U;
        uint32_t topName = 0U;
        uint32_t btmName = 0U;
        uint32_t rightName = 0U;
        uint32_t rightSysName = 0U;
        if (!memory.Read32(director, &vtable) || vtable < 0x00100000U ||
            vtable >= 0x00C00000U || (vtable & 3U) != 0U) {
            return false;
        }
        if (!memory.Read32(director + kLeftListOffset + kNodeNameOffset, &topName) ||
            topName != names.TopRootDraw ||
            !memory.Read32(director + kLowerListOffset + kNodeNameOffset, &btmName) ||
            btmName != names.BtmRootDraw ||
            !memory.Read32(director + kRightListOffset + kNodeNameOffset, &rightName) ||
            rightName != names.RightRootDraw ||
            !memory.Read32(director + kRightSysListOffset + kNodeNameOffset, &rightSysName) ||
            rightSysName != names.RightSysDraw) {
            return false;
        }
        uint32_t left = 0U;
        uint32_t lower = 0U;
        uint32_t right = 0U;
        if (!memory.Read32(director + kLeftListOffset + kListFlagsOffset, &left) ||
            !memory.Read32(director + kLowerListOffset + kListFlagsOffset, &lower) ||
            !memory.Read32(director + kRightListOffset + kListFlagsOffset, &right)) {
            return false;
        }
        return (left & kSkipBits) == 0U && (lower & kSkipBits) == 0U &&
               left <= 0xFFU && lower <= 0xFFU && right <= 0xFFU;
    }

    void SetSeadMethodTreeNames(const SeadMethodTreeNames& names) noexcept {
        mSeadNames = names;
    }

    [[nodiscard]] const SeadMethodTreeNames& SeadNames() const noexcept {
        return mSeadNames;
    }

    [[nodiscard]] bool UsingSeadDirect() const noexcept {
        return mUseSeadDirect;
    }

    // Call after guest memory is replaced (savestate load): a restored image
    // may hold skip bits written before the save even if skip is now off, and
    // frame numbers may jump backwards.
    void NoteStateRestored() noexcept {
        mStats.SignatureChecked = false;
        mStats.SignatureMatches = false;
        mStats.Framework = 0U;
        mStats.Director = 0U;
        mStats.Scans = 0U;
        mStats.Skipping = false;
        mMatchedFrameworkVtable = kFrameworkVtable;
        mUseSeadDirect = false;
        mNextScanFrame = 0U;
        mLastFrame = 0U;
        mNeedsUndoCheck = true;
    }

    // Once per game refresh, on the game thread. `skip`: the right-eye list
    // should be off now. `scan(word)` returns the address of the framework
    // object (legacy path) or DualScreenMethodTreeMgr (generic sead path), or 0.
    template <typename Memory, typename Scan>
    void Update(Memory& memory, uint64_t frame, bool skip, Scan&& scan) {
        if (frame < mLastFrame) {
            NoteStateRestored();
        }
        mLastFrame = frame;
        if (!mStats.SignatureChecked) {
            mStats.SignatureChecked = true;
            mMatchedFrameworkVtable = MatchFrameworkVtable(memory);
            if (mMatchedFrameworkVtable != 0U) {
                mUseSeadDirect = false;
                mStats.SignatureMatches = true;
            } else if (mSeadNames.Valid()) {
                mUseSeadDirect = true;
                mStats.SignatureMatches = true;
            } else {
                mUseSeadDirect = false;
                mStats.SignatureMatches = false;
            }
        }
        mStats.Skipping = false;
        if (!mStats.SignatureMatches) return;
        // Nothing to undo and nothing asked: the object is not looked for.
        if (!skip && mStats.Writes == 0U && !mNeedsUndoCheck) return;
        uint32_t director = 0U;
        uint32_t left = 0U;
        uint32_t lower = 0U;
        uint32_t right = 0U;
        if (mUseSeadDirect) {
            if (mStats.Director == 0U ||
                !LooksLikeSeadDirector(memory, mStats.Director, mSeadNames)) {
                mStats.Director = 0U;
                if (mStats.Scans < kMaximumScans && frame >= mNextScanFrame) {
                    ++mStats.Scans;
                    mNextScanFrame = frame + kFramesBetweenScans;
                    const uint32_t found = scan(mSeadNames.RightRootDraw);
                    if (LooksLikeSeadDirector(memory, found, mSeadNames)) {
                        mStats.Director = found;
                    }
                }
                if (mStats.Director == 0U) return;
            }
            director = mStats.Director;
            if (!memory.Read32(director + kLeftListOffset + kListFlagsOffset, &left) ||
                !memory.Read32(director + kLowerListOffset + kListFlagsOffset, &lower) ||
                !memory.Read32(director + kRightListOffset + kListFlagsOffset, &right) ||
                (left & kSkipBits) != 0U || (lower & kSkipBits) != 0U ||
                left > 0xFFU || lower > 0xFFU || right > 0xFFU) {
                mStats.Director = 0U;
                return;
            }
        } else {
            uint32_t word = 0;
            if (mStats.Framework == 0U || !memory.Read32(mStats.Framework, &word) || word != mMatchedFrameworkVtable) {
                mStats.Framework = 0U;
                if (LooksLikeFramework(memory, kUsualFrameworkAddress, mMatchedFrameworkVtable)) {
                    mStats.Framework = kUsualFrameworkAddress;
                } else if (mStats.Scans < kMaximumScans && frame >= mNextScanFrame) {
                    ++mStats.Scans;
                    mNextScanFrame = frame + kFramesBetweenScans;
                    mStats.Framework = scan(mMatchedFrameworkVtable);
                }
                if (mStats.Framework == 0U) return;
            }
            if (!ReadValidatedLists(memory, mStats.Framework, director, left, lower, right)) {
                mStats.Framework = 0U;
                mStats.Director = 0U;
                return;
            }
            mStats.Director = director;
        }
        const uint32_t wanted = (right & ~kSkipBits) | (skip ? kSkipBits : 0U);
        if (right != wanted) {
            if (!memory.Write32(director + kRightListOffset + kListFlagsOffset, wanted)) return;
            ++mStats.Writes;
        }
        if (!skip) {
            mNeedsUndoCheck = false;
        }
        mStats.Skipping = skip;
    }

    [[nodiscard]] const Stats& GetStats() const noexcept { return mStats; }

  private:
    Stats mStats;
    SeadMethodTreeNames mSeadNames{};
    uint32_t mMatchedFrameworkVtable = kFrameworkVtable;
    bool mUseSeadDirect = false;
    uint64_t mNextScanFrame = 0;
    uint64_t mLastFrame = 0;
    bool mNeedsUndoCheck = false;
};

} // namespace Sm3dlNativeGame
