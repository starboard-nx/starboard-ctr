#pragma once

// Super Mario 3D Land culls actors and their shadow volumes on the CPU against
// the native 5:3 (400x240) top screen aspect ratio inside
// al::ClippingDirector::execute() -> al::ClippingJudge::update() ->
// getTopScreenAspect(). When 16:9 widescreen is enabled, the renderer widens
// the top render target and 3D projection by 16/15 (~3.3% extra on each side),
// so actors and shadows entering those side margins disappear abruptly while
// still visible on screen.
//
// al::ClippingDirector::execute() is invoked exclusively through slot 0 of its
// vtable (0x003D6600 on Europe v0, Japan v0, and North America v0.3.0). When
// widescreen is active on a signature-verified build, this hook redirects that
// vtable slot to a synthetic trampoline PC (kPreHookPc) handled once per frame
// by the runtime:
//   1. kPreHookPc saves {lr, topDisplay, savedRightBits, magic} on the guest
//      stack (16-byte aligned), widens TopDisplay.right from 400.0 to
//      400.0 * wideFactor * kShadowOverscanFactor, sets lr = kPostHookPc, and
//      branches to the real ClippingDirector::execute() in the title AOT module.
//   2. ClippingDirector::execute() runs natively with getTopScreenAspect()
//      returning the widened 16:9 aspect (plus a small horizontal overscan
//      margin so vertical drop shadows cast by elevated actors like swinging
//      spiky balls never pop out while still visible at the screen edge).
//   3. kPostHookPc restores the exact original TopDisplay.right bits, pops the
//      16-byte frame, and returns to the saved lr.
//
// Zero changes to the precompiled title AOT plugin are required, zero host
// side-state is held across guest execution (the saved frame lives on the
// guest stack), and unknown builds are left completely untouched.

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>

namespace Sm3dlNativeGame {

class CtrWidescreenFrustum {
  public:
    // Synthetic hook PCs far outside valid 3DS code/RAM ranges.
    static constexpr uint32_t kPreHookPc = 0xFFFF0100U;
    static constexpr uint32_t kPostHookPc = 0xFFFF0104U;
    static constexpr uint32_t kFrameMagic = 0x53424652U; // "SBFR"
    static constexpr uint32_t kFrameBytes = 16U;

    // Extra horizontal half-width margin applied on top of `wideFactor` inside
    // ClippingDirector::execute(). Elevated actors (such as swinging spiky
    // balls) cast cylindrical drop shadows onto the floor that project ~3.5%
    // further inward horizontally than the actor's own clipping sphere under
    // downward-pitched cameras; without this margin LiveActor::startClipped()
    // calls hideShadow() while the shadow is still touching the screen edge.
    // 1.12x gives +6% screen-width headroom on each side beyond the 16:9 edge.
    static constexpr float kShadowOverscanFactor = 1.12F;

    // Offsets inside the TopDisplay object (*TopDisplayGlobalPtr):
    //   +0x1C = viewport rect base
    //   +0x20 = left (0.0f), +0x24 = bottom (0.0f),
    //   +0x28 = right (400.0f), +0x2C = top (240.0f)
    static constexpr uint32_t kTopDisplayLeftOffset = 0x20U;
    static constexpr uint32_t kTopDisplayBottomOffset = 0x24U;
    static constexpr uint32_t kTopDisplayRightOffset = 0x28U;
    static constexpr uint32_t kTopDisplayTopOffset = 0x2CU;

    struct BuildInfo {
        uint32_t ExecutePc = 0;
        uint32_t VtableSlot = 0;
        uint32_t VtableSlot1 = 0;
        uint32_t TopDisplayGlobalPtr = 0;
        std::array<std::array<uint32_t, 2>, 9> Signature{};
    };

    static constexpr std::array<BuildInfo, 2> kKnownBuilds{{
        // Europe v0 (CTR-P-AREP) and Japan v0 (CTR-P-AREJ).
        {
            0x001DC2F8U,
            0x003D6600U,
            0x00330450U,
            0x003E23C4U,
            {{
                {0x001DC2F8U, 0xE92D4010U}, // ClippingDirector::execute: push {r4, lr}
                {0x001DC300U, 0xE5900004U}, // ldr r0, [r0, #4] (mClippingJudge)
                {0x001DC304U, 0xEBFFA596U}, // bl ClippingJudge::update
                {0x003D6604U, 0x00330450U}, // ClippingDirector vtable[1] (bx lr)
                {0x00276774U, 0xE92D4010U}, // getTopScreenAspect: push {r4, lr}
                {0x00276778U, 0xEB005FC2U}, // bl getTopDisplay
                {0x0027677CU, 0xE280001CU}, // add r0, r0, #28
                {0x00276798U, 0xEE800A81U}, // vdiv.f32 s0, s1, s2
                {0x0028E694U, 0x003E23C4U}, // getTopDisplay global pointer
            }},
        },
        // North America v0.3.0 (CTR-P-AREE): code 8 bytes lower, same vtable & global.
        {
            0x001DC2F0U,
            0x003D6600U,
            0x00330448U,
            0x003E23C4U,
            {{
                {0x001DC2F0U, 0xE92D4010U},
                {0x001DC2F8U, 0xE5900004U},
                {0x001DC2FCU, 0xEBFFA596U},
                {0x003D6604U, 0x00330448U},
                {0x0027676CU, 0xE92D4010U},
                {0x00276770U, 0xEB005FC2U},
                {0x00276774U, 0xE280001CU},
                {0x00276790U, 0xEE800A81U},
                {0x0028E68CU, 0x003E23C4U},
            }},
        },
    }};

    struct Stats {
        bool SignatureChecked = false;
        bool SignatureMatches = false;
        bool Patched = false;
        uint32_t ExecutePc = 0;
        uint32_t VtableSlot = 0;
        float WideFactor = 1.0F;
        uint64_t PatchWrites = 0;
        uint64_t HookCalls = 0;
        uint64_t HookReturns = 0;
        uint64_t PassthroughCalls = 0;
    };

    // Finds which known SM3DL build matches the mapped code/rodata image.
    template <typename Memory>
    [[nodiscard]] static const BuildInfo* MatchKnownBuild(Memory& memory) {
        for (const BuildInfo& build : kKnownBuilds) {
            bool matches = true;
            for (const auto& [address, expected] : build.Signature) {
                uint32_t word = 0U;
                if (!memory.Read32(address, &word) || word != expected) {
                    matches = false;
                    break;
                }
            }
            if (!matches) {
                continue;
            }
            // Slot 0 must currently hold either the original ExecutePc or our own
            // kPreHookPc (e.g., after a savestate load from a patched session).
            uint32_t slot0 = 0U;
            if (!memory.Read32(build.VtableSlot, &slot0) ||
                (slot0 != build.ExecutePc && slot0 != kPreHookPc)) {
                continue;
            }
            return &build;
        }
        return nullptr;
    }

    void NoteStateRestored() noexcept {
        mStats.SignatureChecked = false;
        mStats.SignatureMatches = false;
        mStats.Patched = false;
        mBuild = nullptr;
    }

    // Enables or disables the vtable hook according to `wideFactor` (> 1.0 enables).
    // Safe to call at startup and once per game refresh (cheap no-op once synced).
    template <typename Memory>
    void Update(Memory& memory, float wideFactor) {
        const bool wantActive = std::isfinite(wideFactor) && wideFactor > 1.0F && wideFactor <= 2.5F;
        mStats.WideFactor = wantActive ? (wideFactor * kShadowOverscanFactor) : 1.0F;

        if (!mStats.SignatureChecked) {
            mStats.SignatureChecked = true;
            mBuild = MatchKnownBuild(memory);
            mStats.SignatureMatches = (mBuild != nullptr);
            if (mBuild != nullptr) {
                mStats.ExecutePc = mBuild->ExecutePc;
                mStats.VtableSlot = mBuild->VtableSlot;
            }
        }
        if (mBuild == nullptr) {
            mStats.Patched = false;
            return;
        }

        uint32_t currentSlot = 0U;
        if (!memory.Read32(mBuild->VtableSlot, &currentSlot)) {
            mStats.Patched = false;
            return;
        }
        if (currentSlot != mBuild->ExecutePc && currentSlot != kPreHookPc) {
            mStats.Patched = false;
            return;
        }

        const uint32_t wantedSlot = wantActive ? kPreHookPc : mBuild->ExecutePc;
        if (currentSlot != wantedSlot) {
            std::array<uint8_t, 4> bytes{};
            std::memcpy(bytes.data(), &wantedSlot, sizeof(wantedSlot));
            if (!memory.WriteHostBytes(mBuild->VtableSlot, bytes)) {
                return;
            }
            ++mStats.PatchWrites;
        }
        mStats.Patched = wantActive;
    }

    [[nodiscard]] bool HandlesPc(uint32_t pc) const noexcept {
        return pc == kPreHookPc || pc == kPostHookPc;
    }

    // Runs either kPreHookPc or kPostHookPc on the guest thread.
    // Returns true and populates `nextPc` when handled.
    template <typename GuestState, typename Memory>
    bool ExecuteHook(uint32_t pc, GuestState& state, Memory& memory,
                     uint32_t* nextPc) {
        if (pc != kPreHookPc && pc != kPostHookPc) {
            return false;
        }
        if (mBuild == nullptr) {
            return false;
        }

        if (pc == kPreHookPc) {
            const float wideFactor = mStats.WideFactor;
            if (!mStats.Patched || !(wideFactor > 1.0F)) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            uint32_t topDisplay = 0U;
            if (!memory.Read32(mBuild->TopDisplayGlobalPtr, &topDisplay) ||
                topDisplay < 0x08000000U || topDisplay >= 0x18000000U ||
                (topDisplay & 3U) != 0U) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            uint32_t leftBits = 0U, bottomBits = 0U, rightBits = 0U, topBits = 0U;
            if (!memory.Read32(topDisplay + kTopDisplayLeftOffset, &leftBits) ||
                !memory.Read32(topDisplay + kTopDisplayBottomOffset, &bottomBits) ||
                !memory.Read32(topDisplay + kTopDisplayRightOffset, &rightBits) ||
                !memory.Read32(topDisplay + kTopDisplayTopOffset, &topBits)) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            const float left = std::bit_cast<float>(leftBits);
            const float bottom = std::bit_cast<float>(bottomBits);
            const float right = std::bit_cast<float>(rightBits);
            const float top = std::bit_cast<float>(topBits);
            const float width = right - left;
            const float height = top - bottom;
            if (!std::isfinite(width) || !std::isfinite(height) ||
                width < 399.0F || width > 401.0F ||
                height < 239.0F || height > 241.0F) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            const uint32_t sp = state.r[13];
            if (sp < 0x00100000U || (sp & 3U) != 0U) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }
            const uint32_t frameSp = sp - kFrameBytes;
            const uint32_t savedLr = state.r[14];
            if (!memory.Write32(frameSp + 0U, savedLr) ||
                !memory.Write32(frameSp + 4U, topDisplay) ||
                !memory.Write32(frameSp + 8U, rightBits) ||
                !memory.Write32(frameSp + 12U, kFrameMagic)) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            const float widenedRight = left + width * wideFactor;
            const uint32_t widenedRightBits = std::bit_cast<uint32_t>(widenedRight);
            if (!memory.Write32(topDisplay + kTopDisplayRightOffset, widenedRightBits)) {
                ++mStats.PassthroughCalls;
                state.r[15] = mBuild->ExecutePc;
                if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
                return true;
            }

            state.r[13] = frameSp;
            state.r[14] = kPostHookPc;
            state.r[15] = mBuild->ExecutePc;
            ++mStats.HookCalls;
            if (nextPc != nullptr) *nextPc = mBuild->ExecutePc;
            return true;
        }

        // kPostHookPc: restore original TopDisplay.right and return to savedLr.
        const uint32_t frameSp = state.r[13];
        uint32_t savedLr = 0U, topDisplay = 0U, savedRightBits = 0U, magic = 0U;
        if (!memory.Read32(frameSp + 0U, &savedLr) ||
            !memory.Read32(frameSp + 4U, &topDisplay) ||
            !memory.Read32(frameSp + 8U, &savedRightBits) ||
            !memory.Read32(frameSp + 12U, &magic) ||
            magic != kFrameMagic) {
            return false;
        }
        (void)memory.Write32(topDisplay + kTopDisplayRightOffset, savedRightBits);
        state.r[13] = frameSp + kFrameBytes;
        state.r[15] = savedLr;
        ++mStats.HookReturns;
        if (nextPc != nullptr) *nextPc = savedLr;
        return true;
    }

    [[nodiscard]] const Stats& GetStats() const noexcept { return mStats; }

  private:
    const BuildInfo* mBuild = nullptr;
    Stats mStats{};
};

} // namespace Sm3dlNativeGame
