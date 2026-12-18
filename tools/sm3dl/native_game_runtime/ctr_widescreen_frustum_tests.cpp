// Unit tests for the 16:9 widescreen CPU frustum hook (ctr_widescreen_frustum.h)
// on synthetic guest memory images covering EUR/JPN, USA, unknown builds,
// savestate reload, and pre/post trampoline round-trips.

#include "ctr_widescreen_frustum.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <unordered_map>

namespace {

using Sm3dlNativeGame::CtrWidescreenFrustum;

int gFailures = 0;

void Require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++gFailures;
    }
}

struct FakeMemory {
    std::unordered_map<uint32_t, uint32_t> Words;
    bool FailWrites = false;

    bool Read32(uint32_t address, uint32_t* out) const {
        const auto it = Words.find(address);
        if (it == Words.end()) return false;
        *out = it->second;
        return true;
    }

    bool Write32(uint32_t address, uint32_t value) {
        if (FailWrites) return false;
        Words[address] = value;
        return true;
    }

    bool WriteHostBytes(uint32_t address, std::span<const uint8_t> bytes) {
        if (FailWrites || bytes.size() != 4U) return false;
        uint32_t word = 0U;
        std::memcpy(&word, bytes.data(), 4U);
        Words[address] = word;
        return true;
    }
};

struct FakeGuestState {
    std::array<uint32_t, 16> r{};
};

constexpr uint32_t kTopDisplay = 0x15901000U;
constexpr uint32_t kStackTop = 0x10004000U;
constexpr uint32_t kCallerLr = 0x001CF500U;

FakeMemory MakeBuildImage(size_t buildIndex) {
    FakeMemory mem;
    const auto& build = CtrWidescreenFrustum::kKnownBuilds[buildIndex];
    for (const auto& [addr, word] : build.Signature) {
        mem.Words[addr] = word;
    }
    mem.Words[build.VtableSlot] = build.ExecutePc;
    mem.Words[build.FrustumProjVtableSlot3] = build.DoUpdateDeviceMatrixPc;
    mem.Words[build.TopDisplayGlobalPtr] = kTopDisplay;
    mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayLeftOffset] = std::bit_cast<uint32_t>(0.0F);
    mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayBottomOffset] = std::bit_cast<uint32_t>(0.0F);
    mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayRightOffset] = std::bit_cast<uint32_t>(400.0F);
    mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayTopOffset] = std::bit_cast<uint32_t>(240.0F);
    return mem;
}

} // namespace

int main() {
    // 1. EUR/JPN and USA builds both patch vtable[0], widen right during
    //    ClippingDirector::execute, and restore exact 400.0f bits on return.
    for (size_t idx = 0; idx < CtrWidescreenFrustum::kKnownBuilds.size(); ++idx) {
        const auto& build = CtrWidescreenFrustum::kKnownBuilds[idx];
        FakeMemory mem = MakeBuildImage(idx);
        CtrWidescreenFrustum hook;

        const float factor = 16.0F / 15.0F;
        hook.Update(mem, factor);
        Require(hook.GetStats().SignatureMatches, "known build signature matched");
        Require(hook.GetStats().Patched, "vtable patched when wideFactor > 1");
        Require(hook.GetStats().PatchWrites == 1U, "exactly one patch write");
        Require(mem.Words[build.VtableSlot] == CtrWidescreenFrustum::kPreHookPc,
                "vtable slot redirected to kPreHookPc");

        // Second Update with same factor is a no-op.
        hook.Update(mem, factor);
        Require(hook.GetStats().PatchWrites == 1U, "idempotent update does not rewrite vtable");

        // Pre-hook execution.
        FakeGuestState state{};
        state.r[0] = 0x15920000U; // ClippingDirector*
        state.r[13] = kStackTop;
        state.r[14] = kCallerLr;
        state.r[15] = CtrWidescreenFrustum::kPreHookPc;

        uint32_t nextPc = 0U;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kPreHookPc, state, mem, &nextPc),
                "pre-hook handled");
        Require(nextPc == build.ExecutePc && state.r[15] == build.ExecutePc,
                "pre-hook branches to real ClippingDirector::execute");
        Require(state.r[14] == CtrWidescreenFrustum::kPostHookPc,
                "pre-hook sets lr to kPostHookPc");
        Require(state.r[13] == kStackTop - CtrWidescreenFrustum::kFrameBytes,
                "pre-hook pushes 16-byte aligned guest frame");
        Require((state.r[13] & 7U) == 0U, "guest stack stays 8-byte AAPCS aligned");

        const float widenedRight = std::bit_cast<float>(
            mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayRightOffset]);
        const float expectedRight =
            400.0F * factor * CtrWidescreenFrustum::kShadowOverscanFactor;
        Require(std::fabs(widenedRight - expectedRight) < 1.0e-3F,
                "TopDisplay.right widened by wideFactor * kShadowOverscanFactor inside ClippingDirector::execute");
        Require(widenedRight > 400.0F * factor,
                "TopDisplay.right includes horizontal shadow overscan beyond exact 16:9");

        // Post-hook execution (simulates ClippingDirector::execute returning via lr).
        state.r[15] = CtrWidescreenFrustum::kPostHookPc;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kPostHookPc, state, mem, &nextPc),
                "post-hook handled");
        Require(nextPc == kCallerLr && state.r[15] == kCallerLr,
                "post-hook returns to original caller lr");
        Require(state.r[13] == kStackTop, "post-hook restores original sp");
        Require(mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayRightOffset] ==
                    std::bit_cast<uint32_t>(400.0F),
                "post-hook restores exact 400.0f bits");
        Require(hook.GetStats().HookCalls == 1U && hook.GetStats().HookReturns == 1U,
                "hook call and return counters incremented");

        // Disabling widescreen restores the original vtable slot.
        hook.Update(mem, 1.0F);
        Require(!hook.GetStats().Patched, "unpatched when wideFactor == 1");
        Require(mem.Words[build.VtableSlot] == build.ExecutePc,
                "original vtable slot restored");
    }

    // 2. Savestate reload: restored memory containing kPreHookPc is recognized
    //    and cleanly restored if widescreen is now off.
    {
        FakeMemory mem = MakeBuildImage(0U);
        const auto& build = CtrWidescreenFrustum::kKnownBuilds[0];
        mem.Words[build.VtableSlot] = CtrWidescreenFrustum::kPreHookPc;
        CtrWidescreenFrustum hook;
        hook.Update(mem, 1.0F);
        Require(hook.GetStats().SignatureMatches, "already-patched image still matches build");
        Require(mem.Words[build.VtableSlot] == build.ExecutePc,
                "stale kPreHookPc restored to ExecutePc when widescreen is off");
    }

    // 3. Unknown / other-game image is never modified.
    {
        FakeMemory mem;
        mem.Words[0x003D6600U] = 0xDEADBEEFU;
        CtrWidescreenFrustum hook;
        hook.Update(mem, 16.0F / 15.0F);
        Require(!hook.GetStats().SignatureMatches && !hook.GetStats().Patched,
                "unknown title stays unpatched");
        Require(mem.Words[0x003D6600U] == 0xDEADBEEFU, "unknown title memory untouched");
    }

    // 4. Null TopDisplay pointer (early boot) passes straight through without stack push.
    {
        FakeMemory mem = MakeBuildImage(0U);
        const auto& build = CtrWidescreenFrustum::kKnownBuilds[0];
        mem.Words[build.TopDisplayGlobalPtr] = 0U;
        CtrWidescreenFrustum hook;
        hook.Update(mem, 16.0F / 15.0F);
        FakeGuestState state{};
        state.r[13] = kStackTop;
        state.r[14] = kCallerLr;
        uint32_t nextPc = 0U;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kPreHookPc, state, mem, &nextPc),
                "passthrough handled");
        Require(nextPc == build.ExecutePc && state.r[13] == kStackTop && state.r[14] == kCallerLr,
                "passthrough preserves sp and lr");
        Require(hook.GetStats().PassthroughCalls == 1U, "passthrough counter incremented");
    }

    // 5. Zoomed-out (Far / Very far) 3-axis frustum expansion via
    //    sead::FrustumProjection::vtable[3] (kAfterFrustumUpdatePc): widens
    //    tanHalfFovX, tanHalfFovY, recomputes secants, scales mFar, ignores
    //    unrelated callers, and restores both vtables cleanly on disable.
    for (size_t idx = 0; idx < CtrWidescreenFrustum::kKnownBuilds.size(); ++idx) {
        const auto& build = CtrWidescreenFrustum::kKnownBuilds[idx];
        FakeMemory mem = MakeBuildImage(idx);
        constexpr uint32_t kSceneHolder = 0x15902000U;
        constexpr uint32_t kCamHolder = 0x15903000U;
        constexpr uint32_t kStereoCam = 0x15904000U;
        constexpr uint32_t kClippingJudge = 0x15905000U;
        constexpr uint32_t kFrustum = 0x15906000U;
        mem.Words[kTopDisplay + CtrWidescreenFrustum::kAppSceneHolderOffset] = kSceneHolder;
        mem.Words[kSceneHolder + CtrWidescreenFrustum::kSceneCameraHolderOffset] = kCamHolder;
        mem.Words[kCamHolder + CtrWidescreenFrustum::kCameraHolderStereoCamOffset] = kStereoCam;
        mem.Words[kStereoCam + 0U] = build.FrustumProjVtable;
        mem.Words[kStereoCam + 4U] = 0U;
        mem.Words[kClippingJudge + 0U] = kFrustum;
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumTanHalfFovXOffset] = std::bit_cast<uint32_t>(0.55F);
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumSecHalfFovXOffset] = std::bit_cast<uint32_t>(std::sqrt(1.0F + 0.55F * 0.55F));
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumTanHalfFovYOffset] = std::bit_cast<uint32_t>(0.33F);
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumSecHalfFovYOffset] = std::bit_cast<uint32_t>(std::sqrt(1.0F + 0.33F * 0.33F));
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumNearOffset] = std::bit_cast<uint32_t>(300.0F);
        mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumFarOffset] = std::bit_cast<uint32_t>(2000.0F);

        CtrWidescreenFrustum hook;
        const float horiz = (16.0F / 15.0F) / 0.78F;
        const float vert = 1.0F / 0.78F;
        const float farMul = 1.84F;
        hook.Update(mem, horiz, vert, farMul);
        Require(hook.GetStats().Patched && hook.GetStats().FrustumHookPatched,
                "both vtables patched when zoomed out");
        Require(mem.Words[build.FrustumProjVtableSlot3] == CtrWidescreenFrustum::kAfterFrustumUpdatePc,
                "FrustumProjection::vtable[3] redirected to kAfterFrustumUpdatePc");

        // Pre-hook marks stereoCam->mDeviceDirty (+0x05) without touching TopDisplay.right.
        FakeGuestState state{};
        state.r[13] = kStackTop;
        state.r[14] = kCallerLr;
        uint32_t nextPc = 0U;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kPreHookPc, state, mem, &nextPc),
                "zoomed-out pre-hook handled");
        Require(nextPc == build.ExecutePc && state.r[13] == kStackTop && state.r[14] == kCallerLr,
                "zoomed-out pre-hook tail-branches without stack frame");
        Require((mem.Words[kStereoCam + 4U] & 0x00000100U) != 0U,
                "zoomed-out pre-hook marks stereoCam mDeviceDirty");
        Require(mem.Words[kTopDisplay + CtrWidescreenFrustum::kTopDisplayRightOffset] ==
                    std::bit_cast<uint32_t>(400.0F),
                "TopDisplay.right stays untouched to avoid double-scaling tanHalfFovX");

        // Unrelated caller of vtable[3] passes straight through without mutating mFrustum.
        FakeGuestState other{};
        other.r[13] = kStackTop - 16U;
        other.r[14] = 0x00123456U;
        mem.Words[other.r[13] + 0U] = kClippingJudge;
        mem.Words[other.r[13] + 12U] = 0x00123456U;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kAfterFrustumUpdatePc, other, mem, &nextPc),
                "unrelated vtable[3] caller handled");
        Require(nextPc == build.DoUpdateDeviceMatrixPc && hook.GetStats().FrustumPatchCalls == 0U,
                "unrelated caller tail-branches without patching mFrustum");

        // ClippingJudge::update -> getDeviceProjMatrix caller patches tanX/secX/tanY/secY/mFar.
        FakeGuestState judge{};
        judge.r[13] = kStackTop - 16U;
        judge.r[14] = build.GetDeviceProjRetPc;
        mem.Words[judge.r[13] + 0U] = kClippingJudge;
        mem.Words[judge.r[13] + 12U] = build.JudgeUpdateAfterProjPc;
        Require(hook.ExecuteHook(CtrWidescreenFrustum::kAfterFrustumUpdatePc, judge, mem, &nextPc),
                "ClippingJudge vtable[3] caller handled");
        Require(nextPc == build.DoUpdateDeviceMatrixPc && hook.GetStats().FrustumPatchCalls == 1U,
                "ClippingJudge caller patches mFrustum and tail-branches to DoUpdateDeviceMatrix");
        const float expectedTanX = 0.55F * horiz * CtrWidescreenFrustum::kShadowOverscanFactor;
        const float expectedTanY = 0.33F * vert * CtrWidescreenFrustum::kShadowOverscanFactor;
        Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumTanHalfFovXOffset]) - expectedTanX) < 1e-4F,
                "tanHalfFovX scaled");
        Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumSecHalfFovXOffset]) - std::sqrt(1.0F + expectedTanX * expectedTanX)) < 1e-4F,
                "secHalfFovX recomputed");
        Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumTanHalfFovYOffset]) - expectedTanY) < 1e-4F,
                "tanHalfFovY scaled");
        Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumSecHalfFovYOffset]) - std::sqrt(1.0F + expectedTanY * expectedTanY)) < 1e-4F,
                "secHalfFovY recomputed");
        Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumFarOffset]) - 2000.0F * farMul) < 1e-2F,
                "mFar scaled");

        // Returning to Normal (vert=1, far=1) unpatches vtable[3] while keeping 16:9 vtable[0].
        hook.Update(mem, 16.0F / 15.0F, 1.0F, 1.0F);
        Require(hook.GetStats().Patched && !hook.GetStats().FrustumHookPatched,
                "vtable[3] unpatched when vert/far return to 1.0");
        Require(mem.Words[build.FrustumProjVtableSlot3] == build.DoUpdateDeviceMatrixPc,
                "original FrustumProjection::vtable[3] restored");

        // Course extended far-clip (4.5x Normal -> 9000, 6.0x zoomed -> 12000) patches mFar cleanly.
        for (const float extFar : {4.5F, 6.0F}) {
            mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumFarOffset] = std::bit_cast<uint32_t>(2000.0F);
            hook.Update(mem, 16.0F / 15.0F, 1.0F, extFar);
            Require(hook.GetStats().FrustumHookPatched &&
                        std::fabs(hook.GetStats().FarFactor - extFar) < 1e-4F,
                    "extended course farFactor accepted");
            FakeGuestState extJudge{};
            extJudge.r[13] = kStackTop - 16U;
            extJudge.r[14] = build.GetDeviceProjRetPc;
            mem.Words[extJudge.r[13] + 0U] = kClippingJudge;
            mem.Words[extJudge.r[13] + 12U] = build.JudgeUpdateAfterProjPc;
            Require(hook.ExecuteHook(CtrWidescreenFrustum::kAfterFrustumUpdatePc, extJudge, mem, &nextPc),
                    "extended farFactor ClippingJudge call handled");
            Require(std::fabs(std::bit_cast<float>(mem.Words[kFrustum + CtrWidescreenFrustum::kFrustumFarOffset]) -
                              2000.0F * extFar) < 1e-1F,
                    "extended farFactor writes expected mFar");
        }
    }

    if (gFailures == 0) {
        std::printf("ctr_widescreen_frustum_tests: all passed\n");
    }
    return gFailures == 0 ? 0 : 1;
}
