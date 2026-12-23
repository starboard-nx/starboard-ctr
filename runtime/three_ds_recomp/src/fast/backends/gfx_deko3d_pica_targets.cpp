// deko3d PICA render targets and display images (Switch). See
// gfx_deko3d_pica_targets.h.
#if defined(__SWITCH__)
#include "gfx_deko3d_pica_targets.h"
#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/pica_ab_cycle.h"
#include "fast/renderer3ds/pica_framebuffer_encode.h"

#include "fast/backends/gl_pica_dynamic_scale.h"
#include "fast/sm3dl/scene_presentation_policy.h"
#include "fast/sm3dl/pica_texture_predecode.h"
#include "gfx_opengl_pica_residency.h"
#include "gfx_opengl_pica_scale.h"
#include "sm3dl/renderer/pica_texture_decode.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

namespace Fast::Deko3d {
namespace {

struct ImagePlacement {
    DkImageLayout Layout{};
    uint32_t Offset = 0;
};

DkImageLayout MakeLayout(DkDevice device, DkImageFormat format, uint32_t flags, uint32_t width, uint32_t height) {
    DkImageLayoutMaker maker;
    dkImageLayoutMakerDefaults(&maker, device);
    maker.flags = flags;
    maker.format = format;
    maker.dimensions[0] = width;
    maker.dimensions[1] = height;
    // Heights 6 to 8: the block deko3d sizes the image with (PicaDekoTileHeightShift).
    if (PicaDekoTileHeightShift(height) != PicaDekoDefaultTileHeightShift(height)) {
        maker.flags |= DkImageFlags_CustomTileSize;
        maker.tileSize = static_cast<DkTileSize>(PicaDekoTileHeightShift(height));
    }
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &maker);
    return layout;
}

// Lays images out one after the other in a block; false when it overflows.
bool Place(std::initializer_list<ImagePlacement*> images, uint64_t& total) {
    uint64_t offset = 0U;
    for (ImagePlacement* image : images) {
        const uint32_t alignment = dkImageLayoutGetAlignment(&image->Layout);
        offset = (offset + alignment - 1U) / alignment * alignment;
        image->Offset = static_cast<uint32_t>(offset);
        offset += dkImageLayoutGetSize(&image->Layout);
        if (offset > 0x7FFFFFFFULL) {
            return false;
        }
    }
    total = offset;
    return true;
}

constexpr uint32_t kDefaultRenderFlags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine;
} // namespace

bool PicaTargets::Init(Device& device, PicaResources& resources, float scale, float widescreenFactor) {
    mDevice = &device;
    mResources = &resources;
    // Enable Maxwell ROP delta colour compression by default on both handheld
    // (460.8 MHz GPU) and docked (768 MHz GPU) to cut colour target bandwidth
    // across all Switch models; config/deko3d_fb_compression containing "0"
    // disables it explicitly.
    mRenderFlags = kDefaultRenderFlags | DkImageFlags_HwCompression;
    if (std::FILE* comp = std::fopen(SwitchPath("config/deko3d_fb_compression").c_str(), "rb")) {
        const int first = std::fgetc(comp);
        std::fclose(comp);
        mCompressionFile = first != '0' ? 1 : 0;
        if (first == '0') {
            mRenderFlags &= ~DkImageFlags_HwCompression;
        }
    }
    if (std::FILE* blitBar = std::fopen(SwitchPath("config/deko3d_blit_barrier").c_str(), "rb")) {
        const int first = std::fgetc(blitBar);
        std::fclose(blitBar);
        mBlitBarrier = first != '0';
    }
    if (std::FILE* cap = std::fopen(SwitchPath("config/deko3d_target_cap").c_str(), "rb")) {
        mTargetCap = std::fgetc(cap) != '0';
        std::fclose(cap);
    }
    {
        const auto policy = PicaGlResidency::RenderTargetPolicy();
        Log("targets: idle cap %s (above %llu MiB or %llu targets, idle %llu frames or more)",
            mTargetCap ? "on" : "off (config/deko3d_target_cap)",
            static_cast<unsigned long long>(policy.BudgetBytes >> 20),
            static_cast<unsigned long long>(policy.MaxEntries),
            static_cast<unsigned long long>(policy.MinIdleFrames));
    }
    mCompressionConfigured = (mRenderFlags & DkImageFlags_HwCompression) != 0U;
    mScale = std::max(scale, 1.0F);
    mWidescreenFactor = std::max(widescreenFactor, 1.0F);
    Log("targets: resolution scale %.2f, widescreen factor %.3f, fb compression %s", static_cast<double>(mScale),
        static_cast<double>(mWidescreenFactor), (mRenderFlags & DkImageFlags_HwCompression) != 0U ? "on" : "off");
    // Dynamic resolution lowers the configured scale, never raises it (no
    // SMAA/FXAA here, whose images would have the source's extent).
    PicaGlDynamicScale::gState.MaxScale = mScale;
    PicaGlDynamicScale::gState.Supported = mScale > 1.0F;
    return true;
}

float PicaTargets::NamespaceScale(uint64_t targetNamespace) const noexcept {
    if (const auto found = mNamespaceScales.find(targetNamespace); found != mNamespaceScales.end()) {
        return found->second;
    }
    return mScale;
}

bool PicaTargets::SetNamespaceScale(uint64_t targetNamespace, float scale) {
    const float clamped = std::clamp(scale, 1.0F, 16.0F);
    if (std::fabs(NamespaceScale(targetNamespace) - clamped) < 1.0e-4F) {
        return true;
    }
    if (std::fabs(clamped - mScale) < 1.0e-4F) {
        mNamespaceScales.erase(targetNamespace);
    } else {
        mNamespaceScales[targetNamespace] = clamped;
    }
    InvalidateTargetL1();
    for (auto it = mTargets.begin(); it != mTargets.end();) {
        if (it->first.Namespace == targetNamespace) {
            (void)RetireTarget(it->second);
            it = mTargets.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = mDepthTargets.begin(); it != mDepthTargets.end();) {
        if (it->first.Namespace == targetNamespace) {
            if (it->second.Memory != nullptr) {
                mRetired.push_back({{it->second.Memory, {}}, PicaResources::kMaxImages, mFrame});
                it->second.Memory = nullptr;
            }
            mStats.LiveTargetBytes -= std::min(mStats.LiveTargetBytes, it->second.Bytes);
            it = mDepthTargets.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = mDirectRttSnapshots.begin(); it != mDirectRttSnapshots.end();) {
        if (it->first.Namespace == targetNamespace) {
            if (it->second.Allocation.Valid()) {
                mRetired.push_back({it->second.Allocation, it->second.ImageSlot, mFrame});
            }
            it = mDirectRttSnapshots.erase(it);
        } else {
            ++it;
        }
    }
    RebuildColorAddressFilter();
    for (auto it = mDisplays.begin(); it != mDisplays.end();) {
        if (it->first.first == targetNamespace) {
            if (it->second.Allocation.Valid()) {
                mRetired.push_back({it->second.Allocation, it->second.ImageSlot, mFrame});
            }
            it = mDisplays.erase(it);
        } else {
            ++it;
        }
    }
    return true;
}

void PicaTargets::SetDocked(bool docked) {
    if (mCompressionFile >= 0) return;  // the file decides
    if (mCompressionConfigured) return;
    mCompressionConfigured = true;
    // BeginFrame turns the flag and makes the top-screen targets again.
    Log("targets: fb compression on by default (%s)", docked ? "docked" : "handheld");
}

void PicaTargets::ReconfigureScale(float scale, float widescreenFactor, bool preserveDisplays) {
    mScale = std::max(scale, 1.0F);
    mWidescreenFactor = std::max(widescreenFactor, 1.0F);
    PicaGlDynamicScale::gState.MaxScale = mScale;
    PicaGlDynamicScale::gState.Supported = mScale > 1.0F;
    Reset(preserveDisplays);
}

void PicaTargets::DestroyTarget(PicaTarget& target) noexcept {
    if (target.Memory != nullptr) {
        dkMemBlockDestroy(target.Memory);
        target.Memory = nullptr;
    }
    if (mResources != nullptr) {
        mResources->FreeImageSlot(target.ColorSlot);
    }
    target.ColorSlot = PicaResources::kMaxImages;
    if (target.FxaaAltMemory != nullptr) {
        dkMemBlockDestroy(target.FxaaAltMemory);
        target.FxaaAltMemory = nullptr;
    }
    if (mResources != nullptr) {
        mResources->FreeImageSlot(target.FxaaAltSlot);
    }
    target.FxaaAltSlot = PicaResources::kMaxImages;
    const uint64_t totalBytes = target.Bytes + target.FxaaAltBytes;
    mStats.LiveTargetBytes -= std::min(mStats.LiveTargetBytes, totalBytes);
    target.Bytes = 0U;
    target.FxaaAltBytes = 0U;
    target.FxaaAltWidth = 0U;
    target.FxaaAltHeight = 0U;
}

uint64_t PicaTargets::RetireTarget(PicaTarget& target) {
    if (target.Memory != nullptr || target.ColorSlot < PicaResources::kMaxImages) {
        mRetired.push_back({{target.Memory, {}}, target.ColorSlot, mFrame});
        target.Memory = nullptr;
        target.ColorSlot = PicaResources::kMaxImages;
    }
    if (target.FxaaAltMemory != nullptr || target.FxaaAltSlot < PicaResources::kMaxImages) {
        mRetired.push_back({{target.FxaaAltMemory, {}}, target.FxaaAltSlot, mFrame});
        target.FxaaAltMemory = nullptr;
        target.FxaaAltSlot = PicaResources::kMaxImages;
    }
    const uint64_t totalBytes = target.Bytes + target.FxaaAltBytes;
    mStats.LiveTargetBytes -= std::min(mStats.LiveTargetBytes, totalBytes);
    target.Bytes = 0U;
    target.FxaaAltBytes = 0U;
    target.FxaaAltWidth = 0U;
    target.FxaaAltHeight = 0U;
    return totalBytes;
}

void PicaTargets::DestroyDepthTarget(PicaDepthTarget& depth) noexcept {
    if (depth.Memory != nullptr) {
        dkMemBlockDestroy(depth.Memory);
        depth.Memory = nullptr;
    }
}

void PicaTargets::RebuildColorAddressFilter() noexcept {
    uint64_t mask = 0U;
    for (const auto& [key, target] : mTargets) {
        if (key.ColorAddress != 0U) {
            mask |= PicaColorAddressBloomMask(key.ColorAddress);
        }
    }
    mColorAddressFilter = mask;
}

void PicaTargets::RetireCopySurface(uint64_t identity) {
    const auto found = mCopySurfaces.find(identity);
    if (found == mCopySurfaces.end()) {
        return;
    }
    for (auto derived = mDerivedCopies.begin(); derived != mDerivedCopies.end();) {
        const auto& producers = derived->second.ProducerIdentities;
        if (std::find(producers.begin(), producers.end(), identity) != producers.end()) {
            mRetired.push_back({derived->second.Allocation, derived->second.ImageSlot, derived->second.LastUsedFrame});
            derived = mDerivedCopies.erase(derived);
        } else {
            ++derived;
        }
    }
    const uint64_t lastFrame = std::max(found->second.Meta.CapturedFrame, found->second.Meta.LastUsedFrame);
    mRetired.push_back({found->second.Allocation, found->second.ImageSlot, lastFrame});
    for (auto producer = mCopyProducers.begin(); producer != mCopyProducers.end();) {
        if (producer->second == identity) {
            producer = mCopyProducers.erase(producer);
        } else {
            ++producer;
        }
    }
    mCopySurfaces.erase(found);
}

void PicaTargets::Reset(bool preserveDisplays) noexcept {
    for (auto& [key, target] : mTargets) {
        DestroyTarget(target);
    }
    mTargets.clear();
    for (auto& [key, depth] : mDepthTargets) {
        DestroyDepthTarget(depth);
    }
    mDepthTargets.clear();
    InvalidateTargetL1();
    if (preserveDisplays) {
        for (auto& [key, display] : mDisplays) {
            display.LastCopy = {};
        }
    } else {
        for (auto& [key, display] : mDisplays) {
            if (mResources != nullptr) {
                mResources->FreeImageBlock(display.Allocation);
                mResources->FreeImageSlot(display.ImageSlot);
            }
        }
        mDisplays.clear();
    }
    for (auto& [identity, surface] : mCopySurfaces) {
        if (mResources != nullptr) {
            mResources->FreeImageBlock(surface.Allocation);
            mResources->FreeImageSlot(surface.ImageSlot);
        }
    }
    mCopySurfaces.clear();
    mCopyProducers.clear();
    mHandledRawCopies.clear();
    mCopyPins.Clear();
    for (auto& [identity, derived] : mDerivedCopies) {
        if (mResources != nullptr) {
            mResources->FreeImageBlock(derived.Allocation);
            mResources->FreeImageSlot(derived.ImageSlot);
        }
    }
    mDerivedCopies.clear();
    for (auto& [key, snapshot] : mDirectRttSnapshots) {
        if (mResources != nullptr) {
            mResources->FreeImageBlock(snapshot.Allocation);
            mResources->FreeImageSlot(snapshot.ImageSlot);
        }
    }
    mDirectRttSnapshots.clear();
    mColorAddressFilter = 0U;
    for (const Retired& retired : mRetired) {
        if (mResources != nullptr) {
            mResources->FreeImageBlock(retired.Allocation);
            mResources->FreeImageSlot(retired.ImageSlot);
        }
    }
    mRetired.clear();
    mStats.TargetBytes = 0;
    mStats.LiveTargetBytes = 0;
}

void PicaTargets::Shutdown() noexcept {
    Reset();
    mNamespaceScales.clear();
    mDevice = nullptr;
    mResources = nullptr;
}

void PicaTargets::BeginFrame(uint64_t frame) {
    mFrame = frame;
    if (frame >= kFramesInFlight && !mCopySurfaces.empty()) {
        std::vector<uint64_t> retiredCopies;
        PicaRawCopy::CollectRetiredCopySurfaces(mCopySurfaces, mCopyPins, mHandledRawCopies, frame - kFramesInFlight,
                                                retiredCopies);
        for (const uint64_t identity : retiredCopies) {
            RetireCopySurface(identity);
        }
    }
    for (auto derived = mDerivedCopies.begin(); derived != mDerivedCopies.end();) {
        if (derived->second.LastUsedFrame + 120U < frame) {
            mRetired.push_back({derived->second.Allocation, derived->second.ImageSlot, derived->second.LastUsedFrame});
            derived = mDerivedCopies.erase(derived);
        } else {
            ++derived;
        }
    }
    for (auto snap = mDirectRttSnapshots.begin(); snap != mDirectRttSnapshots.end();) {
        if (snap->second.LastUsedFrame + 120U < frame) {
            mRetired.push_back({snap->second.Allocation, snap->second.ImageSlot, snap->second.LastUsedFrame});
            snap = mDirectRttSnapshots.erase(snap);
        } else {
            ++snap;
        }
    }
    // BeginFrame waited for the slot of frame - kFramesInFlight: anything
    // retired at or before it is no longer read.
    auto keep = mRetired.begin();
    for (auto it = mRetired.begin(); it != mRetired.end(); ++it) {
        if (it->Frame + kFramesInFlight <= frame) {
            mResources->FreeImageBlock(it->Allocation);
            mResources->FreeImageSlot(it->ImageSlot);
        } else {
            *keep++ = *it;
        }
    }
    mRetired.erase(keep, mRetired.end());
    EvictIdleTargets();
    // Comparison cycle (pica_ab_cycle.h): colour compression turned for the
    // top-screen targets. They are made again (cleared) with the other flag
    // at their next use; every picture clears and redraws them anyway.
    const bool wantCompression =
        mCompressionConfigured != PicaAbCycle::Toggled(PicaAbCycle::kFbCompression);
    if (wantCompression != ((mRenderFlags & DkImageFlags_HwCompression) != 0U)) {
        mRenderFlags ^= DkImageFlags_HwCompression;
        InvalidateTargetL1();
        for (auto it = mTargets.begin(); it != mTargets.end();) {
            if (it->first.Width == Sm3dl::NativeTopScreenTargetWidth() && it->first.Height == kTopScreenPhysicalHeight) {
                (void)RetireTarget(it->second);
                it = mTargets.erase(it);
            } else {
                ++it;
            }
        }
        RebuildColorAddressFilter();
        Log("targets: fb compression %s (top-screen targets made again)", wantCompression ? "on" : "off");
    }
}

void PicaTargets::EvictIdleTargets() {
    const auto policy = PicaGlResidency::RenderTargetPolicy();
    const bool overBudget = mStats.LiveTargetBytes > policy.BudgetBytes;
    if (!mTargetCap || (!overBudget && mTargets.size() <= policy.MaxEntries && mDepthTargets.size() <= policy.MaxEntries)) {
        return;
    }
    mTargetEvictions.clear();
    mDepthEvictions.clear();
    if (overBudget || mTargets.size() > policy.MaxEntries) {
        PicaGlResidency::CollectEvictions(mTargets, mFrame, mStats.LiveTargetBytes, policy, mTargetEvictions);
    }
    if (overBudget || mDepthTargets.size() > policy.MaxEntries) {
        PicaGlResidency::CollectEvictions(mDepthTargets, mFrame, mStats.LiveTargetBytes, policy, mDepthEvictions);
    }
    if (mTargetEvictions.empty() && mDepthEvictions.empty()) {
        return;
    }
    InvalidateTargetL1();
    uint64_t freedBytes = 0U;
    for (const PicaColorTargetKey& key : mTargetEvictions) {
        const auto found = mTargets.find(key);
        if (found == mTargets.end()) {
            continue;
        }
        // Released once the frames in flight that may read it are done.
        freedBytes += RetireTarget(found->second);
        mTargets.erase(found);
        ++mStats.TargetsEvicted;
    }
    for (const PicaDepthTargetKey& key : mDepthEvictions) {
        const auto found = mDepthTargets.find(key);
        if (found == mDepthTargets.end()) {
            continue;
        }
        if (found->second.Memory != nullptr) {
            mRetired.push_back({{found->second.Memory, {}}, PicaResources::kMaxImages, mFrame});
            found->second.Memory = nullptr;
        }
        freedBytes += found->second.Bytes;
        mStats.LiveTargetBytes -= std::min(mStats.LiveTargetBytes, found->second.Bytes);
        mDepthTargets.erase(found);
        ++mStats.TargetsEvicted;
    }
    if (!mTargetEvictions.empty()) {
        RebuildColorAddressFilter();
    }
    Log("targets: idle cap released %zu colour + %zu depth targets (%llu MiB), %zu colour + %zu depth live (%llu MiB)",
        mTargetEvictions.size(), mDepthEvictions.size(), static_cast<unsigned long long>(freedBytes >> 20),
        mTargets.size(), mDepthTargets.size(), static_cast<unsigned long long>(mStats.LiveTargetBytes >> 20));
}

PicaTarget* PicaTargets::Get(const PicaColorTargetKey& key, bool* created) {
    if (created != nullptr) {
        *created = false;
    }
    if (mLastTargetValid && mLastTargetKey == key) {
        mLastTarget->LastUsedFrame = mFrame;
        return mLastTarget;
    }
    if (const auto found = mTargets.find(key); found != mTargets.end()) {
        mLastTargetKey = key;
        mLastTarget = &found->second;
        mLastTargetValid = true;
        mLastTarget->LastUsedFrame = mFrame;
        return mLastTarget;
    }
    PicaTarget target;
    const float nsScale = NamespaceScale(key.Namespace);
    target.Extent = PlanPicaTargetExtent(key.Width, key.Height, nsScale, mWidescreenFactor,
                                         Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
    ImagePlacement color{MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, mRenderFlags, target.Extent.Width,
                                    target.Extent.Height)};
    uint64_t bytes = 0U;
    if (!Place({&color}, bytes) ||
        (target.Memory = mDevice->MakeBlock(static_cast<uint32_t>(bytes),
                                            DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "render target")) ==
            nullptr) {
        if (mStats.Failures++ < 10U) {
            Log("targets: no memory for a %ux%u colour target (%zu live, %llu MiB)", target.Extent.Width,
                target.Extent.Height, mTargets.size(), static_cast<unsigned long long>(mStats.LiveTargetBytes >> 20));
        }
        return nullptr;
    }
    target.Alloc = target.Extent;
    target.DynamicEligible =
        key.Width == Sm3dl::NativeTopScreenTargetWidth() && key.Height == kTopScreenPhysicalHeight;
    target.Id = mNextId++;
    target.Bytes = bytes;
    target.LastUsedFrame = mFrame;
    mStats.TargetBytes += bytes;
    mStats.LiveTargetBytes += bytes;
    mStats.PeakLiveTargetBytes = std::max(mStats.PeakLiveTargetBytes, mStats.LiveTargetBytes);
    ++mStats.TargetsCreated;
    auto& stored = mTargets.emplace(key, target).first->second;
    if (key.ColorAddress != 0U) {
        mColorAddressFilter |= PicaColorAddressBloomMask(key.ColorAddress);
    }
    // Images and views only after the copy into the map: a DkImageView keeps a
    // pointer to its DkImage, and views built on the local pointed at the stack
    // (p5/p5b: Data Abort in dkCmdBufBindRenderTargets on the first draw).
    dkImageInitialize(&stored.Color, &color.Layout, stored.Memory, color.Offset);
    dkImageViewDefaults(&stored.ColorView, &stored.Color);
    stored.ColorSlot = mResources->AllocateImageSlot();
    if (stored.ColorSlot < PicaResources::kMaxImages) {
        mResources->WriteImageDescriptor(stored.ColorSlot, stored.Color);
    }
    // GL: a new target starts cleared (colour 0).
    DkCmdBuf cmd = mDevice->Cmd();
    const DkImageView* colors[] = {&stored.ColorView};
    dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
    const DkScissor scissor = {0, 0, stored.Extent.Width, stored.Extent.Height};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
    BumpTargetWrite(stored);
    if (mStats.TargetsCreated <= 32U) {
        Log("targets: colour %ux%u (native %ux%u, ns %llu, colour %08x%s), %llu KiB", stored.Extent.Width,
            stored.Extent.Height, key.Width, key.Height, static_cast<unsigned long long>(key.Namespace),
            key.ColorAddress, stored.Extent.Wide ? ", wide" : "", static_cast<unsigned long long>(bytes >> 10));
    }
    mLastTargetKey = key;
    mLastTarget = &stored;
    mLastTargetValid = true;
    if (created != nullptr) {
        *created = true;
    }
    return &stored;
}

bool PicaTargets::EnsureFxaaAlt(PicaTarget& target) {
    if (mDevice == nullptr || mResources == nullptr || target.Memory == nullptr ||
        target.Alloc.Width == 0U || target.Alloc.Height == 0U) {
        return false;
    }
    if (target.ColorSlot >= PicaResources::kMaxImages) {
        const uint32_t colorSlot = mResources->AllocateImageSlot();
        if (colorSlot >= PicaResources::kMaxImages) {
            if (mStats.Failures++ < 10U) {
                Log("targets: no descriptor slot for colour target FXAA");
            }
            return false;
        }
        target.ColorSlot = colorSlot;
        mResources->WriteImageDescriptor(target.ColorSlot, target.Color);
    }
    if (target.FxaaAltMemory != nullptr && target.FxaaAltSlot < PicaResources::kMaxImages &&
        target.FxaaAltWidth == target.Alloc.Width && target.FxaaAltHeight == target.Alloc.Height) {
        return true;
    }
    if (target.FxaaAltMemory != nullptr || target.FxaaAltSlot < PicaResources::kMaxImages) {
        mRetired.push_back({{target.FxaaAltMemory, {}}, target.FxaaAltSlot, mFrame});
        target.FxaaAltMemory = nullptr;
        target.FxaaAltSlot = PicaResources::kMaxImages;
        mStats.LiveTargetBytes -= std::min(mStats.LiveTargetBytes, target.FxaaAltBytes);
        target.FxaaAltBytes = 0U;
        target.FxaaAltWidth = 0U;
        target.FxaaAltHeight = 0U;
    }
    ImagePlacement alt{MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, mRenderFlags,
                                  target.Alloc.Width, target.Alloc.Height)};
    uint64_t bytes = 0U;
    if (!Place({&alt}, bytes)) {
        ++mStats.Failures;
        return false;
    }
    const uint32_t altSlot = mResources->AllocateImageSlot();
    if (altSlot >= PicaResources::kMaxImages) {
        if (mStats.Failures++ < 10U) {
            Log("targets: no descriptor slot for %ux%u FXAA target", target.Alloc.Width, target.Alloc.Height);
        }
        return false;
    }
    DkMemBlock memory = mDevice->MakeBlock(static_cast<uint32_t>(bytes),
                                           DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "fxaa alt target");
    if (memory == nullptr) {
        mResources->FreeImageSlot(altSlot);
        if (mStats.Failures++ < 10U) {
            Log("targets: no memory for a %ux%u FXAA alt target (%zu live, %llu MiB)", target.Alloc.Width,
                target.Alloc.Height, mTargets.size(),
                static_cast<unsigned long long>(mStats.LiveTargetBytes >> 20));
        }
        return false;
    }
    target.FxaaAltMemory = memory;
    dkImageInitialize(&target.FxaaAltColor, &alt.Layout, target.FxaaAltMemory, alt.Offset);
    dkImageViewDefaults(&target.FxaaAltView, &target.FxaaAltColor);
    target.FxaaAltSlot = altSlot;
    mResources->WriteImageDescriptor(target.FxaaAltSlot, target.FxaaAltColor);
    target.FxaaAltBytes = bytes;
    target.FxaaAltWidth = target.Alloc.Width;
    target.FxaaAltHeight = target.Alloc.Height;
    mStats.TargetBytes += bytes;
    mStats.LiveTargetBytes += bytes;
    mStats.PeakLiveTargetBytes = std::max(mStats.PeakLiveTargetBytes, mStats.LiveTargetBytes);
    Log("targets: fxaa alt %ux%u, %llu KiB", target.Alloc.Width, target.Alloc.Height,
        static_cast<unsigned long long>(bytes >> 10));
    return true;
}

PicaDepthTarget* PicaTargets::GetDepth(const PicaDepthTargetKey& key, bool* created) {
    if (created != nullptr) {
        *created = false;
    }
    if (mLastDepthValid && mLastDepthKey == key) {
        mLastDepth->LastUsedFrame = mFrame;
        return mLastDepth;
    }
    if (const auto found = mDepthTargets.find(key); found != mDepthTargets.end()) {
        mLastDepthKey = key;
        mLastDepth = &found->second;
        mLastDepthValid = true;
        mLastDepth->LastUsedFrame = mFrame;
        return mLastDepth;
    }
    PicaDepthTarget depth;
    const float nsScale = NamespaceScale(key.Namespace);
    depth.Alloc = PlanPicaTargetExtent(key.Width, key.Height, nsScale, mWidescreenFactor,
                                       Sm3dl::NativeTopScreenTargetWidth(), kTopScreenPhysicalHeight);
    ImagePlacement depthPlacement{MakeLayout(mDevice->Handle(), DkImageFormat_Z24S8,
                                             DkImageFlags_UsageRender | DkImageFlags_HwCompression, depth.Alloc.Width,
                                             depth.Alloc.Height)};
    uint64_t bytes = 0U;
    if (!Place({&depthPlacement}, bytes) ||
        (depth.Memory = mDevice->MakeBlock(static_cast<uint32_t>(bytes),
                                           DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "depth target")) ==
            nullptr) {
        if (mStats.Failures++ < 10U) {
            Log("targets: no memory for a %ux%u depth target (%zu live, %llu MiB)", depth.Alloc.Width,
                depth.Alloc.Height, mDepthTargets.size(),
                static_cast<unsigned long long>(mStats.LiveTargetBytes >> 20));
        }
        return nullptr;
    }
    depth.Bytes = bytes;
    depth.LastUsedFrame = mFrame;
    mStats.TargetBytes += bytes;
    mStats.LiveTargetBytes += bytes;
    mStats.PeakLiveTargetBytes = std::max(mStats.PeakLiveTargetBytes, mStats.LiveTargetBytes);
    auto& stored = mDepthTargets.emplace(key, depth).first->second;
    dkImageInitialize(&stored.DepthStencil, &depthPlacement.Layout, stored.Memory, depthPlacement.Offset);
    dkImageViewDefaults(&stored.DepthView, &stored.DepthStencil);
    // GL: a new depth target starts cleared (depth 1, stencil 0).
    DkCmdBuf cmd = mDevice->Cmd();
    dkCmdBufBindRenderTargets(cmd, nullptr, 0, &stored.DepthView);
    const DkScissor scissor = {0, 0, stored.Alloc.Width, stored.Alloc.Height};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    dkCmdBufClearDepthStencil(cmd, true, 1.0F, 0xFF, 0);
    if (mDepthTargets.size() <= 32U) {
        Log("targets: depth %ux%u (native %ux%u, ns %llu, depth %08x%s), %llu KiB", stored.Alloc.Width,
            stored.Alloc.Height, key.Width, key.Height, static_cast<unsigned long long>(key.Namespace),
            key.DepthAddress, stored.Alloc.Wide ? ", wide" : "", static_cast<unsigned long long>(bytes >> 10));
    }
    mLastDepthKey = key;
    mLastDepth = &stored;
    mLastDepthValid = true;
    if (created != nullptr) {
        *created = true;
    }
    return &stored;
}

PicaDepthTarget* PicaTargets::FindDepth(const PicaDepthTargetKey& key) {
    if (mLastDepthValid && mLastDepthKey == key) {
        return mLastDepth;
    }
    if (const auto found = mDepthTargets.find(key); found != mDepthTargets.end()) {
        return &found->second;
    }
    return nullptr;
}

std::pair<const PicaColorTargetKey*, PicaTarget*> PicaTargets::FindColor(uint64_t targetNamespace,
                                                                         uint32_t colorAddress, uint32_t inputWidth,
                                                                         uint32_t inputHeight, uint32_t inputLineOffset,
                                                                         uint32_t outputHeight) {
    const PicaColorTargetKey* bestKey = nullptr;
    PicaTarget* best = nullptr;
    uint32_t bestTier = 0U;
    const bool matchDimensions = inputWidth != 0U && inputHeight != 0U;
    const auto order = [](const PicaColorTargetKey& key) {
        return std::tie(key.Namespace, key.ColorAddress, key.Width, key.Height, key.ColorFormat);
    };
    for (auto& [key, target] : mTargets) {
        if (key.Namespace != targetNamespace || key.ColorAddress != colorAddress) {
            continue;
        }
        const uint32_t tier = matchDimensions
                                  ? PicaTransferTargetMatchTier(key.Width, key.Height, inputWidth, inputHeight,
                                                                inputLineOffset, outputHeight)
                                  : 0U;
        const bool better =
            bestKey == nullptr || tier > bestTier ||
            (tier == bestTier &&
             (target.WriteSerial > best->WriteSerial ||
              (target.WriteSerial == best->WriteSerial && order(key) < order(*bestKey))));
        if (better) {
            bestKey = &key;
            best = &target;
            bestTier = tier;
        }
    }
    if (best != nullptr) {
        best->LastUsedFrame = mFrame;
    }
    return {bestKey, best};
}

bool PicaTargets::ApplyDynamicScale(const PicaColorTargetKey& key, PicaTarget& target) {
    if (!target.DynamicEligible) {
        return false;
    }
    const auto& dynamic = PicaGlDynamicScale::gState;
    float desired = target.Alloc.Scale;
    if (dynamic.Supported && dynamic.Requested > 0.0F) {
        desired = std::clamp(std::round(dynamic.Requested * 4.0F) / 4.0F, 1.0F, target.Alloc.Scale);
    }
    PicaGlDynamicScale::TargetPhase phase{target.Extent.Scale, target.ScaleSerial};
    const bool moved = PicaGlDynamicScale::ScaleAtDraw(phase, dynamic.FrameSerial, desired);
    target.ScaleSerial = phase.Serial;
    if (!moved) {
        return false;
    }
    if (desired == target.Alloc.Scale) {
        target.Extent = target.Alloc;
    } else {
        const auto extent = PicaGlScale::DynamicSubRectangle(key.Width, key.Height, desired, target.Alloc.Width,
                                                             target.Alloc.Height, target.Alloc.Wide,
                                                             target.Alloc.WideFactor);
        target.Extent.Width = extent.Width;
        target.Extent.Height = extent.Height;
        target.Extent.Scale = desired;
        target.Extent.ScaleY = static_cast<float>(extent.Height) / static_cast<float>(key.Height);
    }
    DkCmdBuf cmd = mDevice->Cmd();
    const DkImageView* colors[] = {&target.ColorView};
    dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
    const DkScissor scissor = {0, 0, target.Alloc.Width, target.Alloc.Height};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 1.0F);
    BumpTargetWrite(target);
    PicaGlDynamicScale::gState.Applied.fetch_add(1U, std::memory_order_relaxed);
    PicaGlDynamicScale::gState.AppliedAtDraw.fetch_add(1U, std::memory_order_relaxed);
    return true;
}

void PicaTargets::ApplyDynamicScaleAtColorClear(const PicaColorTargetKey& key, PicaTarget& target) {
    if (!target.DynamicEligible) {
        return;
    }
    const auto& dynamic = PicaGlDynamicScale::gState;
    float desired = target.Alloc.Scale;
    if (dynamic.Supported && dynamic.Requested > 0.0F) {
        desired = std::clamp(std::round(dynamic.Requested * 4.0F) / 4.0F, 1.0F, target.Alloc.Scale);
    }
    const float previous = target.Extent.Scale;
    PicaGlDynamicScale::TargetPhase phase{previous, target.ScaleSerial};
    const float chosen = PicaGlDynamicScale::ScaleAtColourClear(phase, dynamic.FrameSerial, desired);
    target.ScaleSerial = phase.Serial;
    if (chosen == previous) {
        return;
    }
    if (chosen == target.Alloc.Scale) {
        target.Extent = target.Alloc;
    } else {
        const auto extent = PicaGlScale::DynamicSubRectangle(key.Width, key.Height, chosen, target.Alloc.Width,
                                                             target.Alloc.Height, target.Alloc.Wide,
                                                             target.Alloc.WideFactor);
        target.Extent.Width = extent.Width;
        target.Extent.Height = extent.Height;
        target.Extent.Scale = chosen;
        target.Extent.ScaleY = static_cast<float>(extent.Height) / static_cast<float>(key.Height);
    }
    PicaGlDynamicScale::gState.Applied.fetch_add(1U, std::memory_order_relaxed);
}

bool PicaTargets::ApplySecondaryScale(const PicaColorTargetKey& key, PicaTarget& target) {
    if (!target.SecondaryLowerScreen || !(target.SecondaryDesiredScale > 0.0F)) {
        return false;
    }
    const float desired = std::clamp(std::round(target.SecondaryDesiredScale * 4.0F) / 4.0F, 1.0F, target.Alloc.Scale);
    if (std::abs(desired - target.Extent.Scale) < 0.01F) {
        return false;
    }
    if (desired >= target.Alloc.Scale - 0.01F) {
        target.Extent = target.Alloc;
    } else {
        const auto extent = PicaGlScale::DynamicSubRectangle(key.Width, key.Height, desired, target.Alloc.Width,
                                                             target.Alloc.Height, target.Alloc.Wide,
                                                             target.Alloc.WideFactor);
        target.Extent.Width = extent.Width;
        target.Extent.Height = extent.Height;
        target.Extent.Scale = desired;
        target.Extent.ScaleY = static_cast<float>(extent.Height) / static_cast<float>(key.Height);
    }
    DkCmdBuf cmd = mDevice->Cmd();
    const DkImageView* colors[] = {&target.ColorView};
    dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
    const DkScissor scissor = {0, 0, target.Alloc.Width, target.Alloc.Height};
    dkCmdBufSetScissors(cmd, 0, &scissor, 1);
    dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, 0.0F);
    BumpTargetWrite(target);
    return true;
}

PicaDisplay* PicaTargets::GetDisplay(uint64_t targetNamespace, uint32_t outputAddress, uint32_t width,
                                     uint32_t height, uint32_t allocWidth, uint32_t allocHeight) {
    auto [found, inserted] = mDisplays.try_emplace({targetNamespace, outputAddress});
    PicaDisplay& display = found->second;
    if (!inserted && display.Allocation.Valid() && display.Width == width && display.Height == height &&
        display.AllocWidth == allocWidth && display.AllocHeight == allocHeight) {
        return &display;
    }
    if (display.Allocation.Valid()) {
        mRetired.push_back({display.Allocation, display.ImageSlot, mFrame});
        display = PicaDisplay{};
    }
    const DkImageLayout layout =
        MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, mRenderFlags, allocWidth, allocHeight);
    const uint64_t bytes = dkImageLayoutGetSize(&layout);
    const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
    const uint32_t slot = mResources->AllocateImageSlot();
    if (slot >= PicaResources::kMaxImages || bytes > 0x7FFFFFFFULL ||
        !(display.Allocation = mResources->AllocateImageBlock(static_cast<uint32_t>(bytes), alignment, "display image"))
             .Valid()) {
        if (slot < PicaResources::kMaxImages) {
            mResources->FreeImageSlot(slot);
        }
        ++mStats.Failures;
        mDisplays.erase(found);
        return nullptr;
    }
    dkImageInitialize(&display.Image, &layout, display.Allocation.Memory, display.Allocation.Offset());
    dkImageViewDefaults(&display.View, &display.Image);
    display.ImageSlot = slot;
    mResources->WriteImageDescriptor(slot, display.Image);
    display.Width = width;
    display.Height = height;
    display.AllocWidth = allocWidth;
    display.AllocHeight = allocHeight;
    ++mStats.DisplaysCreated;
    Log("targets: display image %ux%u (native %ux%u, ns %llu, output %08x)", allocWidth, allocHeight, width, height,
        static_cast<unsigned long long>(targetNamespace), outputAddress);
    return &display;
}

PicaDisplay* PicaTargets::FindDisplay(uint64_t targetNamespace, uint32_t outputAddress) noexcept {
    const auto found = mDisplays.find({targetNamespace, outputAddress});
    if (found == mDisplays.end() || !found->second.Allocation.Valid()) {
        return nullptr;
    }
    return &found->second;
}

bool PicaTargets::ColorAddressShared(uint64_t targetNamespace, uint32_t colorAddress) const noexcept {
    if (colorAddress == 0U) {
        return false;
    }
    uint32_t matches = 0U;
    for (const auto& [key, target] : mTargets) {
        (void)target;
        if (key.Namespace == targetNamespace && key.ColorAddress == colorAddress) {
            if (++matches > 1U) {
                return true;
            }
        }
    }
    return false;
}

void PicaTargets::SetPinnedCopies(std::span<const Renderer3ds::PicaTextureCopyReference> copies) {
    mCopyPins.Declare(copies);
}

bool PicaTargets::PlanRawCopy(const GfxNativePicaDisplayTransferView& transfer, PicaRawCopyTargets& targets,
                              PicaRawCopy::RawCopyPlan& plan, bool& alreadyHandled, bool& needsGuestComplete,
                              std::string* error) {
    targets = {};
    alreadyHandled = false;
    needsGuestComplete = false;

    const PicaRawCopy::ProducerKey producerKey{
        transfer.RenderTargetNamespace,
        transfer.CompletionId,
        transfer.AfterDrawSubmissionId,
    };
    const auto previous = mHandledRawCopies.find({transfer.RenderTargetNamespace, transfer.OutputPhysicalAddress});
    const auto existingProducer = mCopyProducers.find(producerKey);
    if (previous != mHandledRawCopies.end() && previous->second.first == transfer.CompletionId &&
        existingProducer != mCopyProducers.end()) {
        if (const auto hit = mCopySurfaces.find(existingProducer->second); hit != mCopySurfaces.end()) {
            hit->second.Meta.LastUsedFrame = mFrame;
        }
        if (transfer.MaterializeGuest && !previous->second.second) {
            needsGuestComplete = true;
            previous->second.second = true;
        }
        alreadyHandled = true;
        return true;
    }

    std::vector<PicaRawCopy::TargetCandidate> candidates;
    std::vector<std::unordered_map<PicaColorTargetKey, PicaTarget, PicaColorTargetKeyHash>::iterator> iterators;
    candidates.reserve(mTargets.size());
    iterators.reserve(mTargets.size());
    for (auto entry = mTargets.begin(); entry != mTargets.end(); ++entry) {
        candidates.push_back({
            iterators.size(),
            entry->first.Namespace,
            entry->first.ColorAddress,
            entry->first.Width,
            entry->first.Height,
            entry->first.ColorFormat,
            entry->second.WriteSerial,
        });
        iterators.push_back(entry);
    }

    if (!PicaRawCopy::PlanRawTextureCopy(transfer, candidates, transfer.MaterializeGuest, plan, error)) {
        return false;
    }
    auto sourceEntry = iterators.at(plan.SourceTargetIndex);
    targets.SourceKey = &sourceEntry->first;
    targets.SourceTarget = &sourceEntry->second;
    sourceEntry->second.LastUsedFrame = mFrame;
    targets.DestinationUpdates.reserve(plan.DestinationUpdates.size());
    for (const auto& update : plan.DestinationUpdates) {
        auto dstEntry = iterators.at(update.TargetIndex);
        targets.DestinationUpdates.emplace_back(&dstEntry->first, &dstEntry->second);
    }
    targets.RetiredTargets.reserve(plan.RetiredTargetIndices.size());
    for (const size_t retiredIndex : plan.RetiredTargetIndices) {
        auto retiredEntry = iterators.at(retiredIndex);
        targets.RetiredTargets.emplace_back(retiredEntry->first, &retiredEntry->second);
    }
    return true;
}

bool PicaTargets::CaptureRawCopy(const GfxNativePicaDisplayTransferView& transfer, const PicaRawCopyTargets& targets,
                                 PicaRawCopy::RawCopyPlan&& plan, std::string* error) {
    if (targets.SourceKey == nullptr || targets.SourceTarget == nullptr ||
        targets.SourceTarget->Extent.Width == 0U || targets.SourceTarget->Extent.Height == 0U ||
        targets.SourceTarget->Memory == nullptr) {
        if (error != nullptr) {
            *error = "raw PICA copy source target has no image";
        }
        return false;
    }
    const PicaColorTargetKey& sourceKey = *targets.SourceKey;
    const PicaTarget& sourceTarget = *targets.SourceTarget;
    const DkImageLayout layout =
        MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, mRenderFlags, sourceTarget.Extent.Width,
                   sourceTarget.Extent.Height);
    const uint64_t bytes = dkImageLayoutGetSize(&layout);
    const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
    const uint32_t slot = mResources->AllocateImageSlot();
    PicaResources::ImageSlabBlock alloc;
    if (slot >= PicaResources::kMaxImages || bytes > 0x7FFFFFFFULL ||
        !(alloc = mResources->AllocateImageBlock(static_cast<uint32_t>(bytes), alignment, "copy surface")).Valid()) {
        if (slot < PicaResources::kMaxImages) {
            mResources->FreeImageSlot(slot);
        }
        ++mStats.Failures;
        if (error != nullptr) {
            *error = "deko3d copy surface memory";
        }
        return false;
    }

    const uint64_t identity = mNextCopyIdentity++;
    PicaCopySurface local;
    local.Allocation = alloc;
    local.ImageSlot = slot;
    local.Meta.Identity = identity;
    local.Meta.Namespace = transfer.RenderTargetNamespace;
    local.Meta.CompletionId = transfer.CompletionId;
    local.Meta.AfterDrawSubmissionId = transfer.AfterDrawSubmissionId;
    local.Meta.DestinationAddress = transfer.OutputPhysicalAddress;
    local.Meta.SourceAddress = sourceKey.ColorAddress;
    local.Meta.SourceWidth = sourceKey.Width;
    local.Meta.SourceHeight = sourceKey.Height;
    local.Meta.SourceFormat = sourceKey.ColorFormat;
    local.Meta.ImageWidth = sourceTarget.Extent.Width;
    local.Meta.ImageHeight = sourceTarget.Extent.Height;
    local.Meta.CapturedFrame = mFrame;
    local.Meta.LastUsedFrame = mFrame;
    local.Meta.Spans = std::move(plan.Spans);

    auto& stored = mCopySurfaces.emplace(identity, std::move(local)).first->second;
    dkImageInitialize(&stored.Image, &layout, stored.Allocation.Memory, stored.Allocation.Offset());
    dkImageViewDefaults(&stored.View, &stored.Image);
    mResources->WriteImageDescriptor(slot, stored.Image,
                                     !PicaRawCopy::FramebufferFormatCarriesAlpha(sourceKey.ColorFormat));

    DkCmdBuf cmd = mDevice->Cmd();
    if (mBlitBarrier) {
        dkCmdBufBarrier(cmd, DkBarrier_Fragments, 0);
    }
    const DkImageRect srcRect = {0U, 0U, 0U, sourceTarget.Extent.Width, sourceTarget.Extent.Height, 1U};
    const DkImageRect dstRect = {0U, 0U, 0U, stored.Meta.ImageWidth, stored.Meta.ImageHeight, 1U};
    dkCmdBufBlitImage(cmd, &sourceTarget.ColorView, &srcRect, &stored.View, &dstRect,
                      DkBlitFlag_FlipY | DkBlitFlag_FilterNearest, 0);
    dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_Descriptors);

    // If the raw TextureCopy writes into an existing compatible render target,
    // update that GPU attachment in-place from the immutable snapshot so
    // subsequent draws or transfers see the copied image (including self-copies).
    bool updatedAnyDestination = false;
    for (size_t i = 0U; i < plan.DestinationUpdates.size() && i < targets.DestinationUpdates.size(); ++i) {
        const PicaColorTargetKey* dstKey = targets.DestinationUpdates[i].first;
        PicaTarget* dstTarget = targets.DestinationUpdates[i].second;
        if (dstKey == nullptr || dstTarget == nullptr || dstTarget->Extent.Width == 0U ||
            dstTarget->Extent.Height == 0U || dstTarget->Memory == nullptr) {
            continue;
        }
        for (const auto& region : plan.DestinationUpdates[i].Regions) {
            const auto rect = PicaRawCopy::ScaleCopyRegionToRenderTarget(
                region, stored.Meta, dstKey->Width, dstKey->Height, dstTarget->Extent.Width,
                dstTarget->Extent.Height);
            if (rect.SourceX1 <= rect.SourceX0 || rect.SourceY1 <= rect.SourceY0 ||
                rect.DestinationX1 <= rect.DestinationX0 || rect.DestinationY1 <= rect.DestinationY0) {
                continue;
            }
            const DkImageRect uSrcRect = {rect.SourceX0, rect.SourceY0, 0U, rect.SourceX1 - rect.SourceX0,
                                          rect.SourceY1 - rect.SourceY0, 1U};
            const DkImageRect uDstRect = {rect.DestinationX0, rect.DestinationY0, 0U,
                                          rect.DestinationX1 - rect.DestinationX0,
                                          rect.DestinationY1 - rect.DestinationY0, 1U};
            dkCmdBufBlitImage(cmd, &stored.View, &uSrcRect, &dstTarget->ColorView, &uDstRect,
                              DkBlitFlag_FlipY | DkBlitFlag_FilterNearest, 0);
            updatedAnyDestination = true;
        }
        dstTarget->LastUsedFrame = mFrame;
        dstTarget->FxaaAppliedSinceClear = false;
        BumpTargetWrite(*dstTarget);
    }
    if (updatedAnyDestination) {
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_Descriptors);
    }
    // Retire stale or layout-incompatible targets overwritten by this raw copy
    // (for example an earlier offscreen RTT whose VRAM/FCRAM address was reused).
    if (!targets.RetiredTargets.empty()) {
        InvalidateTargetL1();
        for (const auto& [retiredKey, _] : targets.RetiredTargets) {
            if (const auto it = mTargets.find(retiredKey); it != mTargets.end()) {
                (void)RetireTarget(it->second);
                mTargets.erase(it);
                ++mStats.TargetsEvicted;
            }
            if (const auto snap = mDirectRttSnapshots.find(retiredKey); snap != mDirectRttSnapshots.end()) {
                if (snap->second.Allocation.Valid()) {
                    mRetired.push_back({snap->second.Allocation, snap->second.ImageSlot, mFrame});
                }
                mDirectRttSnapshots.erase(snap);
            }
        }
        RebuildColorAddressFilter();
    }
    mDevice->Checkpoint("rawcopy", stored.Meta.ImageWidth, stored.Meta.ImageHeight);

    const PicaRawCopy::ProducerKey producerKey{
        transfer.RenderTargetNamespace,
        transfer.CompletionId,
        transfer.AfterDrawSubmissionId,
    };
    mCopyProducers[producerKey] = identity;
    mHandledRawCopies.insert_or_assign({transfer.RenderTargetNamespace, transfer.OutputPhysicalAddress},
                                       std::pair{transfer.CompletionId, transfer.MaterializeGuest});
    ++mStats.RawCopiesCaptured;
    if (mStats.RawCopiesCaptured <= 8U || !targets.DestinationUpdates.empty() || !targets.RetiredTargets.empty()) {
        static uint32_t aliasLogs = 0U;
        if (mStats.RawCopiesCaptured <= 8U || aliasLogs++ < 8U) {
            Log("targets: raw copy %llu (%ux%u, native %ux%u, ns %llu, %08x -> %08x, dst_updates=%zu, retired=%zu)",
                static_cast<unsigned long long>(transfer.CompletionId), stored.Meta.ImageWidth, stored.Meta.ImageHeight,
                sourceKey.Width, sourceKey.Height, static_cast<unsigned long long>(transfer.RenderTargetNamespace),
                transfer.InputPhysicalAddress, transfer.OutputPhysicalAddress, targets.DestinationUpdates.size(),
                targets.RetiredTargets.size());
        }
    }
    return true;
}

bool PicaTargets::ReadRawCopyBytes(uint64_t renderTargetNamespace, uint64_t completionId,
                                   uint64_t afterDrawSubmissionId, uint32_t physicalAddress,
                                   std::span<uint8_t> bytes, std::string* error) {
    if (bytes.empty()) {
        return true;
    }
    const PicaRawCopy::ProducerKey key{renderTargetNamespace, completionId, afterDrawSubmissionId};
    const auto identity = PicaRawCopy::FindCopyProducerIdentity(mCopyProducers, mCopySurfaces, key);
    if (!identity.has_value()) {
        if (error != nullptr) {
            *error = "raw PICA copy surface not found for readback";
        }
        return false;
    }
    auto& surface = mCopySurfaces.at(*identity);
    surface.Meta.LastUsedFrame = mFrame;
    if (surface.MaterializedNativeBytes.empty()) {
        const auto& meta = surface.Meta;
        if (meta.SourceWidth == 0U || meta.SourceHeight == 0U || meta.ImageWidth == 0U || meta.ImageHeight == 0U) {
            if (error != nullptr) {
                *error = "raw PICA copy surface has zero extent";
            }
            return false;
        }
        // Downscale and decompress on the GPU 2D engine to native SourceWidth x SourceHeight
        // with FlipY so rows match attachment order expected by EncodePicaFramebuffer.
        const DkImageLayout scratchLayout =
            MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, DkImageFlags_Usage2DEngine,
                       meta.SourceWidth, meta.SourceHeight);
        const uint64_t scratchBytes = dkImageLayoutGetSize(&scratchLayout);
        const uint32_t scratchAlign = dkImageLayoutGetAlignment(&scratchLayout);
        if (scratchBytes > 0x7FFFFFFFULL) {
            if (error != nullptr) {
                *error = "raw PICA copy readback scratch exceeds slab limit";
            }
            return false;
        }
        const auto scratchAlloc =
            mResources->AllocateImageBlock(static_cast<uint32_t>(scratchBytes), scratchAlign, "raw copy readback");
        if (!scratchAlloc.Valid()) {
            ++mStats.Failures;
            if (error != nullptr) {
                *error = "deko3d raw copy readback scratch memory";
            }
            return false;
        }
        DkImage scratchImage{};
        DkImageView scratchView{};
        dkImageInitialize(&scratchImage, &scratchLayout, scratchAlloc.Memory, scratchAlloc.Offset());
        dkImageViewDefaults(&scratchView, &scratchImage);

        DkCmdBuf cmd = mDevice->Cmd();
        dkCmdBufBarrier(cmd, DkBarrier_Full, 0);
        const DkImageRect srcRect = {0U, 0U, 0U, meta.ImageWidth, meta.ImageHeight, 1U};
        const DkImageRect dstRect = {0U, 0U, 0U, meta.SourceWidth, meta.SourceHeight, 1U};
        dkCmdBufBlitImage(cmd, &surface.View, &srcRect, &scratchView, &dstRect,
                          DkBlitFlag_FlipY | DkBlitFlag_FilterLinear, 0);
        std::vector<uint8_t> rgba;
        const bool readOk = mDevice->ReadImageRgba8(scratchView, meta.SourceWidth, meta.SourceHeight, rgba);
        mRetired.push_back({scratchAlloc, PicaResources::kMaxImages, mFrame});
        if (!readOk) {
            if (error != nullptr) {
                *error = "deko3d raw copy GPU->CPU image readback failed";
            }
            return false;
        }
        surface.MaterializedNativeBytes = Fast::Renderer3ds::EncodePicaFramebuffer(
            rgba, meta.SourceWidth, meta.SourceHeight, meta.SourceWidth, meta.SourceHeight, meta.SourceFormat);
    }
    if (!PicaRawCopy::ReadMaterializedCopySpanBytes(surface.Meta, surface.MaterializedNativeBytes,
                                                    physicalAddress, bytes)) {
        if (error != nullptr) {
            *error = "raw PICA copy readback address outside producer spans";
        }
        return false;
    }
    return true;
}

DkResHandle PicaTargets::ResolveCopyTexture(const GfxNativePicaTextureView& texture, uint64_t renderTargetNamespace,
                                            bool* targetRebound) {
    const uint32_t mipLevels = Sm3dl::PicaTextureMipCount(texture.Width, texture.Height, texture.MaxMipLevel);
    PicaRawCopy::CopyConsumerResolution resolution;
    std::string resolveError;
    const auto findSurface = [&](const PicaRawCopy::ProducerKey& key) -> const PicaRawCopy::CopySurfaceMeta* {
        return PicaRawCopy::FindCopyProducerSurface(mCopyProducers, mCopySurfaces, key);
    };
    if (!PicaRawCopy::ResolveCopyConsumer(texture, renderTargetNamespace, mipLevels, findSurface, resolution,
                                          &resolveError)) {
        static bool reported = false;
        if (!reported) {
            reported = true;
            Log("targets: copy consumer miss: %s", resolveError.c_str());
        }
        return 0U;
    }

    const uint32_t samplerSlot = mResources->SamplerSlot(MakePicaSamplerKey(texture, 1U));
    if (resolution.DirectBind) {
        auto& surface = mCopySurfaces.at(resolution.DirectSurfaceIdentity);
        surface.Meta.LastUsedFrame = mFrame;
        return dkMakeTextureHandle(surface.ImageSlot, samplerSlot);
    }

    for (const auto& group : resolution.Groups) {
        if (const auto hit = mCopySurfaces.find(group.SurfaceIdentity); hit != mCopySurfaces.end()) {
            hit->second.Meta.LastUsedFrame = mFrame;
        }
    }
    if (const auto cached = mDerivedCopies.find(resolution.ReferenceIdentity); cached != mDerivedCopies.end()) {
        cached->second.LastUsedFrame = mFrame;
        return dkMakeTextureHandle(cached->second.ImageSlot, samplerSlot);
    }

    const DkImageLayout layout =
        MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, mRenderFlags, resolution.ImageWidth,
                   resolution.ImageHeight);
    const uint64_t bytes = dkImageLayoutGetSize(&layout);
    const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
    const uint32_t slot = mResources->AllocateImageSlot();
    PicaResources::ImageSlabBlock alloc;
    if (slot >= PicaResources::kMaxImages || bytes > 0x7FFFFFFFULL ||
        !(alloc = mResources->AllocateImageBlock(static_cast<uint32_t>(bytes), alignment, "derived copy")).Valid()) {
        if (slot < PicaResources::kMaxImages) {
            mResources->FreeImageSlot(slot);
        }
        ++mStats.Failures;
        return 0U;
    }

    PicaDerivedCopy local;
    local.Allocation = alloc;
    local.ImageSlot = slot;
    local.LastUsedFrame = mFrame;
    local.ProducerIdentities.reserve(resolution.Groups.size());
    for (const auto& group : resolution.Groups) {
        local.ProducerIdentities.push_back(group.SurfaceIdentity);
    }
    auto& stored = mDerivedCopies.emplace(resolution.ReferenceIdentity, std::move(local)).first->second;
    dkImageInitialize(&stored.Image, &layout, stored.Allocation.Memory, stored.Allocation.Offset());
    dkImageViewDefaults(&stored.View, &stored.Image);
    const bool carriesAlpha = PicaRawCopy::TextureFormatCarriesAlpha(texture.NativeFormat);
    mResources->WriteImageDescriptor(slot, stored.Image, !carriesAlpha);

    DkCmdBuf cmd = mDevice->Cmd();
    if (!resolution.CoversDeclaredLayout) {
        bool uploadedBase = false;
        const auto encoded = Sm3dl::PicaTextureEncodedMipSize(texture.NativeFormat, texture.Width, texture.Height);
        if (encoded.has_value() && *encoded <= texture.NativeBytes.size()) {
            const auto baseBytes = texture.NativeBytes.first(*encoded);
            const bool anyNonZero = std::any_of(baseBytes.begin(), baseBytes.end(), [](uint8_t b) { return b != 0U; });
            if (anyNonZero) {
                std::vector<uint8_t> rgba8;
                if (::Sm3dl::Renderer::DecodePicaTextureRgba8(texture.NativeFormat, texture.Width, texture.Height,
                                                              baseBytes, rgba8, nullptr)) {
                    const StreamSpan staging = mDevice->Stream(static_cast<uint32_t>(rgba8.size()), 256U);
                    if (staging.Cpu != nullptr) {
                        std::memcpy(staging.Cpu, rgba8.data(), rgba8.size());
                        const DkCopyBuf copyBuf = {staging.Gpu, 0U, 0U};
                        if (resolution.ImageWidth == texture.Width && resolution.ImageHeight == texture.Height) {
                            const DkImageRect fullRect = {0U, 0U, 0U, texture.Width, texture.Height, 1U};
                            dkCmdBufCopyBufferToImage(cmd, &copyBuf, &stored.View, &fullRect, 0U);
                            uploadedBase = true;
                        } else {
                            const DkImageLayout baseLayout = MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm,
                                                                        DkImageFlags_Usage2DEngine, texture.Width,
                                                                        texture.Height);
                            const uint64_t baseImageBytes = dkImageLayoutGetSize(&baseLayout);
                            const uint32_t baseAlign = dkImageLayoutGetAlignment(&baseLayout);
                            if (baseImageBytes <= 0x7FFFFFFFULL) {
                                const auto baseAlloc = mResources->AllocateImageBlock(
                                    static_cast<uint32_t>(baseImageBytes), baseAlign, "derived base");
                                if (baseAlloc.Valid()) {
                                    DkImage baseImage{};
                                    DkImageView baseView{};
                                    dkImageInitialize(&baseImage, &baseLayout, baseAlloc.Memory, baseAlloc.Offset());
                                    dkImageViewDefaults(&baseView, &baseImage);
                                    const DkImageRect srcFull = {0U, 0U, 0U, texture.Width, texture.Height, 1U};
                                    const DkImageRect dstFull = {0U, 0U, 0U, resolution.ImageWidth,
                                                                 resolution.ImageHeight, 1U};
                                    dkCmdBufCopyBufferToImage(cmd, &copyBuf, &baseView, &srcFull, 0U);
                                    dkCmdBufBarrier(cmd, DkBarrier_Full, 0);
                                    dkCmdBufBlitImage(cmd, &baseView, &srcFull, &stored.View, &dstFull,
                                                      DkBlitFlag_FilterNearest, 0);
                                    mRetired.push_back({baseAlloc, PicaResources::kMaxImages, mFrame});
                                    uploadedBase = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!uploadedBase) {
            if (targetRebound != nullptr) {
                *targetRebound = true;
            }
            const DkImageView* colors[] = {&stored.View};
            dkCmdBufBindRenderTargets(cmd, colors, 1, nullptr);
            const DkScissor scissor = {0U, 0U, resolution.ImageWidth, resolution.ImageHeight};
            dkCmdBufSetScissors(cmd, 0, &scissor, 1);
            dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0F, 0.0F, 0.0F, carriesAlpha ? 0.0F : 1.0F);
        }
    }

    dkCmdBufBarrier(cmd, DkBarrier_Full, 0);
    for (const auto& group : resolution.Groups) {
        const auto& producer = mCopySurfaces.at(group.SurfaceIdentity);
        for (const auto& region : group.Regions) {
            const auto rect = PicaRawCopy::ScaleCopyRegion(region, producer.Meta, texture.Width, texture.Height,
                                                           resolution.ImageWidth, resolution.ImageHeight);
            if (rect.SourceX1 <= rect.SourceX0 || rect.SourceY1 <= rect.SourceY0 ||
                rect.DestinationX1 <= rect.DestinationX0 || rect.DestinationY1 <= rect.DestinationY0) {
                continue;
            }
            const DkImageRect srcRect = {rect.SourceX0, rect.SourceY0, 0U, rect.SourceX1 - rect.SourceX0,
                                         rect.SourceY1 - rect.SourceY0, 1U};
            const DkImageRect dstRect = {rect.DestinationX0, rect.DestinationY0, 0U,
                                         rect.DestinationX1 - rect.DestinationX0,
                                         rect.DestinationY1 - rect.DestinationY0, 1U};
            dkCmdBufBlitImage(cmd, &producer.View, &srcRect, &stored.View, &dstRect, DkBlitFlag_FilterNearest, 0);
        }
    }
    dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_Descriptors);
    mDevice->Checkpoint("derivedcopy", resolution.ImageWidth, resolution.ImageHeight);
    ++mStats.RawCopiesDerived;
    return dkMakeTextureHandle(stored.ImageSlot, samplerSlot);
}

DkResHandle PicaTargets::ResolveDirectTargetTexture(const GfxNativePicaTextureView& texture,
                                                    uint64_t renderTargetNamespace) {
    const PicaColorTargetKey* bestKey = nullptr;
    PicaTarget* best = nullptr;
    const auto order = [](const PicaColorTargetKey& key) {
        return std::tie(key.Namespace, key.ColorAddress, key.Width, key.Height, key.ColorFormat);
    };
    for (auto& [key, target] : mTargets) {
        if (!PicaDirectRttTargetMatches(key.Namespace, key.ColorAddress, key.Width, key.Height, key.ColorFormat,
                                        target.WriteSerial, renderTargetNamespace, texture.PhysicalAddress,
                                        texture.Width, texture.Height, texture.NativeFormat)) {
            continue;
        }
        if (bestKey == nullptr || target.WriteSerial > best->WriteSerial ||
            (target.WriteSerial == best->WriteSerial && order(key) < order(*bestKey))) {
            bestKey = &key;
            best = &target;
        }
    }
    if (best == nullptr || best->Extent.Width == 0U || best->Extent.Height == 0U || best->Memory == nullptr) {
        return 0U;
    }
    best->LastUsedFrame = mFrame;
    const uint32_t width = best->Extent.Width;
    const uint32_t height = best->Extent.Height;
    auto& snapshot = mDirectRttSnapshots[*bestKey];

    // Optional clean-room portrait replacement for 64x64 Mii icon RTTs (replaces
    // the open-source archive's red-slash placeholder without affecting gameplay).
    if (bestKey->Width == 64U && bestKey->Height == 64U) {
        if (const auto overrideFn = GetDirectRttPortraitOverride(); overrideFn != nullptr) {
            std::vector<uint32_t> addrs64;
            addrs64.reserve(4U);
            for (const auto& [k, t] : mTargets) {
                if (k.Width == 64U && k.Height == 64U && k.Namespace == bestKey->Namespace &&
                    t.WriteSerial != 0U) {
                    const uint32_t dist = (k.ColorAddress >= bestKey->ColorAddress)
                                              ? (k.ColorAddress - bestKey->ColorAddress)
                                              : (bestKey->ColorAddress - k.ColorAddress);
                    if (dist <= 0x10000U &&
                        std::find(addrs64.begin(), addrs64.end(), k.ColorAddress) == addrs64.end()) {
                        addrs64.push_back(k.ColorAddress);
                    }
                }
            }
            std::sort(addrs64.begin(), addrs64.end());
            uint32_t sortedSlot = 0U;
            for (size_t i = 0U; i < addrs64.size(); ++i) {
                if (addrs64[i] == bestKey->ColorAddress) {
                    sortedSlot = static_cast<uint32_t>(i);
                    break;
                }
            }
            uint32_t overrideSize = 0U;
            uint64_t overrideGen = 0ULL;
            std::vector<uint8_t> overrideRgba;
            const uint64_t cachedGen =
                (snapshot.IsOverride && snapshot.Allocation.Valid() && snapshot.ImageSlot < PicaResources::kMaxImages)
                    ? snapshot.OverrideGeneration
                    : 0ULL;
            if (overrideFn(bestKey->ColorAddress, sortedSlot, best->WriteSerial, cachedGen,
                           &overrideSize, &overrideGen, &overrideRgba) &&
                overrideSize > 0U && overrideGen != 0ULL) {
                const bool needsAlloc = !snapshot.IsOverride || !snapshot.Allocation.Valid() ||
                                        snapshot.ImageSlot >= PicaResources::kMaxImages ||
                                        snapshot.Width != overrideSize || snapshot.Height != overrideSize;
                if (needsAlloc) {
                    if (snapshot.Allocation.Valid()) {
                        mRetired.push_back({snapshot.Allocation, snapshot.ImageSlot, mFrame});
                        snapshot.Allocation = {};
                        snapshot.ImageSlot = PicaResources::kMaxImages;
                    }
                    // Plain uncompressed sampled RGBA8 image for dkCmdBufCopyBufferToImage.
                    const DkImageLayout layout =
                        MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, 0U, overrideSize, overrideSize);
                    const uint64_t bytes = dkImageLayoutGetSize(&layout);
                    const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
                    const uint32_t slot = mResources->AllocateImageSlot();
                    PicaResources::ImageSlabBlock alloc;
                    if (slot >= PicaResources::kMaxImages || bytes > 0x7FFFFFFFULL ||
                        !(alloc = mResources->AllocateImageBlock(static_cast<uint32_t>(bytes), alignment,
                                                                 "mii portrait rtt"))
                             .Valid()) {
                        if (slot < PicaResources::kMaxImages) {
                            mResources->FreeImageSlot(slot);
                        }
                        ++mStats.Failures;
                        return 0U;
                    }
                    snapshot.Allocation = alloc;
                    snapshot.ImageSlot = slot;
                    snapshot.Width = overrideSize;
                    snapshot.Height = overrideSize;
                    snapshot.TargetId = best->Id;
                    snapshot.WriteSerial = best->WriteSerial;
                    snapshot.IsOverride = true;
                    snapshot.OverrideGeneration = 0ULL;
                    dkImageInitialize(&snapshot.Image, &layout, snapshot.Allocation.Memory,
                                      snapshot.Allocation.Offset());
                    dkImageViewDefaults(&snapshot.View, &snapshot.Image);
                    mResources->WriteImageDescriptor(slot, snapshot.Image, /*opaqueAlpha=*/false);
                }
                const uint64_t uploadBytes = static_cast<uint64_t>(overrideSize) * overrideSize * 4ULL;
                if (snapshot.OverrideGeneration != overrideGen && overrideRgba.size() >= uploadBytes &&
                    uploadBytes <= UINT32_MAX) {
                    const StreamSpan staging = mDevice->Stream(static_cast<uint32_t>(uploadBytes), 16U);
                    if (staging.Cpu != nullptr) {
                        std::memcpy(staging.Cpu, overrideRgba.data(), static_cast<size_t>(uploadBytes));
                        DkCmdBuf cmd = mDevice->Cmd();
                        const DkCopyBuf copyBuf = {staging.Gpu, 0U, 0U};
                        const DkImageRect dstRect = {0U, 0U, 0U, overrideSize, overrideSize, 1U};
                        dkCmdBufCopyBufferToImage(cmd, &copyBuf, &snapshot.View, &dstRect, 0);
                        dkCmdBufBarrier(cmd, DkBarrier_Full,
                                        DkInvalidateFlags_Image | DkInvalidateFlags_Descriptors);
                        snapshot.OverrideGeneration = overrideGen;
                        snapshot.TargetId = best->Id;
                        snapshot.WriteSerial = best->WriteSerial;
                    }
                }
                snapshot.LastUsedFrame = mFrame;
                PicaSamplerKey linearKey = MakePicaSamplerKey(texture, 1U);
                linearKey.MagLinear = true;
                linearKey.MinLinear = true;
                const uint32_t samplerSlot = mResources->SamplerSlot(linearKey);
                return dkMakeTextureHandle(snapshot.ImageSlot, samplerSlot);
            }
        }
    }

    const bool needsAlloc = snapshot.IsOverride || !snapshot.Allocation.Valid() ||
                            snapshot.ImageSlot >= PicaResources::kMaxImages ||
                            snapshot.Width != width || snapshot.Height != height;
    if (needsAlloc) {
        snapshot.IsOverride = false;
        snapshot.OverrideGeneration = 0ULL;
        if (snapshot.Allocation.Valid()) {
            mRetired.push_back({snapshot.Allocation, snapshot.ImageSlot, mFrame});
            snapshot.Allocation = {};
            snapshot.ImageSlot = PicaResources::kMaxImages;
        }
        const DkImageLayout layout =
            MakeLayout(mDevice->Handle(), DkImageFormat_RGBA8_Unorm, mRenderFlags, width, height);
        const uint64_t bytes = dkImageLayoutGetSize(&layout);
        const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
        const uint32_t slot = mResources->AllocateImageSlot();
        PicaResources::ImageSlabBlock alloc;
        if (slot >= PicaResources::kMaxImages || bytes > 0x7FFFFFFFULL ||
            !(alloc = mResources->AllocateImageBlock(static_cast<uint32_t>(bytes), alignment, "direct rtt")).Valid()) {
            if (slot < PicaResources::kMaxImages) {
                mResources->FreeImageSlot(slot);
            }
            ++mStats.Failures;
            return 0U;
        }
        snapshot.Allocation = alloc;
        snapshot.ImageSlot = slot;
        snapshot.Width = width;
        snapshot.Height = height;
        snapshot.TargetId = 0U;
        snapshot.WriteSerial = 0U;
        dkImageInitialize(&snapshot.Image, &layout, snapshot.Allocation.Memory, snapshot.Allocation.Offset());
        dkImageViewDefaults(&snapshot.View, &snapshot.Image);
        mResources->WriteImageDescriptor(slot, snapshot.Image,
                                         !PicaRawCopy::FramebufferFormatCarriesAlpha(bestKey->ColorFormat));
    }
    if (snapshot.TargetId != best->Id || snapshot.WriteSerial != best->WriteSerial) {
        DkCmdBuf cmd = mDevice->Cmd();
        dkCmdBufBarrier(cmd, DkBarrier_Fragments, 0);
        const DkImageRect srcRect = {0U, 0U, 0U, width, height, 1U};
        const DkImageRect dstRect = {0U, 0U, 0U, width, height, 1U};
        dkCmdBufBlitImage(cmd, &best->ColorView, &srcRect, &snapshot.View, &dstRect,
                          DkBlitFlag_FlipY | DkBlitFlag_FilterNearest, 0);
        dkCmdBufBarrier(cmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_Descriptors);
        mDevice->Checkpoint("directrtt", width, height);
        snapshot.TargetId = best->Id;
        snapshot.WriteSerial = best->WriteSerial;
    }
    snapshot.LastUsedFrame = mFrame;
    const uint32_t samplerSlot = mResources->SamplerSlot(MakePicaSamplerKey(texture, 1U));
    return dkMakeTextureHandle(snapshot.ImageSlot, samplerSlot);
}

} // namespace Fast::Deko3d
#endif
