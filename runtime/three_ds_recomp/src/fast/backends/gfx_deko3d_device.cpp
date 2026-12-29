// deko3d device layer (Switch). See gfx_deko3d_device.h.
#if defined(__SWITCH__)
#include "gfx_deko3d_device.h"
#include "fast/backends/gfx_deko3d_memory_policy.h"

#include "fast/backends/gfx_deko3d.h"
#include "fast/backends/gfx_deko3d_shader_pack.h"

#include <switch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <locale>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <sstream>

namespace Fast::Deko3d {
namespace {
// logs/deko3d.txt: Log() only queues the line; a writer thread (service
// priority, sm3dl_switch_threads.cpp) does the fopen/write/fclose. Written on
// the render thread it cost 14-18 ms every 1800 frames (the PICA counters and
// the frame line at 300, 1800, 3600...: 12 of the 56 spikes out of loading in
// the p6q tour, all with dk_finish_ms 14-18).
std::mutex gLogMutex;
std::condition_variable gLogReady;
std::deque<std::string> gLogQueue;
std::thread gLogThread;
bool gLogStop = false;
bool gLogTruncated = false;  // writer thread (or FlushLog with it stopped)
uint64_t gLogBytesWritten = 0U;
uint32_t gLogBatchDepth = 0U;
bool gHandoffLogBatchActive = false;
bool gLogAlwaysSyncDirect = false;
constexpr uint64_t kMaxDeko3dLogBytes = 4ULL * 1024ULL * 1024ULL;

void WriteLogLines(std::deque<std::string>& lines) {
    if (lines.empty()) {
        return;
    }
    const std::string logPath = SwitchPath("logs/deko3d.txt");
    if (gLogTruncated && gLogBytesWritten >= kMaxDeko3dLogBytes) {
        const std::string rotatedPath = SwitchPath("logs/deko3d.1.txt");
        // Horizon FAT32 rename fails if destination already exists.
        (void)std::remove(rotatedPath.c_str());
        (void)std::rename(logPath.c_str(), rotatedPath.c_str());
        gLogTruncated = false;
        gLogBytesWritten = 0U;
    }
    FILE* file = std::fopen(logPath.c_str(), gLogTruncated ? "a" : "w");
    if (!gLogTruncated) {
        gLogBytesWritten = 0U;
    }
    gLogTruncated = true;
    if (file == nullptr) {
        lines.clear();
        return;
    }
    for (const std::string& line : lines) {
        std::fputs(line.c_str(), file);
        std::fputc('\n', file);
        gLogBytesWritten += line.size() + 1U;
    }
    std::fclose(file);
    lines.clear();
}

void LogWriterLoop() {
    std::deque<std::string> batch;
    std::unique_lock lock(gLogMutex);
    for (;;) {
        gLogReady.wait(lock, [] { return gLogStop || !gLogQueue.empty(); });
        if (gLogQueue.empty()) {
            return;
        }
        batch.swap(gLogQueue);
        lock.unlock();
        WriteLogLines(batch);
        lock.lock();
    }
}

// How long the present thread took in the last nwindowQueueBuffer (spikes.txt).
std::atomic<uint64_t> gLastQueueBufferNs{0};

// dkperf: written by the render thread, taken by the perf window (game
// thread).
std::atomic<bool> gPerfLive{false};
std::atomic<uint64_t> gPerfFrames{0};
std::atomic<uint64_t> gPerfGpuNs{0};
std::atomic<uint64_t> gPerfGpuMaxNs{0};
std::atomic<uint64_t> gPerfSceneNs{0};
std::atomic<uint64_t> gPerfWaitNs{0};
std::atomic<uint64_t> gPerfTailNs{0};
std::atomic<uint64_t> gPerfBusyMaxNs{0};
// GPU busy time of the last frame measured (burst recorder frame metadata).
std::atomic<float> gLastGpuBusyMs{0.0F};
std::atomic<uint64_t> gPerfSplitFrames{0};
std::atomic<uint64_t> gPerfMarkNs[Device::kGpuMarkKinds] = {};
// Render-thread (CPU) waits of the frame: the fence of the frame in flight,
// the window acquire, the present; slow = over 4 ms (p6n: the swap took
// 14-18 ms in the frames that missed a refresh).
struct CpuWait {
    std::atomic<uint64_t> Ns{0};
    std::atomic<uint64_t> MaxNs{0};
    std::atomic<uint64_t> Slow{0};
    std::atomic<uint64_t> Count{0};
};
CpuWait gFenceWait;
CpuWait gAcquireWait;
CpuWait gPresentWait;
std::atomic<uint64_t> gSwapAcquires{0};
// config/deko3d_present_mailbox: frames replaced before the present thread copied them.
std::atomic<uint64_t> gMailboxDropped{0};
std::atomic<uint64_t> gMailboxCopies{0};
CpuWait gSubmitWait;
// config/deko3d_early_submit: the submits of the scene's parts (their count
// per window is the number of parts) and the GPU's waits between parts.
CpuWait gPartSubmitWait;
// config/deko3d_early_tail: frames whose scanout went to the GPU before the
// pacer's wait, and how many finished on the GPU before the swap vs still late.
std::atomic<uint64_t> gPerfEarlyTails{0};
std::atomic<uint64_t> gPerfEarlyTailOnTime{0};
std::atomic<uint64_t> gPerfEarlyTailLate{0};
std::atomic<uint64_t> gPerfIdleNs{0};
// Frames whose scene was not finished when the commands of the swap (scanout,
// overlay) reached the GPU, i.e. pictures presented before they were done.
// The stamp at the end of the scene (t1) and the stamp at the top of the
// swap's commands (t2) tell: when the scene ended first, t2 - t1 is the time
// the GPU then waited for the swap (the pacer's wait, perf.txt
// acquire_wait_ms); when the scene was still running, the swap's commands
// were queued behind it and t2 follows t1 at once (the renderer's full
// barrier before the scanout makes the GPU finish the scene first), or t2
// even precedes t1. A gap under 0.2 ms counts as late.
std::atomic<uint64_t> gPerfLateSceneFrames{0};
constexpr uint64_t kLateSceneGapTicks = 122'880U; // 0.2 ms of the 614.4 MHz GPU clock
// The same per kind of picture (Deko3dTagFrame: 1 is a step picture, anything
// else here an in-between picture or a picture without a new game step):
// frames, late ones, and the sum of the gaps. With pair presents the step
// picture is recorded after the previous swap and the in-between picture
// right after the step picture's swap, so the two kinds differ.
struct SwapGap {
    std::atomic<uint64_t> Frames{0};
    std::atomic<uint64_t> Late{0};
    std::atomic<uint64_t> GapNs{0};
};
SwapGap gPerfSwapGap[2]; // [0] step pictures, [1] the others
// config/deko3d_present_thread: nwindowQueueBuffer on the present thread.
CpuWait gQueueBufferWait;

// deko3d's internal Fence (source/dk_fence.h, deko3d 0.5): the NvFence that
// dkQueuePresentImage hands nwindowQueueBuffer, read the same way here.
struct DkFenceMirror {
    uint32_t Type; // 1 = Internal
    uint32_t SemaphoreValue;
    DkGpuAddr SemaphoreAddr;
    const volatile uint32_t* SemaphoreCpu;
    DkDevice Device;
    NvFence Fence;
};
static_assert(sizeof(DkFenceMirror) <= sizeof(DkFence) && offsetof(DkFenceMirror, Fence) == 32U);
// The last swap's parts (render thread only; Deko3dLastSwapTimes).
Fast::Deko3dSwapTimes gLastSwap;
uint64_t gLastFenceNs = 0;

void StoreMax(std::atomic<uint64_t>& max, uint64_t value) {
    uint64_t seen = max.load(std::memory_order_relaxed);
    while (value > seen && !max.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}

void NoteCpuWait(CpuWait& wait, uint64_t ns) {
    wait.Ns.fetch_add(ns, std::memory_order_relaxed);
    wait.Count.fetch_add(1, std::memory_order_relaxed);
    if (ns > 4'000'000U) {
        wait.Slow.fetch_add(1, std::memory_order_relaxed);
    }
    StoreMax(wait.MaxNs, ns);
}

// Deko3dTagFrame / Deko3dTakeGpuFrame (render thread only).
FrameTag gPendingTag;
constexpr size_t kGpuFrameRing = 8U;
std::array<Fast::Deko3dGpuFrame, kGpuFrameRing> gGpuFrames{};
size_t gGpuFrameHead = 0U;
size_t gGpuFrameCount = 0U;
std::atomic<uint64_t> gPerfSubmits{0};
std::atomic<uint64_t> gPerfCommandBytes{0};
std::atomic<bool> gPerfSyncCheck{false};

// Report timestamps count GPU ticks (614.4 MHz on the Tegra X1).
constexpr uint64_t GpuTicksToNs(uint64_t ticks) {
    return ticks * 625U / 384U;
}
constexpr uint32_t kTimestampBytes = 16U; // DkCounter report: value, timestamp
// Per slot: frame top, scene end (before the acquire), after the acquire, frame end.
// The acquire makes the GPU wait for the display to release the image; that wait
// is not GPU work, so busy = scene + tail.
constexpr uint32_t kTimestampSlotBytes = (4U + Device::kMaxGpuMarks) * kTimestampBytes;
static_assert(kFramesInFlight * kTimestampSlotBytes <= DK_MEMBLOCK_ALIGNMENT, "timestamps fit one block");

uint64_t NowNanoseconds() {
    return armTicksToNs(armGetSystemTick());
}

void DebugCallback(void*, const char* context, DkResult result, const char* message) {
    Log("deko3d debug: %s: result %d: %s", context != nullptr ? context : "?", static_cast<int>(result),
        message != nullptr ? message : "");
}

// The allocations Device::MakeBlock reserved for the dkMemBlockCreate in
// flight on this thread (gfx_deko3d_memory_policy.h: deko3d aborts when its
// allocator fails, so a block must never depend on it).
thread_local MemoryPolicy::BlockAllocHandoff tBlockAllocHandoff;

void* AlignedAllocOrNull(size_t alignment, size_t size) noexcept {
    void* mem = std::aligned_alloc(alignment, MemoryPolicy::AlignAllocationBytes(size, alignment));
    return mem;
}

void FreeAllocation(void* mem) noexcept {
    std::free(mem);
}

std::atomic<uint32_t> gBlockFailures{0U};
// Serializes dkMemBlockCreate / dkMemBlockDestroy across the render thread and
// background slab prewarmer so libnx nvMapCreate / nvAddressSpaceMap never race
// on the shared nvdrv handles and fail with DkResult_Fail (2359-0001).
std::mutex gMemBlockMutex;

DkMemBlock MakeDeviceBlock(DkDevice device, uint32_t size, uint32_t flags, const char* what) {
    static_assert(MemoryPolicy::kBlockStorageAlignment == DK_MEMBLOCK_ALIGNMENT);
    if (device == nullptr) {
        return nullptr;
    }
    const uint32_t bytes = AlignUp(size, DK_MEMBLOCK_ALIGNMENT);
    // Reserve the object and the storage first: a heap that cannot give them
    // fails here as a nullptr; inside dkMemBlockCreate it would end the program.
    tBlockAllocHandoff = MemoryPolicy::ReserveBlockAlloc(bytes, AlignedAllocOrNull, FreeAllocation);
    if (!tBlockAllocHandoff.Armed()) {
        const uint32_t failures = gBlockFailures.fetch_add(1U, std::memory_order_relaxed);
        if (failures < 16U || (failures & 255U) == 0U) {
            Log("memory block for %s (%u KiB) failed: heap exhausted (%u failures)", what != nullptr ? what : "?",
                bytes >> 10, failures + 1U);
        }
        return nullptr;
    }
    DkMemBlockMaker maker;
    dkMemBlockMakerDefaults(&maker, device, bytes);
    maker.flags = flags;
    DkMemBlock block = nullptr;
    {
        const std::lock_guard<std::mutex> lock(gMemBlockMutex);
        block = dkMemBlockCreate(&maker);
    }
    if (MemoryPolicy::ReleaseBlockAllocLeftovers(tBlockAllocHandoff, FreeAllocation)) {
        static std::atomic<bool> sLogged{false};
        if (!sLogged.exchange(true, std::memory_order_relaxed)) {
            Log("memory block for %s: deko3d did not take the reserved storage", what != nullptr ? what : "?");
        }
    }
    return block;
}

bool ReadShortDeko3dConfig(const char* relativePath, std::string* contentOut) {
    contentOut->clear();
    if (!ConfigFilePresent(relativePath)) {
        return false;
    }
    std::FILE* file = std::fopen(SwitchPath(relativePath).c_str(), "rb");
    if (file == nullptr) {
        return false;
    }
    char buf[64]{};
    const size_t readBytes = std::fread(buf, 1U, sizeof(buf) - 1U, file);
    std::fclose(file);
    contentOut->assign(buf, readBytes);
    return true;
}

struct EarlyBootState {
    std::atomic<bool> Active{false};
    bool Adopted = false;
    DkDevice Device = nullptr;
    DkMemBlock SwapchainMemory = nullptr;
    std::array<DkImage, kMaxSwapchainImages> SwapchainImages{};
    std::array<DkImageView, kMaxSwapchainImages> SwapchainViews{};
    DkSwapchain Swapchain = nullptr;
    uint32_t SwapchainCount = 0U;
    uint32_t SwapWidth = 0U;
    uint32_t SwapHeight = 0U;
    uint32_t ImageSize = 0U;
    bool WindowCompression = false;
    // Tiny presenter resources freed as soon as Device acquires Frame 1.
    DkQueue Queue = nullptr;
    DkMemBlock CmdMemory = nullptr;
    DkCmdBuf Cmd = nullptr;
    DkMemBlock StagingMemory = nullptr;
    uint8_t* StagingCpu = nullptr;
    DkGpuAddr StagingGpu = DK_GPU_ADDR_INVALID;
    uint32_t StagingBytes = 0U;
    DkMemBlock SrcImageMemory = nullptr;
    DkImage SrcImage{};
    DkImageView SrcImageView{};
    DkFence Fence{};
    bool FenceArmed = false;
    uint32_t CanvasWidth = 0U;
    uint32_t CanvasHeight = 0U;
};

std::mutex gEarlyBootMutex;
EarlyBootState gEarlyBoot;

void DestroyEarlyBootPresenterLocked() noexcept {
    if (gEarlyBoot.Queue != nullptr && !dkQueueIsInErrorState(gEarlyBoot.Queue)) {
        dkQueueWaitIdle(gEarlyBoot.Queue);
    }
    gEarlyBoot.FenceArmed = false;
    if (gEarlyBoot.Cmd != nullptr) {
        dkCmdBufDestroy(gEarlyBoot.Cmd);
        gEarlyBoot.Cmd = nullptr;
    }
    if (gEarlyBoot.CmdMemory != nullptr) {
        dkMemBlockDestroy(gEarlyBoot.CmdMemory);
        gEarlyBoot.CmdMemory = nullptr;
    }
    if (gEarlyBoot.Queue != nullptr) {
        dkQueueDestroy(gEarlyBoot.Queue);
        gEarlyBoot.Queue = nullptr;
    }
    if (gEarlyBoot.SrcImageMemory != nullptr) {
        dkMemBlockDestroy(gEarlyBoot.SrcImageMemory);
        gEarlyBoot.SrcImageMemory = nullptr;
    }
    if (gEarlyBoot.StagingMemory != nullptr) {
        dkMemBlockDestroy(gEarlyBoot.StagingMemory);
        gEarlyBoot.StagingMemory = nullptr;
    }
    gEarlyBoot.StagingCpu = nullptr;
    gEarlyBoot.StagingGpu = DK_GPU_ADDR_INVALID;
    gEarlyBoot.StagingBytes = 0U;
    gEarlyBoot.CanvasWidth = 0U;
    gEarlyBoot.CanvasHeight = 0U;
    gEarlyBoot.Active.store(false, std::memory_order_release);
}

void DestroyEarlyBootAllLocked() noexcept {
    DestroyEarlyBootPresenterLocked();
    if (!gEarlyBoot.Adopted) {
        if (gEarlyBoot.Swapchain != nullptr) {
            dkSwapchainDestroy(gEarlyBoot.Swapchain);
        }
        if (gEarlyBoot.SwapchainMemory != nullptr) {
            dkMemBlockDestroy(gEarlyBoot.SwapchainMemory);
        }
        if (gEarlyBoot.Device != nullptr) {
            dkDeviceDestroy(gEarlyBoot.Device);
        }
    }
    gEarlyBoot.Device = nullptr;
    gEarlyBoot.SwapchainMemory = nullptr;
    gEarlyBoot.Swapchain = nullptr;
    gEarlyBoot.SwapchainCount = 0U;
    gEarlyBoot.SwapWidth = 0U;
    gEarlyBoot.SwapHeight = 0U;
    gEarlyBoot.ImageSize = 0U;
    gEarlyBoot.WindowCompression = false;
    gEarlyBoot.Adopted = false;
}

DkResult AllocCallback(void*, size_t alignment, size_t size, void** out) {
    void* mem = tBlockAllocHandoff.Take(alignment, size);
    if (mem == nullptr) {
        mem = AlignedAllocOrNull(alignment, size);
    }
    *out = mem;
    return mem != nullptr ? DkResult_Success : DkResult_OutOfMemory;
}

void FreeCallback(void*, void* mem) {
    FreeAllocation(mem);
}
} // namespace

// Lines are written by the caller itself (no writer thread) until the 60th
// frame is presented, or always with config/deko3d_log_sync: a start-up that
// stalls must leave its last step in the file, which a writer thread that never
// got scheduled did not (Eden, 2026-11-26).
std::atomic<bool> gLogDirect{true};

void Log(const char* format, ...) {
    char line[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(line, sizeof(line), format, args);
    va_end(args);
    if (gLogDirect.load(std::memory_order_relaxed)) {
        const std::lock_guard lock(gLogMutex);
        if (!gLogThread.joinable()) {
            gLogQueue.emplace_back(line);
            if (gLogBatchDepth == 0U || gLogAlwaysSyncDirect) {
                WriteLogLines(gLogQueue);
            }
            return;
        }
    }
    {
        const std::lock_guard lock(gLogMutex);
        gLogQueue.emplace_back(line);
        if (!gLogThread.joinable() && !gLogStop) {
            gLogThread = std::thread(LogWriterLoop);
        }
    }
    gLogReady.notify_one();
}

void BeginLogBatch() noexcept {
    const std::lock_guard lock(gLogMutex);
    ++gLogBatchDepth;
}

void FlushDirectLog() noexcept {
    const std::lock_guard lock(gLogMutex);
    if (!gLogThread.joinable() && !gLogQueue.empty()) {
        WriteLogLines(gLogQueue);
    }
}

void EndLogBatch() noexcept {
    const std::lock_guard lock(gLogMutex);
    if (gLogBatchDepth > 0U) {
        --gLogBatchDepth;
    }
    if (gLogBatchDepth == 0U && !gLogThread.joinable() && !gLogQueue.empty()) {
        WriteLogLines(gLogQueue);
    }
}

void FlushLog() {
    {
        const std::lock_guard lock(gLogMutex);
        gLogStop = true;
    }
    gLogReady.notify_one();
    if (gLogThread.joinable()) {
        gLogThread.join();
    }
    // Lines queued after the writer left (or with no writer at all).
    const std::lock_guard lock(gLogMutex);
    WriteLogLines(gLogQueue);
}

Device::~Device() {
    Destroy();
}

DkMemBlock Device::MakeBlock(uint32_t size, uint32_t flags, const char* what) {
    return MakeDeviceBlock(mDevice, size, flags, what);
}

void Device::DestroyBlock(DkMemBlock block) noexcept {
    if (block == nullptr) {
        return;
    }
    const std::lock_guard<std::mutex> lock(gMemBlockMutex);
    dkMemBlockDestroy(block);
}

bool EarlyBootStart(uint32_t canvasWidth, uint32_t canvasHeight) noexcept {
    if (canvasWidth == 0U || canvasHeight == 0U) {
        return false;
    }
    std::lock_guard<std::mutex> lock(gEarlyBootMutex);
    if (gEarlyBoot.Active.load(std::memory_order_acquire)) {
        return true;
    }
    bool presentThreaded = false;
    if (ConfigFilePresent("deko3d_present_thread")) {
        if (std::FILE* file = std::fopen(SwitchPath("config/deko3d_present_thread").c_str(), "rb")) {
            std::fclose(file);
            presentThreaded = true;
        }
    }
    std::string earlyBootText;
    const bool earlyBootPresent = ReadShortDeko3dConfig("config/deko3d_early_boot", &earlyBootText);
    if (!ResolveDeko3dEarlyBootSwapchain(Fast::Deko3dRendererSelected(), presentThreaded, earlyBootPresent,
                                         earlyBootText)) {
        return false;
    }

    std::string countText;
    const bool countPresent = ReadShortDeko3dConfig("config/deko3d_swapchain_images", &countText);
    std::string forceFourText;
    const bool forceFourPresent = ReadShortDeko3dConfig("config/deko3d_swapchain_4", &forceFourText);
    const uint32_t swapchainCount =
        ResolveDeko3dSwapchainImages(countPresent, countText, forceFourPresent, forceFourText, nullptr);

    std::string compText;
    const bool compPresent = ReadShortDeko3dConfig("config/deko3d_window_compression", &compText);
    const bool windowCompression = ResolveDeko3dWindowCompression(compPresent, compText);

    const bool docked = appletGetOperationMode() == AppletOperationMode_Console;
    const uint32_t swapWidth = docked ? 1920U : 1280U;
    const uint32_t swapHeight = docked ? 1080U : 720U;

    // When HOS firmware version is unavailable (0, e.g., emulators without
    // installed firmware), libnx nvGpuChannelKickoff() falls back to legacy
    // HOS < 4.0 nvioctlChannel_SubmitGpfifo(), which hard-rejects > 512
    // GPFIFO entries with LibnxError_BadInput and triggers
    // dk::detail::Queue::flush abort. Real Switch always has a non-zero
    // hosversionGet(), so real hardware is untouched.
    if (hosversionGet() == 0U) {
        hosversionSet(MAKEHOSVERSION(19, 0, 0));
    }

    DkDeviceMaker deviceMaker;
    dkDeviceMakerDefaults(&deviceMaker);
    deviceMaker.cbDebug = &DebugCallback;
    deviceMaker.cbAlloc = &AllocCallback;
    deviceMaker.cbFree = &FreeCallback;
    deviceMaker.flags = DkDeviceFlags_DepthMinusOneToOne | DkDeviceFlags_OriginUpperLeft;
    gEarlyBoot.Device = dkDeviceCreate(&deviceMaker);
    if (gEarlyBoot.Device == nullptr) {
        return false;
    }

    DkImageLayoutMaker layoutMaker;
    dkImageLayoutMakerDefaults(&layoutMaker, gEarlyBoot.Device);
    layoutMaker.flags = DkImageFlags_UsageRender | DkImageFlags_UsagePresent | DkImageFlags_Usage2DEngine;
    if (windowCompression) {
        layoutMaker.flags |= DkImageFlags_HwCompression;
    }
    layoutMaker.format = DkImageFormat_RGBA8_Unorm;
    layoutMaker.dimensions[0] = swapWidth;
    layoutMaker.dimensions[1] = swapHeight;
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &layoutMaker);
    const uint32_t imageAlignment = dkImageLayoutGetAlignment(&layout);
    const uint32_t imageSize = AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), imageAlignment);
    gEarlyBoot.SwapchainMemory = MakeDeviceBlock(
        gEarlyBoot.Device, imageSize * swapchainCount, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
        "early window images");
    if (gEarlyBoot.SwapchainMemory == nullptr) {
        DestroyEarlyBootAllLocked();
        return false;
    }
    std::array<const DkImage*, kMaxSwapchainImages> images{};
    for (uint32_t i = 0U; i < swapchainCount; ++i) {
        dkImageInitialize(&gEarlyBoot.SwapchainImages[i], &layout, gEarlyBoot.SwapchainMemory, i * imageSize);
        dkImageViewDefaults(&gEarlyBoot.SwapchainViews[i], &gEarlyBoot.SwapchainImages[i]);
        images[i] = &gEarlyBoot.SwapchainImages[i];
    }
    NWindow* const win = nwindowGetDefault();
    nwindowSetDimensions(win, swapWidth, swapHeight);
    nwindowSetCrop(win, 0, 0, 0, 0);
    DkSwapchainMaker swapchainMaker;
    dkSwapchainMakerDefaults(&swapchainMaker, gEarlyBoot.Device, win, images.data(), swapchainCount);
    gEarlyBoot.Swapchain = dkSwapchainCreate(&swapchainMaker);
    if (gEarlyBoot.Swapchain == nullptr) {
        DestroyEarlyBootAllLocked();
        return false;
    }
    dkSwapchainSetSwapInterval(gEarlyBoot.Swapchain, 1);

    DkQueueMaker queueMaker;
    dkQueueMakerDefaults(&queueMaker, gEarlyBoot.Device);
    queueMaker.flags = DkQueueFlags_Graphics | DkQueueFlags_MediumPrio | DkQueueFlags_DisableZcull;
    queueMaker.commandMemorySize = 64U << 10;
    queueMaker.flushThreshold = 16U << 10;
    queueMaker.perWarpScratchMemorySize = 0U;
    gEarlyBoot.Queue = dkQueueCreate(&queueMaker);
    if (gEarlyBoot.Queue == nullptr) {
        DestroyEarlyBootAllLocked();
        return false;
    }
    constexpr uint32_t kEarlyCmdBytes = 64U << 10;
    gEarlyBoot.CmdMemory = MakeDeviceBlock(
        gEarlyBoot.Device, kEarlyCmdBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
        "early cmd memory");
    if (gEarlyBoot.CmdMemory == nullptr) {
        DestroyEarlyBootAllLocked();
        return false;
    }
    DkCmdBufMaker cmdMaker;
    dkCmdBufMakerDefaults(&cmdMaker, gEarlyBoot.Device);
    gEarlyBoot.Cmd = dkCmdBufCreate(&cmdMaker);
    if (gEarlyBoot.Cmd == nullptr) {
        DestroyEarlyBootAllLocked();
        return false;
    }

    const uint32_t stagingBytes = AlignUp(canvasWidth * canvasHeight * 4U, DK_MEMBLOCK_ALIGNMENT);
    gEarlyBoot.StagingMemory = MakeDeviceBlock(
        gEarlyBoot.Device, stagingBytes, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached,
        "early staging");
    if (gEarlyBoot.StagingMemory == nullptr) {
        DestroyEarlyBootAllLocked();
        return false;
    }
    gEarlyBoot.StagingCpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(gEarlyBoot.StagingMemory));
    gEarlyBoot.StagingGpu = dkMemBlockGetGpuAddr(gEarlyBoot.StagingMemory);
    gEarlyBoot.StagingBytes = stagingBytes;

    DkImageLayoutMaker srcMaker;
    dkImageLayoutMakerDefaults(&srcMaker, gEarlyBoot.Device);
    srcMaker.flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine;
    srcMaker.format = DkImageFormat_RGBA8_Unorm;
    srcMaker.dimensions[0] = canvasWidth;
    srcMaker.dimensions[1] = canvasHeight;
    DkImageLayout srcLayout;
    dkImageLayoutInitialize(&srcLayout, &srcMaker);
    const uint32_t srcAlign = dkImageLayoutGetAlignment(&srcLayout);
    const uint32_t srcSize = AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&srcLayout)), srcAlign);
    gEarlyBoot.SrcImageMemory = MakeDeviceBlock(
        gEarlyBoot.Device, srcSize, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "early src image");
    if (gEarlyBoot.SrcImageMemory == nullptr) {
        DestroyEarlyBootAllLocked();
        return false;
    }
    dkImageInitialize(&gEarlyBoot.SrcImage, &srcLayout, gEarlyBoot.SrcImageMemory, 0U);
    dkImageViewDefaults(&gEarlyBoot.SrcImageView, &gEarlyBoot.SrcImage);

    gEarlyBoot.SwapchainCount = swapchainCount;
    gEarlyBoot.SwapWidth = swapWidth;
    gEarlyBoot.SwapHeight = swapHeight;
    gEarlyBoot.ImageSize = imageSize;
    gEarlyBoot.WindowCompression = windowCompression;
    gEarlyBoot.CanvasWidth = canvasWidth;
    gEarlyBoot.CanvasHeight = canvasHeight;
    gEarlyBoot.Adopted = false;
    gEarlyBoot.FenceArmed = false;
    gEarlyBoot.Active.store(true, std::memory_order_release);
    std::fprintf(stderr, "SM3DL_LOADING_SCREEN early_deko3d=1 swapchain=%ux%ux%u canvas=%ux%u\n",
                 swapWidth, swapHeight, swapchainCount, canvasWidth, canvasHeight);
    return true;
}

uint8_t* EarlyBootBeginFrame(uint32_t* outStrideBytes) noexcept {
    if (!gEarlyBoot.Active.load(std::memory_order_acquire) || gEarlyBoot.StagingCpu == nullptr) {
        return nullptr;
    }
    if (gEarlyBoot.FenceArmed) {
        (void)dkFenceWait(&gEarlyBoot.Fence, 2'000'000'000LL);
        gEarlyBoot.FenceArmed = false;
    }
    if (outStrideBytes != nullptr) {
        *outStrideBytes = gEarlyBoot.CanvasWidth * 4U;
    }
    return gEarlyBoot.StagingCpu;
}

void EarlyBootEndFrame() noexcept {
    if (!gEarlyBoot.Active.load(std::memory_order_acquire) || gEarlyBoot.Queue == nullptr ||
        gEarlyBoot.Swapchain == nullptr || gEarlyBoot.Cmd == nullptr) {
        return;
    }
    if (dkQueueIsInErrorState(gEarlyBoot.Queue)) {
        return;
    }
    (void)dkMemBlockFlushCpuCache(gEarlyBoot.StagingMemory, 0U, gEarlyBoot.StagingBytes);
    const int slot = dkQueueAcquireImage(gEarlyBoot.Queue, gEarlyBoot.Swapchain);
    if (slot < 0 || slot >= static_cast<int>(gEarlyBoot.SwapchainCount)) {
        return;
    }
    constexpr uint32_t kEarlyCmdBytes = 64U << 10;
    dkCmdBufClear(gEarlyBoot.Cmd);
    dkCmdBufAddMemory(gEarlyBoot.Cmd, gEarlyBoot.CmdMemory, 0U, kEarlyCmdBytes);
    const DkCopyBuf srcBuf{gEarlyBoot.StagingGpu, 0U, 0U};
    const DkImageRect canvasRect{0U, 0U, 0U, gEarlyBoot.CanvasWidth, gEarlyBoot.CanvasHeight, 1U};
    dkCmdBufCopyBufferToImage(gEarlyBoot.Cmd, &srcBuf, &gEarlyBoot.SrcImageView, &canvasRect, 0U);
    dkCmdBufBarrier(gEarlyBoot.Cmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
    if (gEarlyBoot.SwapWidth == gEarlyBoot.CanvasWidth && gEarlyBoot.SwapHeight == gEarlyBoot.CanvasHeight) {
        dkCmdBufCopyImage(gEarlyBoot.Cmd, &gEarlyBoot.SrcImageView, &canvasRect,
                          &gEarlyBoot.SwapchainViews[static_cast<size_t>(slot)], &canvasRect, 0U);
    } else {
        const DkImageRect swapRect{0U, 0U, 0U, gEarlyBoot.SwapWidth, gEarlyBoot.SwapHeight, 1U};
        dkCmdBufBlitImage(gEarlyBoot.Cmd, &gEarlyBoot.SrcImageView, &canvasRect,
                          &gEarlyBoot.SwapchainViews[static_cast<size_t>(slot)], &swapRect,
                          DkBlitFlag_FilterLinear, 0U);
    }
    dkCmdBufBarrier(gEarlyBoot.Cmd, DkBarrier_Full, 0U);
    dkCmdBufSignalFence(gEarlyBoot.Cmd, &gEarlyBoot.Fence, true);
    const DkCmdList list = dkCmdBufFinishList(gEarlyBoot.Cmd);
    if (dkQueueIsInErrorState(gEarlyBoot.Queue)) {
        return;
    }
    dkQueueSubmitCommands(gEarlyBoot.Queue, list);
    dkQueueFlush(gEarlyBoot.Queue);
    if (!dkQueueIsInErrorState(gEarlyBoot.Queue)) {
        dkQueuePresentImage(gEarlyBoot.Queue, gEarlyBoot.Swapchain, slot);
    }
    gEarlyBoot.FenceArmed = true;
}

void EarlyBootStop(bool destroyIfUnadopted) noexcept {
    std::lock_guard<std::mutex> lock(gEarlyBootMutex);
    if (destroyIfUnadopted && !gEarlyBoot.Adopted) {
        DestroyEarlyBootAllLocked();
        return;
    }
    DestroyEarlyBootPresenterLocked();
    if (gEarlyBoot.Adopted) {
        // Ownership of Device, SwapchainMemory, and Swapchain already moved to
        // Fast::Deko3d::Device; clear our non-owning view pointers now that the
        // loading thread and early queue are stopped.
        gEarlyBoot.Swapchain = nullptr;
        gEarlyBoot.SwapWidth = 0U;
        gEarlyBoot.SwapHeight = 0U;
        gEarlyBoot.SwapchainCount = 0U;
        gEarlyBoot.ImageSize = 0U;
        gEarlyBoot.WindowCompression = false;
        gEarlyBoot.Adopted = false;
    }
}

bool EarlyBootActive() noexcept {
    return gEarlyBoot.Active.load(std::memory_order_acquire);
}

bool Device::Create(uint32_t width, uint32_t height, std::string* error) {
    const auto fail = [&](const char* what) {
        Log("create failed: %s", what);
        if (error != nullptr) {
            *error = std::string("deko3d: ") + what;
        }
        Destroy();
        return false;
    };
    mWidth = width;
    mHeight = height;
    Log("deko3d: creating device for a %ux%u window", width, height);

    if (ConfigFilePresent("deko3d_log_sync")) {
        if (std::FILE* file = std::fopen(SwitchPath("config/deko3d_log_sync").c_str(), "rb")) {
            std::fclose(file);
            mLogAlwaysDirect = true;
            {
                const std::lock_guard lock(gLogMutex);
                gLogAlwaysSyncDirect = true;
            }
            FlushDirectLog();
        }
    }

    // Window images: render target + present, compressed (not on the
    // present thread: dkQueuePresentImage decompresses them, nwindow alone
    // does not).
    if (ConfigFilePresent("deko3d_present_thread")) {
        if (std::FILE* file = std::fopen(SwitchPath("config/deko3d_present_thread").c_str(), "rb")) {
            std::fclose(file);
            mPresentThreaded = true;
            if (ConfigFilePresent("deko3d_present_mailbox")) {
                if (std::FILE* mailbox = std::fopen(SwitchPath("config/deko3d_present_mailbox").c_str(), "rb")) {
                    std::fclose(mailbox);
                    mMailbox = true;
                }
            }
        }
    }
    {
        std::string countText;
        const bool countPresent = ReadShortDeko3dConfig("config/deko3d_swapchain_images", &countText);
        std::string forceFourText;
        const bool forceFourPresent = ReadShortDeko3dConfig("config/deko3d_swapchain_4", &forceFourText);
        bool ignoredLegacyFour = false;
        mSwapchainCount = ResolveDeko3dSwapchainImages(countPresent, countText, forceFourPresent, forceFourText,
                                                       &ignoredLegacyFour);
        if (ignoredLegacyFour) {
            Log("deko3d: ignoring legacy swapchain count 4 in config/deko3d_swapchain_images "
                "(using %u; create config/deko3d_swapchain_4 to force 4)",
                mSwapchainCount);
        }
    }
    // Window images without hardware compression by default: dkQueuePresentImage
    // runs a full-screen decompression pass over a compressed window image at
    // every present (deko3d's Queue::decompressSurface), after the frame's last
    // timestamp, so that pass is in no GPU time of perf.txt. The scanout writes
    // every pixel once, so compression saves it little. Create
    // config/deko3d_window_compression containing "1" to re-enable for A/B.
    {
        std::string compText;
        const bool compPresent = ReadShortDeko3dConfig("config/deko3d_window_compression", &compText);
        mWindowCompression = ResolveDeko3dWindowCompression(compPresent, compText);
    }
    // config/deko3d_early_tail: on by default (see SubmitTail); "0" disables.
    {
        std::string tailText;
        const bool tailPresent = ReadShortDeko3dConfig("config/deko3d_early_tail", &tailText);
        mEarlyTail = ResolveDeko3dEarlyTail(tailPresent, tailText);
    }
    Log("deko3d: window images %s, scanout submitted %s the pacer's wait",
        mPresentThreaded || !mWindowCompression ? "uncompressed" : "compressed", mEarlyTail ? "before" : "after");

    bool adoptedEarlyBoot = false;
    uint32_t imageSize = 0U;
    DkImageLayoutMaker layoutMaker{};
    {
        std::lock_guard<std::mutex> lock(gEarlyBootMutex);
        if (gEarlyBoot.Active.load(std::memory_order_acquire) && !gEarlyBoot.Adopted &&
            gEarlyBoot.Device != nullptr && gEarlyBoot.Swapchain != nullptr && !mPresentThreaded &&
            gEarlyBoot.SwapchainCount == mSwapchainCount && gEarlyBoot.WindowCompression == mWindowCompression &&
            gEarlyBoot.SwapWidth == width && gEarlyBoot.SwapHeight == height) {
            mDevice = gEarlyBoot.Device;
            mSwapchainMemory = gEarlyBoot.SwapchainMemory;
            mSwapchainImages = gEarlyBoot.SwapchainImages;
            mSwapchainViews = gEarlyBoot.SwapchainViews;
            mSwapchain = gEarlyBoot.Swapchain;
            imageSize = gEarlyBoot.ImageSize;
            gEarlyBoot.Device = nullptr;
            gEarlyBoot.SwapchainMemory = nullptr;
            gEarlyBoot.Adopted = true;
            mAdoptedEarlyBootSwapchain = true;
            adoptedEarlyBoot = true;
        }
    }
    if (!adoptedEarlyBoot && EarlyBootActive()) {
        // Rare mid-boot dock/config change: tear down early-boot swapchain cleanly
        // before creating a fresh device/swapchain at the requested dimensions.
        if (const auto preAcquire = TakePreSwapchainCreateCallback(); preAcquire != nullptr) {
            preAcquire();
        } else {
            EarlyBootStop(true);
        }
    }
    if (adoptedEarlyBoot) {
        Log("deko3d: adopted persistent early-boot device + swapchain (%ux%u x %u)", mWidth, mHeight, mSwapchainCount);
        SetSwapchainImageCount(mSwapchainCount);
        mLastTailFinishedBeforeSwap = false;
        mPreHandoffRenderPending = false;
        SetLastTailFinishedBeforeSwap(false);
    } else {
        // When HOS firmware version is unavailable (0, e.g., emulators without
        // installed firmware), libnx nvGpuChannelKickoff() falls back to legacy
        // HOS < 4.0 nvioctlChannel_SubmitGpfifo(), which hard-rejects > 512
        // GPFIFO entries with LibnxError_BadInput and triggers
        // dk::detail::Queue::flush abort. Real Switch always has a non-zero
        // hosversionGet(), so real hardware is untouched.
        if (hosversionGet() == 0U) {
            hosversionSet(MAKEHOSVERSION(19, 0, 0));
        }

        DkDeviceMaker deviceMaker;
        dkDeviceMakerDefaults(&deviceMaker);
        deviceMaker.cbDebug = &DebugCallback;
        deviceMaker.cbAlloc = &AllocCallback;
        deviceMaker.cbFree = &FreeCallback;
        deviceMaker.flags = DkDeviceFlags_DepthMinusOneToOne | DkDeviceFlags_OriginUpperLeft;
        mDevice = dkDeviceCreate(&deviceMaker);
        if (mDevice == nullptr) {
            return fail("dkDeviceCreate");
        }
        Log("deko3d: device created");

        dkImageLayoutMakerDefaults(&layoutMaker, mDevice);
        layoutMaker.flags = DkImageFlags_UsageRender | DkImageFlags_UsagePresent | DkImageFlags_Usage2DEngine;
        if (!mPresentThreaded && mWindowCompression) {
            layoutMaker.flags |= DkImageFlags_HwCompression;
        }
        layoutMaker.format = DkImageFormat_RGBA8_Unorm;
        layoutMaker.dimensions[0] = width;
        layoutMaker.dimensions[1] = height;
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &layoutMaker);
        const uint32_t imageAlignment = dkImageLayoutGetAlignment(&layout);
        imageSize = AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), imageAlignment);
        mSwapchainMemory = MakeBlock(imageSize * mSwapchainCount, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                                     "window images");
        if (mSwapchainMemory == nullptr) {
            return fail("window image memory");
        }
        for (uint32_t index = 0; index < mSwapchainCount; ++index) {
            dkImageInitialize(&mSwapchainImages[index], &layout, mSwapchainMemory, index * imageSize);
            dkImageViewDefaults(&mSwapchainViews[index], &mSwapchainImages[index]);
        }
        SetSwapchainImageCount(mSwapchainCount);
        mLastTailFinishedBeforeSwap = false;
        mPreHandoffRenderPending = false;
        SetLastTailFinishedBeforeSwap(false);
        // When a pre-swapchain handoff callback is registered (CPU loading screen),
        // defer dkSwapchainCreate() until the very first AcquireWindow() or Resize()
        // so the CPU loading screen keeps animating smoothly on nwindowGetDefault()
        // during shader-pack loading, warm reserve allocation, audio, and font setup.
        if (GetPreSwapchainCreateCallback() == nullptr) {
            if (!EnsureSwapchain()) {
                return fail("dkSwapchainCreate");
            }
        } else {
            Log("deko3d: deferring swapchain of %u images until first present", mSwapchainCount);
        }
    }

    // Main graphics queue: hardware ZCULL enabled by default with strict
    // hazard invalidation in GfxRenderingAPIDeko3d (config/deko3d_zcull = "0"
    // disables as a clean kill-switch). Early-boot queue (:560) stays OFF.
    std::string zcullText;
    const bool zcullPresent = ReadShortDeko3dConfig("config/deko3d_zcull", &zcullText);
    const bool enableZcull = ResolveDeko3dZcull(zcullPresent, zcullText);
    mZcullEnabled = enableZcull;
    DkQueueMaker queueMaker;
    dkQueueMakerDefaults(&queueMaker, mDevice);
    queueMaker.flags = DkQueueFlags_Graphics | DkQueueFlags_MediumPrio |
                       (enableZcull ? 0U : static_cast<uint32_t>(DkQueueFlags_DisableZcull));
    queueMaker.commandMemorySize = 1U << 20;
    queueMaker.flushThreshold = 128U << 10;
    // Shaders that spill need more than the default 2 KiB per warp
    // (ShaderStore refuses the ones above it).
    queueMaker.perWarpScratchMemorySize = kPerWarpScratchBytes;
    mQueue = dkQueueCreate(&queueMaker);
    if (mQueue == nullptr) {
        return fail("dkQueueCreate");
    }
    Log("deko3d: queue created");

    mCommandMemory = MakeBlock(kCommandSliceBytes * kFramesInFlight,
                               DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, "command memory");
    if (mCommandMemory == nullptr) {
        return fail("command memory");
    }
    DkCmdBufMaker cmdMaker;
    dkCmdBufMakerDefaults(&cmdMaker, mDevice);
    cmdMaker.userData = this;
    cmdMaker.cbAddMem = &Device::AddCommandMemory;
    mCmd = dkCmdBufCreate(&cmdMaker);
    if (mCmd == nullptr) {
        return fail("dkCmdBufCreate");
    }
    mTimestamps = MakeBlock(DK_MEMBLOCK_ALIGNMENT, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                            "timestamps");
    mTimestampsGpu = mTimestamps != nullptr ? dkMemBlockGetGpuAddr(mTimestamps) : DK_GPU_ADDR_INVALID;
    // Pre-allocate each frame slot's stream block at boot (10 MiB on full
    // Title Override RAM, 4 MiB in applet mode) so heavy overworld burst frames
    // never stall the render thread on a CpuUncached dkMemBlockCreate remap.
    {
        // Sized from the newlib heap the blocks come from (gfx_deko3d_memory_policy.h).
        const uint32_t reserveStreamBytes =
            MemoryPolicy::ComputeWarmReserve(MemoryPolicy::QueryFullRam()).StreamBlockBytes;
        mStreamBlockBytes = reserveStreamBytes != 0U ? reserveStreamBytes : kStreamBlockBytes;
        for (FrameSlot& slot : mSlots) {
            DkMemBlock block =
                MakeBlock(mStreamBlockBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, "prewarm stream");
            if (block == nullptr) {
                break;
            }
            slot.StreamBlocks.push_back({block, static_cast<uint8_t*>(dkMemBlockGetCpuAddr(block)),
                                         dkMemBlockGetGpuAddr(block), mStreamBlockBytes});
            ++mStats.StreamBlocks;
        }
    }
    if (ConfigFilePresent("deko3d_sync_check")) {
        if (std::FILE* file = std::fopen(SwitchPath("config/deko3d_sync_check").c_str(), "rb")) {
            char word[64];
            while (std::fscanf(file, "%63s", word) == 1) {
                if (std::strcmp(word, "nowait") == 0) {
                    mSyncNoWait = true;
                } else if (std::strncmp(word, "trace_from=", 11) == 0) {
                    // Name each checkpoint in the log before waiting on it, from
                    // this frame on: a wait that never returns leaves its name as
                    // the last line.
                    mSyncTraceFrom = std::strtoull(word + 11, nullptr, 10);
                } else {
                    mSyncPoints.emplace_back(word);
                }
            }
            std::fclose(file);
            mSyncCheck = true;
            std::string points;
            for (const std::string& point : mSyncPoints) {
                points += ' ';
                points += point;
            }
            Log("sync check on (slow; diagnosis only): %s at%s%s", mSyncNoWait ? "submit only" : "submit and wait",
                points.empty() ? " every operation" : points.c_str(), "");
        }
    }
    if (mMailbox && !CreateMailbox(layoutMaker)) {
        return fail("present mailbox");
    }
    if (mPresentThreaded) {
        Log("deko3d: starting the present thread");
        StartPresentThread();
        Log("present thread on (config/deko3d_present_thread)%s",
            mMailbox ? ", mailbox (config/deko3d_present_mailbox)" : "");
    }
    gPerfSyncCheck.store(mSyncCheck, std::memory_order_relaxed);
    gPerfLive.store(true, std::memory_order_release);
    Log("deko3d: ready (window image %u KiB x %u, %u frames in flight, zcull %s)", imageSize >> 10, mSwapchainCount,
        kFramesInFlight, enableZcull ? "on" : "off");
    return true;
}

bool Device::Resize(uint32_t width, uint32_t height, std::string* error) {
    if (mDevice == nullptr || width == 0U || height == 0U) {
        return false;
    }
    if (mWidth == width && mHeight == height) {
        return true;
    }
    if (mFrameOpen) {
        Submit();
        mFrameOpen = false;
    }
    mRenderTargetDirty = false;
    mCompressedTargetDirty = false;
    StopPresentThread();
    WaitIdle();
    {
        const std::lock_guard<std::mutex> lock(mThumbMutex);
        mThumbCaptureRequested.store(false, std::memory_order_release);
        mThumbInFlight.store(false, std::memory_order_release);
        mThumbPendingSubmit = false;
    }
    if (mReadback != nullptr) {
        dkMemBlockDestroy(mReadback);
        mReadback = nullptr;
    }
    if (mRawReadback != nullptr) {
        dkMemBlockDestroy(mRawReadback);
        mRawReadback = nullptr;
        mRawReadbackBytes = 0U;
    }
    DestroyMailbox();
    if (mAdoptedEarlyBootSwapchain) {
        if (const auto preAcquire = TakePreSwapchainCreateCallback(); preAcquire != nullptr) {
            preAcquire();
        } else {
            EarlyBootStop(false);
        }
        mAdoptedEarlyBootSwapchain = false;
    }
    if (gHandoffLogBatchActive) {
        gHandoffLogBatchActive = false;
        EndLogBatch();
    }
    if (mSwapchain != nullptr) {
        dkSwapchainDestroy(mSwapchain);
        mSwapchain = nullptr;
    }
    if (mSwapchainMemory != nullptr) {
        dkMemBlockDestroy(mSwapchainMemory);
        mSwapchainMemory = nullptr;
    }
    mWidth = width;
    mHeight = height;
    mWindowSlot = -1;

    DkImageLayoutMaker layoutMaker;
    dkImageLayoutMakerDefaults(&layoutMaker, mDevice);
    layoutMaker.flags = DkImageFlags_UsageRender | DkImageFlags_UsagePresent | DkImageFlags_Usage2DEngine;
    if (!mPresentThreaded && mWindowCompression) {
        layoutMaker.flags |= DkImageFlags_HwCompression;
    }
    layoutMaker.format = DkImageFormat_RGBA8_Unorm;
    layoutMaker.dimensions[0] = width;
    layoutMaker.dimensions[1] = height;
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &layoutMaker);
    const uint32_t imageAlignment = dkImageLayoutGetAlignment(&layout);
    const uint32_t imageSize = AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), imageAlignment);
    mSwapchainMemory = MakeBlock(imageSize * mSwapchainCount, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                                 "window images");
    if (mSwapchainMemory == nullptr) {
        if (error != nullptr) *error = "deko3d: resize window image memory";
        return false;
    }
    std::array<const DkImage*, kMaxSwapchainImages> images{};
    for (uint32_t index = 0; index < mSwapchainCount; ++index) {
        dkImageInitialize(&mSwapchainImages[index], &layout, mSwapchainMemory, index * imageSize);
        dkImageViewDefaults(&mSwapchainViews[index], &mSwapchainImages[index]);
        images[index] = &mSwapchainImages[index];
    }
    if (const auto preAcquire = TakePreSwapchainCreateCallback(); preAcquire != nullptr) {
        if (!gHandoffLogBatchActive) {
            BeginLogBatch();
            gHandoffLogBatchActive = true;
        }
        preAcquire();
    }
    nwindowSetDimensions(nwindowGetDefault(), width, height);
    DkSwapchainMaker swapchainMaker;
    dkSwapchainMakerDefaults(&swapchainMaker, mDevice, nwindowGetDefault(), images.data(), mSwapchainCount);
    mSwapchain = dkSwapchainCreate(&swapchainMaker);
    if (mSwapchain == nullptr) {
        if (gHandoffLogBatchActive) {
            gHandoffLogBatchActive = false;
            EndLogBatch();
        }
        if (error != nullptr) *error = "deko3d: resize dkSwapchainCreate";
        return false;
    }
    dkSwapchainSetSwapInterval(mSwapchain, 1);
    SetSwapchainImageCount(mSwapchainCount);
    if (mMailbox && !CreateMailbox(layoutMaker)) {
        if (error != nullptr) *error = "deko3d: resize mailbox";
        return false;
    }
    if (mPresentThreaded) {
        StartPresentThread();
    }
    Log("deko3d: resized window to %ux%u", width, height);
    return true;
}

bool Device::ReadWindowRgb8(uint32_t width, uint32_t height, uint8_t* rgb) {
    if (mDevice == nullptr || mWindowSlot < 0 || rgb == nullptr || width == 0U || height == 0U ||
        CheckQueueError("read_window")) {
        return false;
    }
    if (mReadback == nullptr) {
        mReadback = MakeBlock(AlignUp(mWidth * mHeight * 4U, DK_MEMBLOCK_ALIGNMENT),
                              DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, "screenshot readback");
        if (mReadback == nullptr) {
            return false;
        }
    }
    const DkImageView& view = mMailbox ? mMailboxViews[static_cast<size_t>(mWindowSlot)]
                                       : mSwapchainViews[static_cast<size_t>(mWindowSlot)];
    // The frame's draws into the window image finish before the copy, and the
    // copy leaves the GPU caches before the CPU reads it.
    dkCmdBufBarrier(mCmd, DkBarrier_Full, 0);
    const DkImageRect rect{0, 0, 0, mWidth, mHeight, 1};
    const DkCopyBuf destination{dkMemBlockGetGpuAddr(mReadback), 0, 0};
    dkCmdBufCopyImageToBuffer(mCmd, &view, &rect, &destination, 0);
    dkCmdBufBarrier(mCmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
    Submit();
    if (CheckQueueError("read_window.wait")) {
        return false;
    }
    dkQueueWaitIdle(mQueue);
    const auto* source = static_cast<const uint8_t*>(dkMemBlockGetCpuAddr(mReadback));
    for (uint32_t y = 0; y < height; ++y) {
        uint8_t* row = rgb + static_cast<size_t>(y) * width * 3U;
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t* pixel = row + static_cast<size_t>(x) * 3U;
            if (x < mWidth && y < mHeight) {
                const uint8_t* texel = source + (static_cast<size_t>(y) * mWidth + x) * 4U;
                pixel[0] = texel[0];
                pixel[1] = texel[1];
                pixel[2] = texel[2];
            } else {
                pixel[0] = pixel[1] = pixel[2] = 0U;
            }
        }
    }
    return true;
}

bool Device::ReadImageRgba8(const DkImageView& view, uint32_t width, uint32_t height, std::vector<uint8_t>& outRgba) {
    if (mDevice == nullptr || mCmd == nullptr || mQueue == nullptr || width == 0U || height == 0U ||
        CheckQueueError("read_image")) {
        return false;
    }
    const uint64_t bytes = uint64_t{width} * height * 4U;
    if (bytes > 0x7FFFFFFFULL) {
        return false;
    }
    if (mRawReadback == nullptr || mRawReadbackBytes < bytes) {
        if (mRawReadback != nullptr) {
            if (!CheckQueueError("read_image.realloc")) {
                dkQueueWaitIdle(mQueue);
            }
            dkMemBlockDestroy(mRawReadback);
            mRawReadback = nullptr;
            mRawReadbackBytes = 0U;
        }
        const uint64_t allocBytes = AlignUp(bytes, DK_MEMBLOCK_ALIGNMENT);
        mRawReadback = MakeBlock(allocBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                 "raw copy readback");
        if (mRawReadback == nullptr) {
            return false;
        }
        mRawReadbackBytes = allocBytes;
    }
    dkCmdBufBarrier(mCmd, DkBarrier_Full, 0);
    const DkImageRect rect{0U, 0U, 0U, width, height, 1U};
    const DkCopyBuf destination{dkMemBlockGetGpuAddr(mRawReadback), 0U, 0U};
    dkCmdBufCopyImageToBuffer(mCmd, &view, &rect, &destination, 0U);
    dkCmdBufBarrier(mCmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
    // Bracket mid-frame synchronous readback submits with Draws/Idle marks so
    // the CPU wait and subsequent work before the next command list are billed
    // to Idle instead of inflating SplitGpuScene into fake +2f gpu_late spikes.
    const bool bracketIdle = mTimestamps != nullptr && mFrameOpen && mWindowSlot < 0 &&
                             EarlySubmitMarksFit(mSlots[mSlot].MarkCount, kMaxGpuMarks);
    if (bracketIdle) {
        Mark(GpuMark::Draws);
    }
    Submit();
    if (CheckQueueError("read_image.wait")) {
        return false;
    }
    dkQueueWaitIdle(mQueue);
    if (bracketIdle) {
        Mark(GpuMark::Idle);
    }
    outRgba.resize(static_cast<size_t>(bytes));
    std::memcpy(outRgba.data(), dkMemBlockGetCpuAddr(mRawReadback), static_cast<size_t>(bytes));
    return true;
}

bool Device::BeginAsyncThumbnailCapture() noexcept {
    if (mDevice == nullptr || mQueue == nullptr) {
        return false;
    }
    if (mThumbInFlight.load(std::memory_order_acquire)) {
        return true;
    }
    mThumbCaptureRequested.store(true, std::memory_order_release);
    return true;
}

void Device::RecordPendingAsyncThumbnailIfRequested() {
    if (mDevice == nullptr || !mFrameOpen || mWindowSlot < 0 || mWidth == 0U || mHeight == 0U) {
        return;
    }
    if (mThumbPendingSubmit || mThumbInFlight.load(std::memory_order_acquire)) {
        return;
    }
    if (CheckQueueError("thumb")) {
        mThumbCaptureRequested.store(false, std::memory_order_release);
        return;
    }
    if (!mThumbCaptureRequested.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    const std::lock_guard<std::mutex> lock(mThumbMutex);
    if (mThumbImageMemory == nullptr) {
        DkImageLayoutMaker maker;
        dkImageLayoutMakerDefaults(&maker, mDevice);
        maker.flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine;
        maker.format = DkImageFormat_RGBA8_Unorm;
        maker.dimensions[0] = kDeko3dAsyncThumbWidth;
        maker.dimensions[1] = kDeko3dAsyncThumbHeight;
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &maker);
        const uint32_t imgAlign = dkImageLayoutGetAlignment(&layout);
        const uint32_t imgSize =
            AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), imgAlign);
        mThumbImageMemory =
            MakeBlock(imgSize, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "async thumb image");
        if (mThumbImageMemory == nullptr) {
            return;
        }
        dkImageInitialize(&mThumbImage, &layout, mThumbImageMemory, 0U);
        dkImageViewDefaults(&mThumbImageView, &mThumbImage);
    }
    if (mThumbStaging == nullptr) {
        const uint32_t stagingBytes = Deko3dAsyncThumbStagingBytes(DK_MEMBLOCK_ALIGNMENT);
        mThumbStaging = MakeBlock(stagingBytes,
                                  DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                  "async thumb staging");
        if (mThumbStaging == nullptr) {
            return;
        }
    }
    const DkImageView& srcView = mMailbox ? mMailboxViews[static_cast<size_t>(mWindowSlot)]
                                          : mSwapchainViews[static_cast<size_t>(mWindowSlot)];
    // Order prior window rendering before linear 2D downsample (2D engine on
    // Subch 3 requires a standalone pre-WFI DkBarrier_Full before L2Cache
    // invalidation on Maxwell, matching ReadWindowRgb8/ReadImageRgba8), then
    // copy the tiny 240x135 image into CPU-readable staging and signal
    // mThumbFence in the active frame's command list (zero dkQueueWaitIdle).
    dkCmdBufBarrier(mCmd, DkBarrier_Full, 0U);
    dkCmdBufBarrier(mCmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
    mRenderTargetDirty = false;
    mCompressedTargetDirty = false;
    const DkImageRect srcRect{0U, 0U, 0U, mWidth, mHeight, 1U};
    const DkImageRect dstRect{0U, 0U, 0U, kDeko3dAsyncThumbWidth, kDeko3dAsyncThumbHeight, 1U};
    dkCmdBufBlitImage(mCmd, &srcView, &srcRect, &mThumbImageView, &dstRect,
                      DkBlitFlag_FilterLinear, 0U);
    dkCmdBufBarrier(mCmd, DkBarrier_Full, 0U);
    dkCmdBufBarrier(mCmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
    const DkCopyBuf dstBuf{dkMemBlockGetGpuAddr(mThumbStaging), 0U, 0U};
    dkCmdBufCopyImageToBuffer(mCmd, &mThumbImageView, &dstRect, &dstBuf, 0U);
    dkCmdBufBarrier(mCmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
    mThumbFence = {};
    dkCmdBufSignalFence(mCmd, &mThumbFence, false);
    // Defer publishing mThumbInFlight until Device::Submit() has actually
    // submitted and flushed mCmd to mQueue so Core 0 never calls dkFenceWait
    // on an unsubmitted DkFence.
    mThumbPendingSubmit = true;
}

bool Device::TryConsumeAsyncThumbnail(std::vector<uint8_t>& outRgba,
                                      uint32_t& outWidth,
                                      uint32_t& outHeight) {
    outWidth = 0U;
    outHeight = 0U;
    if (!mThumbInFlight.load(std::memory_order_acquire)) {
        return false;
    }
    const std::lock_guard<std::mutex> lock(mThumbMutex);
    if (!mThumbInFlight.load(std::memory_order_acquire) || mThumbStaging == nullptr) {
        return false;
    }
    if (dkFenceWait(&mThumbFence, 0) != DkResult_Success) {
        return false;
    }
    outRgba.resize(kDeko3dAsyncThumbRgbaBytes);
    std::memcpy(outRgba.data(), dkMemBlockGetCpuAddr(mThumbStaging), kDeko3dAsyncThumbRgbaBytes);
    // Swapchain color targets can leave auxiliary/zero alpha in sky pixels;
    // force full opacity so Rewind UI thumbnails never bleed card backing.
    for (size_t i = 3U; i < outRgba.size(); i += 4U) {
        outRgba[i] = 0xFFU;
    }
    outWidth = kDeko3dAsyncThumbWidth;
    outHeight = kDeko3dAsyncThumbHeight;
    mThumbInFlight.store(false, std::memory_order_release);
    return true;
}

// ---------------------------------------------------------------------------
// Burst frame recorder. The ring state machine and the SBURST01 format are in
// gfx_deko3d_burst_recorder.h; here are the GPU side, the copy worker and the
// teardown.
//
//   render thread: RecordBurstCaptureFrame records blit + copy + fence into
//                  the open command list (ring slot Acquired); Submit() hands
//                  it to the queue and only then marks the slot Submitted, so
//                  the worker never waits on a fence the queue has not seen.
//   copy worker:   waits for the fence of the oldest Submitted slot, copies
//                  the frame into the RAM ring, completes the slot.

bool Device::ArmBurstCapture(std::string_view specString) {
    if (mDevice == nullptr || mQueue == nullptr) {
        return false;
    }
    if (mBurstArmed.load(std::memory_order_acquire) || mBurstWorker.joinable() || mBurstFrames != nullptr) {
        Log("burst capture: already armed");
        return false;
    }
    std::optional<BurstCaptureSpec> spec = ParseBurstCaptureSpec(specString);
    if (!spec) {
        Log("burst capture: bad spec (want start:count[:half|full]:outpath)");
        return false;
    }
    if (CheckQueueError("burst.arm")) {
        return false;
    }
    const uint32_t width = BurstFrameWidth(spec->HalfScale);
    const uint32_t height = BurstFrameHeight(spec->HalfScale);
    const uint64_t ringBytes = BurstFrameBytes(spec->HalfScale) * spec->FrameCount;
    // The whole capture, up front: nothing is allocated while frames arrive.
    // Not zeroed, so pages are first touched by the worker.
    uint8_t* frames = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(ringBytes)));
    if (frames == nullptr) {
        Log("burst capture: no memory for %u frames of %ux%u (%llu KiB)", spec->FrameCount, width, height,
            static_cast<unsigned long long>(ringBytes >> 10));
        return false;
    }
    DkImageLayoutMaker maker;
    dkImageLayoutMakerDefaults(&maker, mDevice);
    maker.flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine;
    maker.format = DkImageFormat_RGBA8_Unorm;
    maker.dimensions[0] = width;
    maker.dimensions[1] = height;
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &maker);
    const uint32_t imageSize =
        AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), dkImageLayoutGetAlignment(&layout));
    const uint32_t stagingSize = static_cast<uint32_t>(BurstStagingRingState::SlotAllocationBytes(spec->HalfScale));
    bool allocated = true;
    for (BurstGpuSlot& slot : mBurstSlots) {
        slot.ImageMemory = MakeBlock(imageSize, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image, "burst image");
        slot.Staging =
            MakeBlock(stagingSize, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, "burst staging");
        if (slot.ImageMemory == nullptr || slot.Staging == nullptr) {
            allocated = false;
            break;
        }
        dkImageInitialize(&slot.Image, &layout, slot.ImageMemory, 0U);
        dkImageViewDefaults(&slot.View, &slot.Image);
        slot.Fence = {};
    }
    if (!allocated) {
        Log("burst capture: no GPU memory for %u staging slots of %ux%u", kBurstStagingSlots, width, height);
        DestroyBurstGpuSlots();
        std::free(frames);
        return false;
    }
    {
        const std::lock_guard<std::mutex> lock(mBurstMutex);
        mBurstRing = BurstStagingRingState(*spec);
        mBurstFencePendingMask = 0U;
        mBurstStop = false;
        mBurstAbort = false;
    }
    mBurstSpec = std::move(*spec);
    mBurstFrames = frames;
    mBurstMetas.clear();
    mBurstMetas.reserve(mBurstSpec.FrameCount);
    mBurstPendingSubmitMask = 0U;
    mBurstNextFrame = 0U;
    mBurstWorker = std::thread([this] { BurstCopyWorkerLoop(); });
    mBurstArmed.store(true, std::memory_order_release);
    Log("burst capture: armed, frames %llu..%llu at %ux%u, RAM ring %llu KiB, to %s",
        static_cast<unsigned long long>(mBurstSpec.StartFrame),
        static_cast<unsigned long long>(mBurstSpec.StartFrame + mBurstSpec.FrameCount - 1U), width, height,
        static_cast<unsigned long long>(ringBytes >> 10), mBurstSpec.OutPath.c_str());
    return true;
}

bool Device::IsBurstCaptureFrameActive() const noexcept {
    return mBurstArmed.load(std::memory_order_acquire) && IsBurstFrame(mBurstSpec, mFrame);
}

void Device::RecordBurstCaptureFrame(uint64_t frameIndex, float lastBusyMs) {
    // Render-thread copies of the window: a frame outside it, or one already
    // offered (SubmitTail, then EndFrame), costs a few compares and no lock.
    if (!IsBurstFrame(mBurstSpec, frameIndex) || frameIndex < mBurstNextFrame) {
        return;
    }
    if (mDevice == nullptr || !mFrameOpen || mWindowSlot < 0 || mWidth == 0U || mHeight == 0U) {
        return;
    }
    if (CheckQueueError("burst")) {
        return;
    }
    mBurstNextFrame = frameIndex + 1U;
    std::optional<uint32_t> acquired;
    {
        const std::lock_guard<std::mutex> lock(mBurstMutex);
        // Zero-timeout polls only, and only of fences nobody saw signal yet.
        // The worker clears the bit of every slot it completes, so in steady
        // state there is nothing to poll; a slot the worker still owns is
        // refused by its phase, and its fence is the worker's to wait on.
        uint32_t slotBusyMask = 0U;
        for (uint32_t i = 0; i < kBurstStagingSlots; ++i) {
            const uint32_t bit = 1U << i;
            if ((mBurstFencePendingMask & bit) == 0U || mBurstRing.Slots[i].Phase != BurstSlotPhase::Free) {
                continue;
            }
            if (dkFenceWait(&mBurstSlots[i].Fence, 0) == DkResult_Success) {
                mBurstFencePendingMask &= ~bit;
            } else {
                slotBusyMask |= bit;
            }
        }
        acquired = mBurstRing.TryAcquireSlot(frameIndex, slotBusyMask);
    }
    if (!acquired) {
        return; // every slot in flight: dropped and counted, never waited for
    }
    BurstGpuSlot& gpu = mBurstSlots[*acquired];
    const DkImageView& srcView = mMailbox ? mMailboxViews[static_cast<size_t>(mWindowSlot)]
                                          : mSwapchainViews[static_cast<size_t>(mWindowSlot)];
    // The thumbnail's sequence (RecordPendingAsyncThumbnailIfRequested): order
    // the window rendering before the 2D blit, the blit before the copy into
    // the staging block, then the slot's fence in this frame's command list.
    dkCmdBufBarrier(mCmd, DkBarrier_Full, 0U);
    dkCmdBufBarrier(mCmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
    mRenderTargetDirty = false;
    mCompressedTargetDirty = false;
    const DkImageRect srcRect{0U, 0U, 0U, mWidth, mHeight, 1U};
    const DkImageRect dstRect{0U, 0U, 0U, BurstFrameWidth(mBurstSpec.HalfScale),
                              BurstFrameHeight(mBurstSpec.HalfScale), 1U};
    dkCmdBufBlitImage(mCmd, &srcView, &srcRect, &gpu.View, &dstRect, DkBlitFlag_FilterLinear, 0U);
    dkCmdBufBarrier(mCmd, DkBarrier_Full, 0U);
    dkCmdBufBarrier(mCmd, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
    const DkCopyBuf dstBuf{dkMemBlockGetGpuAddr(gpu.Staging), 0U, 0U};
    dkCmdBufCopyImageToBuffer(mCmd, &gpu.View, &dstRect, &dstBuf, 0U);
    dkCmdBufBarrier(mCmd, DkBarrier_Full, DkInvalidateFlags_L2Cache);
    gpu.Fence = {};
    dkCmdBufSignalFence(mCmd, &gpu.Fence, false);
    gpu.PendingFrame = frameIndex;
    gpu.PendingBusyMs = lastBusyMs;
    mBurstPendingSubmitMask |= 1U << *acquired;
}

// From Submit(): the slots recorded since the last submit. submitted=false
// when the command list never reached the queue; those frames are dropped.
void Device::PublishPendingBurstSlots(bool submitted) noexcept {
    const uint32_t pending = std::exchange(mBurstPendingSubmitMask, 0U);
    if (pending == 0U) {
        return;
    }
    const uint32_t flags = mBurstSpec.HalfScale ? kBurstFrameFlagHalfScale : 0U;
    {
        const std::lock_guard<std::mutex> lock(mBurstMutex);
        for (uint32_t i = 0; i < kBurstStagingSlots; ++i) {
            const uint32_t bit = 1U << i;
            if ((pending & bit) == 0U) {
                continue;
            }
            const BurstGpuSlot& gpu = mBurstSlots[i];
            if (submitted && mBurstRing.MarkSlotSubmitted(i, gpu.PendingFrame, gpu.PendingBusyMs, flags)) {
                mBurstFencePendingMask |= bit;
            } else {
                (void)mBurstRing.ReleaseSlot(i);
            }
        }
    }
    if (submitted) {
        mBurstWake.notify_one();
    }
}

void Device::BurstCopyWorkerLoop() {
    // Service priority, below Render (0x2D) and PicaPlan (0x2E): the copies
    // run in what the frame leaves over.
    svcSetThreadPriority(CUR_THREAD_HANDLE, 0x3B);
    // A fence that takes longer than this: look at the stop words again.
    constexpr int64_t kFenceWaitNs = 50'000'000;
    // At teardown: how long one queued copy may take before it is given up.
    constexpr int64_t kDrainWaitNs = 2'000'000'000;
    const size_t frameBytes = static_cast<size_t>(BurstFrameBytes(mBurstSpec.HalfScale));
    std::unique_lock<std::mutex> lock(mBurstMutex);
    for (;;) {
        mBurstWake.wait(lock, [this] { return mBurstStop || mBurstRing.OldestSubmittedSlot().has_value(); });
        if (mBurstAbort) {
            break;
        }
        const std::optional<uint32_t> oldest = mBurstRing.OldestSubmittedSlot();
        if (!oldest) {
            break; // stopping and drained
        }
        const bool draining = mBurstStop;
        // A Submitted slot is this thread's until CompleteSlot: the render
        // thread touches neither its fence nor its staging block.
        BurstGpuSlot& gpu = mBurstSlots[*oldest];
        lock.unlock();
        const bool signalled = dkFenceWait(&gpu.Fence, draining ? kDrainWaitNs : kFenceWaitNs) == DkResult_Success;
        lock.lock();
        const std::optional<uint32_t> ready = mBurstRing.ReadySlot(signalled ? 0U : (1U << *oldest));
        if (!ready) {
            if (draining || mBurstAbort) {
                break; // the GPU never finished it; teardown counts it as dropped
            }
            continue;
        }
        const size_t stored = mBurstMetas.size();
        if (stored >= mBurstSpec.FrameCount) {
            (void)mBurstRing.CompleteSlot(*ready); // cannot happen: one slot per frame of the window
            mBurstFencePendingMask &= ~(1U << *ready);
            continue;
        }
        lock.unlock();
        uint8_t* dst = mBurstFrames + frameBytes * stored;
        std::memcpy(dst, dkMemBlockGetCpuAddr(mBurstSlots[*ready].Staging), frameBytes);
        // As for the thumbnail: window images can carry zero alpha; store the
        // frame opaque (in the cached copy, not the uncached staging block).
        for (size_t i = 3U; i < frameBytes; i += 4U) {
            dst[i] = 0xFFU;
        }
        lock.lock();
        if (const std::optional<BurstFrameMeta> meta = mBurstRing.CompleteSlot(*ready)) {
            mBurstMetas.push_back(*meta);
        }
        mBurstFencePendingMask &= ~(1U << *ready);
    }
}

void Device::FlushAndStopBurstCapture() noexcept {
    StopBurstCapture(true);
}

// submitPending=false from Destroy(): the open command list is dropped there,
// not submitted, so a copy recorded into it counts as a dropped frame.
void Device::StopBurstCapture(bool submitPending) noexcept {
    if (!mBurstArmed.load(std::memory_order_acquire) && !mBurstWorker.joinable() && mBurstFrames == nullptr) {
        return;
    }
    mBurstArmed.store(false, std::memory_order_release);
    const bool queueOk = mQueue != nullptr && !dkQueueIsInErrorState(mQueue);
    // A copy recorded into the open command list must reach the queue (and
    // its fence) before the staging block it writes to goes away.
    if (mBurstPendingSubmitMask != 0U) {
        if (submitPending && queueOk && mFrameOpen && mCmd != nullptr) {
            Submit(); // publishes the slots
        }
        PublishPendingBurstSlots(false); // whatever Submit() did not take
    }
    {
        const std::lock_guard<std::mutex> lock(mBurstMutex);
        mBurstRing.Close();
        mBurstStop = true;
        mBurstAbort = !queueOk;
    }
    mBurstWake.notify_all();
    if (mBurstWorker.joinable()) {
        mBurstWorker.join(); // drains every slot already submitted
    }
    uint32_t discarded = 0U;
    uint32_t dropped = 0U;
    {
        const std::lock_guard<std::mutex> lock(mBurstMutex);
        discarded = mBurstRing.DiscardSubmitted();
        dropped = mBurstRing.DroppedFrames;
        mBurstFencePendingMask = 0U;
    }
    // Nothing may still write to a staging block or blit target.
    if (queueOk && !dkQueueIsInErrorState(mQueue)) {
        dkQueueWaitIdle(mQueue);
    }
    DestroyBurstGpuSlots();
    const bool written = WriteBurstCaptureFile();
    Log("burst capture: %zu of %u frames stored, %u dropped (%u at teardown), %s %s", mBurstMetas.size(),
        mBurstSpec.FrameCount, dropped, discarded, written ? "wrote" : "could NOT write", mBurstSpec.OutPath.c_str());
    std::free(mBurstFrames);
    mBurstFrames = nullptr;
    mBurstMetas.clear();
    mBurstMetas.shrink_to_fit();
    mBurstSpec = BurstCaptureSpec{};
    mBurstNextFrame = 0U;
}

void Device::DestroyBurstGpuSlots() noexcept {
    for (BurstGpuSlot& slot : mBurstSlots) {
        if (slot.Staging != nullptr) {
            dkMemBlockDestroy(slot.Staging);
        }
        if (slot.ImageMemory != nullptr) {
            dkMemBlockDestroy(slot.ImageMemory);
        }
        slot = BurstGpuSlot{};
    }
}

// The capture as one SBURST01 file: written to "<outpath>.tmp" and renamed, so
// a reader never sees half a file; straight to the path where that fails.
bool Device::WriteBurstCaptureFile() noexcept {
    if (mBurstFrames == nullptr || mBurstSpec.OutPath.empty()) {
        return false;
    }
    BurstFileHeader header;
    header.Width = BurstFrameWidth(mBurstSpec.HalfScale);
    header.Height = BurstFrameHeight(mBurstSpec.HalfScale);
    header.FrameCount = static_cast<uint32_t>(mBurstMetas.size());
    header.MetaCapacity = header.FrameCount;
    {
        const std::lock_guard<std::mutex> lock(mBurstMutex);
        header.DroppedCount = mBurstRing.DroppedFrames;
    }
    if (!IsValidBurstFileHeader(header)) {
        return false;
    }
    const auto writeTo = [&](const std::string& path) {
        std::FILE* file = std::fopen(path.c_str(), "wb");
        if (file == nullptr) {
            return false;
        }
        const auto headerBytes = EncodeBurstFileHeader(header);
        bool ok = std::fwrite(headerBytes.data(), 1U, headerBytes.size(), file) == headerBytes.size();
        for (size_t i = 0; ok && i < mBurstMetas.size(); ++i) {
            const auto metaBytes = EncodeBurstFrameMeta(mBurstMetas[i]);
            ok = std::fwrite(metaBytes.data(), 1U, metaBytes.size(), file) == metaBytes.size();
        }
        const size_t frameBytes = static_cast<size_t>(BurstFileFrameBytes(header));
        for (size_t i = 0; ok && i < mBurstMetas.size(); ++i) {
            ok = std::fwrite(mBurstFrames + frameBytes * i, 1U, frameBytes, file) == frameBytes;
        }
        if (std::fclose(file) != 0) {
            ok = false;
        }
        if (!ok) {
            (void)std::remove(path.c_str());
        }
        return ok;
    };
    const std::string& outPath = mBurstSpec.OutPath;
    const std::string tmpPath = outPath + ".tmp";
    if (writeTo(tmpPath)) {
        if (std::rename(tmpPath.c_str(), outPath.c_str()) == 0) {
            return true;
        }
        // Not every file system renames over an existing file.
        (void)std::remove(outPath.c_str());
        if (std::rename(tmpPath.c_str(), outPath.c_str()) == 0) {
            return true;
        }
        (void)std::remove(tmpPath.c_str());
    }
    return writeTo(outPath);
}

void Device::Destroy() noexcept {
    if (mAdoptedEarlyBootSwapchain) {
        if (const auto preAcquire = TakePreSwapchainCreateCallback(); preAcquire != nullptr) {
            preAcquire();
        } else {
            EarlyBootStop(false);
        }
        mAdoptedEarlyBootSwapchain = false;
    }
    mPreSubmitCallback = nullptr;
    mPreSubmitUser = nullptr;
    mDiagnosticSnapshotCallback = nullptr;
    mDiagnosticSnapshotUser = nullptr;
    StopPresentThread();
    // Burst recorder: join the copy worker, free the staging slots and write
    // the file (FlushAndStopBurstCapture without submitting the open list).
    StopBurstCapture(false);
    FlushLog();
    if (mQueue != nullptr && !dkQueueIsInErrorState(mQueue)) {
        dkQueueWaitIdle(mQueue);
    }
    {
        const std::lock_guard<std::mutex> lock(mThumbMutex);
        mThumbCaptureRequested.store(false, std::memory_order_release);
        mThumbInFlight.store(false, std::memory_order_release);
        mThumbPendingSubmit = false;
        if (mThumbStaging != nullptr) {
            dkMemBlockDestroy(mThumbStaging);
            mThumbStaging = nullptr;
        }
        if (mThumbImageMemory != nullptr) {
            dkMemBlockDestroy(mThumbImageMemory);
            mThumbImageMemory = nullptr;
        }
    }
    if (mReadback != nullptr) {
        dkMemBlockDestroy(mReadback);
        mReadback = nullptr;
    }
    if (mRawReadback != nullptr) {
        dkMemBlockDestroy(mRawReadback);
        mRawReadback = nullptr;
        mRawReadbackBytes = 0U;
    }
    DestroyMailbox();
    if (mCmd != nullptr) {
        dkCmdBufDestroy(mCmd);
        mCmd = nullptr;
    }
    for (FrameSlot& slot : mSlots) {
        for (auto& [block, size] : slot.CommandOverflow) {
            (void)size;
            dkMemBlockDestroy(block);
        }
        for (const StreamBlockInfo& info : slot.StreamBlocks) {
            dkMemBlockDestroy(info.Block);
        }
        slot = FrameSlot{};
    }
    if (mQueue != nullptr) {
        dkQueueDestroy(mQueue);
        mQueue = nullptr;
    }
    mZcullEnabled = false;
    mCommandChunksSinceSubmit = 0U;
    if (gHandoffLogBatchActive) {
        gHandoffLogBatchActive = false;
        EndLogBatch();
    }
    if (mSwapchain != nullptr) {
        dkSwapchainDestroy(mSwapchain);
        mSwapchain = nullptr;
    }
    if (mSwapchainMemory != nullptr) {
        dkMemBlockDestroy(mSwapchainMemory);
        mSwapchainMemory = nullptr;
    }
    if (mCommandMemory != nullptr) {
        dkMemBlockDestroy(mCommandMemory);
        mCommandMemory = nullptr;
    }
    if (mTimestamps != nullptr) {
        dkMemBlockDestroy(mTimestamps);
        mTimestamps = nullptr;
        mTimestampsGpu = DK_GPU_ADDR_INVALID;
    }
    gPerfLive.store(false, std::memory_order_release);
    mLastTailFinishedBeforeSwap = false;
    mPreHandoffRenderPending = false;
    SetLastTailFinishedBeforeSwap(false);
    SetLastGpuAcquireWaitMs(0.0);
    SetLastCpuAcquireWaitMs(0.0);
    if (mDevice != nullptr) {
        dkDeviceDestroy(mDevice);
        mDevice = nullptr;
    }
    mFrameOpen = false;
    mWindowSlot = -1;
    mRenderTargetDirty = false;
    mCompressedTargetDirty = false;
    mQueueErrorLogged = false;
    mCheckpointRing.Reset();
}

void Device::LogQueueErrorSnapshot(const char* where) noexcept {
    const uint32_t cmdUsed = mSlot < kFramesInFlight ? mSlots[mSlot].CommandUsed : 0U;
    Log("gpu queue error at %s: frame=%llu submits=%llu slot=%u win_slot=%d cmd_used=%u "
        "overflows=%llu stream_blocks=%llu fence_timeouts=%llu checkpoints=%llu",
        where != nullptr ? where : "?", static_cast<unsigned long long>(mFrame),
        static_cast<unsigned long long>(mStats.Submits), mSlot, mWindowSlot, cmdUsed,
        static_cast<unsigned long long>(mStats.CommandOverflows),
        static_cast<unsigned long long>(mStats.StreamBlocks),
        static_cast<unsigned long long>(mStats.FenceTimeouts),
        static_cast<unsigned long long>(mCheckpointRing.TotalCount()));
    if (mDiagnosticSnapshotCallback != nullptr) {
        char diagBuf[384]{};
        mDiagnosticSnapshotCallback(mDiagnosticSnapshotUser, diagBuf, sizeof(diagBuf));
        if (diagBuf[0] != '\0') {
            Log("gpu queue error state: %s", diagBuf);
        }
    }
    const size_t count = mCheckpointRing.Size();
    for (size_t i = 0U; i < count; ++i) {
        const Deko3dCheckpointEntry cp = mCheckpointRing.At(i);
        Log("gpu queue error cp[%zu/%zu]: frame=%llu submit=%llu %s(0x%llx, 0x%llx)", i + 1U, count,
            static_cast<unsigned long long>(cp.Frame), static_cast<unsigned long long>(cp.Submit),
            cp.What != nullptr ? cp.What : "?", static_cast<unsigned long long>(cp.A),
            static_cast<unsigned long long>(cp.B));
    }
    FlushDirectLog();
}

bool Device::CheckQueueError(const char* where) noexcept {
    if (mQueue == nullptr) {
        return true;
    }
    if (!dkQueueIsInErrorState(mQueue)) {
        return false;
    }
    if (!mQueueErrorLogged) {
        mQueueErrorLogged = true;
        LogQueueErrorSnapshot(where);
    }
    return true;
}

void Device::AddCommandMemory(void* user, DkCmdBuf, size_t minimumSize) {
    static_cast<Device*>(user)->FeedCommandMemory(minimumSize);
}

// The command buffer asks for memory while recording: the next chunk of this
// slot's slice, then the slot's overflow blocks (kept for later frames).
void Device::FeedCommandMemory(size_t minimumSize) {
    FrameSlot& slot = mSlots[mSlot];
    const uint32_t want = AlignUp(static_cast<uint32_t>(std::max<size_t>(minimumSize, kCommandChunkBytes)),
                                  DK_MEMBLOCK_ALIGNMENT);
    if (slot.CommandUsed + want + kCommandGuardBytes <= kCommandSliceBytes) {
        dkCmdBufAddMemory(mCmd, mCommandMemory, mSlot * kCommandSliceBytes + slot.CommandUsed, want);
        slot.CommandUsed += want + kCommandGuardBytes;
        ++mCommandChunksSinceSubmit;
        mStats.CommandBytes += want;
        return;
    }
    if (slot.CommandOverflowUsed == 0) {
        ++mStats.CommandOverflows;
    }
    while (slot.CommandOverflowUsed < slot.CommandOverflow.size()) {
        auto [block, size] = slot.CommandOverflow[slot.CommandOverflowUsed++];
        if (size >= want + kCommandGuardBytes) {
            dkCmdBufAddMemory(mCmd, block, 0, size - kCommandGuardBytes);
            ++mCommandChunksSinceSubmit;
            mStats.CommandBytes += size;
            return;
        }
    }
    const uint32_t size = std::max<uint32_t>(want + kCommandGuardBytes, 1U << 20);
    DkMemBlock block = MakeBlock(size, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, "command overflow");
    if (block == nullptr) {
        Log("command memory exhausted (frame %llu)", static_cast<unsigned long long>(mFrame));
        return;
    }
    slot.CommandOverflow.emplace_back(block, size);
    slot.CommandOverflowUsed = slot.CommandOverflow.size();
    dkCmdBufAddMemory(mCmd, block, 0, size - kCommandGuardBytes);
    ++mCommandChunksSinceSubmit;
    mStats.CommandBytes += size;
}

void Device::BeginFrame() {
    if (mFrameOpen || mDevice == nullptr) {
        return;
    }
    mSlot = static_cast<uint32_t>(mFrame % kFramesInFlight);
    FrameSlot& slot = mSlots[mSlot];
    if (slot.Fenced) {
        const uint64_t fenceBegin = NowNanoseconds();
        // The slot's command and stream memory is rewritten below: it must not
        // be reused while the GPU may still read it, however long that takes
        // (an emulator that compiles shaders or waits for its display took more
        // than 10 s, and reusing the memory then made the GPU run garbage).
        // Only a queue in error state, which will never finish, stops the wait.
        for (int waited = 0;; ++waited) {
            const DkResult result = dkFenceWait(&slot.Fence, 2'000'000'000LL);
            if (result == DkResult_Success) {
                break;
            }
            ++mStats.FenceTimeouts;
            const bool failed = dkQueueIsInErrorState(mQueue);
            if (waited < 5 || waited % 15 == 0 || failed) {
                Log("frame %llu: the GPU has not finished frame %llu after %d s (result %d)%s",
                    static_cast<unsigned long long>(mFrame),
                    static_cast<unsigned long long>(mFrame - kFramesInFlight), (waited + 1) * 2,
                    static_cast<int>(result), failed ? "; queue in error state, not waiting" : "");
            }
            if (failed) {
                break;
            }
        }
        slot.Fenced = false;
        gLastFenceNs = NowNanoseconds() - fenceBegin;
        NoteCpuWait(gFenceWait, gLastFenceNs);
        CollectTimestamps(mSlot);
    }
    slot.StreamBlock = 0;
    slot.StreamUsed = 0;
    if (!slot.StreamBlocks.empty()) {
        slot.ActiveStreamCpu = slot.StreamBlocks[0].Cpu;
        slot.ActiveStreamGpu = slot.StreamBlocks[0].Gpu;
        slot.ActiveStreamSize = slot.StreamBlocks[0].Size;
    } else {
        slot.ActiveStreamCpu = nullptr;
        slot.ActiveStreamGpu = DK_GPU_ADDR_INVALID;
        slot.ActiveStreamSize = 0;
    }
    slot.CommandOverflowUsed = 0;
    // dkCmdBufClear rewinds to the memory fed last (the previous frame's):
    // feed this slot's first chunk explicitly.
    dkCmdBufClear(mCmd);
    dkCmdBufAddMemory(mCmd, mCommandMemory, mSlot * kCommandSliceBytes, kCommandChunkBytes);
    slot.CommandUsed = kCommandChunkBytes + kCommandGuardBytes;
    mCommandChunksSinceSubmit = 1U;
    mStats.CommandBytes += kCommandChunkBytes;
    if (mTimestamps != nullptr) {
        dkCmdBufReportCounter(mCmd, DkCounter_TimestampPipelineTop,
                              mTimestampsGpu + mSlot * kTimestampSlotBytes);
    }
    slot.MarkCount = 0;
    slot.PartSubmits = 0;
    slot.TailStamped = false;
    slot.TailFenceArmed = false;
    slot.TailFinishedBeforeSwap = false;
    slot.CpuAcquireReturnNs = 0;
    slot.CpuAcquireWaitMs = 0.0;
    slot.TailSubmitGpuTicks = 0;
    mWindowSlot = -1;
    mRecorded = false;
    mRenderTargetDirty = false;
    mCompressedTargetDirty = false;
    mFrameOpen = true;
    mFrameStartSubmits = mStats.Submits;
}

void Device::MarkSlow(GpuMark phase) {
    if (mTimestamps == nullptr || !mFrameOpen || mWindowSlot >= 0) {
        return; // no timer, or after the acquire (the tail has its own pair)
    }
    FrameSlot& slot = mSlots[mSlot];
    if (slot.MarkCount >= kMaxGpuMarks) {
        return;
    }
    dkCmdBufReportCounter(mCmd, DkCounter_Timestamp,
                          mTimestampsGpu + mSlot * kTimestampSlotBytes +
                              (4U + slot.MarkCount) * kTimestampBytes);
    slot.MarkKinds[slot.MarkCount++] = static_cast<uint8_t>(phase);
}

void Device::Submit() {
    if (mDevice == nullptr) {
        return;
    }
    if (mPreSubmitCallback != nullptr) {
        mPreSubmitCallback(mPreSubmitUser);
    }
    if (CheckQueueError("submit.pre")) {
        if (mCmd != nullptr) {
            (void)dkCmdBufFinishList(mCmd);
        }
        mCommandChunksSinceSubmit = 0U;
        mRenderTargetDirty = false;
        mCompressedTargetDirty = false;
        mThumbPendingSubmit = false;
        PublishPendingBurstSlots(false);
        return;
    }
    if (ShouldEmitPreSubmitRenderBarrier(mRenderTargetDirty || mCompressedTargetDirty) && mCmd != nullptr) {
        // Drain all in-flight 3D ROP writes (uncompressed AND compressed) before
        // dkQueueFlush emits Queue::postSubmitFlush()'s un-WFI'd Subch-6
        // MemOpB(L2SysmemInvalidate), preventing Maxwell L2/GOB tile corruption.
        dkCmdBufBarrier(mCmd, DkBarrier_Full, 0U);
        mRenderTargetDirty = false;
        mCompressedTargetDirty = false;
    }
    const DkCmdList list = dkCmdBufFinishList(mCmd);
    mCommandChunksSinceSubmit = 0U;
    if (CheckQueueError("submit.cmd")) {
        mThumbPendingSubmit = false;
        PublishPendingBurstSlots(false);
        return;
    }
    dkQueueSubmitCommands(mQueue, list);
    if (!CheckQueueError("submit.flush")) {
        dkQueueFlush(mQueue);
    }
    const bool queueErrored = CheckQueueError("submit.post");
    ++mStats.Submits;
    if (mThumbPendingSubmit) {
        mThumbPendingSubmit = false;
        if (!queueErrored) {
            const std::lock_guard<std::mutex> lock(mThumbMutex);
            mThumbInFlight.store(true, std::memory_order_release);
        }
    }
    // Burst slots recorded into this list: fenced on the queue now, so the
    // copy worker may wait for them.
    if (mBurstPendingSubmitMask != 0U) {
        PublishPendingBurstSlots(!queueErrored);
    }
}

bool Device::SubmitScenePart(GpuMark ended, bool commandPressureHigh) {
    if (mDevice == nullptr || !mFrameOpen || mWindowSlot >= 0) {
        return false; // after the acquire the rest goes with EndFrame
    }
    FrameSlot& slot = mSlots[mSlot];
    // Not past the parts a frame may have (kEarlySubmitMaxPartsPerFrame in
    // steady state, or kEarlySubmitSafetyMaxPartsPerFrame under cold-burst
    // command pressure), and not when the two marks would not fit (the GPU's
    // wait would be booked as GPU work).
    if (!EarlySubmitPartAllowed(slot.PartSubmits, slot.MarkCount, kMaxGpuMarks, mTimestamps != nullptr,
                                commandPressureHigh)) {
        return false;
    }
    ++slot.PartSubmits;
    Mark(ended);
    const uint64_t begin = NowNanoseconds();
    Submit();
    NoteCpuWait(gPartSubmitWait, NowNanoseconds() - begin);
    // Reached by the GPU when this part's successor arrives: the time since
    // the mark above is the GPU waiting for the render thread.
    Mark(GpuMark::Idle);
    return true;
}

bool Device::SubmitTail() {
    if (!mEarlyTail || mDevice == nullptr || !mFrameOpen || mWindowSlot < 0) {
        return false;
    }
    FrameSlot& slot = mSlots[mSlot];
    if (slot.TailStamped) {
        return false;
    }
    RecordPendingAsyncThumbnailIfRequested();
    RecordPendingBurstCaptureIfRequested(mFrame, gLastGpuBusyMs.load(std::memory_order_relaxed));
    // The frame's last timestamp here: what EndFrame adds after the pacer's
    // wait is the fence, and a stamp there would count the wait as GPU time.
    if (mTimestamps != nullptr) {
        dkCmdBufReportCounter(mCmd, DkCounter_Timestamp,
                              mTimestampsGpu + mSlot * kTimestampSlotBytes + 3U * kTimestampBytes);
    }
    dkCmdBufSignalFence(mCmd, &slot.TailFence, false);
    slot.TailFenceArmed = true;
    slot.TailStamped = true;
    if (mTimestamps != nullptr && !mMailbox) {
        slot.TailSubmitGpuTicks = dkDeviceGetCurrentTimestamp(mDevice);
    }
    Submit();
    gPerfEarlyTails.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool Device::EnsureSwapchain() {
    if (mSwapchain != nullptr) {
        return true;
    }
    if (mDevice == nullptr || mSwapchainMemory == nullptr) {
        return false;
    }
    if (const auto preAcquire = TakePreSwapchainCreateCallback(); preAcquire != nullptr) {
        // Hold startup log writes in RAM until frame 1 finishes presenting so
        // synchronous SD fopen/fwrite/fclose calls (~9 ms each) never occur
        // between framebufferClose() (bqDisconnect) and dkQueuePresentImage(),
        // eliminating the 1-frame black flash across the CPU -> Deko3D handoff.
        if (!gHandoffLogBatchActive) {
            BeginLogBatch();
            gHandoffLogBatchActive = true;
        }
        preAcquire();
    }
    std::array<const DkImage*, kMaxSwapchainImages> images{};
    for (uint32_t index = 0; index < mSwapchainCount; ++index) {
        images[index] = &mSwapchainImages[index];
    }
    NWindow* const win = nwindowGetDefault();
    nwindowSetDimensions(win, mWidth, mHeight);
    nwindowSetCrop(win, 0, 0, 0, 0);
    DkSwapchainMaker swapchainMaker;
    dkSwapchainMakerDefaults(&swapchainMaker, mDevice, win, images.data(), mSwapchainCount);
    mSwapchain = dkSwapchainCreate(&swapchainMaker);
    if (mSwapchain == nullptr) {
        Log("deko3d: dkSwapchainCreate failed");
        if (gHandoffLogBatchActive) {
            gHandoffLogBatchActive = false;
            EndLogBatch();
        }
        return false;
    }
    dkSwapchainSetSwapInterval(mSwapchain, 1);
    Log("deko3d: swapchain of %u images", mSwapchainCount);
    return true;
}

const DkImageView& Device::AcquireWindow(AcquireHook hook) {
    BeginFrame();
    if (mWindowSlot < 0) {
        if (mSwapchain == nullptr) {
            if (!mMailbox && GetPreSwapchainCreateCallback() != nullptr) {
                // Pre-render Frame 1 directly into mSwapchainImages[0] while
                // the CPU loading screen is still scanning out on
                // nwindowGetDefault(). EndFrame() waits for GPU idle, tears
                // down the CPU framebuffer right after VSync, creates the
                // swapchain, and immediately presents the already-finished
                // image (<0.5 ms gap, zero black frame).
                mWindowSlot = 0;
                mPreHandoffRenderPending = true;
                return mSwapchainViews[0];
            }
            // Submit any pre-acquire GPU work (e.g., ImGui font atlas upload on
            // frame 1) while the CPU loading screen is still scanned out, so
            // the GPU is completely idle before EnsureSwapchain() tears down
            // the libnx Framebuffer.
            if (mTimestamps != nullptr) {
                dkCmdBufReportCounter(mCmd, DkCounter_Timestamp,
                                      mTimestampsGpu + mSlot * kTimestampSlotBytes + kTimestampBytes);
            }
            Submit();
            if (GetPreSwapchainCreateCallback() != nullptr && !CheckQueueError("acquire.pre_wait")) {
                dkQueueWaitIdle(mQueue);
            }
            if (!EnsureSwapchain()) {
                mWindowSlot = 0;
                return mMailbox ? mMailboxViews[0] : mSwapchainViews[0];
            }
        } else {
            // The scene recorded so far goes to the GPU before the wait.
            if (mTimestamps != nullptr) {
                dkCmdBufReportCounter(mCmd, DkCounter_Timestamp,
                                      mTimestampsGpu + mSlot * kTimestampSlotBytes + kTimestampBytes);
            }
            Submit();
            if (mAdoptedEarlyBootSwapchain) {
                // Join the early-boot loading screen thread and wait for its
                // tiny 2D-blit queue to finish presenting the last loading
                // frame on this exact swapchain before mQueue acquires the
                // next slot (zero framebufferClose / zero bqDisconnect).
                if (const auto preAcquire = TakePreSwapchainCreateCallback(); preAcquire != nullptr) {
                    preAcquire();
                } else {
                    EarlyBootStop(false);
                }
                mAdoptedEarlyBootSwapchain = false;
            }
        }
        if (hook != nullptr) {
            hook(false);
        }
        const uint64_t begin = NowNanoseconds();
        if (mMailbox) {
            mWindowSlot = AcquireMailbox();
            gLastSwap.WaitPresentMs = 0.0F;
            gLastSwap.QueueBufferMs = static_cast<float>(
                static_cast<double>(gLastQueueBufferNs.load(std::memory_order_relaxed)) / 1.0e6);
            gLastSwap.AcquireMs = static_cast<float>(static_cast<double>(NowNanoseconds() - begin) / 1.0e6);
        } else {
        WaitPresent();
        // spikes.txt: the render thread waits for the present thread to return the
        // previous frame's nwindowQueueBuffer (p6q: ~24 ms, nearly the whole window).
        const uint64_t presentDone = NowNanoseconds();
        gLastSwap.WaitPresentMs = static_cast<float>(static_cast<double>(presentDone - begin) / 1.0e6);
        gLastSwap.QueueBufferMs = static_cast<float>(
            static_cast<double>(gLastQueueBufferNs.load(std::memory_order_relaxed)) / 1.0e6);
        if (mFrame < 2U) {
            Log("frame %llu: acquiring a window image", static_cast<unsigned long long>(mFrame + 1U));
        }
        if (CheckQueueError("acquire.image")) {
            mWindowSlot = 0;
        } else {
            mWindowSlot = dkQueueAcquireImage(mQueue, mSwapchain);
            (void)CheckQueueError("acquire.post");
        }
        if (mFrame < 2U) {
            Log("frame %llu: window image %d", static_cast<unsigned long long>(mFrame + 1U), mWindowSlot);
        }
        gLastSwap.AcquireMs = static_cast<float>(static_cast<double>(NowNanoseconds() - presentDone) / 1.0e6);
        }
        if (mTimestamps != nullptr) {
            dkCmdBufReportCounter(mCmd, DkCounter_TimestampPipelineTop,
                                  mTimestampsGpu + mSlot * kTimestampSlotBytes + 2U * kTimestampBytes);
            mSlots[mSlot].Split = true;
        }
        const uint64_t acquireNs = NowNanoseconds() - begin;
        mStats.AcquireNanoseconds += acquireNs;
        NoteCpuWait(gAcquireWait, acquireNs);
        if (!mMailbox) {
            mSlots[mSlot].CpuAcquireWaitMs = static_cast<double>(acquireNs) / 1.0e6;
            mSlots[mSlot].CpuAcquireReturnNs =
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count();
        }
        if (hook != nullptr) {
            hook(true);
        }
        if (!mMailbox && (mWindowSlot < 0 || mWindowSlot >= static_cast<int>(mSwapchainCount))) {
            Log("dkQueueAcquireImage returned %d", mWindowSlot);
            mWindowSlot = 0;
        }
    }
    if (mMailbox) {
        return mMailboxViews[static_cast<size_t>(mWindowSlot)];
    }
    return mSwapchainViews[static_cast<size_t>(mWindowSlot)];
}

void Device::EndFrame(AcquireHook hook) {
    if (mDevice == nullptr) {
        return;
    }
    if (!mFrameOpen) {
        BeginFrame();
    }
    AcquireWindow(hook);
    RecordPendingAsyncThumbnailIfRequested();
    RecordPendingBurstCaptureIfRequested(mFrame, gLastGpuBusyMs.load(std::memory_order_relaxed));
    FrameSlot& slot = mSlots[mSlot];
    if (mTimestamps != nullptr) {
        if (!slot.TailStamped) {
            dkCmdBufReportCounter(mCmd, DkCounter_Timestamp,
                                  mTimestampsGpu + mSlot * kTimestampSlotBytes +
                                      3U * kTimestampBytes);
        }
        slot.Timed = true;
        slot.Tag = std::exchange(gPendingTag, FrameTag{});
    }
    dkCmdBufSignalFence(mCmd, &slot.Fence, true);
    const uint64_t submitBegin = NowNanoseconds();
    Submit();
    const uint64_t submitNs = NowNanoseconds() - submitBegin;
    NoteCpuWait(gSubmitWait, submitNs);
    gLastSwap.SubmitMs = static_cast<float>(static_cast<double>(submitNs) / 1.0e6);
    slot.Fenced = true;
    gPerfFrames.fetch_add(1, std::memory_order_relaxed);
    gPerfSubmits.fetch_add(mStats.Submits - mFrameStartSubmits, std::memory_order_relaxed);
    gPerfCommandBytes.fetch_add(slot.CommandUsed, std::memory_order_relaxed);
    const bool tailOnTime =
        slot.TailFenceArmed && (dkFenceWait(&slot.TailFence, 0) == DkResult_Success);
    slot.TailFinishedBeforeSwap = tailOnTime;
    mLastTailFinishedBeforeSwap = tailOnTime;
    SetLastTailFinishedBeforeSwap(tailOnTime);
    if (slot.TailFenceArmed) {
        if (tailOnTime) {
            gPerfEarlyTailOnTime.fetch_add(1, std::memory_order_relaxed);
        } else {
            gPerfEarlyTailLate.fetch_add(1, std::memory_order_relaxed);
        }
    }
    const uint64_t presentBegin = NowNanoseconds();
    const bool queueErrorBeforePresent = CheckQueueError("present.pre");
    if (queueErrorBeforePresent) {
        mPreHandoffRenderPending = false;
    } else if (mPreHandoffRenderPending) {
        mPreHandoffRenderPending = false;
        // Finish Frame 1 GPU rendering into mSwapchainImages[0] while the CPU
        // loading screen is still live so the bqDisconnect -> present gap is
        // sub-millisecond with an already-signaled GPU fence.
        if (!CheckQueueError("handoff.wait")) {
            dkQueueWaitIdle(mQueue);
        }
        if (!CheckQueueError("handoff.swapchain") && EnsureSwapchain() && mSwapchain != nullptr) {
            dkSwapchainSetSwapInterval(mSwapchain, 0);
            const int acquiredSlot = dkQueueAcquireImage(mQueue, mSwapchain);
            if (!CheckQueueError("handoff.acquire") && acquiredSlot >= 0 &&
                acquiredSlot < static_cast<int>(mSwapchainCount)) {
                if (acquiredSlot != 0) {
                    const DkImageRect rect{0, 0, 0, mWidth, mHeight, 1};
                    dkCmdBufCopyImage(mCmd, &mSwapchainViews[0], &rect,
                                      &mSwapchainViews[static_cast<size_t>(acquiredSlot)], &rect, 0);
                    Submit();
                    if (!CheckQueueError("handoff.copy_wait")) {
                        dkQueueWaitIdle(mQueue);
                    }
                }
                mWindowSlot = acquiredSlot;
                if (!CheckQueueError("handoff.present")) {
                    if (mPresentThreaded) {
                        QueuePresent(mWindowSlot);
                    } else {
                        dkQueuePresentImage(mQueue, mSwapchain, mWindowSlot);
                    }
                }
            } else if (!QueueInErrorState()) {
                Log("dkQueueAcquireImage returned %d during handoff", acquiredSlot);
            }
            dkSwapchainSetSwapInterval(mSwapchain, 1);
        }
    } else if (mMailbox) {
        QueueMailbox();
    } else if (mPresentThreaded) {
        QueuePresent(mWindowSlot);
    } else if (!CheckQueueError("present.direct")) {
        dkQueuePresentImage(mQueue, mSwapchain, mWindowSlot);
    }
    const uint64_t presentNs = NowNanoseconds() - presentBegin;
    NoteCpuWait(gPresentWait, presentNs);
    gLastSwap.PresentMs = static_cast<float>(static_cast<double>(presentNs) / 1.0e6);
    (void)CheckQueueError("present.post");
    mWindowSlot = -1;
    mFrameOpen = false;
    ++mFrame;
    ++mStats.Frames;
    if (mFrame == 60U && !mLogAlwaysDirect) {
        gLogDirect.store(false, std::memory_order_relaxed);
    }
    if (Deko3dFrameLogDue(mFrame)) {
        Log("frame %llu presented (submits %llu, acquire %.2f ms total, command %llu KiB, stream %llu KiB, "
            "overflows %llu)",
            static_cast<unsigned long long>(mFrame), static_cast<unsigned long long>(mStats.Submits),
            static_cast<double>(mStats.AcquireNanoseconds) / 1e6,
            static_cast<unsigned long long>(mStats.CommandBytes >> 10),
            static_cast<unsigned long long>(mStats.StreamBytes >> 10),
            static_cast<unsigned long long>(mStats.CommandOverflows));
    }
    if (gHandoffLogBatchActive) {
        gHandoffLogBatchActive = false;
        EndLogBatch();
    }
}

void Device::StartPresentThread() {
    mPresentStop = false;
    mPresentThread = std::thread([this] {
        if (mMailbox) {
            MailboxLoop();
        } else {
            PresentLoop();
        }
    });
}

void Device::StopPresentThread() noexcept {
    if (!mPresentThread.joinable()) {
        return;
    }
    {
        const std::lock_guard<std::mutex> lock(mPresentMutex);
        mPresentStop = true;
    }
    mPresentReady.notify_one();
    mPresentThread.join();
}

void Device::PresentLoop() {
    // __wrap_pthread_create places unnamed std::threads at service priority
    // (0x3B) on cores 1|2, where Render (0x2D) and PicaPlan (0x2E) starve them.
    // 0x2C wakes immediately once per frame to run nwindowQueueBuffer and sleeps.
    svcSetThreadPriority(CUR_THREAD_HANDLE, 0x2C);
    std::unique_lock<std::mutex> lock(mPresentMutex);
    for (;;) {
        mPresentReady.wait(lock, [this] { return mPresentPending || mPresentStop; });
        if (!mPresentPending) {
            return;
        }
        const int slot = mPresentSlot;
        const NvMultiFence fence = mPresentFence;
        lock.unlock();
        const uint64_t begin = NowNanoseconds();
        const Result rc = nwindowQueueBuffer(nwindowGetDefault(), slot, &fence);
        const uint64_t queueNs = NowNanoseconds() - begin;
        NoteCpuWait(gQueueBufferWait, queueNs);
        gLastQueueBufferNs.store(queueNs, std::memory_order_relaxed);
        if (R_FAILED(rc)) {
            static bool reported = false;
            if (!reported) {
                reported = true;
                Log("present thread: nwindowQueueBuffer(%d) failed 0x%X", slot, rc);
            }
        }
        lock.lock();
        mPresentPending = false;
        mPresentDone.notify_all();
    }
}

void Device::QueuePresent(int windowSlot) {
    if (CheckQueueError("queue_present")) {
        return;
    }
    // dkQueuePresentImage without the queue-buffer IPC: a fence after the
    // frame's work, flushed, handed to the present thread.
    DkFence fence{};
    dkQueueSignalFence(mQueue, &fence, true);
    DkFenceMirror mirror;
    std::memcpy(&mirror, &fence, sizeof(mirror));
    NvMultiFence multi{};
    nvMultiFenceCreate(&multi, &mirror.Fence);
    {
        const std::lock_guard<std::mutex> lock(mPresentMutex);
        mPresentSlot = windowSlot;
        mPresentFence = multi;
        mPresentPending = true;
    }
    mPresentReady.notify_one();
}

bool Device::CreateMailbox(const DkImageLayoutMaker& windowLayout) {
    DkImageLayoutMaker maker = windowLayout;
    maker.flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine;
    mMailboxCompressed = false;
    if (ConfigFilePresent("deko3d_fb_compression")) {
        if (std::FILE* comp = std::fopen(SwitchPath("config/deko3d_fb_compression").c_str(), "rb")) {
            char buf[32]{};
            const size_t n = std::fread(buf, 1U, sizeof(buf) - 1U, comp);
            std::fclose(comp);
            const Deko3dFbCompressionMode mode =
                ParseDeko3dFbCompressionMode(true, std::string_view(buf, n));
            const bool docked = appletGetOperationMode() == AppletOperationMode_Console;
            if (ResolveDeko3dSurfaceHwCompression(mode, docked, false, Deko3dImageSurfaceRole::MailboxImage)) {
                maker.flags |= DkImageFlags_HwCompression;
                mMailboxCompressed = true;
            }
        }
    }
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &maker);
    const uint32_t alignment = dkImageLayoutGetAlignment(&layout);
    const uint32_t size = AlignUp(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), alignment);
    mMailboxMemory = MakeBlock(size * kMailboxImages, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image,
                               "mailbox images");
    if (mMailboxMemory == nullptr) {
        return false;
    }
    for (uint32_t index = 0; index < kMailboxImages; ++index) {
        dkImageInitialize(&mMailboxImages[index], &layout, mMailboxMemory, index * size);
        dkImageViewDefaults(&mMailboxViews[index], &mMailboxImages[index]);
    }
    // The copy and the queue-buffer on a queue of their own: the present
    // thread never touches the render thread's queue.
    DkQueueMaker queueMaker;
    dkQueueMakerDefaults(&queueMaker, mDevice);
    queueMaker.flags = DkQueueFlags_Graphics | DkQueueFlags_HighPrio;
    queueMaker.commandMemorySize = 64U << 10;
    mPresentQueue = dkQueueCreate(&queueMaker);
    if (mPresentQueue == nullptr) {
        return false;
    }
    mPresentCommandMemory = MakeBlock(2U * kPresentCommandBytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
                                      "present commands");
    if (mPresentCommandMemory == nullptr) {
        return false;
    }
    DkCmdBufMaker cmdMaker;
    dkCmdBufMakerDefaults(&cmdMaker, mDevice);
    mPresentCmd = dkCmdBufCreate(&cmdMaker);
    Log("mailbox: %u images of %u KiB", kMailboxImages, size >> 10);
    return mPresentCmd != nullptr;
}

void Device::DestroyMailbox() noexcept {
    if (mPresentQueue != nullptr && !dkQueueIsInErrorState(mPresentQueue)) {
        dkQueueWaitIdle(mPresentQueue);
    }
    if (mPresentCmd != nullptr) {
        dkCmdBufDestroy(mPresentCmd);
        mPresentCmd = nullptr;
    }
    if (mPresentQueue != nullptr) {
        dkQueueDestroy(mPresentQueue);
        mPresentQueue = nullptr;
    }
    if (mPresentCommandMemory != nullptr) {
        dkMemBlockDestroy(mPresentCommandMemory);
        mPresentCommandMemory = nullptr;
    }
    if (mMailboxMemory != nullptr) {
        dkMemBlockDestroy(mMailboxMemory);
        mMailboxMemory = nullptr;
    }
    mMailboxCopiedSet = {};
    mPresentCmdFenceSet = {};
    mMailboxPending = -1;
    mMailboxCopying = -1;
    mMailboxCompressed = false;
}

// Render thread: an image neither waiting nor being copied (three, so never a wait
// on the CPU); the GPU waits for its last copy out.
int Device::AcquireMailbox() {
    int image = 0;
    DkFence copied{};
    bool wait = false;
    {
        const std::lock_guard<std::mutex> lock(mPresentMutex);
        while (image == mMailboxPending || image == mMailboxCopying) {
            ++image;
        }
        wait = mMailboxCopiedSet[static_cast<size_t>(image)];
        copied = mMailboxCopied[static_cast<size_t>(image)];
    }
    if (wait && !CheckQueueError("mailbox.acquire")) {
        dkQueueWaitFence(mQueue, &copied);
    }
    return image;
}

// Render thread: the frame drawn into mWindowSlot becomes the newest one; the
// one still waiting (if any) is dropped and its image is free again.
void Device::QueueMailbox() {
    if (CheckQueueError("mailbox.queue")) {
        return;
    }
    DkFence drawn{};
    dkQueueSignalFence(mQueue, &drawn, true);
    {
        const std::lock_guard<std::mutex> lock(mPresentMutex);
        if (mMailboxPending >= 0) {
            gMailboxDropped.fetch_add(1, std::memory_order_relaxed);
        }
        mMailboxPending = mWindowSlot;
        mMailboxPendingFence = drawn;
    }
    mPresentReady.notify_one();
}

// Present thread: dequeue, copy the newest frame, queue. nwindow is used by
// this thread alone (it lends one image at a time).
void Device::MailboxLoop() {
    svcSetThreadPriority(CUR_THREAD_HANDLE, 0x2C);
    std::unique_lock<std::mutex> lock(mPresentMutex);
    for (;;) {
        mPresentReady.wait(lock, [this] { return mMailboxPending >= 0 || mPresentStop; });
        if (mPresentStop) {
            return;
        }
        const int image = std::exchange(mMailboxPending, -1);
        DkFence drawn = mMailboxPendingFence;
        mMailboxCopying = image;
        lock.unlock();

        int slot = -1;
        DkFence dequeued{};
        dkSwapchainAcquireImage(mSwapchain, &slot, &dequeued);
        if (slot < 0 || slot >= static_cast<int>(mSwapchainCount)) {
            Log("mailbox: dkSwapchainAcquireImage returned %d", slot);
            lock.lock();
            mMailboxCopying = -1;
            continue;
        }
        const uint32_t half = mPresentCmdHalf;
        mPresentCmdHalf ^= 1U;
        if (mPresentCmdFenceSet[half]) {
            dkFenceWait(&mPresentCmdFence[half], -1);
        }
        if (mPresentQueue == nullptr || dkQueueIsInErrorState(mPresentQueue)) {
            lock.lock();
            mMailboxCopying = -1;
            continue;
        }
        dkCmdBufClear(mPresentCmd);
        dkCmdBufAddMemory(mPresentCmd, mPresentCommandMemory, half * kPresentCommandBytes, kPresentCommandBytes);
        dkQueueWaitFence(mPresentQueue, &dequeued);
        dkQueueWaitFence(mPresentQueue, &drawn);
        const DkImageRect rect{0, 0, 0, mWidth, mHeight, 1};
        dkCmdBufCopyImage(mPresentCmd, &mMailboxViews[static_cast<size_t>(image)], &rect,
                          &mSwapchainViews[static_cast<size_t>(slot)], &rect, 0);
        const DkCmdList presentList = dkCmdBufFinishList(mPresentCmd);
        if (dkQueueIsInErrorState(mPresentQueue)) {
            lock.lock();
            mMailboxCopying = -1;
            continue;
        }
        dkQueueSubmitCommands(mPresentQueue, presentList);
        DkFence copied{};
        if (!dkQueueIsInErrorState(mPresentQueue)) {
            dkQueueSignalFence(mPresentQueue, &copied, true);
        }
        mPresentCmdFence[half] = copied;
        mPresentCmdFenceSet[half] = !dkQueueIsInErrorState(mPresentQueue);
        gMailboxCopies.fetch_add(1, std::memory_order_relaxed);

        const uint64_t begin = NowNanoseconds();
        if (!dkQueueIsInErrorState(mPresentQueue)) {
            dkQueuePresentImage(mPresentQueue, mSwapchain, slot);
        }
        const uint64_t queueNs = NowNanoseconds() - begin;
        NoteCpuWait(gQueueBufferWait, queueNs);
        gLastQueueBufferNs.store(queueNs, std::memory_order_relaxed);

        lock.lock();
        mMailboxCopied[static_cast<size_t>(image)] = copied;
        mMailboxCopiedSet[static_cast<size_t>(image)] = true;
        mMailboxCopying = -1;
    }
}

void Device::WaitPresent() {
    if (!mPresentThreaded) {
        return;
    }
    std::unique_lock<std::mutex> lock(mPresentMutex);
    mPresentDone.wait(lock, [this] { return !mPresentPending; });
}

void Device::WaitIdle() {
    if (!CheckQueueError("wait_idle")) {
        dkQueueWaitIdle(mQueue);
    }
}

StreamSpan Device::StreamSlow(uint32_t size, uint32_t alignment) {
    BeginFrame();
    FrameSlot& slot = mSlots[mSlot];
    alignment = std::max<uint32_t>(alignment, 4U);
    while (true) {
        if (slot.StreamBlock < slot.StreamBlocks.size()) {
            const StreamBlockInfo& info = slot.StreamBlocks[slot.StreamBlock];
            const uint32_t offset = AlignUp(slot.StreamUsed, alignment);
            if (offset >= slot.StreamUsed && size <= info.Size && offset <= info.Size - size) {
                slot.StreamUsed = offset + size;
                slot.ActiveStreamCpu = info.Cpu;
                slot.ActiveStreamGpu = info.Gpu;
                slot.ActiveStreamSize = info.Size;
                mStats.StreamBytes += size;
                return {info.Cpu + offset, info.Gpu + offset, size};
            }
            ++slot.StreamBlock;
            slot.StreamUsed = 0;
            continue;
        }
        const uint32_t blockSize =
            std::max<uint32_t>(mStreamBlockBytes, AlignUp(size + alignment, DK_MEMBLOCK_ALIGNMENT));
        DkMemBlock block = MakeBlock(blockSize, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached, "stream");
        if (block == nullptr) {
            return {};
        }
        slot.StreamBlocks.push_back(
            {block, static_cast<uint8_t*>(dkMemBlockGetCpuAddr(block)), dkMemBlockGetGpuAddr(block), blockSize});
        ++mStats.StreamBlocks;
        if (mStats.StreamBlocks > kFramesInFlight) {
            Log("stream memory: slot %u grew to %zu blocks (%u KiB asked)", mSlot, slot.StreamBlocks.size(),
                size >> 10);
        }
    }
}

SwapClock::SwapClock() noexcept : mBegin(NowNanoseconds()) {
    gLastFenceNs = 0;
}

SwapClock::~SwapClock() {
    gLastSwap.FinishMs = static_cast<float>(static_cast<double>(NowNanoseconds() - mBegin) / 1.0e6);
    gLastSwap.FenceMs = static_cast<float>(static_cast<double>(gLastFenceNs) / 1.0e6);
}

void Device::CountSwapAcquire() {
    gSwapAcquires.fetch_add(1, std::memory_order_relaxed);
}

// After the slot's fence: its frame's timestamps are written.
void Device::CollectTimestamps(uint32_t slotIndex) {
    FrameSlot& slot = mSlots[slotIndex];
    const auto gpuAcquireCb = GetGpuAcquireVsyncCallback();
    const double cpuAcquireWaitMs = std::exchange(slot.CpuAcquireWaitMs, 0.0);
    const int64_t cpuAcquireReturnNs = std::exchange(slot.CpuAcquireReturnNs, 0);
    const uint64_t tailSubmitGpuTicks = std::exchange(slot.TailSubmitGpuTicks, 0ULL);
    SetLastCpuAcquireWaitMs(cpuAcquireWaitMs);
    const auto feedCpuAcquireFallback = [&]() {
        if (gpuAcquireCb != nullptr && cpuAcquireWaitMs >= 1.5 &&
            cpuAcquireWaitMs <= 40.0 && cpuAcquireReturnNs > 0) {
            gpuAcquireCb(cpuAcquireReturnNs, cpuAcquireWaitMs);
        }
    };
    if (!slot.Timed || mTimestamps == nullptr) {
        SetLastGpuAcquireWaitMs(0.0);
        feedCpuAcquireFallback();
        return;
    }
    slot.Timed = false;
    const auto* reports = static_cast<const uint8_t*>(dkMemBlockGetCpuAddr(mTimestamps)) + slotIndex * kTimestampSlotBytes;
    uint64_t t[4] = {};
    for (uint32_t i = 0; i < 4U; ++i) {
        std::memcpy(&t[i], reports + i * kTimestampBytes + 8U, sizeof(t[i]));
    }
    const bool split = slot.Split;
    slot.Split = false;
    slot.Tag.Set = slot.Tag.Set && split;
    if (t[3] <= t[0]) {
        SetLastGpuAcquireWaitMs(0.0);
        feedCpuAcquireFallback();
        return;
    }
    // On Switch with early-tail enabled, dkQueueAcquireImage queues an async
    // NVN display-release fence on the GPU rather than blocking the CPU. When
    // the swapchain FIFO is full, t[2] - t[1] measures that GPU acquire wait
    // and t[2] marks the exact hardware VSync release. Convert t[2] to
    // steady_clock via dkDeviceGetCurrentTimestamp so AcquireVsyncFilter can
    // lock in strict FIFO frame order even when CPU acquire_ms stays ~0.2 ms.
    bool fedGpuAcquire = false;
    if (split && slot.TailFenceArmed && !mMailbox && t[1] >= t[0] && t[2] > t[1] && t[3] >= t[2]) {
        // Subtract any CPU tail-recording idle gap (between t[1] and SubmitTail)
        // so light scenes or ImGui menus never masquerade as a hardware VSync wait.
        const uint64_t readyTicks =
            (tailSubmitGpuTicks != 0ULL && tailSubmitGpuTicks > t[1]) ? tailSubmitGpuTicks : t[1];
        const double gpuAcquireWaitMs =
            t[2] > readyTicks ? static_cast<double>(GpuTicksToNs(t[2] - readyTicks)) / 1.0e6 : 0.0;
        SetLastGpuAcquireWaitMs(gpuAcquireWaitMs);
        if (gpuAcquireCb != nullptr && gpuAcquireWaitMs >= 1.5 && gpuAcquireWaitMs <= 40.0) {
            const uint64_t gpuNowTicks = dkDeviceGetCurrentTimestamp(mDevice);
            const int64_t steadyNowNs =
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count();
            if (gpuNowTicks >= t[2]) {
                const uint64_t ageNs = GpuTicksToNs(gpuNowTicks - t[2]);
                if (ageNs <= 200'000'000ULL) {
                    gpuAcquireCb(steadyNowNs - static_cast<int64_t>(ageNs), gpuAcquireWaitMs);
                    fedGpuAcquire = true;
                }
            }
        }
    } else {
        SetLastGpuAcquireWaitMs(0.0);
    }
    if (!fedGpuAcquire) {
        feedCpuAcquireFallback();
    }
    const uint64_t ns = GpuTicksToNs(t[3] - t[0]);
    gPerfGpuNs.fetch_add(ns, std::memory_order_relaxed);
    StoreMax(gPerfGpuMaxNs, ns);
    if (!split || t[1] < t[0] || t[3] < t[1] || t[3] < t[2]) {
        return;
    }
    // With early SubmitTail(), pipeline-top t[2] can be read before bottom-of-pipe
    // t[1] retires; clamp t[2] to t[1] so tail time is never dropped or double-counted.
    const uint64_t effectiveT2 = t[2] >= t[1] ? t[2] : t[1];
    const uint64_t gpuAcquireWaitNs = GpuTicksToNs(effectiveT2 - t[1]);
    const uint64_t tail = GpuTicksToNs(t[3] - effectiveT2);
    // The scene starts when the previous frame's work ends, if it was queued
    // behind it (NativeGpuFrameBusyTicks on GL).
    const uint64_t previousEnd = std::exchange(mPreviousGpuEnd, t[3]);
    const uint64_t start = previousEnd > t[0] && previousEnd < t[1] ? previousEnd : t[0];
    // The scene split at its marks; what follows the last mark is draws. The
    // waits between submitted parts (SubmitScenePart) are not GPU work.
    std::array<GpuSceneMark, kMaxGpuMarks> marks{};
    const uint32_t markCount = std::min(slot.MarkCount, kMaxGpuMarks);
    for (uint32_t i = 0; i < markCount; ++i) {
        marks[i].Kind = slot.MarkKinds[i];
        std::memcpy(&marks[i].At, reports + (4U + i) * kTimestampBytes + 8U, sizeof(marks[i].At));
    }
    const GpuSceneSplit parts = SplitGpuScene(start, t[1], std::span<const GpuSceneMark>(marks.data(), markCount));
    // Classify early-tail lateness from this frame's actual GPU busy work
    // (parts.Busy() + tail, excluding queue overlap behind the previous frame
    // and idle gaps between submitted parts) so healthy ~10-11 ms pipelined
    // 60 FPS frames never trip TailLate and trap DRS at MinScale.
    const uint64_t actualBusyNs = GpuTicksToNs(parts.Busy()) + tail;
    gLastGpuBusyMs.store(static_cast<float>(static_cast<double>(actualBusyNs) / 1.0e6), std::memory_order_relaxed);
    const bool tailLate = slot.TailFenceArmed
                              ? Deko3dIsEarlyTailLate(slot.TailFinishedBeforeSwap,
                                                      gpuAcquireWaitNs, tail,
                                                      actualBusyNs)
                              : (t[2] < t[1] || t[2] - t[1] < kLateSceneGapTicks);
    if (tailLate) {
        gPerfLateSceneFrames.fetch_add(1, std::memory_order_relaxed);
    }
    if (slot.Tag.Set) {
        SwapGap& gap = gPerfSwapGap[slot.Tag.Kind == 1U ? 0U : 1U];
        gap.Frames.fetch_add(1, std::memory_order_relaxed);
        gap.Late.fetch_add(tailLate ? 1U : 0U, std::memory_order_relaxed);
        gap.GapNs.fetch_add(t[2] > t[1] ? GpuTicksToNs(t[2] - t[1]) : 0U, std::memory_order_relaxed);
    }
    for (uint32_t kind = 0; kind < kGpuMarkKinds; ++kind) {
        if (kind != kGpuMarkIdle && parts.Ticks[kind] != 0U) {
            gPerfMarkNs[kind].fetch_add(GpuTicksToNs(parts.Ticks[kind]), std::memory_order_relaxed);
        }
    }
    const uint64_t idle = GpuTicksToNs(parts.Idle());
    gPerfIdleNs.fetch_add(idle, std::memory_order_relaxed);
    // scene_ms counts from the frame's own top (a wait behind the previous
    // frame included, as before), without the waits between parts.
    const uint64_t sceneAll = GpuTicksToNs(t[1] - t[0]);
    const uint64_t scene = sceneAll > idle ? sceneAll - idle : 0U;
    gPerfSceneNs.fetch_add(scene, std::memory_order_relaxed);
    gPerfWaitNs.fetch_add(gpuAcquireWaitNs, std::memory_order_relaxed);
    gPerfTailNs.fetch_add(tail, std::memory_order_relaxed);
    gPerfSplitFrames.fetch_add(1, std::memory_order_relaxed);
    StoreMax(gPerfBusyMaxNs, scene + tail);
    if (slot.Tag.Set) {
        Fast::Deko3dGpuFrame frame;
        frame.Kind = slot.Tag.Kind;
        frame.Variant = slot.Tag.Variant;
        frame.TailLate = tailLate;
        frame.Milliseconds = static_cast<double>(actualBusyNs) / 1.0e6;
        frame.CpuMilliseconds = slot.Tag.CpuMilliseconds;
        gGpuFrames[(gGpuFrameHead + gGpuFrameCount) % kGpuFrameRing] = frame;
        if (gGpuFrameCount < kGpuFrameRing) {
            ++gGpuFrameCount;
        } else {
            gGpuFrameHead = (gGpuFrameHead + 1U) % kGpuFrameRing;
        }
    }
}

bool Device::CheckpointSlow(const char* what, uint64_t a, uint64_t b) {
    if (!mSyncCheck || mSyncFailed || !mFrameOpen || mQueue == nullptr) {
        return false;
    }
    if (!mSyncPoints.empty() && std::find(mSyncPoints.begin(), mSyncPoints.end(), what) == mSyncPoints.end()) {
        return false;
    }
    ++mCheckpoints;
    char name[128];
    std::snprintf(name, sizeof(name), "%s(%llu, %llu)", what, static_cast<unsigned long long>(a),
                  static_cast<unsigned long long>(b));
    if (mSyncTraceFrom != 0U && mFrame >= mSyncTraceFrom) {
        Log("sync trace: frame %llu checkpoint %llu %s", static_cast<unsigned long long>(mFrame),
            static_cast<unsigned long long>(mCheckpoints), name);
    }
    Submit();
    if (mSyncNoWait) {
        return false;
    }
    const uint64_t waitBegin = NowNanoseconds();
    if (!CheckQueueError("checkpoint.wait")) {
        dkQueueWaitIdle(mQueue);
    }
    const uint64_t waitMs = (NowNanoseconds() - waitBegin) / 1000000U;
    if (mSyncTraceFrom != 0U && waitMs >= 200U) {
        Log("sync trace: %s took %llu ms", name, static_cast<unsigned long long>(waitMs));
    }
    if (CheckQueueError("checkpoint.post")) {
        mSyncFailed = true;
        mSyncFailurePending = true;
        Log("sync check: the queue failed at %s, checkpoint %llu of frame %llu; the one before was %s", name,
            static_cast<unsigned long long>(mCheckpoints), static_cast<unsigned long long>(mFrame),
            mLastCheckpoint.empty() ? "(none)" : mLastCheckpoint.c_str());
        return true;
    }
    mLastCheckpoint = name;
    return false;
}

} // namespace Fast::Deko3d

namespace Fast {
namespace {
void AppendCpuWaitReport(std::ostringstream& out, const char* name, Deko3d::CpuWait& wait) {
    const uint64_t count = wait.Count.exchange(0, std::memory_order_relaxed);
    const uint64_t ns = wait.Ns.exchange(0, std::memory_order_relaxed);
    out << ' ' << name << "_cpu_ms=" << (count != 0U ? static_cast<double>(ns) / static_cast<double>(count) / 1.0e6 : 0.0)
        << ' ' << name << "_cpu_max_ms=" << static_cast<double>(wait.MaxNs.exchange(0, std::memory_order_relaxed)) / 1.0e6
        << ' ' << name << "_slow=" << wait.Slow.exchange(0, std::memory_order_relaxed);
}

// " <name>_frames=N <name>_late=N <name>_swap_gap_ms=X": tagged frames of a
// kind, those not finished when their swap's commands arrived, and the mean
// time between the scene's end and those commands.
void AppendSwapGapReport(std::ostringstream& out, const char* name, Deko3d::SwapGap& gap) {
    const uint64_t frames = gap.Frames.exchange(0, std::memory_order_relaxed);
    const uint64_t late = gap.Late.exchange(0, std::memory_order_relaxed);
    const uint64_t ns = gap.GapNs.exchange(0, std::memory_order_relaxed);
    out << ' ' << name << "_frames=" << frames << ' ' << name << "_late=" << late << ' ' << name
        << "_swap_gap_ms=" << (frames != 0U ? static_cast<double>(ns) / static_cast<double>(frames) / 1.0e6 : 0.0);
}
} // namespace

std::string Deko3dPerfReport(unsigned long long hostFrames) {
    using namespace Deko3d;
    if (!gPerfLive.load(std::memory_order_acquire)) {
        return {};
    }
    const uint64_t frames = gPerfFrames.exchange(0, std::memory_order_relaxed);
    const uint64_t gpuNs = gPerfGpuNs.exchange(0, std::memory_order_relaxed);
    const uint64_t gpuMaxNs = gPerfGpuMaxNs.exchange(0, std::memory_order_relaxed);
    const uint64_t submits = gPerfSubmits.exchange(0, std::memory_order_relaxed);
    const uint64_t commandBytes = gPerfCommandBytes.exchange(0, std::memory_order_relaxed);
    const uint64_t split = gPerfSplitFrames.exchange(0, std::memory_order_relaxed);
    const uint64_t sceneNs = gPerfSceneNs.exchange(0, std::memory_order_relaxed);
    const uint64_t waitNs = gPerfWaitNs.exchange(0, std::memory_order_relaxed);
    const uint64_t tailNs = gPerfTailNs.exchange(0, std::memory_order_relaxed);
    const uint64_t busyMaxNs = gPerfBusyMaxNs.exchange(0, std::memory_order_relaxed);
    const double count = frames != 0U ? static_cast<double>(frames) : 1.0;
    const double splitCount = split != 0U ? static_cast<double>(split) : 1.0;
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "dkperf host_frames=" << hostFrames << " frames=" << frames
        << " gpu_ms=" << static_cast<double>(gpuNs) / count / 1.0e6
        << " gpu_max_ms=" << static_cast<double>(gpuMaxNs) / 1.0e6
        << " busy_ms=" << static_cast<double>(sceneNs + tailNs) / splitCount / 1.0e6
        << " busy_max_ms=" << static_cast<double>(busyMaxNs) / 1.0e6
        << " scene_ms=" << static_cast<double>(sceneNs) / splitCount / 1.0e6
        << " acquire_wait_ms=" << static_cast<double>(waitNs) / splitCount / 1.0e6
        << " tail_ms=" << static_cast<double>(tailNs) / splitCount / 1.0e6
        << " gpu_draw_ms=" << static_cast<double>(gPerfMarkNs[0].exchange(0, std::memory_order_relaxed)) / splitCount / 1.0e6
        << " gpu_fill_ms=" << static_cast<double>(gPerfMarkNs[1].exchange(0, std::memory_order_relaxed)) / splitCount / 1.0e6
        << " gpu_barrier_ms=" << static_cast<double>(gPerfMarkNs[2].exchange(0, std::memory_order_relaxed)) / splitCount / 1.0e6
        << " gpu_stencil_ms=" << static_cast<double>(gPerfMarkNs[3].exchange(0, std::memory_order_relaxed)) / splitCount / 1.0e6
        << " gpu_idle_ms=" << static_cast<double>(gPerfIdleNs.exchange(0, std::memory_order_relaxed)) / splitCount / 1.0e6
        << " split_frames=" << split
        << " late_scene_frames=" << gPerfLateSceneFrames.exchange(0, std::memory_order_relaxed);
    AppendSwapGapReport(out, "step", gPerfSwapGap[0]);
    AppendSwapGapReport(out, "inbetween", gPerfSwapGap[1]);
    out << " submits_per_frame=" << static_cast<double>(submits) / count
        << " command_kib_per_frame=" << static_cast<double>(commandBytes) / count / 1024.0;
    AppendCpuWaitReport(out, "fence", gFenceWait);
    AppendCpuWaitReport(out, "acquire", gAcquireWait);
    AppendCpuWaitReport(out, "present", gPresentWait);
    AppendCpuWaitReport(out, "submit", gSubmitWait);
    out << " part_submits_per_frame=" << static_cast<double>(gPartSubmitWait.Count.load(std::memory_order_relaxed)) / count;
    AppendCpuWaitReport(out, "part_submit", gPartSubmitWait);
    out << " early_tails=" << gPerfEarlyTails.exchange(0, std::memory_order_relaxed)
        << " early_tail_on_time=" << gPerfEarlyTailOnTime.exchange(0, std::memory_order_relaxed)
        << " early_tail_late=" << gPerfEarlyTailLate.exchange(0, std::memory_order_relaxed);
    AppendCpuWaitReport(out, "queue_buffer", gQueueBufferWait);
    out << " swap_acquires=" << gSwapAcquires.exchange(0, std::memory_order_relaxed)
        << " mailbox_copies=" << gMailboxCopies.exchange(0, std::memory_order_relaxed)
        << " mailbox_dropped=" << gMailboxDropped.exchange(0, std::memory_order_relaxed)
        << " sync_check=" << (gPerfSyncCheck.load(std::memory_order_relaxed) ? 1 : 0)
        << " build=" << kDeko3dBuildTag;
    return out.str();
}
void Deko3dTagFrame(uint8_t kind, double cpuMilliseconds, uint8_t variant) {
    Deko3d::gPendingTag = {true, kind, cpuMilliseconds, variant};
}

Deko3dSwapTimes Deko3dLastSwapTimes() {
    return Deko3d::gLastSwap;
}

bool Deko3dTakeGpuFrame(Deko3dGpuFrame& frame) {
    using namespace Deko3d;
    if (gGpuFrameCount == 0U) {
        return false;
    }
    frame = gGpuFrames[gGpuFrameHead];
    gGpuFrameHead = (gGpuFrameHead + 1U) % kGpuFrameRing;
    --gGpuFrameCount;
    return true;
}
} // namespace Fast
#endif
