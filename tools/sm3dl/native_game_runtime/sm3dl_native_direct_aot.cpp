#include "sm3dl_native_direct_aot.h"
#include "ctr_fast_libc_hle.h"
#include "ctr_fast_libc_hle.h"
#include "ctr_yaz0_hle.h"

#include "sm3dl_native_a32_memory.h"
#include "recomp/a32_runtime.h"
#include "sm3dl_title_whole_aot_abi.h"
#include "sm3dl_title_plugin_loader.h"
#include "starboard_title_hooks.h"
#include <stdexcept>
#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <dlfcn.h>
#elif defined(__SWITCH__) && defined(SM3DL_SWITCH_DYNAMIC_TITLE_PLUGIN)
#include "sm3dl_switch_elf_loader.h"
#include "sm3dl_hang_watchdog.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace Sm3dlNativeGame {
namespace {

namespace a32 = sm3dl::recomp::a32;

std::string gSwitchPluginLoadError;
std::string gSwitchPluginMapping;

#if defined(_WIN32) || defined(__linux__) || \
    (defined(__SWITCH__) && defined(SM3DL_SWITCH_DYNAMIC_TITLE_PLUGIN))
std::filesystem::path SelectedPlugin;
bool PluginQueried = false;

#if defined(_WIN32)
HMODULE TitleModule() noexcept {
  static HMODULE module = []() noexcept -> HMODULE {
    PluginQueried = true;
    try {
      auto path = SelectedPlugin;
      if (path.empty()) {
        wchar_t executable[32768];
        const DWORD length = GetModuleFileNameW(nullptr, executable, 32768);
        if (length == 0 || length == 32768) return nullptr;
        const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
        path = std::filesystem::path(executable).parent_path() /
               std::string(titleId.WindowsPluginFilename);
      }
      return LoadLibraryExW(path.c_str(), nullptr,
          LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    } catch (...) {
      return nullptr;
    }
  }();
  return module;
}
#elif defined(__linux__)
void* TitleModule() noexcept {
  // ABI tables contain function pointers used for the entire process lifetime.
  static void* module = []() noexcept -> void* {
    PluginQueried = true;
    try {
      auto path = SelectedPlugin;
      if (path.empty()) {
        const auto& titleId = StarboardCtr::GetTitleHooks().Identity;
        path = std::filesystem::read_symlink("/proc/self/exe").parent_path() /
               std::string(titleId.PluginFilename);
      }
      return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    } catch (...) {
      return nullptr;
    }
  }();
  return module;
}
#else
std::once_flag gSwitchTitleModuleOnce;
SwitchElfModule* gSwitchTitleModule = nullptr;

SwitchElfModule* TitleModule() noexcept {
  std::call_once(gSwitchTitleModuleOnce, []() noexcept {
    PluginQueried = true;
    try {
      const std::string path =
          SelectedPlugin.empty()
              ? StarboardCtr::GetTitleHooks().Identity.SwitchDefaultPluginPath()
              : SelectedPlugin.string();
      auto* loaded = new (std::nothrow) SwitchElfModule();
      if (loaded == nullptr) {
        gSwitchPluginLoadError = "out of memory allocating SwitchElfModule";
        return;
      }
      std::string err;
      if (!loaded->LoadFromFile(path.c_str(), DefaultSwitchElfHostImports(), &err)) {
        gSwitchPluginLoadError = err.empty() ? ("could not load " + path) : err;
        std::fprintf(stderr, "SM3DL_SWITCH_PLUGIN load failed (%s): %s\n",
                     path.c_str(), gSwitchPluginLoadError.c_str());
        delete loaded;
        return;
      }
      std::fprintf(stderr,
                   "SM3DL_SWITCH_PLUGIN loaded %s (mode=%s base=0x%llx eh_frame=%d tls=%d)\n",
                   path.c_str(), loaded->MappingMode(),
                   static_cast<unsigned long long>(loaded->BaseAddress()),
                   loaded->EhFrameRegistered() ? 1 : 0,
                   loaded->HasIsolatedTls() ? 1 : 0);
      char mapping[96];
      std::snprintf(mapping, sizeof(mapping), "base=0x%llx size=0x%llx mode=%s",
                    static_cast<unsigned long long>(loaded->BaseAddress()),
                    static_cast<unsigned long long>(loaded->MappedSize()), loaded->MappingMode());
      gSwitchPluginMapping = mapping;
      HangWatch::SetTitlePluginRange(loaded->BaseAddress(), loaded->BaseAddress() + loaded->MappedSize(),
                                     loaded->MappingMode());
      gSwitchTitleModule = loaded;
    } catch (const std::exception& ex) {
      gSwitchPluginLoadError = ex.what();
    } catch (...) {
      gSwitchPluginLoadError = "unknown error loading Switch title plugin";
    }
  });
  return gSwitchTitleModule;
}
#endif

template <class Result>
const Result* QueryTitle(const char* name, uint32_t abi) noexcept {
  auto module = TitleModule();
  if (!module) return nullptr;
  auto query = reinterpret_cast<const Result* (*)(uint32_t) noexcept>(
#if defined(_WIN32)
      GetProcAddress(module, name));
#elif defined(__linux__)
      dlsym(module, name));
#else
      module->FindSymbol(name));
#endif
  return query ? query(abi) : nullptr;
}
#endif

// Pure-Rust ET_DYN Switch title plugin host adapter (Sm3dlRustAotPluginV1).
// Hosts the 2-way L2 dispatch cache, cold lookup, execution loop wrapper, and
// optional 500us sampling profiler right inside sm3dl.nro so sm3dl_title_aot.so
// needs zero C++ runtime, zero PT_TLS, and zero external compiler/linker.
struct Sm3dlResolvedDispatchEntry {
  uint32_t Pc = 0U;
  uint32_t OwnerEntry = 0U;
  const void *Execute = nullptr;
};
static_assert(sizeof(Sm3dlResolvedDispatchEntry) == 16U);
static_assert(offsetof(Sm3dlResolvedDispatchEntry, Pc) == 0U);
static_assert(offsetof(Sm3dlResolvedDispatchEntry, OwnerEntry) == 4U);
static_assert(offsetof(Sm3dlResolvedDispatchEntry, Execute) == 8U);

constexpr uint32_t kRustDispatchCacheSetBits = 11U;
struct alignas(16) RustDispatchCacheSet {
  std::atomic<uint64_t> Way[2];
};
static_assert(sizeof(RustDispatchCacheSet) == 16U);

const Sm3dlRustAotPluginV1 *gActiveRustAotPlugin = nullptr;
RustDispatchCacheSet gRustDispatchCache[size_t{1} << kRustDispatchCacheSetBits]{};

struct RustAotFnSlowEntry {
  uint32_t Pc;
  uint32_t Pad;
  uint64_t Counts[7]; // 0=rd, 1=wr, 2=ldm, 3=stm, 4=vfp, 5=rc, 6=blim
};
static_assert(sizeof(RustAotFnSlowEntry) == 64U);

constexpr std::array<const char *, 16> kRustSampleHelperNames{{
    "vfp_slow", "za_hit", "rd_slow", "wr_slow",
    "rc_miss", "ldm_slow", "stm_slow", "indirect",
    "tail_ind", "exec_misc", "shift_reg", "block_limit",
    "external", "outer_loop", "exec_vfp_dir", "aot_calls",
}};

const char *RustSampleLogPath() noexcept {
  if (const char *env = std::getenv("SM3DL_AOT_SAMPLE_LOG");
      env != nullptr && env[0] != '\0') {
    return env;
  }
#if defined(__SWITCH__)
  static const std::string path =
      StarboardCtr::GetTitleHooks().Identity.SwitchLogPath("aot_sample_profile.txt");
  return path.c_str();
#else
  return "aot_sample_profile.txt";
#endif
}

struct RustAotSamplerState {
  std::atomic<bool> Stop{false};
  std::atomic<bool> Started{false};
  std::atomic<uint64_t> ActiveNs{0U};
  std::atomic<uint64_t> Blocks{0U};
  std::mutex StartMu;
  std::thread Thread;
  const Sm3dlRustAotPluginV1 *Plugin = nullptr;
  std::vector<uint64_t> FnSamples;
  std::array<uint64_t, 16> HelperSamples{};
  uint64_t ActiveSamples = 0U;
  uint64_t IdleSamples = 0U;
  uint64_t UnknownSamples = 0U;

  const char *FnNameAt(size_t idx) const noexcept {
    if (Plugin == nullptr || Plugin->SampleFns == nullptr ||
        idx >= Plugin->SampleFnCount || Plugin->SampleFnNames == nullptr) {
      return "unknown";
    }
    const uint32_t off = Plugin->SampleFns[idx].NameOffset;
    if (off >= Plugin->SampleFnNamesSize) {
      return "unknown";
    }
    return Plugin->SampleFnNames + off;
  }

  void WriteReport() const {
    if (ActiveSamples == 0U || Plugin == nullptr) return;
    FILE *fp = std::fopen(RustSampleLogPath(), "wb");
    if (fp == nullptr) return;
    const uint64_t activeNs = ActiveNs.load(std::memory_order_relaxed);
    const uint64_t blocks = Blocks.load(std::memory_order_relaxed);
    const double activeMs = static_cast<double>(activeNs) / 1e6;
    const double nsPerBlock =
        blocks ? static_cast<double>(activeNs) / static_cast<double>(blocks) : 0.0;
    std::fprintf(
        fp,
        "# aot_sample_profile v1 mode=all active_samples=%" PRIu64
        " idle_samples=%" PRIu64 " unknown=%" PRIu64
        " active_ms=%.2f blocks=%" PRIu64 " ns_per_block=%.2f\n",
        ActiveSamples, IdleSamples, UnknownSamples, activeMs, blocks, nsPerBlock);
    std::fprintf(fp, "# helpers: name calls samples pct%% est_ms\n");
    for (size_t i = 0; i < 16U; ++i) {
      const uint64_t calls =
          Plugin->HelperCounts != nullptr ? Plugin->HelperCounts[i] : 0U;
      const uint64_t hs = HelperSamples[i];
      if (calls == 0U && hs == 0U) continue;
      const double pct =
          100.0 * static_cast<double>(hs) / static_cast<double>(ActiveSamples);
      const double estMs =
          activeMs * static_cast<double>(hs) / static_cast<double>(ActiveSamples);
      std::fprintf(fp,
                   "HELPER %-14s calls=%12" PRIu64 " samples=%8" PRIu64
                   " pct=%6.2f%% est_ms=%8.2f\n",
                   kRustSampleHelperNames[i], calls, hs, pct, estMs);
    }
    std::fprintf(
        fp,
        "# top_functions: rank pct%% samples est_ms pc name [slow[rd wr ldm stm vfp rc blim]]\n");
    std::vector<size_t> order;
    order.reserve(FnSamples.size());
    for (size_t i = 0; i < FnSamples.size(); ++i) {
      if (FnSamples[i] != 0U) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return FnSamples[a] != FnSamples[b] ? FnSamples[a] > FnSamples[b] : a < b;
    });
    const auto *fnSlow = static_cast<const RustAotFnSlowEntry *>(Plugin->FnSlow);
    auto printSlow = [&](uint32_t entryPc) {
      if (fnSlow == nullptr) return;
      const auto &e = fnSlow[(entryPc >> 2U) & 0x3FFFU];
      if (e.Pc != entryPc) return;
      const uint64_t tot = e.Counts[0] + e.Counts[1] + e.Counts[2] +
                           e.Counts[3] + e.Counts[4] + e.Counts[5] + e.Counts[6];
      if (tot == 0U) return;
      static constexpr const char *kSlowLbl[7] = {
          "rd", "wr", "ldm", "stm", "vfp", "rc", "blim"};
      std::fputs(" slow[", fp);
      bool first = true;
      for (size_t k = 0; k < 7U; ++k) {
        if (e.Counts[k] == 0U) continue;
        std::fprintf(fp, "%s%s=%" PRIu64, first ? "" : " ", kSlowLbl[k], e.Counts[k]);
        first = false;
      }
      std::fputc(']', fp);
    };
    const size_t limit = std::min<size_t>(order.size(), 80U);
    for (size_t r = 0; r < limit; ++r) {
      const size_t idx = order[r];
      const uint64_t s = FnSamples[idx];
      const double pct =
          100.0 * static_cast<double>(s) / static_cast<double>(ActiveSamples);
      const double estMs =
          activeMs * static_cast<double>(s) / static_cast<double>(ActiveSamples);
      std::fprintf(fp, "%3zu %6.2f%% %8" PRIu64 " %8.2f 0x%08X %s",
                   r + 1U, pct, s, estMs, Plugin->SampleFns[idx].Entry, FnNameAt(idx));
      printSlow(Plugin->SampleFns[idx].Entry);
      std::fputc('\n', fp);
    }
    if (fnSlow != nullptr) {
      std::fprintf(fp, "# top_slow_functions: rank total pc rd wr ldm stm vfp rc blim\n");
      std::vector<std::pair<uint64_t, size_t>> slowOrder;
      for (size_t i = 0; i < 16384U; ++i) {
        const auto &e = fnSlow[i];
        if (e.Pc == 0U) continue;
        const uint64_t tot = e.Counts[0] + e.Counts[1] + e.Counts[2] +
                             e.Counts[3] + e.Counts[4] + e.Counts[5] + e.Counts[6];
        if (tot != 0U) slowOrder.emplace_back(tot, i);
      }
      std::sort(slowOrder.begin(), slowOrder.end(), [](const auto &a, const auto &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
      });
      const size_t slowLim = std::min<size_t>(slowOrder.size(), 25U);
      for (size_t r = 0; r < slowLim; ++r) {
        const auto &e = fnSlow[slowOrder[r].second];
        std::fprintf(
            fp,
            "SLOW %2zu %10" PRIu64 " 0x%08X rd=%" PRIu64 " wr=%" PRIu64
            " ldm=%" PRIu64 " stm=%" PRIu64 " vfp=%" PRIu64 " rc=%" PRIu64
            " blim=%" PRIu64 "\n",
            r + 1U, slowOrder[r].first, e.Pc, e.Counts[0], e.Counts[1], e.Counts[2],
            e.Counts[3], e.Counts[4], e.Counts[5], e.Counts[6]);
      }
    }
    std::fclose(fp);
  }

  void Loop() {
    FnSamples.assign(Plugin->SampleFnCount, 0U);
    auto lastFlush = std::chrono::steady_clock::now();
    uint64_t lastFlushedSamples = 0U;
    bool wroteInitial = false;
    const Sm3dlRustAotSampleFnV1 *fnsBegin = Plugin->SampleFns;
    const Sm3dlRustAotSampleFnV1 *fnsEnd = fnsBegin + Plugin->SampleFnCount;
    while (!Stop.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::microseconds(500));
      const uint32_t pc = *Plugin->SamplePc;
      if (pc == 0U) {
        ++IdleSamples;
      } else {
        ++ActiveSamples;
        if ((pc & 0xFFFFFFF0U) == 0xF0000000U) {
          const uint32_t slot = (pc & 0xFU) - 1U;
          if (slot < 16U) ++HelperSamples[slot];
          else ++UnknownSamples;
        } else {
          const auto *it = std::lower_bound(
              fnsBegin, fnsEnd, pc,
              [](const Sm3dlRustAotSampleFnV1 &info, uint32_t target) {
                return info.Entry < target;
              });
          if (it != fnsEnd && it->Entry == pc) {
            ++FnSamples[static_cast<size_t>(it - fnsBegin)];
          } else {
            ++UnknownSamples;
          }
        }
      }
      const auto now = std::chrono::steady_clock::now();
      const bool due =
          (!wroteInitial && ActiveSamples >= 100U) ||
          (ActiveSamples > lastFlushedSamples &&
           (now - lastFlush) >= std::chrono::seconds(2));
      if (due) {
        WriteReport();
        lastFlushedSamples = ActiveSamples;
        lastFlush = now;
        wroteInitial = true;
      }
    }
    if (ActiveSamples > lastFlushedSamples) {
      WriteReport();
    }
  }

  void EnsureStarted(const Sm3dlRustAotPluginV1 *plugin) {
    if (Started.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(StartMu);
    if (Started.load(std::memory_order_relaxed)) return;
    Plugin = plugin;
    Thread = std::thread([this]() { Loop(); });
    Started.store(true, std::memory_order_release);
  }

  void StopAndJoin() noexcept {
    Stop.store(true, std::memory_order_relaxed);
    if (Thread.joinable()) Thread.join();
    Plugin = nullptr;
    Started.store(false, std::memory_order_release);
  }

  ~RustAotSamplerState() {
    StopAndJoin();
  }
};

RustAotSamplerState &RustSampler() noexcept {
  static RustAotSamplerState sampler;
  return sampler;
}

const Sm3dlRustAotDispatchEntryV1 *SearchRustDispatchEntry(
    const Sm3dlRustAotPluginV1 *plugin, uint32_t pc) noexcept {
  if (plugin == nullptr || plugin->EntryPointCount == 0U) {
    return nullptr;
  }
  const uint32_t page = pc >> plugin->DispatchPageShift;
  if (page < plugin->DispatchBasePage || page > plugin->DispatchLastPage) {
    return nullptr;
  }
  const size_t pageIndex = static_cast<size_t>(page - plugin->DispatchBasePage);
  const Sm3dlRustAotDispatchEntryV1 *const begin =
      plugin->DispatchEntries + plugin->DispatchPageOffsets[pageIndex];
  const Sm3dlRustAotDispatchEntryV1 *const end =
      plugin->DispatchEntries + plugin->DispatchPageOffsets[pageIndex + 1U];
  const auto *found = std::lower_bound(
      begin, end, pc,
      [](const Sm3dlRustAotDispatchEntryV1 &entry, uint32_t target) {
        return entry.Pc < target;
      });
  return (found != end && found->Pc == pc) ? found : nullptr;
}

const Sm3dlRustAotDispatchEntryV1 *FindRustDispatchEntry(
    const Sm3dlRustAotPluginV1 *plugin, uint32_t pc) noexcept {
  RustDispatchCacheSet &set = gRustDispatchCache[
      static_cast<uint32_t>(pc * 0x9E3779B1U) >> (32U - kRustDispatchCacheSetBits)];
  const uint64_t first = set.Way[0].load(std::memory_order_relaxed);
  if (pc != 0U && static_cast<uint32_t>(first >> 32U) == pc) {
    const uint32_t index = static_cast<uint32_t>(first);
    return index != 0U ? &plugin->DispatchEntries[index - 1U] : nullptr;
  }
  const uint64_t second = set.Way[1].load(std::memory_order_relaxed);
  if (pc != 0U && static_cast<uint32_t>(second >> 32U) == pc) {
    set.Way[1].store(first, std::memory_order_relaxed);
    set.Way[0].store(second, std::memory_order_relaxed);
    const uint32_t index = static_cast<uint32_t>(second);
    return index != 0U ? &plugin->DispatchEntries[index - 1U] : nullptr;
  }
  const Sm3dlRustAotDispatchEntryV1 *entry = SearchRustDispatchEntry(plugin, pc);
  const uint64_t index = entry != nullptr
                             ? static_cast<uint64_t>(entry - plugin->DispatchEntries) + 1U
                             : 0U;
  set.Way[1].store(first, std::memory_order_relaxed);
  set.Way[0].store((static_cast<uint64_t>(pc) << 32U) | index,
                   std::memory_order_relaxed);
  return entry;
}

constexpr size_t kMaxRustAotThumbFastEntries = 32U;
std::array<RustAotThumbFastEntry, kMaxRustAotThumbFastEntries> gRustAotThumbFastEntries{};
std::atomic<size_t> gRustAotThumbFastEntryCount{0U};
struct RustAotThumbHookMask {
  bool Unfiltered = false;
  const uint32_t *Pcs = nullptr;
  size_t PcCount = 0U;
  const Sm3dlAotBlockEntryFilter *Filter = nullptr;
};
thread_local RustAotThumbHookMask gRustAotThumbHookMask{};

[[nodiscard]] bool RustAotThumbPcHooked(uint32_t pc) noexcept {
  const auto &mask = gRustAotThumbHookMask;
  if (mask.Unfiltered) {
    return true;
  }
  if (mask.PcCount == 0U) {
    return false;
  }
  if (mask.Filter != nullptr && !mask.Filter->MayContain(pc)) {
    return false;
  }
  for (size_t i = 0U; i < mask.PcCount; ++i) {
    if (mask.Pcs[i] == pc) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] const void *FindRustAotThumbFastEntry(uint32_t pc) noexcept {
  if (RustAotThumbPcHooked(pc)) {
    return nullptr;
  }
  const size_t count = gRustAotThumbFastEntryCount.load(std::memory_order_acquire);
  for (size_t i = 0U; i < count; ++i) {
    if (gRustAotThumbFastEntries[i].ThumbPc == pc) {
      return gRustAotThumbFastEntries[i].Execute;
    }
  }
  return nullptr;
}

bool RustAotRunNestedLoop(void *guestPtr,
                          void *contextPtr,
                          void *statePtr,
                          uint32_t targetPc,
                          uint32_t stopPc,
                          uint32_t *outFlowKind,
                          uint32_t *outFlowPc,
                          uint32_t *outFlowDetail) noexcept {
  const Sm3dlRustAotPluginV1 *const plugin = gActiveRustAotPlugin;
  if (plugin == nullptr || guestPtr == nullptr || contextPtr == nullptr ||
      statePtr == nullptr || (targetPc & 1U) != 0U) {
    return false;
  }
  const Sm3dlRustAotDispatchEntryV1 *const entry = FindRustDispatchEntry(plugin, targetPc);
  if (entry == nullptr) {
    return false;
  }
  const Sm3dlResolvedDispatchEntry entryCopy{
      entry->Pc,
      entry->OwnerEntry,
      static_cast<const void *>(plugin->PluginBase + entry->ExecuteOffset),
  };
  auto *const guest = static_cast<a32::GuestState *>(guestPtr);
  auto *const context = static_cast<Sm3dlWholeAotContext *>(contextPtr);
  auto *const state = static_cast<Sm3dlAotArchitecturalState *>(statePtr);
  Sm3dlWholeAotFrame nestedFrame(*guest);
  const Sm3dlWholeAotFlow flow =
      plugin->RunLoop(&nestedFrame, context, state, targetPc, stopPc, &entryCopy);
  if (outFlowKind != nullptr) *outFlowKind = static_cast<uint32_t>(flow.Kind);
  if (outFlowPc != nullptr) *outFlowPc = flow.Pc;
  if (outFlowDetail != nullptr) *outFlowDetail = flow.Detail;
  return true;
}

extern "C" const void *Sm3dlHostRustAotFindEntry(uint32_t pc) noexcept {
  const Sm3dlRustAotPluginV1 *const plugin = gActiveRustAotPlugin;
  if (plugin == nullptr) {
    return nullptr;
  }
  if ((pc & 1U) != 0U) [[unlikely]] {
    const void *const thumbExec = FindRustAotThumbFastEntry(pc);
    if (thumbExec == nullptr) {
      return nullptr;
    }
    if (plugin->FastEntryCache != nullptr) {
      const intptr_t delta =
          reinterpret_cast<intptr_t>(thumbExec) -
          reinterpret_cast<intptr_t>(plugin->FastEntryCache);
      if (delta != 0 && (delta & 3) == 0 &&
          delta >= static_cast<intptr_t>(INT32_MIN) &&
          delta <= static_cast<intptr_t>(INT32_MAX)) {
        const uint32_t lo = static_cast<uint32_t>(static_cast<int32_t>(delta));
        auto *fcache = static_cast<RustDispatchCacheSet *>(plugin->FastEntryCache);
        RustDispatchCacheSet &fset = fcache[
            ((pc ^ (pc >> 11U)) >> 2U) & ((1U << kRustDispatchCacheSetBits) - 1U)];
        const uint64_t f0 = fset.Way[0].load(std::memory_order_relaxed);
        const uint64_t packed = (static_cast<uint64_t>(pc) << 32U) | lo;
        if (f0 != packed) {
          fset.Way[1].store(f0, std::memory_order_relaxed);
          fset.Way[0].store(packed, std::memory_order_relaxed);
        }
      }
    }
    thread_local Sm3dlResolvedDispatchEntry tlsThumbResolved{};
    tlsThumbResolved.Pc = pc;
    tlsThumbResolved.OwnerEntry = pc;
    tlsThumbResolved.Execute = thumbExec;
    return &tlsThumbResolved;
  }
  const Sm3dlRustAotDispatchEntryV1 *const entry = FindRustDispatchEntry(plugin, pc);
  if (entry == nullptr) {
    return nullptr;
  }
  const void *executePtr =
      static_cast<const void *>(plugin->PluginBase + entry->ExecuteOffset);
  // Only cache direct function entries in FastEntryCache: inline indirect-call
  // probes reject lo == 0 (external overrides) and (lo & 1) != 0 (mid-function
  // resumes), so writing those would evict live virtual targets.
  if (pc != 0U && entry->OwnerEntry == pc && plugin->FastEntryCache != nullptr) {
    const intptr_t delta =
        reinterpret_cast<intptr_t>(executePtr) -
        reinterpret_cast<intptr_t>(plugin->FastEntryCache);
    if (delta != 0 && (delta & 3) == 0 &&
        delta >= static_cast<intptr_t>(INT32_MIN) &&
        delta <= static_cast<intptr_t>(INT32_MAX)) {
      const uint32_t lo = static_cast<uint32_t>(static_cast<int32_t>(delta));
      auto *fcache = static_cast<RustDispatchCacheSet *>(plugin->FastEntryCache);
      RustDispatchCacheSet &fset = fcache[
          ((pc ^ (pc >> 11U)) >> 2U) & ((1U << kRustDispatchCacheSetBits) - 1U)];
      const uint64_t f0 = fset.Way[0].load(std::memory_order_relaxed);
      const uint64_t packed = (static_cast<uint64_t>(pc) << 32U) | lo;
      if (f0 != packed) {
        fset.Way[1].store(f0, std::memory_order_relaxed);
        fset.Way[0].store(packed, std::memory_order_relaxed);
      }
    }
  }
  thread_local Sm3dlResolvedDispatchEntry tlsResolved{};
  tlsResolved.Pc = entry->Pc;
  tlsResolved.OwnerEntry = entry->OwnerEntry;
  tlsResolved.Execute = executePtr;
  return &tlsResolved;
}

bool RustAotExecutionActive() noexcept {
  return Sm3dlWholeAotExecutionActive();
}

void RustAotObservableExit(uint32_t pc, const a32::GuestState *state) {
  if (state != nullptr) {
    Sm3dlWholeAotExitAt(pc, *state);
  }
  Sm3dlWholeAotExitAt(pc);
}

bool ExecuteRustAotPlugin(
    uint32_t pc, a32::GuestState &state, NativeA32Memory &memory,
    a32::ExecutionResult *result, Sm3dlWholeAotStats *stats,
    Sm3dlWholeAotExternalCall externalCall, uint32_t blockBudget,
    uint32_t *blocksConsumed, a32::BlockEntryCallback blockEntry,
    void *blockEntryUser, const uint32_t *blockEntryPcs,
    size_t blockEntryPcCount, const Sm3dlAotBlockEntryFilter *blockEntryFilter,
    bool skipFirstBlockEntry, uint32_t stopPc) {
  const Sm3dlRustAotPluginV1 *const plugin = gActiveRustAotPlugin;
  if (plugin == nullptr || result == nullptr || stats == nullptr || blockBudget == 0U) {
    return false;
  }
  if (blocksConsumed != nullptr) {
    *blocksConsumed = 0U;
  }
  const bool sampleProfile =
      (plugin->Flags & kSm3dlRustAotFlagSampleProfile) != 0U &&
      plugin->SamplePc != nullptr && plugin->HelperCounts != nullptr;
  if (sampleProfile) {
    RustSampler().EnsureStarted(plugin);
    ++plugin->HelperCounts[15];
  }
  const Sm3dlRustAotDispatchEntryV1 *const initialEntry =
      FindRustDispatchEntry(plugin, pc);
  if (initialEntry == nullptr) {
    return false;
  }
  const Sm3dlResolvedDispatchEntry entryCopy{
      initialEntry->Pc,
      initialEntry->OwnerEntry,
      static_cast<const void *>(plugin->PluginBase + initialEntry->ExecuteOffset),
  };
  const auto sampleStart = sampleProfile
                               ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};

  Sm3dlWholeAotFrame frame(state);
  Sm3dlAotArchitecturalState promotedState(state);
  Sm3dlWholeAotContext context{
      memory, memory, *stats, externalCall, blockEntry, blockEntryUser,
      blockEntryPcs, blockEntryPcCount, blockEntryFilter, skipFirstBlockEntry,
      blockBudget};
  Sm3dlWholeAotFlow flow{};
  a32::GuestState observableExitState{};
  bool restoreObservableExitState = false;
  const bool nativeVfp = (plugin->Flags & kSm3dlRustAotFlagNativeVfp) != 0U;
  struct ScopedThumbHookMask {
    RustAotThumbHookMask Previous{};
    ScopedThumbHookMask(a32::BlockEntryCallback entry,
                        const uint32_t *pcs,
                        size_t pcCount,
                        const Sm3dlAotBlockEntryFilter *filter) noexcept
        : Previous(gRustAotThumbHookMask) {
      if (entry != nullptr) {
        gRustAotThumbHookMask = {
            (pcCount == 0U && filter == nullptr),
            pcs,
            pcCount,
            filter,
        };
      } else {
        gRustAotThumbHookMask = {};
      }
    }
    ~ScopedThumbHookMask() { gRustAotThumbHookMask = Previous; }
  } thumbHookMaskGuard(blockEntry, blockEntryPcs, blockEntryPcCount, blockEntryFilter);
  try {
    Sm3dlWholeAotExecutionScope executionScope;
    const uint32_t prevSamplePc = sampleProfile ? *plugin->SamplePc : 0U;
    if (sampleProfile) {
      *plugin->SamplePc = entryCopy.OwnerEntry;
    }
    if (nativeVfp) {
      Sm3dlGuestFpScope guestFpScope(state.fpscr);
      flow = plugin->RunLoop(&frame, &context, &promotedState, pc, stopPc, &entryCopy);
    } else {
      flow = plugin->RunLoop(&frame, &context, &promotedState, pc, stopPc, &entryCopy);
    }
    if (sampleProfile) {
      *plugin->SamplePc = prevSamplePc;
    }
  } catch (const Sm3dlWholeAotObservableExit &exit) {
    if (sampleProfile) {
      *plugin->SamplePc = 0U;
    }
    restoreObservableExitState =
        Sm3dlWholeAotTakeObservableExitSnapshot(exit.Pc, &observableExitState);
    flow = Sm3dlAotBranch(exit.Pc);
  }
  promotedState.Flush(0x7FFFU, true);
  if (restoreObservableExitState) {
    state = observableExitState;
  }
  ++stats->Calls;
  state.r[15] = flow.Pc;
  const uint32_t consumed = context.BlocksConsumed() != 0U ? context.BlocksConsumed() : 1U;
  if (blocksConsumed != nullptr) {
    *blocksConsumed = consumed;
  }
  if (sampleProfile) {
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - sampleStart)
                             .count();
    if (elapsed > 0) {
      RustSampler().ActiveNs.fetch_add(static_cast<uint64_t>(elapsed),
                                       std::memory_order_relaxed);
    }
    RustSampler().Blocks.fetch_add(consumed, std::memory_order_relaxed);
    if (flow.Kind == Sm3dlWholeAotFlowKind::BlockLimit) {
      ++plugin->HelperCounts[11];
      if (plugin->FnSlow != nullptr && plugin->SampleFns != nullptr &&
          plugin->SampleFnCount != 0U) {
        const Sm3dlRustAotSampleFnV1 *begin = plugin->SampleFns;
        const Sm3dlRustAotSampleFnV1 *end = begin + plugin->SampleFnCount;
        const auto *it = std::upper_bound(
            begin, end, flow.Pc,
            [](uint32_t target, const Sm3dlRustAotSampleFnV1 &info) {
              return target < info.Entry;
            });
        const uint32_t ownerPc = (it != begin) ? (it - 1)->Entry : flow.Pc;
        auto *fnSlow = static_cast<RustAotFnSlowEntry *>(plugin->FnSlow);
        auto &e = fnSlow[(ownerPc >> 2U) & 0x3FFFU];
        if (e.Pc == 0U || e.Pc == ownerPc) {
          e.Pc = ownerPc;
          ++e.Counts[6];
        }
      }
    }
  }
  switch (flow.Kind) {
  case Sm3dlWholeAotFlowKind::Returned:
  case Sm3dlWholeAotFlowKind::Branch:
    *result = {a32::ExitKind::Branch, flow.Pc, a32::FallbackReason::None, 0U};
    return true;
  case Sm3dlWholeAotFlowKind::Svc:
    *result = {a32::ExitKind::Svc, flow.Pc, a32::FallbackReason::None, flow.Detail};
    return true;
  case Sm3dlWholeAotFlowKind::BlockLimit:
    *result = {a32::ExitKind::BlockLimit, flow.Pc, a32::FallbackReason::None,
               context.BlocksConsumed()};
    return true;
  case Sm3dlWholeAotFlowKind::MemoryFault:
    *result = {a32::ExitKind::MemoryFault, flow.Pc, a32::FallbackReason::None,
               flow.Detail};
    return true;
  case Sm3dlWholeAotFlowKind::Unsupported:
    ++stats->UnsupportedExits;
    *result = {a32::ExitKind::Unsupported, flow.Pc,
               a32::FallbackReason::Unsupported, flow.Detail};
    return true;
  }
  return false;
}

const Sm3dlWholeAotProgramV2 *TryAdaptRustAotPlugin(
    const Sm3dlRustAotPluginV1 *rust) noexcept {
  if (rust == nullptr ||
      rust->AbiVersion != kSm3dlRustAotPluginAbiV1 ||
      rust->StructSize < sizeof(Sm3dlRustAotPluginV1) ||
      rust->WholeAotAbiVersion != kSm3dlWholeAotPluginAbiV2 ||
      rust->MemoryWriteObservationVersion != NativeA32Memory::WriteObservationAbiVersion() ||
      rust->PluginBase == nullptr ||
      rust->EntryPoints == nullptr || rust->EntryPointCount == 0U ||
      rust->DispatchEntries == nullptr || rust->DispatchPageOffsets == nullptr ||
      rust->RunLoop == nullptr || rust->CallOne == nullptr ||
      rust->FastEntryCache == nullptr ||
      rust->DispatchPageShift >= 32U ||
      rust->DispatchLastPage < rust->DispatchBasePage) {
    return nullptr;
  }
  const size_t expectedPageOffsets =
      static_cast<size_t>(rust->DispatchLastPage - rust->DispatchBasePage) + 2U;
  if (rust->DispatchPageOffsetCount != expectedPageOffsets) {
    return nullptr;
  }
  if (rust->DispatchPageOffsets[0] != 0U ||
      rust->DispatchPageOffsets[expectedPageOffsets - 1U] != rust->EntryPointCount) {
    return nullptr;
  }
  for (size_t i = 1U; i < expectedPageOffsets; ++i) {
    if (rust->DispatchPageOffsets[i - 1U] > rust->DispatchPageOffsets[i]) {
      return nullptr;
    }
  }
  for (size_t i = 1U; i < rust->EntryPointCount; ++i) {
    if (rust->EntryPoints[i - 1U] >= rust->EntryPoints[i]) {
      return nullptr;
    }
  }
  if ((rust->Flags & kSm3dlRustAotFlagSampleProfile) != 0U) {
    if (rust->SamplePc == nullptr || rust->HelperCounts == nullptr ||
        rust->SampleFns == nullptr || rust->SampleFnCount == 0U ||
        rust->SampleFnNames == nullptr || rust->SampleFnNamesSize == 0U ||
        rust->SampleFnNames[rust->SampleFnNamesSize - 1U] != '\0') {
      return nullptr;
    }
  }
  gActiveRustAotPlugin = rust;
  static Sm3dlWholeAotProgramV2 adapted{};
  adapted.AbiVersion = kSm3dlWholeAotPluginAbiV2;
  adapted.StructSize = sizeof(Sm3dlWholeAotProgramV2);
  adapted.EntryPoints = rust->EntryPoints;
  adapted.EntryPointCount = rust->EntryPointCount;
  adapted.Execute = &ExecuteRustAotPlugin;
  adapted.ExecutionActive = &RustAotExecutionActive;
  adapted.ObservableExit = &RustAotObservableExit;
  adapted.MemoryWriteObservationVersion = rust->MemoryWriteObservationVersion;
  return &adapted;
}

const Sm3dlWholeAotProgramV2 *WholeAotProgram() noexcept {
  static const Sm3dlWholeAotProgramV2 *program = []() noexcept {
#if defined(_WIN32) || defined(__linux__) || \
    (defined(__SWITCH__) && defined(SM3DL_SWITCH_DYNAMIC_TITLE_PLUGIN))
    if (const Sm3dlRustAotPluginV1 *rust =
            QueryTitle<Sm3dlRustAotPluginV1>("sm3dl_title_rust_aot_query",
                                             kSm3dlRustAotPluginAbiV1);
        rust != nullptr) {
      if (const Sm3dlWholeAotProgramV2 *adapted = TryAdaptRustAotPlugin(rust);
          adapted != nullptr) {
        return adapted;
      }
      gSwitchPluginLoadError = "Rust title plugin failed ABI/table validation";
      return static_cast<const Sm3dlWholeAotProgramV2 *>(nullptr);
    }
#endif
    const Sm3dlWholeAotProgramV2 *candidate =
#if defined(_WIN32) || defined(__linux__) || \
    (defined(__SWITCH__) && defined(SM3DL_SWITCH_DYNAMIC_TITLE_PLUGIN))
        QueryTitle<Sm3dlWholeAotProgramV2>("sm3dl_title_whole_aot_query", kSm3dlWholeAotPluginAbiV2);
#else
        sm3dl_title_whole_aot_query(kSm3dlWholeAotPluginAbiV2);
#endif
    if (candidate == nullptr ||
        candidate->AbiVersion != kSm3dlWholeAotPluginAbiV2 ||
        candidate->StructSize < sizeof(Sm3dlWholeAotProgramV2) ||
        candidate->MemoryWriteObservationVersion != NativeA32Memory::WriteObservationAbiVersion() ||
        candidate->EntryPoints == nullptr || candidate->EntryPointCount == 0U ||
        candidate->Execute == nullptr || candidate->ExecutionActive == nullptr ||
        candidate->ObservableExit == nullptr) {
      return static_cast<const Sm3dlWholeAotProgramV2 *>(nullptr);
    }
    for (size_t index = 1U; index < candidate->EntryPointCount; ++index) {
      if (candidate->EntryPoints[index - 1U] >= candidate->EntryPoints[index]) {
        return static_cast<const Sm3dlWholeAotProgramV2 *>(nullptr);
      }
    }
    return candidate;
  }();
  return program;
}

const Sm3dlDirectAotProgramV1 *DirectAotProgram() noexcept {
  static const Sm3dlDirectAotProgramV1 *program = []() noexcept {
    const Sm3dlDirectAotProgramV1 *candidate =
#if defined(_WIN32) || defined(__linux__) || \
    (defined(__SWITCH__) && defined(SM3DL_SWITCH_DYNAMIC_TITLE_PLUGIN))
        QueryTitle<Sm3dlDirectAotProgramV1>("sm3dl_title_aot_query", kSm3dlDirectAotPluginAbiV1);
#else
        sm3dl_title_aot_query(kSm3dlDirectAotPluginAbiV1);
#endif
    if (candidate == nullptr ||
        candidate->AbiVersion != kSm3dlDirectAotPluginAbiV1 ||
        candidate->StructSize < sizeof(Sm3dlDirectAotProgramV1) ||
        candidate->DispatchPcs == nullptr ||
        candidate->DispatchFunctionIndices == nullptr ||
        candidate->DispatchCount == 0U || candidate->Functions == nullptr ||
        candidate->FunctionCount == 0U) {
      return static_cast<const Sm3dlDirectAotProgramV1 *>(nullptr);
    }
    for (size_t index = 0U; index < candidate->DispatchCount; ++index) {
      if (candidate->DispatchFunctionIndices[index] >=
              candidate->FunctionCount ||
          (index != 0U && candidate->DispatchPcs[index - 1U] >=
                              candidate->DispatchPcs[index])) {
        return static_cast<const Sm3dlDirectAotProgramV1 *>(nullptr);
      }
    }
    return candidate;
  }();
  return program;
}

const Sm3dlDirectAotFunctionV1 *
FindDirectAotFunction(const Sm3dlDirectAotProgramV1 &program,
                      uint32_t pc) noexcept {
  const uint32_t *begin = program.DispatchPcs;
  const uint32_t *end = begin + program.DispatchCount;
  const uint32_t *found = std::lower_bound(begin, end, pc);
  if (found == end || *found != pc) {
    return nullptr;
  }
  const size_t index = static_cast<size_t>(found - begin);
  return &program.Functions[program.DispatchFunctionIndices[index]];
}

void ExecuteDirectAotBlock(Sm3dlWholeAotFlow *output, Sm3dlWholeAotFrame *frame,
                           Sm3dlWholeAotContext *context, uint32_t pc,
                           const a32::PackedOp *operations,
                           uint32_t operationCount) {
  if (output == nullptr || frame == nullptr || context == nullptr ||
      operations == nullptr || operationCount == 0U) {
    if (output != nullptr) {
      *output = {Sm3dlWholeAotFlowKind::Unsupported, pc, 0U};
    }
    return;
  }
  if (!Sm3dlAotEnterBlock(*context, *frame, pc)) {
    *output = Sm3dlAotBlockLimit(*context, pc);
    return;
  }

  const a32::Block block{pc, operations, operationCount, false};
  const a32::ExecutionResult result =
      a32::ExecuteBlock(block, frame->Guest, context->Memory);
  switch (result.kind) {
  case a32::ExitKind::Fallthrough:
  case a32::ExitKind::Branch:
    *output = Sm3dlAotBranch(result.pc);
    return;
  case a32::ExitKind::Svc:
    *output = Sm3dlAotSvc(*context, result.pc, result.detail);
    return;
  case a32::ExitKind::MemoryFault:
    *output = Sm3dlAotMemoryFault(*context, result.pc, result.detail);
    return;
  case a32::ExitKind::BlockLimit:
    *output = Sm3dlAotBlockLimit(*context, result.pc);
    return;
  case a32::ExitKind::Wait:
  case a32::ExitKind::MissingBlock:
  case a32::ExitKind::Fallback:
  case a32::ExitKind::Unsupported:
    *output = {Sm3dlWholeAotFlowKind::Unsupported, result.pc, result.detail};
    return;
  }
  *output = {Sm3dlWholeAotFlowKind::Unsupported, pc, 0U};
}

bool DispatchDirectAot(const Sm3dlDirectAotProgramV1 &program, uint32_t pc,
                       Sm3dlWholeAotFrame &frame, Sm3dlWholeAotContext &context,
                       Sm3dlWholeAotFlow *output) {
  const Sm3dlDirectAotFunctionV1 *function = FindDirectAotFunction(program, pc);
  if (function == nullptr || *function == nullptr) {
    return false;
  }
  (*function)(output, &frame, &context, pc, ExecuteDirectAotBlock);
  return true;
}

} // namespace

void ConfigureTitlePlugin(const std::filesystem::path& path) {
#if defined(_WIN32) || defined(__linux__)
  if (PluginQueried) throw std::runtime_error("Title plugin was already queried");
  SelectedPlugin = std::filesystem::absolute(path).lexically_normal();
  if (!std::filesystem::is_regular_file(SelectedPlugin))
    throw std::runtime_error("Selected title plugin is missing: " + SelectedPlugin.string());
#elif defined(__SWITCH__) && defined(SM3DL_SWITCH_DYNAMIC_TITLE_PLUGIN)
  if (PluginQueried) throw std::runtime_error("Title plugin was already queried");
  SelectedPlugin = path;
  if (SelectedPlugin.empty())
    throw std::runtime_error("Selected title plugin path is empty");
#else
  throw std::runtime_error("Explicit title plugins are not supported on this platform yet");
#endif
}

const std::string& SwitchTitlePluginLoadError() noexcept {
  return gSwitchPluginLoadError;
}

const std::string& SwitchTitlePluginMapping() noexcept {
  return gSwitchPluginMapping;
}

size_t SwitchTitlePluginFunctionCount() noexcept {
  if (const auto* program = WholeAotProgram()) {
    return program->EntryPointCount;
  }
  return 0U;
}

void UnloadTitlePlugin() noexcept {
  RustSampler().StopAndJoin();
  gActiveRustAotPlugin = nullptr;
  const auto yaz0Stats = GetCtrYaz0RuntimeStats();
  if (yaz0Stats.DecompCalls != 0U || yaz0Stats.StreamCalls != 0U) {
    std::fprintf(stderr,
                 "SM3DL_NATIVE_YAZ0 stats decomp=%llu stream=%llu bytes=%llu patched=%llu\n",
                 static_cast<unsigned long long>(yaz0Stats.DecompCalls),
                 static_cast<unsigned long long>(yaz0Stats.StreamCalls),
                 static_cast<unsigned long long>(yaz0Stats.BytesDecompressed),
                 static_cast<unsigned long long>(CtrYaz0OutputsPatched()));
  }
  const auto libcStats = GetCtrFastLibcRuntimeStats();
  if (libcStats.CopyCalls != 0U || libcStats.FillCalls != 0U ||
      libcStats.StringCalls != 0U) {
    std::fprintf(stderr,
                 "SM3DL_NATIVE_LIBC stats copy=%llu(%lluB) fill=%llu(%lluB) str=%llu\n",
                 static_cast<unsigned long long>(libcStats.CopyCalls),
                 static_cast<unsigned long long>(libcStats.CopyBytes),
                 static_cast<unsigned long long>(libcStats.FillCalls),
                 static_cast<unsigned long long>(libcStats.FillBytes),
                 static_cast<unsigned long long>(libcStats.StringCalls));
  }
#if defined(__SWITCH__) && defined(SM3DL_SWITCH_DYNAMIC_TITLE_PLUGIN)
  if (gSwitchTitleModule != nullptr) {
    HangWatch::SetTitlePluginRange(0U, 0U, "unloaded");
    gSwitchTitleModule->Unload();
    delete gSwitchTitleModule;
    gSwitchTitleModule = nullptr;
    gSwitchPluginMapping.clear();
  }
#endif
}

bool Sm3dlWholeAotPluginV2Available() noexcept {
  return WholeAotProgram() != nullptr;
}

bool Sm3dlWholeAotPluginObservesMemoryWrites() noexcept {
  const auto* program = WholeAotProgram();
  if (program == nullptr) return DirectAotProgram() != nullptr;
  return program->StructSize >= sizeof(Sm3dlWholeAotProgramV2) &&
         program->MemoryWriteObservationVersion == NativeA32Memory::WriteObservationAbiVersion();
}

bool Sm3dlWholeAotPluginExecutionActive() noexcept {
  const Sm3dlWholeAotProgramV2 *program = WholeAotProgram();
  return program != nullptr && program->ExecutionActive();
}

[[noreturn]] void Sm3dlWholeAotPluginObservableExit(
    uint32_t pc, const a32::GuestState &state) {
  const Sm3dlWholeAotProgramV2 *program = WholeAotProgram();
  if (program != nullptr) {
    program->ObservableExit(pc, &state);
  }
  std::terminate();
}

std::span<const uint32_t> Sm3dlWholeAotEntryPoints() noexcept {
  if (const Sm3dlWholeAotProgramV2 *program = WholeAotProgram();
      program != nullptr) {
    return {program->EntryPoints, program->EntryPointCount};
  }
  const Sm3dlDirectAotProgramV1 *program = DirectAotProgram();
  return program == nullptr ? std::span<const uint32_t>{}
                            : std::span<const uint32_t>(program->DispatchPcs,
                                                        program->DispatchCount);
}

bool ExecuteSm3dlWholeAotFunction(
    uint32_t pc, a32::GuestState &state, NativeA32Memory &memory,
    a32::ExecutionResult *result, Sm3dlWholeAotStats *stats,
    Sm3dlWholeAotExternalCall externalCall, uint32_t blockBudget,
    uint32_t *blocksConsumed, a32::BlockEntryCallback blockEntry,
    void *blockEntryUser, const uint32_t *blockEntryPcs,
    size_t blockEntryPcCount, const Sm3dlAotBlockEntryFilter *blockEntryFilter,
    bool skipFirstBlockEntry, uint32_t stopPc) {
  if (const Sm3dlWholeAotProgramV2 *program = WholeAotProgram();
      program != nullptr) {
    return program->Execute(pc, state, memory, result, stats, externalCall,
                            blockBudget, blocksConsumed, blockEntry,
                            blockEntryUser, blockEntryPcs, blockEntryPcCount,
                            blockEntryFilter, skipFirstBlockEntry, stopPc);
  }
  const Sm3dlDirectAotProgramV1 *program = DirectAotProgram();
  if (program == nullptr || result == nullptr || stats == nullptr ||
      blockBudget == 0U) {
    return false;
  }
  if (blocksConsumed != nullptr) {
    *blocksConsumed = 0U;
  }

  Sm3dlWholeAotFrame frame(state);
  Sm3dlWholeAotContext context{memory,           memory,
                               *stats,           externalCall,
                               blockEntry,       blockEntryUser,
                               blockEntryPcs,    blockEntryPcCount,
                               blockEntryFilter, skipFirstBlockEntry,
                               blockBudget};
  Sm3dlWholeAotFlow flow{};
  a32::GuestState observableExitState{};
  bool restoreObservableExitState = false;
  try {
    Sm3dlWholeAotExecutionScope executionScope;
    if (!DispatchDirectAot(*program, pc, frame, context, &flow)) {
      return false;
    }
    while ((flow.Kind == Sm3dlWholeAotFlowKind::Returned ||
            flow.Kind == Sm3dlWholeAotFlowKind::Branch) &&
           flow.Pc != stopPc && context.BlocksRemaining != 0U) {
      if (!DispatchDirectAot(*program, flow.Pc, frame, context, &flow)) {
        break;
      }
      ++context.Stats.ResolvedIndirectCalls;
    }
  } catch (const Sm3dlWholeAotObservableExit &exit) {
    restoreObservableExitState =
        Sm3dlWholeAotTakeObservableExitSnapshot(exit.Pc, &observableExitState);
    flow = Sm3dlAotBranch(exit.Pc);
  }
  if (restoreObservableExitState) {
    state = observableExitState;
  }
  ++stats->Calls;
  state.r[15] = flow.Pc;
  if (blocksConsumed != nullptr) {
    *blocksConsumed =
        context.BlocksConsumed() != 0U ? context.BlocksConsumed() : 1U;
  }
  switch (flow.Kind) {
  case Sm3dlWholeAotFlowKind::Returned:
  case Sm3dlWholeAotFlowKind::Branch:
    *result = {a32::ExitKind::Branch, flow.Pc, a32::FallbackReason::None, 0U};
    return true;
  case Sm3dlWholeAotFlowKind::Svc:
    *result = {a32::ExitKind::Svc, flow.Pc, a32::FallbackReason::None,
               flow.Detail};
    return true;
  case Sm3dlWholeAotFlowKind::BlockLimit:
    *result = {a32::ExitKind::BlockLimit, flow.Pc, a32::FallbackReason::None,
               context.BlocksConsumed()};
    return true;
  case Sm3dlWholeAotFlowKind::MemoryFault:
    *result = {a32::ExitKind::MemoryFault, flow.Pc, a32::FallbackReason::None,
               flow.Detail};
    return true;
  case Sm3dlWholeAotFlowKind::Unsupported:
    ++stats->UnsupportedExits;
    *result = {a32::ExitKind::Unsupported, flow.Pc,
               a32::FallbackReason::Unsupported, flow.Detail};
    return true;
  }
  return false;
}

void SetRustAotThumbFastEntries(
    std::span<const RustAotThumbFastEntry> entries) noexcept {
  gRustAotThumbFastEntryCount.store(0U, std::memory_order_release);
  size_t count = 0U;
  for (const RustAotThumbFastEntry &entry : entries) {
    if (count >= kMaxRustAotThumbFastEntries) {
      break;
    }
    if ((entry.ThumbPc & 1U) == 0U || entry.Execute == nullptr) {
      continue;
    }
    gRustAotThumbFastEntries[count++] = entry;
  }
  gRustAotThumbFastEntryCount.store(count, std::memory_order_release);
  SetCtrFastNestedLoopRunner(count != 0U ? &RustAotRunNestedLoop : nullptr);
}

} // namespace Sm3dlNativeGame
