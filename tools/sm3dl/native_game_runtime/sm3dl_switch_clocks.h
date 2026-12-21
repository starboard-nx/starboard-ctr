#pragma once

// Current console clocks for logs/perf.txt (sm3dl_switch_clocks.cpp).
//
// Read-only: the MHz values come from the public sys-clk IPC ("sys:clk",
// GetCurrentContext), the handheld/dock mode and the performance mode come from the
// applet (values that libnx already stores, without IPC). The app never opens clkrst
// or pcv and never changes a clock (SwitchWakerHD issue #33: clkrst in the app
// hung the console on wake from sleep; the one that changes clocks is sys-clk).
//
// Outside the Switch everything here is empty.

#include <string>

namespace Sm3dlNativeGame {

#if defined(__SWITCH__)
// " clocks: cpu_mhz=1785 gpu_mhz=768 mem_mhz=1600 clk_src=sysclk_real
// op_mode=handheld perf_mode=normal sysclk_profile=handheld sysclk_enabled=1
// sysclk_api=4 clk_ipc_us=40 clk_busy=0" for the window's line. Returns the
// previous reading and requests the next one from a dedicated thread (the IPC never runs on the
// game thread; clk_busy=1 if the previous one has not come back yet); the session with
// sys-clk is opened the first time and kept. A field that could not be read
// is -1 (clk_src=none when sys-clk is not running).
std::string SwitchClockPerfSummary();
// Spawns the background sys-clk reader thread and kicks off its first async
// reading during startup setup so the first perf.txt window on live frames
// never hits an 8 ms thread-creation spike.
void WarmSwitchClockReader();
// Stops and joins the background sys-clk reader thread and closes its IPC
// session before returning to nx-hbloader. Safe to call even if never started.
void ShutdownSwitchClockReader() noexcept;
#else
inline std::string SwitchClockPerfSummary() { return {}; }
inline void WarmSwitchClockReader() {}
inline void ShutdownSwitchClockReader() noexcept {}
#endif

} // namespace Sm3dlNativeGame
