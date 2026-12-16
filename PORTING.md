# Porting a 3DS Game with Starboard

Bring a new Nintendo 3DS title to native Nintendo Switch in **4 steps** with zero duplicated compiler or runtime code.

---

## Architecture

| Layer | Repository | Responsibility |
| --- | --- | --- |
| **Game Repo** | `starboard-nx/<game>-switch` | `kit/starboard-game.json`, `src/<game>_title_hooks.h`, 25-line `CMakeLists.txt`, icon |
| **3DS Runtime** | [`starboard-nx/starboard-ctr`](https://github.com/starboard-nx/starboard-ctr) | CTR HLE (`APT`, `FS`, `GSP`, `DSP`, `HID`, `CFG`, `NDM`, `Y2R`), PICA200 to [`deko3d`](https://github.com/devkitPro/deko3d), [`uam`](https://github.com/devkitPro/uam) host/console shader compiler, 2D UI upscaling, `FastLoad` startup, plugin loader, OTA updater |
| **AOT Compiler** | [`starboard-nx/starboard-recomp`](https://github.com/starboard-nx/starboard-recomp) | `std`-only Rust ARM32 to AArch64 static compiler, `ET_DYN` `.so` linker, zero-dep `<game>-switch-setup` CLI with multi-core shader pack orchestration |

---

## Step 1: Scaffold the Game Repository

```bash
mkdir <slug>-switch && cd <slug>-switch && git init
git submodule add https://github.com/starboard-nx/starboard-ctr.git deps/starboard-ctr
git submodule add https://github.com/starboard-nx/starboard-recomp.git deps/starboard-recomp
```

Required files:

```text
<slug>-switch/
├── CMakeLists.txt             # Pins title identity + add_subdirectory(deps/starboard-ctr)
├── kit/
│   ├── starboard-game.json    # Supported dump SHA-256s, SD paths, default config
│   ├── build.sh               # Thin wrapper calling deps/starboard-ctr/kit/build.sh
│   └── send.sh                # Thin wrapper calling deps/starboard-ctr/kit/send.sh
├── src/<slug>_title_hooks.h   # StarboardCtr::TitleHooks + CtrTitleProfile overrides
└── res/switch/icon.jpg        # 256×256 JPEG icon (no game assets)
```

---

## Step 2: Configure `kit/starboard-game.json`

```json
{
  "schema_version": 1,
  "slug": "mygame",
  "display_name": "My 3DS Game",
  "sd_dir": "switch/mygame",
  "nro_name": "mygame.nro",
  "plugin_name": "mygame_title_aot.so",
  "process_manifest_name": "mygame_native_process_manifest.json",
  "updater_manifest_url": "https://github.com/starboard-nx/mygame-switch/releases/latest/download/mygame-switch-release.json",
  "supported_versions": [
    {
      "name": "Region / Version",
      "code_sha256": "<sha256 of exefs code.bin>",
      "exheader_sha256": "<sha256 of exheader.bin>"
    }
  ],
  "external_access": [],
  "excluded_literal_ranges": [],
  "default_config": {
    "deko3d_swapchain_images": "4\n",
    "fps60": "1\n",
    "gpu_raw_copies": "1\n",
    "gx_worker": "1\n",
    "renderer": "deko3d\n",
    "resolution_scale": "3\n",
    "resolution_scale_docked": "4.5\n",
    "shader_fast": "1\n"
  }
}
```

---

## Step 3: Wire `TitleHooks` & `CMakeLists.txt`

Start Day 1 with `SingleScreen = false` (`BottomScreenPictureInPicture = true`) and `EnableRightEyeSkip = false` so the title boots immediately with the full lower screen visible. Set every `Identity` field: any field left out keeps the default value.

```cpp
// src/mygame_title_hooks.h
#pragma once
#include "ctr_title_profile.h"
#include "starboard_title_hooks.h"

namespace StarboardTitle {
inline Sm3dlNativeGame::CtrTitleProfile SelectProfile(std::optional<uint64_t> titleId) {
    auto p = Sm3dlNativeGame::GenericTitleProfile(titleId);
    p.Name = "mygame";
    p.SingleScreen = false;                 // Start in PiP; add HUD rules once playable
    p.BottomScreenPictureInPicture = true;
    p.ReserveItemShortcut = {};
    p.MapCharacterShortcut = {};
    p.MapWorldTabShortcut = false;
    p.RightStickTurnsCamera = false;
    p.CrouchJumpBuffer = false;
    return p;
}

inline void RegisterTitleHooks() noexcept {
    StarboardCtr::TitleHooks h{};
    h.Identity.Slug = "mygame";
    h.Identity.DisplayName = "My 3DS Game";
    h.Identity.AppId = "mygame_native_game";
    h.Identity.ConfigFilename = "mygame_native_game.json";
    h.Identity.ControlsConfigFilename = "mygame_controls.json";
    h.Identity.UiProfile = "mygame";
    h.Identity.SwitchRootDir = "sdmc:/switch/mygame";
    h.Identity.NroFilename = "mygame.nro";      // the updater only installs a release NRO of this name
    h.Identity.PluginFilename = "mygame_title_aot.so";
    h.Identity.WindowsPluginFilename = "mygame_title_aot.dll";
    h.Identity.ProcessManifestFilename = "mygame_native_process_manifest.json";
    h.Identity.DefaultUpdaterManifestUrl =
        "https://github.com/starboard-nx/mygame-switch/releases/latest/download/mygame-switch-release.json";
    h.Identity.PcSetupToolName = "mygame-switch-setup";
    // Settings menu fonts from the game's RomFS; empty = the built-in font.
    h.Identity.GameFontArchive = "";
    h.Identity.TitleFontName = "";
    h.Identity.TextFontName = "";
    h.Identity.SmallFontName = "";
    h.SelectProfile = &SelectProfile;
    h.InstallGraphicsDefaults = +[] {};       // without it the default title grass rules are installed
    h.EnableRightEyeSkip = false;
    h.UseNw4cViewMatrixUniforms = false;      // true only once the camera rows (c86-c92) are confirmed
    StarboardCtr::SetTitleHooks(h);
}
} // namespace StarboardTitle
```

In `CMakeLists.txt`, pin the title before `add_subdirectory`: the runtime compiles the SD root, the Homebrew Menu name, and the update URL from these (without them the log reports `STARBOARD_TITLE_IDENTITY mismatch`):

```cmake
set(STARBOARD_TITLE_NAME "My 3DS Game" CACHE STRING "" FORCE)
set(STARBOARD_TITLE_SLUG "mygame" CACHE STRING "" FORCE)
set(STARBOARD_SWITCH_ROOT_DIR "sdmc:/switch/mygame" CACHE STRING "" FORCE)
set(STARBOARD_SWITCH_NRO_ICON "${CMAKE_CURRENT_SOURCE_DIR}/res/switch/icon.jpg" CACHE FILEPATH "" FORCE)
set(STARBOARD_SWITCH_UPDATE_MANIFEST_URL
    "https://github.com/starboard-nx/mygame-switch/releases/latest/download/mygame-switch-release.json"
    CACHE STRING "" FORCE)

add_subdirectory(deps/starboard-ctr "${CMAKE_BINARY_DIR}/starboard-ctr")
starboard_ctr_add_title_sources(
    INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    HOOKS_HEADER "mygame_title_hooks.h"
    HOOKS_REGISTER "StarboardTitle::RegisterTitleHooks"
)
```

---

## Step 4: Build & Bring-Up Checklist

```bash
# 1. Build dump-free Switch runtime NRO (once per runtime change)
cmake -S . -B build-switch -G Ninja -DCMAKE_TOOLCHAIN_FILE=$DEVKITPRO/cmake/Switch.cmake ...
ninja -C build-switch sm3dl_native_game_nro

# 2. Build standalone end-user setup CLI
STARBOARD_GAME_CONFIG=$PWD/kit/starboard-game.json \
  cargo build --release --manifest-path deps/starboard-recomp/Cargo.toml --bin sm3dl-switch-setup

# 3. Optional: build companion host shader precompiler (tools/starboard-shader-pack)
#    Placed beside the setup CLI, it precompiles Switch shaders across all host cores in seconds.
bash deps/starboard-ctr/tools/sm3dl/uam/fetch-uam.sh /tmp/uam-src
bash deps/starboard-ctr/tools/sm3dl/uam/build-uam-host.sh /tmp/uam-src /tmp/uam-build /tmp/uam-out
cmake -S deps/starboard-ctr/tools/sm3dl/shader_pack_cli -B /tmp/shader-pack -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSM3DL_HOST_UAM_DIR=/tmp/uam-out
cmake --build /tmp/shader-pack

# 4. Generate SD card tree from a decrypted user dump
./deps/starboard-recomp/target/release/sm3dl-switch-setup /path/to/game.cci --nro ./mygame.nro --out ./sd
```

| Bring-Up Milestone | What to Check |
| --- | --- |
| **1. Static Discovery** | Run `starboard-ctr-discover` on `code.bin` + `exheader.bin`; verify ARM32 vs Thumb entry coverage |
| **2. First Boot** | Check `stderr.log` for `[ctr-host] srv:GetServiceHandle(...)` stub logs (`StubUnknownServices = true`) |
| **3. Graphics & Audio** | Verify PICA draws in `deko3d.txt`, `0` shader failures, `48 kHz` DSP output |
| **4. 60 fps & HUD** | Tune single-screen layout (`ctr_single_screen_layout.cpp`), controller shortcuts, and camera/interpolation hooks |
| **5. Profile & Optimise** | Run `--aot-sample-profile` to identify top ARM32 functions; upstream generic wins into `starboard-recomp` |

---

## Platform Readiness Notes

| Area | Status | Notes |
| --- | --- | --- |
| **ARM32 + VFPv2 AOT** | Ready | Full whole-function translator, `ABI 2/3` plugin loader, `0` residual A32 on shipped titles |
| **Thumb (ARMv6K Thumb-1)** | Ready (interpreted) | The translator decodes ARM32 only; Thumb code runs in the runtime's Thumb interpreter (`ctr_thumb_interpreter.cpp`): an odd guest PC enters it, and it returns to translated code at the next switch to ARM state (or for an SVC, a fault, or the end of its instruction budget). Discovery follows Thumb `BL`/`BLX` pairs and Thumb literal-pool pointers to find ARM functions called only from Thumb code. `starboard-ctr-discover` prints a `Thumb interworking:` summary |
| **PC Shader Precompilation** | Ready | `tools/sm3dl/shader_pack_cli` builds a self-contained `starboard-shader-pack` binary for Windows, macOS, and Linux sharing the exact UAM identity as the Switch NRO, cutting first-launch shader compilation from minutes on console to a few seconds on PC |
| **CTR Services** | Core ready | `APT:U/A/S`, `fs:USER`, `gsp::Gpu`, `dsp::DSP`, `cfg:u`, `hid:USER`, `ndm:u`, `y2r:u`, `ir:rst` implemented; unknown services (`cecd:u`, `ptm:u`, `boss:U`, `frd:u`, `ac:u`) auto-stub with full IPC logging |
| **Library Applets** | Core ready | The Mii selector (`0x402`/`0x202`) and software keyboard (`0x401`/`0x201`) run in HLE and close cleanly, matching [Azahar](https://github.com/azahar-emu/azahar)'s default frontend (`cfg:u` username block). Other applets return `NotSupported` |
| **60 fps Native Games** | Ready | Titles running natively at 60 Hz can disable frame interpolation (`config/fps60` = `0`) and run 1:1 native 60 fps |
