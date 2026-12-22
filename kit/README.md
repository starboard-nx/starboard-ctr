# Setting up and building the Switch port from your own game

This folder turns your own decrypted copy of the game into a folder for your Switch's SD card.
Nothing from the game is included in this repository, and nothing is uploaded anywhere.

There are two ways to prepare your SD card folder:

1. **Quick setup (`sm3dl-switch-setup`):** uses the standalone setup binary and dump-free Switch runtime (`sm3dl.nro`, zero game code or assets) to compile your game's native AArch64 plugin (`sm3dl_title_aot.so`) locally without Docker, Podman, Python, or any toolchain download.
2. **Full container build kit (`kit/build.sh` / `kit\build.cmd`):** runs locally inside a container
   with devkitPro's official Switch toolchain to build from source (static `.nro` or split plugin).

## Quick setup (`sm3dl-switch-setup`)

With a release bundle containing `sm3dl-switch-setup` and the dump-free `sm3dl.nro` (or after
running `bash kit/build-rust-aot.sh --strip` locally):

```bash
sm3dl-switch-setup "/path/to/your game.3ds"    # or .cci, .cia, .cxi, or extracted folder
```

It checks your dump locally, translates the game's executable directly to a native AArch64 Switch
title plugin (`sm3dl_title_aot.so`), extracts `romfs.bin` and the Homebrew Menu icon, and writes
`sd/switch/sm3dl/` (pass `--out DIR` for a custom folder). Copy `sd/switch` to the root of your
Switch SD card (merging into `/switch/sm3dl/`) and launch from the Homebrew Menu using title
override (hold **R** while starting a game).

## What you need (container build kit)

- A Nintendo Switch that runs homebrew ([Atmosphère](https://github.com/Atmosphere-NX/Atmosphere) and the [Homebrew Menu](https://github.com/switchbrew/nx-hbmenu)).
- Your own copy of the game, dumped from your own cartridge or console as a **decrypted** file:
  `.3ds`/`.cci` (for example [GodMode9](https://github.com/d0k3/GodMode9) on a 3DS: "Dump Cart (decrypted)"), `.cia` (a decrypted
  CIA) or `.cxi`; or a folder with `code.bin`, `exheader.bin`, `romfs.bin` and `exefs/`.
  Encrypted dumps are refused; this kit has no keys and no decryption. Supported versions: see
  `supported.json`.
- A computer with Linux, macOS, or Windows, about 15 GB of free disk space, and 8 GB of memory:
  - **Linux / macOS:** [Podman](https://podman.io) or [Docker](https://www.docker.com), and [Rust](https://rustup.rs) (`cargo`): the
    kit builds the port's translator from [`starboard-recomp`](https://github.com/starboard-nx/starboard-recomp) once, in under a minute.
  - **Windows:** **Docker Desktop** (with the default WSL2 backend) from PowerShell/Command Prompt,
    or `kit/build.sh` inside a WSL2 Linux shell with Docker/Podman. With **Rust** installed,
    `kit\build.cmd` also builds the translator once and translates the game code on Windows; without
    it, the build uses the translator in the downloaded prebuilt runtime, which only matches
    unchanged runtime sources.
  - On macOS (and with Docker Desktop on Windows) the build runs in Podman's or Docker's virtual
    machine: give it at least 8 GB of memory and all CPU cores in its settings (Podman:
    `podman machine set --memory 8192 --cpus N`). The kit uses one parallel job per 1.5 GB of
    that memory.

## Build

### Linux and macOS (or Windows inside WSL2)

```bash
kit/build.sh "/path/to/your game.3ds"      # or .cci, .cia, .cxi, or a folder
```

(Running `kit/build.sh` with no argument in a terminal lets you drag and drop your dump straight into
the terminal window.)

### Windows (Docker Desktop)

**Double-click `kit\build.cmd`** in File Explorer to pick your dump (or **drag and drop** your
`.3ds`, `.cci`, `.cia`, `.cxi`, or extracted folder straight onto `kit\build.cmd`), or run it from
Command Prompt or PowerShell:

```bat
kit\build.cmd "C:\path\to\your game.3ds"
```

(`kit\build.cmd` launches `kit\build.ps1` with `-ExecutionPolicy Bypass`, so it works out of the
box on stock Windows even from a downloaded ZIP, and keeps the window open when started from File
Explorer; you can also invoke `.\kit\build.ps1` directly.)

You can pass a custom output folder as a second argument (`kit\build.cmd "C:\game.3ds" "C:\out"`).
To limit parallel compiler jobs, set `JOBS` before running (`JOBS=8 kit/build.sh ...` on Linux/macOS,
or `$env:JOBS = "8"; kit\build.cmd ...` in PowerShell).

## How long it takes

- **The first time only:** [devkitPro](https://github.com/devkitPro)'s toolchain and the build container are downloaded and
  prepared (about 1 GB; a few minutes on a fast connection).
- **The build:** reads the dump, then translates the game's functions directly to AArch64 object
  files (`sm3dl-aot-gen`, built from `starboard-recomp` on the first run or taken from a prebuilt
  runtime archive) and links them with the Switch runtime. Without a prebuilt runtime archive
  (`NO_PREBUILT=1`), the container also compiles the runtime and UAM shader compiler from source.
- **Slower option (same game, compiled through GCC):** `WHOLE_AOT_ASM_MODE=none` compiles all of it as C++
  (about 3,300 CPU-seconds: 12 minutes with 5 jobs, roughly 15 with 4, 8 with 8, 5 with 16; with
  `WHOLE_AOT_COLD_OPT_LEVEL=none` about 6,200 CPU-seconds, 20 minutes with 5 jobs). This option
  downloads the profile archive. The kit runs one job per CPU thread but at most one per 1.5 GB of
  memory, so a machine with 8 GB of memory runs about 4 to 5 jobs whatever its number of threads.
- **Updates:** the kit keeps its work folder (`out/.work`); a newer version of this repository
  recompiles only what changed, often a few minutes.

## What the kit does

The kit first checks that your dump is decrypted and supported before downloading anything, then on
the first run builds the local container image (downloading devkitPro's Switch toolchain and pinned
open-source dependency sources, about 1 GB total), and:

1. reads your dump and checks its version;
2. finds the game's functions in its executable;
3. translates them in parallel directly to AArch64 object files using the port's Rust
   translator (`sm3dl-aot-gen`, the default, no profile download), or with
   `WHOLE_AOT_ASM_MODE=none` to portable C++ via `sm3dl-aot-gen --emit-cpp`;
4. fetches and verifies the prebuilt Switch runtime archive (`kit/prebuilt.json`, built without any
   game files), or builds the runtime and shader compiler (UAM) from the baked dependency sources
   automatically if `NO_PREBUILT=1` is set or no matching release archive is available;
5. configures and
6. links the translated game code and runtime into `sm3dl.nro`;
7. creates the SD card folder in `out/sd/switch/sm3dl/`.

Copy the folder `out/sd/switch/sm3dl` into the `switch` folder of your SD card (or copy
`out/sd/switch` to the card's root and merge it with the `switch` folder already there; do not
replace that folder) and start the game from the Homebrew Menu (see "Playing").

## Build options

- `JOBS=N`: number of parallel translation and compilation jobs (defaults to your CPU threads,
  capped at one per 1.5 GB of available memory).
- `NO_PREBUILT=1`: skip the prebuilt Switch runtime archive and compile the entire runtime and
  UAM from source inside the container (works offline once the container image is built).
- `KIT_ALLOW_NO_PROFILE=1`: with `WHOLE_AOT_ASM_MODE=none`, continue compiling C++ shards without a
  matching PGO profile.
- `WHOLE_AOT_COLD_OPT_LEVEL=Og|O1|Os|O0|none`: with `WHOLE_AOT_ASM_MODE=none`, optimisation level
  used for cold shards (defaults to `Og`; set `none` to compile all shards at `-O3`).
- `WHOLE_AOT_ASM_MODE=all|none`: how the game code is built. `all` (the default) compiles every game
  function straight to AArch64 ELF64 `.o` object files with `sm3dl-aot-gen`. `none` emits portable
  C++ via `sm3dl-aot-gen --emit-cpp` (kept for comparison).
- `KIT_NATIVE_ARM64=0`: on an ARM computer (Apple Silicon, ARM Linux) the kit's container uses
  devkitPro's ARM64 image natively by default; set `0` to run the x86-64 image under emulation
  instead. `logs/build-info.txt` records which container was used.
- `SEND_TO=<SWITCH_IP>`: after a successful build, send `sm3dl.nro` directly to the Homebrew
  Menu's network loader over Wi-Fi (`SEND_TO=auto` on Linux uses UDP discovery; see below).

## Updating over Wi-Fi

After you have copied `out/sd/switch` to your SD card once (so `sdmc:/switch/sm3dl/` and your game
files already exist on the card), later updates only need the new `sm3dl.nro`. You can either use
the in-game updater (**hold L3 + R3 → Update game**) or send `sm3dl.nro` over Wi-Fi with
devkitPro's `nxlink` inside the kit container:

1. On the Switch, open the Homebrew Menu (title override) and press **Y** to start NetLoader.
2. On your computer, run:

   ```bash
   kit/send.sh out 192.168.1.50              # Linux / macOS (omit the IP on Linux for UDP discovery)
   ```

   Or build and send in one step:

   ```bash
   SEND_TO=192.168.1.50 kit/build.sh "/path/to/your game.3ds"
   ```

   On Windows PowerShell:

   ```powershell
   $env:SEND_TO = "192.168.1.50"; kit\build.cmd "C:\path\to\your game.3ds"
   ```

Notes (`nx-hbmenu` NetLoader):

- `nx-hbmenu` writes relative to `sdmc:/switch/` (`sm3dl/sm3dl.nro` by default) and does **not**
  create folders, so the first installation still goes on the SD card.
- `nx-hbmenu` overwrites the target file in place and **deletes it if Wi-Fi drops mid-transfer**
  (your saves, settings, and compiled shaders stay intact, and you can send again or copy
  `sm3dl.nro` via SD card). To keep your working copy untouched while updating, send under a second
  name first: `kit/send.sh --path sm3dl/sm3dl-new.nro out 192.168.1.50`.
- On macOS and Windows, Docker Desktop runs inside a VM where UDP broadcast discovery usually cannot
  reach your LAN, so pass the Switch's IPv4 address shown on the NetLoader screen.

## Playing

- Start the Homebrew Menu from a game's title override (hold R while starting any game): the
  port needs full memory, which the album's applet mode does not provide.
- After you choose the port, the screen stays black briefly while the Homebrew Menu reads
  `sm3dl.nro` from the SD card; the loading screen appears as soon as it starts and shows each step.
- The first time each shader is needed the console compiles it and keeps it on the card
  (`switch/sm3dl/shadercache/compiled/`); while it compiles (a fraction of a second) that object
  is not drawn yet, or, for some shaders, the picture holds until it is ready. The first minutes of
  a new area can show this; later runs read the shaders back from the card and it does not happen
  again.
- Saves are kept in `sdmc:/switch/sm3dl/savedata/`. To update the port, build again with a newer
  version of this repository and copy `out/sd/switch` over the old folder: your saves, settings,
  and compiled shaders stay intact.

## Settings

Hold both sticks (L3 + R3) for half a second in the game. The rows:

- **Show pictures per second**: a counter in the corner.
- **60 pictures per second**: the game runs its logic 30 times a second; with this on (the
  default) the port draws a blended picture between two steps.
- **Lower resolution when slow**: drops the resolution a little while a scene is too heavy.
- **Keep 60 when the GPU is busy** (docked): draws a blended picture at a lower resolution instead
  of skipping it when the GPU is short of time.
- **Shorter input delay**: how soon the picture follows the controller (half is the default).
- **Sound delay**: shorter values bring the sound closer to the picture, with a risk of crackle.
- **Update game** (split-plugin builds): opt-in one-tap updater. The port makes **zero**
  network connections at boot or during play; only when you select this row does it contact GitHub
  Releases over HTTPS (allowlisted hosts only), check ABI compatibility with your on-card
  `sm3dl_title_aot.so`, download and SHA-256-verify the new dump-free `sm3dl.nro` on SD storage,
  swap it atomically, and relaunch automatically via the Homebrew Menu. Saves, settings, shaders,
  and your locally compiled title plugin are never touched.

Rows marked as acting at the next start take effect when the game is started again.

## Troubleshooting

What the kit prints, and what to do:

- **"the kit needs podman or docker"**: install one of them (Docker Desktop on Windows and macOS).
- **"... is installed, but its daemon/machine is not running"**: start Docker Desktop, or run
  `podman machine start` on macOS and Windows.
- **"only N GB free where the output goes"**: free some space, or give a second argument with a
  folder on another disk: `kit/build.sh "your game.3ds" /path/with/space`.
- **"this .cia is encrypted"** or another "encrypted" message: the kit needs a decrypted dump;
  dump the cartridge again with the decrypted option (see "What you need").
- **"... is a compressed archive; extract it first"**: unpack the `.zip`/`.7z` and give the kit
  the `.3ds`, `.cci`, `.cia` or `.cxi` inside.
- **"this copy of the game is ..., which is not supported yet"**: only the release named in
  `supported.json` works for now.
- **"Could not download PGO profile archive"** (only with `WHOLE_AOT_ASM_MODE=none`): check
  the internet connection and run the same command again; the kit keeps what it already did.
- **"profile: made with GCC ..., but this toolchain has GCC ..."**: devkitPro updated its
  compiler after this version of the repository; get the newest version of the repository. With
  `KIT_ALLOW_NO_PROFILE=1` the build works, but the game code runs about half as fast.
- **The build stops with "Killed" or "out of memory"**: run it again with fewer jobs, for example
  `JOBS=2 kit/build.sh "your game.3ds"` (in PowerShell: `$env:JOBS = "2"; kit\build.cmd "your
  game.3ds"`). On macOS and Windows, also give the Docker or podman virtual machine more memory
  (8 GB or more).
- **On the Switch, the port closes or stops during its start**: start the Homebrew Menu through a
  game's title override (hold R while starting a game), not from the album, which gives programs
  less memory than the port needs.
- **On the Switch, the picture stays black or broken from the start on**: try the slower OpenGL
  renderer: write `opengl` into `sdmc:/switch/sm3dl/config/renderer` (deko3d is the default, also
  when that file is missing), and say in your report that OpenGL works.

## Known issues

- **The first minutes of each new area:** objects can appear a moment late, and the picture can
  hold briefly, while the console compiles shaders for the first time; this happens once per
  shader (see "Playing").
- **Full memory is needed:** start the Homebrew Menu from a game's title override, not from the
  album.
- **One picture of a dark streak** (Mario's shadow running down a wall at some edges) is the
  game's own and shows on the 3DS too.
- **Comparing direct AArch64 vs C++ translation:** if you hit a crash or gameplay bug and want to
  isolate codegen, you can build with `WHOLE_AOT_ASM_MODE=none KIT_ALLOW_NO_PROFILE=1` and include
  `logs/build-info.txt` in your issue report.

## Reporting problems

Open an issue with the bug report template: the version from the Homebrew Menu, docked or
handheld, and the files in `sdmc:/switch/sm3dl/logs/` with `sdmc:/switch/sm3dl/boot-status.txt`.
Never attach game files or anything made from your dump.

If the program stopped or crashed: the port writes `logs/hang.txt`, and Atmosphère may write a file to
`sdmc:/atmosphere/crash_reports/`. Their code addresses only mean something with the build's
`out/.work/build/sm3dl_native_game.elf`, which holds code made from your dump, so do not attach it; name
the addresses on your computer instead and attach the result (names and addresses only):

```bash
starboard-kit-tools hang-symbols /path/to/card/switch/sm3dl/logs/hang.txt out/.work/build/sm3dl_native_game.elf > hang-named.txt
```

The ELF must come from the same build as the `sm3dl.nro` that ran, so keep the `out` folder of the
build you play. A crash report is read the same way (add `--module NAME` if its program module is not
named with `sm3dl`).
