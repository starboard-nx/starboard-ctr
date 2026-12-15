<p align="center">
  <img src="docs/img/banner.svg" alt="starboard-ctr" width="100%" />
</p>

# starboard-ctr

Shared Nintendo 3DS runtime for native Nintendo Switch ports in [Starboard](https://github.com/starboard-nx).

`starboard-ctr` provides the OS, graphics, audio, and Switch platform layers used by statically recompiled 3DS titles built with [starboard-recomp](https://github.com/starboard-nx/starboard-recomp).

## Components

| Component | Description |
| --- | --- |
| **CPU &amp; Memory** | Guest memory mapping, floating-point helpers, and native code bridge |
| **3DS Services** | Kernel, threads, filesystem, savedata, HID/motion, GSP, and Y2R |
| **Graphics** | PICA200 renderer for [`deko3d`](https://github.com/devkitPro/deko3d), host shader precompiler, 2D UI upscaling, 60 fps interpolation, and single-screen layout |
| **Audio** | 48 kHz DSP audio mixing and Switch output |
| **Switch Frontend** | Title module loader, official `FastLoad` startup, in-game settings menu, and self-updater |

## Using in a Port

Add `starboard-ctr` as a submodule and provide:

1. `kit/starboard-game.json`: title metadata, supported dump hashes, and default settings.
2. `StarboardCtr::TitleHooks`: title profile, controller bindings, and HUD layout ([`starboard_title_hooks.h`](tools/sm3dl/native_game_runtime/starboard_title_hooks.h)).

See [`PORTING.md`](PORTING.md) for a walkthrough of bringing up a new 3DS title.

<p align="center">
  <img src="https://raw.githubusercontent.com/starboard-nx/.github/main/assets/starboard-nx-divider.svg" alt="" width="100%" />
</p>

> [!IMPORTANT]
> Contains no game files, assets, firmware, or encryption keys.

Licensed under [GPL-3.0-or-later](LICENSE). Built on [TriAevum](https://github.com/coccofresco/TriAevum) with components from [Azahar](https://github.com/azahar-emu/azahar), [nihstro](https://github.com/neobrain/nihstro), [libultraship](https://github.com/Kenix3/libultraship), [devkitPro](https://github.com/devkitPro), and [switchbrew](https://github.com/switchbrew) (see [LICENSES/README.md](LICENSES/README.md)).

> [!NOTE]
> Developed with assistance from Claude and Gemini.

<p align="center">
  <img src="https://raw.githubusercontent.com/starboard-nx/.github/main/assets/starboard-nx-footer.svg" alt="" width="100%" />
</p>
