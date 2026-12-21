# starboard-ctr Architecture

Shared Nintendo 3DS runtime for native Nintendo Switch ports in Starboard. Per-game repositories add `starboard-ctr` as a submodule, register a `StarboardCtr::TitleHooks` struct, and keep all title-specific signatures, offsets, HUD rules, menus, and assets in their own repo.

## Directory Map

| Path | Responsibility |
| --- | --- |
| `CMake/starboard_ctr_runtime.cmake` | Root CMake wiring, Switch `-ffile-prefix-map` ccache normalisation, and opt-in `STARBOARD_ENABLE_PCH` |
| `CMake/sm3dl/` | Modular target definitions (`native_runtime.cmake`, `pica.cmake`, `ui_input.cmake`, `host_services.cmake`, `game.cmake`, `tests.cmake`) |
| `tools/sm3dl/native_game_runtime/` | Core 3DS HLE services, Switch window/frame loop, PICA submission/composition, single-screen & widescreen filters, settings menu, Mii bridge, HD rumble, updater, shader precompiler |
| `tools/sm3dl/native_pica_frontend/` | PICA200 register decoder, shader decompiler/generator, CPU vertex program evaluator, transfer & shader cache helpers |
| `tools/sm3dl/native_a32_runtime/` | ARM32 execution state, VFP helpers, direct/indirect AOT dispatch glue |
| `runtime/three_ds_recomp/` | `deko3d` and OpenGL PICA backends (`src/fast/backends/`), texture pack loader (`azahar_texture_pack.cpp`), SDL2 window/input/audio integration |
| `tools/sm3dl/shader_pack_cli/` | Host CLI used by release CI and setup tools to precompile Switch `DKP1` shader packs |
| `tools/dev/` | Fast developer workflow scripts (`starboard-dev.sh`, `run-ryujinx.sh`, `inspect_3ds_layouts.py`, `annotate_ui_draws.py`) |
| `kit/` | Dump-free build kit container, dump verifier, runtime fingerprint, and `test_kit.py` boundary/privacy guards |

## Key Runtime Files and Header Boundaries

- `starboard_title_identity.h`: Lightweight title identity (`Slug`, `DisplayName`, Switch SD paths, updater URL, font names). Include this instead of `starboard_title_hooks.h` in runtime TUs that only read paths or identity.
- `starboard_title_hooks.h`: Full per-title hook registration (`CtrTitleProfile`, settings/cheat providers, DSP haptics, native overlay, colour transforms). Forward-declares `CtrTitleProfile`.
- `starboard_title_overlay.h`: Native single-screen canvas API, RomFS layout image loader (`ReadTitleLayoutImage`), and `TrimRgba8AlphaBounds`.
- `ctr_msbt.h`: Universal Nintendo `MsgStdBn` (MSBT) and SARC binary parser.
- `ctr_widescreen_measure.h` / `ctr_widescreen_filter.h` / `ctr_widescreen_filter.cpp`: CPU vertex bounds measurement and 16:9 widescreen / HUD relocation filter (`ctr_widescreen_filter.cpp` is out-of-line so filter edits recompile 1 TU).
- `ctr_single_screen.h` / `ctr_single_screen.cpp`: Dual-to-single-screen lower-pass composer with `--dump-ui-draws` support.
- `ctr_ui_draw_dumper.h` / `ctr_hud_tune.h`: Zero-overhead-when-off one-shot 2D UI draw JSONL dumper (`config/dump_ui_draws`) and live-reloadable HUD tuning INI (`config/hud_tune.ini`).
- `starboard_hitch_counters.h` / `sm3dl_hitch_recorder.h`: Configurable hitch threshold (`config/hitch_threshold_ms`), per-phase hitch breakdown (`gx_ms`, `cap_ms`, `ui_ms`, `acq_ms`, `gpu_ms`, `wait_ms`), and micro-hitch buckets in `perf.txt`.

## PICA Frame Pipeline

```
Guest ARM32 AOT (code.bin)
  -> GSP GX command queue -> PicaFrontend
  -> CtrSingleScreenComposer / CtrWidescreenFilter (2D HUD rules, 16:9, UI draw dump)
  -> Sm3dlPicaSubmissionQueue -> Sm3dlPicaVisualFrame
  -> deko3d backend (Switch) / OpenGL fallback
  -> Native title overlay + Starboard settings menu (ImGui) -> Present
```

## Developer CLI (`tools/dev/`)

```bash
# Build Switch NRO (emu, console, or both) using shared cross-container ccache
tools/dev/starboard-dev.sh build <slug> [emu|console|both]

# Run ELF hygiene check (0 FEAT_GCS, 0 host path leaks)
tools/dev/starboard-dev.sh check-elf <slug> [emu|console]

# Run fast host unit tests (ctr, recomp, <slug>, or all)
tools/dev/starboard-dev.sh test all

# Enable/disable opt-in PCH across active Switch builder containers
tools/dev/starboard-dev.sh pch on

# Run hidden macOS Ryujinx smoke/replay with 1-shot UI draw dump + annotated PNG
tools/dev/run-ryujinx.sh --game <slug> --nro <path.nro> --frames 180 --shots 60:60 --dump-ui-draws 120

# Extract exact .bclyt/.bflyt UI pane coordinates directly from a 3DS romfs.bin
python3 tools/dev/inspect_3ds_layouts.py <romfs.bin> --screen bottom

# Run kit boundary & privacy guard tests
python3 kit/test_kit.py
```

## Stability Invariants

- Do not rename `tools/sm3dl/` directory paths or binary plugin ABI v2 symbols (`sm3dl_afast_*`, `gSm3dlAotDispatchEntries`); release workflows, `fingerprint.rs`, and user `*_title_aot.so` binaries rely on them.
- Keep `starboard-ctr` strictly title-agnostic (verified by `kit/test_kit.py` `TitleIdentityBoundaryTests` and `PrivacyGuardTests`).
