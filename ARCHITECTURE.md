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
| `tools/dev/` | Fast developer workflow scripts (`starboard-dev.sh`, `run-ryujinx.sh`, `parse_ryujinx_report.py`, `inspect_3ds_layouts.py`, `annotate_ui_draws.py`) |
| `kit/` | Dump-free build kit container, dump verifier, runtime fingerprint, and `test_kit.py` boundary/privacy guards |

## Key Runtime Files and Header Boundaries

- `starboard_title_identity.h`: Lightweight title identity (`Slug`, `DisplayName`, Switch SD paths, updater URL, font names). Include this instead of `starboard_title_hooks.h` in runtime TUs that only read paths or identity.
- `starboard_runtime_toggles.h`: Lightweight forward declarations for live runtime toggles (`SetPicaDistanceFogEnabled`, `SetSm3dlPicaDepthPrepassMenuValue`, `SetSm3dlPicaVisualWeakPairPolicy`, `JoinPendingAsyncSavestate`, `ClearHotSavestateCache`) so UI TUs do not pull in PICA, savestate, or CTR host headers.
- `starboard_title_hooks.h`: Full per-title hook registration (`CtrTitleProfile`, settings/cheat providers, DSP haptics, native overlay, colour transforms). Forward-declares `CtrTitleProfile`.
- `starboard_title_overlay.h` / `starboard_title_overlay.cpp` / `starboard_single_screen_chrome.cpp`: Out-of-line native single-screen canvas API, RomFS layout image loader (`ReadTitleLayoutImage`), BCFNT/BFFNT colour & greyscale glyph extractor (`ReadTitleFontGlyph` + `DecodeCtrFontGlyphRgba8`), `TrimRgba8AlphaBounds`, `TitleOverlayVisualAlpha()`, and single-screen modal/minimap/subtitle chrome (`DrawCornerMinimapBezel`, `DrawBottomScreenModalChrome`, `DrawQuickTapPromptPill`, `DrawSubtitleStripBackdrop`). Extracted out of the settings menu monolith so overlay/chrome edits compile 5-14x faster.
- `starboard_controller_diagram.h` / `starboard_controller_diagram.cpp`: Resolution-independent Switch Pro Controller, Handheld, Dual Joy-Con, and 3DS live-highlight controller diagrams (~1.3s cold compile).
- `sm3dl_native_settings_menu_runtime.cpp` / `sm3dl_native_settings_menu_draw.cpp` / `sm3dl_native_settings_menu_overlay.cpp` (+ `sm3dl_native_settings_menu_state_internal.h`, `sm3dl_native_settings_menu_overlay_internal.h`): Split the 10k-line settings menu monolith into logic/state (~8.1s cold), pure ImGui rendering (~3.6s cold, 22 project headers), and HUD/FPS/shortcut overlays (~1.7s cold, 24 project headers), alongside extracted `starboard_title_overlay.cpp`, `starboard_single_screen_chrome.cpp`, and `starboard_controller_diagram.cpp` (vs 18.5s / 102 headers originally).
- `sm3dl_native_a32_window_frame.cpp` / `sm3dl_native_a32_window_pacing.cpp` / `sm3dl_native_a32_window_guest_step.cpp` / `sm3dl_native_a32_window_present.cpp` / `sm3dl_native_a32_window_perf_log.cpp` (+ `sm3dl_native_a32_window_frame_shared.h`, slimmed `sm3dl_native_a32_window_shared.h` and `sm3dl_native_a32_window_session.h`): Frame loop split into 5 focused TUs (`window_frame.o` down from 17.5s to 8.3s cold; `window_pacing.o` 5.2s, `window_perf_log.o` 5.5s, `window_present.o` 6.7s, `window_guest_step.o` 8.0s); `window_shared.h` stripped of 58 unused includes (cutting `projection_policy.o` / `candidate_dispatch.o` from 224 headers to 27-33 and `window_input.o` from 235 to 119) and `window_session.h` trimmed by 16 unused includes (`277 -> 236-265` headers across window TUs).
- `starboard_coop.h` / `starboard_coop_input.h`: Title-agnostic local couch co-op primitives (vtable slot patcher, `GuestCallChain`, `GuestScope`, `SharedCamera`, multi-port drop-in/out seat assigner with 10s reconnect grace, sideways Joy-Con support, and automated `"p2"` timeline channel). Uses `ConnectedPhysicalDeviceManager::GetAllConnectedSDLGamepads()` plus live Switch `hidGetNpadStyleSet` checks so real Switch hardware multi-controller polling works reliably.
- `ctr_msbt.h`: Universal Nintendo `MsgStdBn` (MSBT) and SARC binary parser.
- `ctr_widescreen_measure_types.h` / `ctr_widescreen_measure.h` / `ctr_widescreen_measure.cpp` / `ctr_widescreen_filter.h` / `ctr_widescreen_filter.cpp`: Lightweight types + incremental `DecodedStateTracker` separated from the 2,700-line CPU vertex-program NDC measurer and `pica_vertex_program_cpu.h` (dropping `ctr_widescreen_filter.o` cold compile from 10.1s to 2.0s, 5x faster, and removing 6,600 lines of vertex-evaluator headers from every window TU).
- `ctr_single_screen.h` / `ctr_single_screen.cpp` / `ctr_single_screen_measure.cpp`: Dual-to-single-screen composer split cleanly from the CPU vertex-program bounds/colour measurer (`ctr_single_screen.cpp` no longer includes `pica_vertex_program_cpu.h`, dropping cold compile from 11.3s to 3.4s).
- `sm3dl_native_a32_savestate.cpp` / `sm3dl_native_a32_savestate_load.cpp` (+ `sm3dl_native_a32_savestate_internal.h`): Savestate capture/save/async-cache split from read/decode/validate/load (dropping cold compile from 13.1s to 8.5s save / 8.7s load).
- `sm3dl_native_pica_visual_frame.cpp` / `sm3dl_native_pica_visual_frame_accumulator.cpp`: Frame accumulator, `Sm3dlPicaPlanVector` pool, continuity tracker, and HUD-preview/frame viewers extracted from the 14k-line draw interpolation TU so frame-boundary and HUD-preview edits recompile in 3.1s instead of 18.2s.
- `sm3dl_game_language.cpp`: Region/language RomFS detector supporting nested `<Region>/<Region>_<Language>`, root-level `<Region>_<Language>`, and `Message/<Region>_<Language>` layouts across Switch system-language auto-matching and manual overrides.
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

# Run fast host unit tests (ctr, recomp, kit, <slug>, or all)
tools/dev/starboard-dev.sh test all

# Quick workspace health check (branches, containers, fingerprint parity, NRO freshness, SD hygiene, ccache)
tools/dev/starboard-dev.sh doctor

# Full cross-repo privacy, ASCII, fingerprint, host-path & SD hygiene gate
tools/dev/starboard-dev.sh hygiene

# Benchmark cold compile time and project header count of any Switch TU
tools/dev/starboard-dev.sh bench-tu <slug> <tu-substr> [emu|console]

# Enable/disable opt-in PCH across active Switch builder containers
tools/dev/starboard-dev.sh pch on

# Run hidden macOS Ryujinx smoke/replay with auto-fresh NRO, --crop-ui pixel crops, and structured telemetry
tools/dev/run-ryujinx.sh --game <slug> --frames 180 --shots 60:60 --crop-ui hud:0,0,480,180 --dump-ui-draws 120

# Extract exact .bclyt/.bflyt UI pane coordinates directly from a 3DS romfs.bin
python3 tools/dev/inspect_3ds_layouts.py <romfs.bin> --screen bottom

# Run kit boundary & privacy guard tests
python3 kit/test_kit.py
```

## Stability Invariants

- Do not rename `tools/sm3dl/` directory paths or binary plugin ABI v2 symbols (`sm3dl_afast_*`, `gSm3dlAotDispatchEntries`); release workflows, `fingerprint.rs`, and user `*_title_aot.so` binaries rely on them.
- Keep `starboard-ctr` strictly title-agnostic (verified by `kit/test_kit.py` `TitleIdentityBoundaryTests` and `PrivacyGuardTests`).
