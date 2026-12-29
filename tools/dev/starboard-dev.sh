#!/usr/bin/env bash
# Fast unified local developer CLI for Starboard (macOS host + Podman builders).
#
# Title-agnostic: works for `sm3dl` and any sibling `<slug>-switch` port repo
# with a matching `<slug>-dev-builder` Podman container.
#
# Usage:
#   starboard-dev.sh build <slug> [emu|console|both]      Build Switch NRO(s)
#   starboard-dev.sh compile-check [slug|all] [emu|console]  Fast Switch-only object compile check (no link)
#   starboard-dev.sh test [ctr|<slug>|recomp|kit|all]     Build & run host tests (+ privacy/ASCII kit)
#   starboard-dev.sh gate [frames-dir] [--logs D] [--nro F]  Run step=1 1-frame glitch, motion-freeze, telemetry & NRO gate
#   starboard-dev.sh gate-scenarios <slug> [--list|--dry-run|--scenario N]  Run declarative kit/gate-scenarios.json golden gates
#   starboard-dev.sh bench-shaders [--json F] [--compare B]  Offline Maxwell uam shader cost benchmark & cliff gate
#   starboard-dev.sh sync-all [--ports ...] [--pin P=SHA] [--dry-run]       Sync deps/starboard-ctr, test, build & stage ports
#   starboard-dev.sh deploy-switch [--ports ...] [--dry-run] [--host IP]    Hygiene-verified Switch FTP NRO deployer
#   starboard-dev.sh harvest-shaders <slug> [--rebuild-fast-v8] [--logs D]  Scan console shader compiles & rebuild v8 fast pack
#   starboard-dev.sh pull-session <game> [--since TS] [...]  Read-only Switch FTP session puller & analyzer
#   starboard-dev.sh analyze-logs <logs-dir> [--top N] [--compare <base>]  Triage Switch/Ryujinx logs
#   starboard-dev.sh push-hw <ip[:port]> [slug|all] [--clean-logs]         FTP upload console NRO(s) & telemetry config
#   starboard-dev.sh pull-hw <ip[:port]> [slug|all] [--compare <base>]     FTP pull Switch logs, archive & auto-triage
#   starboard-dev.sh verify [slug|all] [--hw-parity]      Run hidden Switch-parity savestate verification suite
#   starboard-dev.sh check-elf <slug> [emu|console]       Check ELF hygiene (0 FEAT_GCS, 0 host paths)
#   starboard-dev.sh bench-tu <slug> <tu-substr> [emu|console]  Cold compile & project-header benchmark
#   starboard-dev.sh ccache [stats|enable]                Show shared ccache stats or wire ccache into build dirs
#   starboard-dev.sh pch <on|off>                         Toggle STARBOARD_ENABLE_PCH across Switch builders
#   starboard-dev.sh doctor                               Workspace, container, fingerprint, NRO & SD health check
#   starboard-dev.sh hygiene                              Full privacy, ASCII, fingerprint & SD hygiene gate
#
# Environment:
#   STARBOARD_NO_CCACHE=1              Opt out of ccache compiler launcher / cache lookups
#   STARBOARD_ALLOW_SHARED_CTR_MOUNT=1 Allow building/testing a pinned port against shared starboard-ctr HEAD
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="${STARBOARD_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
WORK="${STARBOARD_WORK:-$ROOT/../sm3dl-switch/work}"

cmd="${1:-help}"
shift || true

timer_now() {
  python3 -c 'import time; print(f"{time.time():.3f}")'
}

timer_diff() {
  python3 -c 'import sys; print(f"{float(sys.argv[2]) - float(sys.argv[1]):.2f}")' "$1" "$2"
}

resolve_builder() {
  local game="$1"
  if [ "$game" = "sm3dl" ]; then
    BUILDER_CONTAINER="starboard-dev-builder"
    BUILDER_EMU_DIR="/devbuild/build-starboard-emu-1g"
    BUILDER_CON_DIR="/devbuild/build-starboard-console-0"
    BUILDER_OUT_EMU="$WORK/mac-ryujinx/sm3dl-emu-dev.nro"
    BUILDER_OUT_CON="$WORK/mac-ryujinx/sm3dl-console-dev.nro"
  else
    BUILDER_CONTAINER="${game}-dev-builder"
    BUILDER_EMU_DIR="/devbuild/build-${game}-emu-1g"
    BUILDER_CON_DIR="/devbuild/build-${game}-console-0"
    BUILDER_OUT_EMU="$WORK/${game}-bringup/${game}-emu-dev.nro"
    BUILDER_OUT_CON="$WORK/${game}-bringup/${game}-console-dev.nro"
  fi
}

# Game folders that may hold the player's own extracted icon (game/icon.jpg, or
# game/exefs/icon, the SMDH it is made from). The NRO is built with the
# placeholder res/switch/icon.jpg; tools/dev/nro_icon.py splices the real one in,
# as the setup tool and the OTA updater do. STARBOARD_GAME_DIR overrides.
resolve_game_icon_dirs() {
  local game="$1"
  GAME_ICON_DIRS=()
  [ -n "${STARBOARD_GAME_DIR:-}" ] && GAME_ICON_DIRS+=("$STARBOARD_GAME_DIR")
  GAME_ICON_DIRS+=(
    "$WORK/${game}-bringup/sd/switch/${game}/game"
    "$WORK/${game}-bringup/sd-eur/switch/${game}/game"
    "$WORK/${game}-bringup/sd-usa/switch/${game}/game"
    "$WORK/${game}-bringup/sd-jpn/switch/${game}/game"
    "$WORK/${game}-bringup/game"
    "$ROOT/${game}-switch/work/sd/switch/${game}/game"
    "$HOME/Library/Application Support/Ryujinx/sdcard/switch/${game}/game"
    "${XDG_CONFIG_HOME:-$HOME/.config}/Ryujinx/sdcard/switch/${game}/game"
  )
}

# Splice the game's own icon into a staged NRO (no-op when none is found).
apply_game_icon() {
  local game="$1" nro="$2"
  resolve_game_icon_dirs "$game"
  python3 "$SCRIPT_DIR/nro_icon.py" auto "$nro" "${GAME_ICON_DIRS[@]}" ||
    echo "warning: could not splice the game icon into $nro (it keeps the placeholder icon)" >&2
}

# Verify that the builder container's /game/deps/starboard-ctr mount matches
# the port repo's pinned deps/starboard-ctr commit so a pinned port (e.g.
# <slug>-switch pinned to an older SHA) never silently compiles against a
# different shared starboard-ctr HEAD.
check_builder_ctr_mount() {
  local game="$1"
  local mode="${2:-strict}" # strict (fail on mismatch) | warn (doctor summary)
  resolve_builder "$game"
  local port_sub="$ROOT/${game}-switch/deps/starboard-ctr"
  if [ ! -e "$port_sub/.git" ]; then
    return 0
  fi
  local pinned_sha
  pinned_sha="$(git -C "$port_sub" rev-parse HEAD 2>/dev/null || true)"
  [ -n "$pinned_sha" ] || return 0

  local mounted_src
  mounted_src="$(podman inspect --format '{{range .Mounts}}{{if eq .Destination "/game/deps/starboard-ctr"}}{{.Source}}{{end}}{{end}}' "$BUILDER_CONTAINER" 2>/dev/null || true)"
  [ -n "$mounted_src" ] || return 0

  local port_sub_real mounted_real
  port_sub_real="$(cd "$port_sub" && pwd -P)"
  mounted_real="$(cd "$mounted_src" 2>/dev/null && pwd -P || printf '%s' "$mounted_src")"
  if [ "$mounted_real" = "$port_sub_real" ]; then
    return 0
  fi

  local mounted_sha="" mounted_dirty="0"
  if [ -e "$mounted_src/.git" ]; then
    mounted_sha="$(git -C "$mounted_src" rev-parse HEAD 2>/dev/null || true)"
    mounted_dirty="$(git -C "$mounted_src" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
  fi
  local pinned_short="${pinned_sha:0:8}"
  local mounted_short="${mounted_sha:0:8}"
  [ -n "$mounted_short" ] || mounted_short="unknown"

  if [ "$mounted_sha" != "$pinned_sha" ] || [ "${mounted_dirty:-0}" -gt 0 ]; then
    local dirty_note=""
    [ "${mounted_dirty:-0}" -gt 0 ] && dirty_note=" (+${mounted_dirty} dirty)"
    if [ "$mode" = "warn" ]; then
      echo "  WARN: $BUILDER_CONTAINER mounts shared $mounted_src ($mounted_short$dirty_note) != ${game}-switch pinned deps/starboard-ctr ($pinned_short)"
      return 0
    fi
    if [ "${STARBOARD_ALLOW_SHARED_CTR_MOUNT:-0}" = "1" ]; then
      echo "NOTE: $BUILDER_CONTAINER mounts shared $mounted_src ($mounted_short$dirty_note) != ${game}-switch pinned ($pinned_short); continuing because STARBOARD_ALLOW_SHARED_CTR_MOUNT=1" >&2
      return 0
    fi
    echo "error: $BUILDER_CONTAINER mounts $mounted_src ($mounted_short$dirty_note) at /game/deps/starboard-ctr," >&2
    echo "       which differs from ${game}-switch's pinned deps/starboard-ctr ($pinned_short)." >&2
    echo "       Refusing to silently compile a mismatched starboard-ctr commit into ${game}.nro." >&2
    echo "       Fix: sync ${game}-switch/deps/starboard-ctr to $mounted_short, recreate $BUILDER_CONTAINER" >&2
    echo "       mounting ${game}-switch/deps/starboard-ctr -> /game/deps/starboard-ctr, or set" >&2
    echo "       STARBOARD_ALLOW_SHARED_CTR_MOUNT=1 to intentionally build against shared starboard-ctr." >&2
    exit 2
  fi
}

build_switch() {
  local game="${1:?Usage: starboard-dev.sh build <slug> [emu|console|both]}"
  local variant="${2:-emu}"
  resolve_builder "$game"
  check_builder_ctr_mount "$game" strict

  local dirs=()
  local outs=()
  case "$variant" in
    emu)     dirs=("$BUILDER_EMU_DIR"); outs=("$BUILDER_OUT_EMU") ;;
    console) dirs=("$BUILDER_CON_DIR"); outs=("$BUILDER_OUT_CON") ;;
    both)    dirs=("$BUILDER_EMU_DIR" "$BUILDER_CON_DIR"); outs=("$BUILDER_OUT_EMU" "$BUILDER_OUT_CON") ;;
    *)       echo "error: unknown variant '$variant' (expected emu, console, or both)" >&2; exit 2 ;;
  esac

  local jobs="${STARBOARD_JOBS:-4}"
  for i in "${!dirs[@]}"; do
    local bdir="${dirs[$i]}"
    local dest="${outs[$i]}"
    local t0 t1 dt
    t0=$(timer_now)
    echo "=== Building $game ($bdir) in $BUILDER_CONTAINER (-j$jobs) ==="
    local ccache_env="CCACHE_DIR=/devbuild/ccache"
    [ "${STARBOARD_NO_CCACHE:-0}" = "1" ] && ccache_env="CCACHE_DISABLE=1"
    podman exec "$BUILDER_CONTAINER" sh -c "$ccache_env ninja -j '$jobs' -C '$bdir' sm3dl_native_game_nro"
    mkdir -p "$(dirname "$dest")"
    podman exec "$BUILDER_CONTAINER" cat "$bdir/starboard-ctr/sm3dl_native_game.nro" > "$dest"
    apply_game_icon "$game" "$dest"
    t1=$(timer_now)
    dt=$(timer_diff "$t0" "$t1")
    echo "-> Staged $dest ($(stat -f%z "$dest") bytes) in ${dt}s"
  done
}

run_port_tests() {
  local slug="$1"
  local repo="$ROOT/${slug}-switch"
  if [ ! -d "$repo/tests" ]; then
    echo "error: no tests directory at $repo/tests" >&2
    exit 2
  fi
  local tmp="/tmp/starboard_${slug}_tests"
  mkdir -p "$tmp"
  local extra_srcs=()
  for s in "$repo"/src/*.cpp; do
    [ -f "$s" ] && extra_srcs+=("$s")
  done
  local ran=0
  for tf in "$repo"/tests/*_tests.cpp; do
    [ -f "$tf" ] || continue
    local name
    name="$(basename "$tf" .cpp)"
    local link_srcs=()
    # Link port src/*.cpp only for tests that pull in out-of-line runtime/overlay TUs.
    if grep -q "RegisterTitleOverlayTexture\|TitleOverlay\|RegisterTitleHooks" "$tf" 2>/dev/null; then
      link_srcs=("${extra_srcs[@]:-}")
    else
      if grep -q 'include "sm3dl_coop\.h"' "$tf" 2>/dev/null && [ -f "$repo/src/sm3dl_coop_runtime.cpp" ]; then
        link_srcs+=("$repo/src/sm3dl_coop_runtime.cpp")
      fi
      if grep -q "MakeSm3dlCheatsProvider\|CheatsState" "$tf" 2>/dev/null && [ -f "$repo/src/sm3dl_cheats_runtime.cpp" ]; then
        link_srcs+=("$repo/src/sm3dl_cheats_runtime.cpp")
      fi
    fi
    local ctr_inc_root="$ROOT/starboard-ctr"
    if [ "${STARBOARD_ALLOW_SHARED_CTR_MOUNT:-0}" != "1" ] &&
       [ -d "$repo/deps/starboard-ctr/tools/sm3dl/native_game_runtime" ]; then
      ctr_inc_root="$repo/deps/starboard-ctr"
    fi
    local cmd_args=(clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror
      -I"$repo/src"
      -I"$ctr_inc_root/tools/sm3dl/native_game_runtime"
      -I"$ctr_inc_root/runtime/three_ds_recomp/include"
      "$tf")
    for s in "${link_srcs[@]:-}"; do
      [ -n "$s" ] && cmd_args+=("$s")
    done
    cmd_args+=(-o "$tmp/$name")
    "${cmd_args[@]}"
    "$tmp/$name"
    ran=$((ran + 1))
  done
  if [ "$ran" -eq 0 ]; then
    echo "warning: no *_tests.cpp found in $repo/tests" >&2
  fi
}

run_tests() {
  local scope="${1:-all}"
  local t0 t1 dt
  t0=$(timer_now)
  case "$scope" in
    ctr)
      local ctr_ccache_args=(-e CCACHE_DIR=/devbuild/ccache)
      [ "${STARBOARD_NO_CCACHE:-0}" = "1" ] && ctr_ccache_args=(-e CCACHE_DISABLE=1)
      podman exec "${ctr_ccache_args[@]}" -e "STARBOARD_NO_CCACHE=${STARBOARD_NO_CCACHE:-0}" starboard-dev-builder sh -c '
        set -e
        ninja -C /devbuild/build-starboard-host \
          ctr_single_screen_layout_tests ctr_single_screen_tests ctr_docked_touch_nav_tests \
          ctr_right_eye_skip_tests ctr_widescreen_frustum_tests ctr_gateway_cheats_tests \
          starboard_coop_tests starboard_coop_input_tests \
          ctr_game_font_tests ctr_layout_image_tests starboard_title_overlay_tests \
          ctr_dev_diagnostics_tests sm3dl_game_language_tests sm3dl_native_a32_savestate_tests \
          sm3dl_native_pica_visual_frame_equivalence_tests \
          sm3dl_native_a32_input_tests three_ds_recomp_input_tests \
          starboard_hd_rumble_tests sm3dl_pica_ui_upscale_tests \
          sm3dl_hitch_recorder_tests sm3dl_native_settings_menu_tests sm3dl_deko3d_backend_tests sm3dl_deko3d_memory_policy_tests gfx_deko3d_burst_recorder_tests \
          sm3dl_sbt_texture_cache_tests \
          sm3dl_frame_spike_tests sm3dl_native_a32_ctr_fs_tests sm3dl_native_a32_ctr_host_tests \
          sm3dl_native_pica_frontend_tests sm3dl_native_pica_submission_tests \
          sm3dl_native_load_boost_tests sm3dl_switch_thread_layout_tests \
          sm3dl_switch_elf_loader_tests sm3dl_switch_updater_tests sm3dl_switch_shader_precompile_tests \
          sm3dl_demo_host_png_tests
        for t in ctr_single_screen_layout_tests ctr_single_screen_tests ctr_docked_touch_nav_tests \
                 ctr_right_eye_skip_tests ctr_widescreen_frustum_tests ctr_gateway_cheats_tests \
                 starboard_coop_tests starboard_coop_input_tests \
                 ctr_game_font_tests ctr_layout_image_tests starboard_title_overlay_tests \
                 ctr_dev_diagnostics_tests sm3dl_game_language_tests sm3dl_native_a32_savestate_tests \
                 sm3dl_native_pica_visual_frame_equivalence_tests \
                 sm3dl_native_a32_input_tests three_ds_recomp_input_tests \
                 starboard_hd_rumble_tests sm3dl_pica_ui_upscale_tests \
                 sm3dl_hitch_recorder_tests sm3dl_native_settings_menu_tests sm3dl_deko3d_backend_tests sm3dl_deko3d_memory_policy_tests gfx_deko3d_burst_recorder_tests \
                 sm3dl_sbt_texture_cache_tests \
                 sm3dl_frame_spike_tests sm3dl_native_a32_ctr_fs_tests sm3dl_native_a32_ctr_host_tests \
                 sm3dl_native_pica_frontend_tests sm3dl_native_pica_submission_tests \
                 sm3dl_native_load_boost_tests sm3dl_switch_thread_layout_tests \
                 sm3dl_switch_elf_loader_tests sm3dl_switch_updater_tests sm3dl_switch_shader_precompile_tests \
                 sm3dl_demo_host_png_tests; do
          echo "--- $t ---"
          "/devbuild/build-starboard-host/$t"
        done
      '
      ;;
    recomp)
      (cd "$ROOT/starboard-recomp" && cargo test --workspace)
      ;;
    kit)
      python3 "$ROOT/starboard-ctr/kit/test_kit.py"
      python3 "$ROOT/starboard-ctr/tools/ctr/test_ncch_extract.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_run_ryujinx_report.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_dev_layout_tools.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_analyze_hw_logs.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_check_frame_glitches.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_analyze_burst_capture.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_bench_uam_shaders.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_sync_all_ports.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_deploy_switch.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_harvest_shaders.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_run_port_gate.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_pull_switch_session.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_switch_version_cmake.py"
      python3 "$ROOT/starboard-ctr/tools/dev/test_verify_suite.py"
      python3 "$ROOT/starboard-ctr/tools/sm3dl/test_cgfx_tev_registers.py"
      python3 "$ROOT/starboard-ctr/tools/sm3dl_release/tests/test_translated_title_sources.py"
      python3 "$ROOT/starboard-ctr/tools/sm3dl/native_a32_runtime/test_aot_abi_offsets.py"
      python3 "$ROOT/starboard-ctr/tools/sm3dl/native_a32_runtime/test_build_process_manifest.py"
      ;;
    all)
      for d in "$ROOT"/*-switch; do
        [ -d "$d/tests" ] || continue
        local slug
        slug="$(basename "$d" -switch)"
        run_tests "$slug"
      done
      run_tests ctr
      run_tests kit
      ;;
    *)
      if [ -d "$ROOT/${scope}-switch/tests" ]; then
        run_port_tests "$scope"
      else
        echo "error: unknown test scope '$scope' (expected ctr, recomp, all, or <slug>)" >&2
        exit 2
      fi
      ;;
  esac
  t1=$(timer_now)
  dt=$(timer_diff "$t0" "$t1")
  echo "=== Tests ($scope) passed in ${dt}s ==="
}

toggle_pch() {
  local mode="${1:?Usage: starboard-dev.sh pch <on|off>}"
  local val="OFF"
  [ "$mode" = "on" ] || [ "$mode" = "ON" ] && val="ON"
  local ccache_cmake_args=()
  if [ "${STARBOARD_NO_CCACHE:-0}" != "1" ]; then
    ccache_cmake_args=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
  fi
  for repo_dir in "$ROOT"/*-switch; do
    [ -d "$repo_dir" ] || continue
    local slug
    slug="$(basename "$repo_dir" -switch)"
    resolve_builder "$slug"
    podman ps --format '{{.Names}}' | grep -qx "$BUILDER_CONTAINER" || continue
    for d in "$BUILDER_EMU_DIR" "$BUILDER_CON_DIR"; do
      podman exec "$BUILDER_CONTAINER" test -f "$d/CMakeCache.txt" || continue
      echo "=== Setting STARBOARD_ENABLE_PCH=$val in $BUILDER_CONTAINER:$d ==="
      podman exec "$BUILDER_CONTAINER" cmake -S /game -B "$d" \
        -DSTARBOARD_ENABLE_PCH="$val" \
        ${ccache_cmake_args[@]+"${ccache_cmake_args[@]}"} >/dev/null
    done
  done
}

manage_ccache() {
  local action="${1:-stats}"
  case "$action" in
    stats)
      podman exec starboard-dev-builder sh -c 'CCACHE_DIR=/devbuild/ccache ccache -s'
      ;;
    enable)
      if [ "${STARBOARD_NO_CCACHE:-0}" = "1" ]; then
        echo "STARBOARD_NO_CCACHE=1 is set; skipping ccache enable."
        return 0
      fi
      for repo_dir in "$ROOT"/*-switch; do
        [ -d "$repo_dir" ] || continue
        local slug
        slug="$(basename "$repo_dir" -switch)"
        resolve_builder "$slug"
        podman ps --format '{{.Names}}' | grep -qx "$BUILDER_CONTAINER" || continue
        for d in "$BUILDER_EMU_DIR" "$BUILDER_CON_DIR"; do
          podman exec "$BUILDER_CONTAINER" test -f "$d/CMakeCache.txt" || continue
          if ! podman exec "$BUILDER_CONTAINER" grep -q "CMAKE_CXX_COMPILER_LAUNCHER.*=ccache" "$d/CMakeCache.txt"; then
            echo "=== Enabling ccache in $BUILDER_CONTAINER:$d ==="
            podman exec "$BUILDER_CONTAINER" cmake -S /game -B "$d" \
              -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache >/dev/null
          fi
        done
      done
      if podman exec starboard-dev-builder test -f /devbuild/build-starboard-host/CMakeCache.txt; then
        if ! podman exec starboard-dev-builder grep -q "CMAKE_CXX_COMPILER_LAUNCHER.*=ccache" /devbuild/build-starboard-host/CMakeCache.txt; then
          echo "=== Enabling ccache in starboard-dev-builder:/devbuild/build-starboard-host ==="
          podman exec starboard-dev-builder cmake -B /devbuild/build-starboard-host \
            -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache >/dev/null
        fi
      fi
      podman exec starboard-dev-builder sh -c 'CCACHE_DIR=/devbuild/ccache ccache -s | grep -E "Hits:|Cache size"'
      ;;
    *)
      echo "error: expected 'ccache [stats|enable]'" >&2
      exit 2
      ;;
  esac
}

check_elf() {
  local game="${1:?Usage: starboard-dev.sh check-elf <slug> [emu|console]}"
  local variant="${2:-emu}"
  resolve_builder "$game"
  local bdir
  case "$variant" in
    emu)     bdir="$BUILDER_EMU_DIR" ;;
    console) bdir="$BUILDER_CON_DIR" ;;
    *) echo "error: expected [emu|console]" >&2; exit 2 ;;
  esac
  podman exec "$BUILDER_CONTAINER" sh -c "
    elf='$bdir/starboard-ctr/sm3dl_native_game.elf'
    gcs=\$(/opt/devkitpro/devkitA64/bin/aarch64-none-elf-readelf -n \"\$elf\" | grep -c GCS || true)
    leaks=\$(strings \"\$elf\" | grep -E '/Users/|/devbuild/' | wc -l || true)
    echo \"ELF hygiene ($game/$variant): FEAT_GCS=\$gcs host_path_leaks=\$leaks\"
    [ \"\$gcs\" -eq 0 ] && [ \"\$leaks\" -eq 0 ]
  "
}

bench_tu() {
  local game="${1:?Usage: starboard-dev.sh bench-tu <slug> <tu-substr> [emu|console]}"
  local substr="${2:?Usage: starboard-dev.sh bench-tu <slug> <tu-substr> [emu|console]}"
  local variant="${3:-emu}"
  resolve_builder "$game"
  local bdir
  case "$variant" in
    emu)     bdir="$BUILDER_EMU_DIR" ;;
    console) bdir="$BUILDER_CON_DIR" ;;
    *) echo "error: expected [emu|console]" >&2; exit 2 ;;
  esac
  local py_script
  py_script=$(cat <<'PY'
import os, subprocess, sys, time
bdir, substr = sys.argv[1], sys.argv[2]
os.chdir(bdir)
out = subprocess.check_output(["ninja", "-t", "targets", "all"], text=True)
targets = [
    line.split(":")[0]
    for line in out.splitlines()
    if line.strip() and (line.split(":")[0].endswith(".o") or line.split(":")[0].endswith(".obj"))
]
matches = [t for t in targets if substr in t and "tests.dir" not in t]
if not matches:
    print(f"error: no non-test object matching '{substr}' in {bdir}", file=sys.stderr)
    sys.exit(2)
env = dict(os.environ)
env["CCACHE_DISABLE"] = "1"
for t in matches[:8]:
    # Warm prerequisites first (with ccache) so we measure ONLY this TU's cold compile.
    pre = subprocess.run(["ninja", t], capture_output=True, text=True)
    if pre.returncode != 0:
        print(f"FAIL {t}:\n{pre.stdout[-1200:]}\n{pre.stderr[-1200:]}", file=sys.stderr)
        sys.exit(1)
    subprocess.run(["rm", "-f", t], check=True)
    t0 = time.monotonic()
    r = subprocess.run(["ninja", t], env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if r.returncode != 0:
        print(f"FAIL {t}:\n{r.stdout[-1200:]}\n{r.stderr[-1200:]}", file=sys.stderr)
        sys.exit(1)
    deps = subprocess.check_output(["ninja", "-t", "deps", t], text=True)
    proj_hdrs = sum(
        1 for l in deps.splitlines()
        if (".h" in l) and ("/opt/" not in l) and ("/usr/" not in l)
    )
    print(f"{os.path.basename(t):42s} cold={dt:5.2f}s  proj_hdrs={proj_hdrs:3d}  ({t})")
PY
)
  podman exec "$BUILDER_CONTAINER" python3 -c "$py_script" "$bdir" "$substr"
}

compile_check_one() {
  local game="$1"
  local variant="${2:-emu}"
  resolve_builder "$game"
  local bdir
  case "$variant" in
    emu)     bdir="$BUILDER_EMU_DIR" ;;
    console) bdir="$BUILDER_CON_DIR" ;;
    *) echo "error: expected [emu|console]" >&2; exit 2 ;;
  esac
  local changed
  changed=$(python3 - "$ROOT" "$game" <<'PY'
import pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
slug = sys.argv[2]
files = []
for repo_name in ("starboard-ctr", f"{slug}-switch"):
    repo = root / repo_name
    if not (repo / ".git").exists():
        continue
    out = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True)
    local_files = []
    for line in out.splitlines():
        if not line.strip():
            continue
        p = line[3:].strip()
        if " -> " in p:
            p = p.split(" -> ", 1)[1]
        if p.endswith((".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hxx")):
            local_files.append(p)
    if not local_files:
        diff = subprocess.check_output(["git", "-C", str(repo), "diff", "--name-only", "HEAD~1..HEAD"], text=True)
        for p in diff.splitlines():
            p = p.strip()
            if p.endswith((".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hxx")):
                local_files.append(p)
    files.extend(local_files)
print("\n".join(sorted(set(files))))
PY
)
  if [ -z "$changed" ]; then
    echo "=== compile-check ($game/$variant): no changed C/C++ files ==="
    return 0
  fi
  local jobs="${STARBOARD_JOBS:-4}"
  local t0 t1 dt
  t0=$(timer_now)
  echo "=== compile-check ($game/$variant) in $BUILDER_CONTAINER (-j$jobs) ==="
  local py_check
  py_check=$(cat <<'PY'
import os, pathlib, subprocess, sys
bdir, jobs = sys.argv[1], sys.argv[2]
changed = [l.strip() for l in sys.argv[3].splitlines() if l.strip()]
os.chdir(bdir)
targets_out = subprocess.check_output(["ninja", "-t", "targets", "all"], text=True)
all_objs = [
    line.split(":")[0]
    for line in targets_out.splitlines()
    if line.strip() and line.split(":")[0].endswith(".o") and "tests.dir" not in line
]
cpp_stems = {pathlib.Path(f).stem for f in changed if f.endswith((".c", ".cc", ".cpp", ".cxx"))}
hdr_names = [f for f in changed if f.endswith((".h", ".hpp", ".hxx"))]
hdr_basenames = {os.path.basename(h) for h in hdr_names}

matched = set()
for obj in all_objs:
    stem = pathlib.Path(obj).stem
    if stem in cpp_stems:
        matched.add(obj)

if hdr_basenames:
    deps_out = subprocess.check_output(["ninja", "-t", "deps"] + all_objs, text=True)
    cur_obj = None
    for line in deps_out.splitlines():
        if line and not line[0].isspace() and ":" in line:
            cur_obj = line.split(":", 1)[0].strip()
        elif cur_obj is not None and line.startswith("    "):
            dep = line.strip()
            if os.path.basename(dep) in hdr_basenames:
                for h in hdr_names:
                    if dep.endswith(h) or dep.endswith("/" + os.path.basename(h)):
                        matched.add(cur_obj)
                        break

if not matched:
    print(f"compile-check: 0 affected Switch object targets ({len(changed)} changed file(s))")
    sys.exit(0)

ordered = sorted(matched)
print(f"compile-check: compiling {len(ordered)} Switch object(s) (skipping ELF/NRO link)...")
env = dict(os.environ)
if os.environ.get("STARBOARD_NO_CCACHE") == "1":
    env["CCACHE_DISABLE"] = "1"
else:
    env["CCACHE_DIR"] = "/devbuild/ccache"
r = subprocess.run(["ninja", "-j", jobs] + ordered, env=env)
sys.exit(r.returncode)
PY
)
  podman exec -e "STARBOARD_NO_CCACHE=${STARBOARD_NO_CCACHE:-0}" "$BUILDER_CONTAINER" python3 -c "$py_check" "$bdir" "$jobs" "$changed"
  t1=$(timer_now)
  dt=$(timer_diff "$t0" "$t1")
  echo "-> compile-check ($game/$variant) OK in ${dt}s"
}

compile_check() {
  local target="${1:-all}"
  local variant="${2:-emu}"
  if [ "$target" = "all" ]; then
    for d in "$ROOT"/*-switch; do
      [ -d "$d/.git" ] || continue
      local slug
      slug="$(basename "$d" -switch)"
      resolve_builder "$slug"
      podman ps --format '{{.Names}}' | grep -qx "$BUILDER_CONTAINER" || continue
      compile_check_one "$slug" "$variant"
    done
  else
    compile_check_one "$target" "$variant"
  fi
}

analyze_logs() {
  python3 "$SCRIPT_DIR/analyze_hw_logs.py" "$@"
}

run_gate() {
  python3 "$SCRIPT_DIR/check_frame_glitches.py" "$@"
}

gate_scenarios() {
  python3 "$SCRIPT_DIR/run_port_gate.py" "$@"
}

bench_shaders() {
  python3 "$SCRIPT_DIR/bench_uam_shaders.py" "$@"
}

sync_all() {
  python3 "$SCRIPT_DIR/sync_all_ports.py" "$@"
}

deploy_switch() {
  python3 "$SCRIPT_DIR/deploy_switch.py" "$@"
}

harvest_shaders() {
  python3 "$SCRIPT_DIR/harvest_shaders.py" "$@"
}

pull_session() {
  python3 "$SCRIPT_DIR/pull_switch_session.py" "$@"
}

collect_slugs_for_hw() {
  local target="${1:-all}"
  if [ "$target" = "all" ]; then
    for d in "$ROOT"/*-switch; do
      [ -d "$d/.git" ] || continue
      basename "$d" -switch
    done
  else
    echo "$target"
  fi
}

push_hw() {
  local endpoint="${1:?Usage: starboard-dev.sh push-hw <ip[:port]> [slug|all] [--clean-logs]}"
  shift || true
  local target="all"
  local clean_logs="0"
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --clean-logs) clean_logs="1" ;;
      -*) echo "error: unknown flag '$1'" >&2; exit 2 ;;
      *) target="$1" ;;
    esac
    shift
  done
  local pairs=()
  while IFS= read -r slug; do
    [ -n "$slug" ] || continue
    resolve_builder "$slug"
    if [ ! -f "$BUILDER_OUT_CON" ]; then
      echo "error: staged console NRO missing for '$slug': $BUILDER_OUT_CON (run 'starboard-dev.sh build $slug console')" >&2
      exit 2
    fi
    # Builds staged before the icon step get the game's own icon here, and
    # game/icon.jpg + title.txt go to the console too, so the on-console setup
    # tool and OTA updater keep re-applying it.
    apply_game_icon "$slug" "$BUILDER_OUT_CON"
    local icon=""
    icon=$(python3 "$SCRIPT_DIR/nro_icon.py" find "${GAME_ICON_DIRS[@]}" 2>/dev/null) || icon=""
    pairs+=("${slug}=${BUILDER_OUT_CON}=${icon}")
  done < <(collect_slugs_for_hw "$target")
  if [ "${#pairs[@]}" -eq 0 ]; then
    echo "error: no port repos matched '$target'" >&2
    exit 2
  fi
  python3 - "$endpoint" "$clean_logs" "${pairs[@]}" <<'PY'
import ftplib
import io
import os
import pathlib
import sys

endpoint = sys.argv[1]
clean_logs = sys.argv[2] == "1"
pairs = [arg.split("=", 2) for arg in sys.argv[3:]]
if ":" in endpoint:
    host, port_s = endpoint.rsplit(":", 1)
    port = int(port_s)
else:
    host, port = endpoint, 5000

def ensure_dir(ftp: ftplib.FTP, remote_dir: str) -> None:
    parts = [p for p in remote_dir.strip("/").split("/") if p]
    cur = ""
    for part in parts:
        cur += "/" + part
        try:
            ftp.mkd(cur)
        except ftplib.error_perm:
            pass

ftp = ftplib.FTP()
ftp.connect(host, port, timeout=15)
ftp.login()
ftp.set_pasv(True)
try:
    for slug, local_path, icon_path in pairs:
        p = pathlib.Path(local_path)
        size = p.stat().st_size
        base = f"/switch/{slug}"
        ensure_dir(ftp, base)
        ensure_dir(ftp, f"{base}/config")
        ensure_dir(ftp, f"{base}/logs")
        remote_nro = f"{base}/{slug}.nro"
        print(f"=== Uploading {slug} ({size:,} bytes) -> ftp://{host}:{port}{remote_nro} ===", flush=True)
        with p.open("rb") as fh:
            ftp.storbinary(f"STOR {remote_nro}", fh, blocksize=65536)
        remote_size = ftp.size(remote_nro)
        if remote_size != size:
            raise RuntimeError(f"size mismatch for {remote_nro}: local={size} remote={remote_size}")
        if icon_path:
            # The game's own icon for the setup tool / OTA updater on the console.
            ensure_dir(ftp, f"{base}/game")
            icon_src = pathlib.Path(icon_path)
            for src in (icon_src, icon_src.with_name("title.txt")):
                if not src.is_file():
                    continue
                remote = f"{base}/game/{src.name}"
                with src.open("rb") as fh:
                    ftp.storbinary(f"STOR {remote}", fh)
                if ftp.size(remote) != src.stat().st_size:
                    raise RuntimeError(f"size mismatch for {remote}")
            print(f"-> {slug}: game icon uploaded to {base}/game/icon.jpg", flush=True)
        else:
            print(f"-> {slug}: no local game icon found; the NRO keeps its placeholder icon", flush=True)
        for cfg_name, cfg_val in (("hitch_threshold_ms", b"17.0\n"), ("frame_spikes", b"1\n")):
            ftp.storbinary(f"STOR {base}/config/{cfg_name}", io.BytesIO(cfg_val))
        if clean_logs:
            for log_name in ("perf.txt", "hitches.txt", "spikes.txt", "deko3d.txt", "coop_probe.log"):
                try:
                    ftp.delete(f"{base}/logs/{log_name}")
                except ftplib.error_perm:
                    pass
        print(f"-> OK {slug}: {remote_size:,} bytes verified, config hitch_threshold_ms=17.0 frame_spikes=1" + (" (logs cleaned)" if clean_logs else ""))
finally:
    try:
        ftp.quit()
    except Exception:
        ftp.close()
PY
}

pull_hw() {
  local endpoint="${1:?Usage: starboard-dev.sh pull-hw <ip[:port]> [slug|all] [--out <dir>] [--compare <base-dir>] [--no-compare]}"
  shift || true
  local target="all"
  local out_dir=""
  local compare_dir=""
  local no_compare="0"
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --out) out_dir="${2:?missing value for --out}"; shift ;;
      --compare) compare_dir="${2:?missing value for --compare}"; shift ;;
      --no-compare) no_compare="1" ;;
      -*) echo "error: unknown flag '$1'" >&2; exit 2 ;;
      *) target="$1" ;;
    esac
    shift
  done
  if [ -z "$out_dir" ]; then
    out_dir="$WORK/hw-archive-$(date -u +%Y%m%d-%H%M)"
  fi
  if [ "$no_compare" = "0" ] && [ -z "$compare_dir" ]; then
    compare_dir="$(python3 - "$WORK" "$out_dir" <<'PY'
import pathlib, sys
work = pathlib.Path(sys.argv[1])
cur = pathlib.Path(sys.argv[2]).resolve()
cands = sorted(
    (p for p in work.glob("hw-archive-*") if p.is_dir() and p.resolve() != cur),
    key=lambda p: p.name,
)
print(str(cands[-1]) if cands else "")
PY
)"
  fi
  local slugs=()
  while IFS= read -r slug; do
    [ -n "$slug" ] && slugs+=("$slug")
  done < <(collect_slugs_for_hw "$target")
  mkdir -p "$out_dir"
  echo "=== Pulling Switch logs from ftp://$endpoint -> $out_dir ==="
  python3 - "$endpoint" "$out_dir" "${slugs[@]}" <<'PY'
import ftplib
import pathlib
import sys

endpoint = sys.argv[1]
out_root = pathlib.Path(sys.argv[2])
slugs = sys.argv[3:]
if ":" in endpoint:
    host, port_s = endpoint.rsplit(":", 1)
    port = int(port_s)
else:
    host, port = endpoint, 5000

ftp = ftplib.FTP()
ftp.connect(host, port, timeout=15)
ftp.login()
ftp.set_pasv(True)
try:
    for slug in slugs:
        dest_logs = out_root / slug / "logs"
        dest_logs.mkdir(parents=True, exist_ok=True)
        pulled = []
        for name in ("perf.txt", "hitches.txt", "spikes.txt", "deko3d.txt", "coop_probe.log", "hang.txt"):
            remote = f"/switch/{slug}/logs/{name}"
            local = dest_logs / name
            try:
                with local.open("wb") as fh:
                    ftp.retrbinary(f"RETR {remote}", fh.write, blocksize=65536)
                pulled.append(f"{name}({local.stat().st_size}B)")
            except ftplib.error_perm:
                if local.exists() and local.stat().st_size == 0:
                    local.unlink()
        for root_file in ("boot-status.txt",):
            remote = f"/switch/{slug}/{root_file}"
            local = out_root / slug / root_file
            try:
                with local.open("wb") as fh:
                    ftp.retrbinary(f"RETR {remote}", fh.write, blocksize=65536)
                pulled.append(f"{root_file}({local.stat().st_size}B)")
            except ftplib.error_perm:
                if local.exists() and local.stat().st_size == 0:
                    local.unlink()
        print(f"  {slug}: " + (", ".join(pulled) if pulled else "(no logs found)"))
finally:
    try:
        ftp.quit()
    except Exception:
        ftp.close()
PY
  for slug in "${slugs[@]}"; do
    local slug_logs="$out_dir/$slug/logs"
    [ -d "$slug_logs" ] || continue
    local cmp_args=()
    if [ -n "$compare_dir" ] && [ -d "$compare_dir/$slug/logs" ]; then
      cmp_args=(--compare "$compare_dir/$slug/logs")
    fi
    echo ""
    python3 "$SCRIPT_DIR/analyze_hw_logs.py" "$slug_logs" ${cmp_args[@]+"${cmp_args[@]}"} | tee "$out_dir/$slug/triage.txt"
  done
  echo ""
  echo "-> Archived hardware logs & triage in $out_dir"
}

verify_port() {
  local target="${1:-all}"
  shift || true
  if [ "$target" = "all" ]; then
    local rc=0
    for d in "$ROOT"/*-switch; do
      [ -d "$d/.git" ] || continue
      local slug
      slug="$(basename "$d" -switch)"
      if [ -f "$WORK/verify-states/$slug/manifest.json" ]; then
        python3 "$SCRIPT_DIR/verify_suite.py" "$slug" --work-dir "$WORK" "$@" || rc=1
      fi
    done
    return "$rc"
  else
    python3 "$SCRIPT_DIR/verify_suite.py" "$target" --work-dir "$WORK" "$@"
  fi
}

doctor() {
  echo "=== Starboard Workspace Doctor ==="
  local repos=("starboard-recomp" "starboard-ctr")
  for d in "$ROOT"/*-switch; do
    [ -d "$d/.git" ] && repos+=("$(basename "$d")")
  done
  for repo in "${repos[@]}"; do
    if [ -d "$ROOT/$repo/.git" ]; then
      local br dirty
      br="$(git -C "$ROOT/$repo" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
      dirty="$(git -C "$ROOT/$repo" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
      printf "  repo %-18s branch=%-28s dirty=%s\n" "$repo" "$br" "$dirty"
    fi
  done
  echo "--- Podman builders ---"
  podman ps --format '  container {{.Names}}: {{.Status}}' 2>/dev/null | grep -- '-dev-builder' || echo "  (none running)"
  for repo_dir in "$ROOT"/*-switch; do
    [ -d "$repo_dir/.git" ] || continue
    local slug
    slug="$(basename "$repo_dir" -switch)"
    resolve_builder "$slug"
    podman ps --format '{{.Names}}' 2>/dev/null | grep -qx "$BUILDER_CONTAINER" || continue
    check_builder_ctr_mount "$slug" warn
  done
  echo "--- Runtime fingerprint parity (Python vs Rust) ---"
  python3 - "$ROOT" << 'PY'
import re, sys
from pathlib import Path
root = Path(sys.argv[1])
py_src = (root / "starboard-ctr/kit/runtime-fingerprint.py").read_text()
rs_src = (root / "starboard-recomp/crates/starboard_kit_tools/src/fingerprint.rs").read_text()
m_py = re.search(r"ROOTS\s*=\s*\((.*?)\)", py_src, re.S)
m_rs = re.search(r"RUNTIME_FINGERPRINT_ROOTS:\s*&\[&str\]\s*=\s*&\[(.*?)\];", rs_src, re.S)
py_paths = re.findall(r'"([^"]+)"', m_py.group(1)) if m_py else []
rs_paths = re.findall(r'"([^"]+)"', m_rs.group(1)) if m_rs else []
if py_paths == rs_paths and py_paths:
    print(f"  OK: {len(py_paths)} tracked runtime paths identical")
else:
    print(f"  DRIFT: python={len(py_paths)} rust={len(rs_paths)}")
    for p in set(py_paths) - set(rs_paths): print("    only in python:", p)
    for p in set(rs_paths) - set(py_paths): print("    only in rust:  ", p)
    sys.exit(1)
PY
  echo "--- Ryujinx SD stale dev overrides ---"
  local ryu_sd="$HOME/Library/Application Support/Ryujinx/sdcard/switch"
  local stale=0
  for d in "$ROOT"/*-switch; do
    [ -d "$d" ] || continue
    local slug
    slug="$(basename "$d" -switch)"
    [ -d "$ryu_sd/$slug/config" ] || continue
    for f in coop_probe settings_menu_script dump_ui_draws hud_tune.ini timeline.json extra_args.txt replay_in.state replay_out.state file_read_delay_ms use_system_language deko3d_swapchain_images; do
      if [ -e "$ryu_sd/$slug/config/$f" ]; then
        echo "  STALE: $ryu_sd/$slug/config/$f"
        stale=$((stale + 1))
      fi
    done
  done
  [ "$stale" -eq 0 ] && echo "  OK: no stale dev overrides on Ryujinx SD"
  echo "--- Staged dev NRO freshness ---"
  for d in "$ROOT"/*-switch; do
    [ -d "$d" ] || continue
    local slug
    slug="$(basename "$d" -switch)"
    resolve_builder "$slug"
    local sd_nro="$ryu_sd/$slug/${slug}.nro"
    if [ -f "$BUILDER_OUT_EMU" ] && [ -f "$sd_nro" ]; then
      if [ "$BUILDER_OUT_EMU" -nt "$sd_nro" ]; then
        echo "  NOTE: $slug staged dev NRO is newer than Ryujinx SD (run-ryujinx.sh will refresh automatically)"
      else
        echo "  OK: $slug Ryujinx SD NRO is up to date with staged dev NRO"
      fi
    elif [ -f "$BUILDER_OUT_EMU" ]; then
      echo "  OK: $slug staged dev NRO present ($BUILDER_OUT_EMU)"
    fi
  done
  echo "--- Shared ccache & PCH parity ---"
  podman exec starboard-dev-builder sh -c 'CCACHE_DIR=/devbuild/ccache ccache -s | grep -E "Hits:|Cache size"' 2>/dev/null || true
  local pch_vals=""
  for repo_dir in "$ROOT"/*-switch; do
    [ -d "$repo_dir" ] || continue
    local slug
    slug="$(basename "$repo_dir" -switch)"
    resolve_builder "$slug"
    podman ps --format '{{.Names}}' | grep -qx "$BUILDER_CONTAINER" || continue
    for d in "$BUILDER_EMU_DIR" "$BUILDER_CON_DIR"; do
      podman exec "$BUILDER_CONTAINER" test -f "$d/CMakeCache.txt" || continue
      local v cc
      v=$(podman exec "$BUILDER_CONTAINER" sh -c "sed -n 's/^STARBOARD_ENABLE_PCH:BOOL=//p' '$d/CMakeCache.txt' 2>/dev/null || echo UNSET")
      cc=$(podman exec "$BUILDER_CONTAINER" sh -c "sed -n 's/^CMAKE_CXX_COMPILER_LAUNCHER:.*=//p' '$d/CMakeCache.txt' 2>/dev/null || echo NONE")
      printf "  pch %-22s %-32s pch=%-5s launcher=%s\n" "$BUILDER_CONTAINER" "$d" "${v:-UNSET}" "${cc:-NONE}"
      pch_vals="${pch_vals}${v:-UNSET} "
    done
  done
  local uniq_pch
  uniq_pch=$(printf '%s\n' $pch_vals | sort -u | grep -v '^$' | wc -l | tr -d ' ')
  if [ "${uniq_pch:-0}" -gt 1 ]; then
    echo "  WARN: STARBOARD_ENABLE_PCH differs across Switch build dirs (hurts ccache sharing; run 'starboard-dev.sh pch on')"
  fi
}

hygiene() {
  echo "=== Starboard Cross-Repo Hygiene Gate ==="
  doctor
  echo "--- Kit & Python tests (privacy/ASCII/tooling) ---"
  run_tests kit
  echo "--- Tracked host-path leak scan ---"
  local leaks=0
  local repos=("starboard-recomp" "starboard-ctr")
  for d in "$ROOT"/*-switch; do
    [ -d "$d/.git" ] && repos+=("$(basename "$d")")
  done
  for repo in "${repos[@]}"; do
    if [ -d "$ROOT/$repo/.git" ]; then
      local hits
      hits=$({ git -C "$ROOT/$repo" grep -I -n -E '(/Users/[A-Za-z0-9_.-]+|C:\\Users\\[A-Za-z0-9_.-]+)' -- . ':!tools/dev/starboard-dev.sh' ':!kit/test_kit.py' 2>/dev/null || true; } | wc -l | tr -d ' ')
      printf "  repo %-18s host_path_hits=%s\n" "$repo" "$hits"
      leaks=$((leaks + hits))
    fi
  done
  if [ "$leaks" -gt 0 ]; then
    echo "error: detected $leaks tracked host-path references" >&2
    exit 1
  fi
  echo "--- Port C++ pure-ASCII source check ---"
  python3 - "$ROOT" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
bad = []
for repo in sorted(root.glob("*-switch")):
    for sub in ("src", "tests"):
        d = repo / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.suffix not in (".h", ".hpp", ".cpp", ".c"):
                continue
            raw = p.read_bytes()
            non_ascii = [i for i, b in enumerate(raw) if b >= 128]
            if non_ascii:
                bad.append((p.relative_to(root), len(non_ascii)))
for rel, cnt in bad:
    print(f"  NON-ASCII: {rel} ({cnt} byte(s))", file=sys.stderr)
if bad:
    sys.exit(1)
print("  OK: all port src/ and tests/ C++ files are pure ASCII")
PY
  echo "=== Hygiene gate PASSED ==="
}

case "$cmd" in
  build)         build_switch "$@" ;;
  compile-check) compile_check "$@" ;;
  test)            run_tests "$@" ;;
  gate)            run_gate "$@" ;;
  gate-scenarios)  gate_scenarios "$@" ;;
  bench-shaders)   bench_shaders "$@" ;;
  sync-all)        sync_all "$@" ;;
  deploy-switch)   deploy_switch "$@" ;;
  harvest-shaders) harvest_shaders "$@" ;;
  pull-session)    pull_session "$@" ;;
  analyze-logs)    analyze_logs "$@" ;;
  push-hw)         push_hw "$@" ;;
  pull-hw)         pull_hw "$@" ;;
  verify)          verify_port "$@" ;;
  check-elf)       check_elf "$@" ;;
  bench-tu)        bench_tu "$@" ;;
  pch)             toggle_pch "$@" ;;
  ccache)          manage_ccache "$@" ;;
  doctor)          doctor ;;
  hygiene)         hygiene ;;
  *)
    sed -n '2,28p' "$0"
    ;;
esac
