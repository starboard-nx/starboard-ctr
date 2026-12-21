#!/usr/bin/env bash
# Fast unified local developer CLI for Starboard (macOS host + Podman builders).
#
# Title-agnostic: works for `sm3dl` and any sibling `<slug>-switch` port repo
# with a matching `<slug>-dev-builder` Podman container.
#
# Usage:
#   starboard-dev.sh build <slug> [emu|console|both]      Build Switch NRO(s)
#   starboard-dev.sh test [ctr|<slug>|recomp|all]         Build & run host tests
#   starboard-dev.sh check-elf <slug> [emu|console]       Check ELF hygiene (0 FEAT_GCS, 0 host paths)
#   starboard-dev.sh ccache                               Show shared ccache stats
#   starboard-dev.sh pch <on|off>                         Toggle STARBOARD_ENABLE_PCH across Switch builders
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

build_switch() {
  local game="${1:?Usage: starboard-dev.sh build <slug> [emu|console|both]}"
  local variant="${2:-emu}"
  resolve_builder "$game"

  local dirs=()
  local outs=()
  case "$variant" in
    emu)     dirs=("$BUILDER_EMU_DIR"); outs=("$BUILDER_OUT_EMU") ;;
    console) dirs=("$BUILDER_CON_DIR"); outs=("$BUILDER_OUT_CON") ;;
    both)    dirs=("$BUILDER_EMU_DIR" "$BUILDER_CON_DIR"); outs=("$BUILDER_OUT_EMU" "$BUILDER_OUT_CON") ;;
    *)       echo "error: unknown variant '$variant' (expected emu, console, or both)" >&2; exit 2 ;;
  esac

  for i in "${!dirs[@]}"; do
    local bdir="${dirs[$i]}"
    local dest="${outs[$i]}"
    local t0 t1 dt
    t0=$(timer_now)
    echo "=== Building $game ($bdir) in $BUILDER_CONTAINER ==="
    podman exec "$BUILDER_CONTAINER" sh -c "CCACHE_DIR=/devbuild/ccache ninja -C '$bdir' sm3dl_native_game_nro"
    mkdir -p "$(dirname "$dest")"
    podman exec "$BUILDER_CONTAINER" cat "$bdir/starboard-ctr/sm3dl_native_game.nro" > "$dest"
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
    # Link port src/*.cpp only for tests that include the main hooks/menu headers
    # (standalone tests like *_cosmetics_tests.cpp do not define StarboardCtr stubs).
    if grep -q "RegisterTitleOverlayTexture\|TitleOverlay" "$tf" 2>/dev/null; then
      link_srcs=("${extra_srcs[@]:-}")
    fi
    local cmd_args=(clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror
      -I"$repo/src"
      -I"$ROOT/starboard-ctr/tools/sm3dl/native_game_runtime"
      -I"$ROOT/starboard-ctr/runtime/three_ds_recomp/include"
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
      podman exec starboard-dev-builder sh -c '
        set -e
        CCACHE_DIR=/devbuild/ccache ninja -C /devbuild/build-starboard-host \
          ctr_single_screen_layout_tests ctr_single_screen_tests ctr_docked_touch_nav_tests \
          ctr_right_eye_skip_tests ctr_widescreen_frustum_tests ctr_gateway_cheats_tests \
          ctr_game_font_tests ctr_layout_image_tests starboard_title_overlay_tests \
          ctr_dev_diagnostics_tests \
          sm3dl_hitch_recorder_tests sm3dl_native_settings_menu_tests sm3dl_deko3d_backend_tests \
          sm3dl_switch_elf_loader_tests sm3dl_switch_updater_tests sm3dl_switch_shader_precompile_tests
        for t in ctr_single_screen_layout_tests ctr_single_screen_tests ctr_docked_touch_nav_tests \
                 ctr_right_eye_skip_tests ctr_widescreen_frustum_tests ctr_gateway_cheats_tests \
                 ctr_game_font_tests ctr_layout_image_tests starboard_title_overlay_tests \
                 ctr_dev_diagnostics_tests \
                 sm3dl_hitch_recorder_tests sm3dl_native_settings_menu_tests sm3dl_deko3d_backend_tests \
                 sm3dl_switch_elf_loader_tests sm3dl_switch_updater_tests sm3dl_switch_shader_precompile_tests; do
          echo "--- $t ---"
          "/devbuild/build-starboard-host/$t"
        done
      '
      ;;
    recomp)
      (cd "$ROOT/starboard-recomp" && cargo test --workspace)
      ;;
    all)
      for d in "$ROOT"/*-switch; do
        [ -d "$d/tests" ] || continue
        local slug
        slug="$(basename "$d" -switch)"
        run_tests "$slug"
      done
      run_tests ctr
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
  while IFS= read -r c; do
    [ -n "$c" ] || continue
    while IFS= read -r d; do
      [ -n "$d" ] || continue
      echo "=== Setting STARBOARD_ENABLE_PCH=$val in $c:$d ==="
      podman exec "$c" cmake -S /game -B "$d" -DSTARBOARD_ENABLE_PCH="$val" >/dev/null
    done < <(podman exec "$c" sh -c 'ls -d /devbuild/build-*-emu-1g /devbuild/build-*-console-0 2>/dev/null || true')
  done < <(podman ps --format '{{.Names}}' | grep -- '-dev-builder$' || true)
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

case "$cmd" in
  build)     build_switch "$@" ;;
  test)      run_tests "$@" ;;
  check-elf) check_elf "$@" ;;
  pch)       toggle_pch "$@" ;;
  ccache)    podman exec starboard-dev-builder sh -c 'CCACHE_DIR=/devbuild/ccache ccache -s' ;;
  *)
    sed -n '2,12p' "$0"
    ;;
esac
