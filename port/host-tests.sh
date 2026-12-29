#!/usr/bin/env bash
# Host (Linux) build and run of the tests that need no game dump.
#
#   port/host-tests.sh                 configure, build and run the single-screen tests
#   port/host-tests.sh --all           also build and run the neighbouring host tests
#   port/host-tests.sh --wiring        also syntax-check the window wiring files (see below)
#   BUILD=/path port/host-tests.sh     build directory (default ~/build-host, outside the repository)
#
# Written on Ubuntu 24.04 in a cloud session (2026-11-26). Packages it needed:
#   apt-get install libsdl2-dev nlohmann-json3-dev libtinyxml2-dev libspdlog-dev libvulkan-dev \
#       libzip-dev zipcmp zipmerge ziptool libogg-dev libvorbis-dev libopus-dev libopusfile-dev \
#       libglew-dev libshaderc-dev glslang-tools glslc ccache
#   pip install 'cmake>=3.30,<4'      (only when the Vulkan renderer is on: NRI wants CMake 3.30)
#
# The Vulkan renderer is configured OFF here: its dependency (NRI) downloads zip
# archives from github.com at configure time, which that session's proxy refused.
# The tests below do not use it. On the laptop the normal build keeps it ON.
#
# The game executable (sm3dl_native_game) cannot be built without the C++ generated
# from the dump, and the window sources (sm3dl_native_a32_window*.cpp) are only added
# to that target when the generated code exists. --wiring compiles those files
# stand-alone (-fsyntax-only) with the game target's own flags and include paths.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BUILD=${BUILD:-$HOME/build-host}
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}
ALL=0 WIRING=0
for arg in "$@"; do
  case "$arg" in
    --all) ALL=1 ;;
    --wiring) WIRING=1 ;;
    *) echo "unknown option: $arg" >&2; exit 64 ;;
  esac
done

# Tests written for the single-screen and raw-copy work.
TESTS=(
  sm3dl_pica_vertex_program_cpu_tests
  ctr_single_screen_layout_tests
  ctr_single_screen_tests
  sm3dl_pica_raw_texture_copy_tests
  ctr_right_eye_skip_tests
  sm3dl_native_settings_menu_tests
  sm3dl_pica_draw_copy_equivalence_tests
  starboard_build_signature_tests
  starboard_shared_primitives_tests
)
# Existing tests of the code the single-screen and raw-copy work touches.
NEIGHBOURS=(
  sm3dl_native_pica_submission_tests
  sm3dl_native_pica_frontend_tests
  sm3dl_native_a32_input_tests
  sm3dl_deko3d_backend_tests
  gfx_deko3d_burst_recorder_tests
  sm3dl_native_pica_transfer_tests
  sm3dl_native_pica_program_descriptor_tests
  sm3dl_native_a32_process_tests
  sm3dl_native_a32_product_library_native_tests
  sm3dl_native_load_boost_tests
  sm3dl_native_load_cpu_boost_tests
  sm3dl_native_half_step_tests
  sm3dl_switch_thread_layout_tests
  sm3dl_native_pica_gx_worker_tests
  sm3dl_native_a32_ctr_host_tests
  sm3dl_native_a32_ctr_fs_tests
  sm3dl_game_language_tests
  sm3dl_native_pica_deferred_plan_tests
  sm3dl_native_offload_tests
  sm3dl_native_pica_vulkan_bridge_tests
  sm3dl_native_pica_visual_savestate_tests
  sm3dl_native_pica_weak_pairs_tests
  pica_fragment_lighting_memo_tests
  sm3dl_native_audio_mix_equivalence_tests
  sm3dl_startup_config_safety_tests
  sm3dl_switch_loading_screen_tests
  sm3dl_switch_elf_loader_tests
  sm3dl_switch_updater_tests
  sm3dl_pica_texture_predecode_tests
  sm3dl_pica_etc1_transcode_tests
  sm3dl_pica_ui_upscale_tests
)

mkdir -p "$BUILD"
# The runtime's CMake downloads stb_image.h from github.com/<repo>/raw/..., which a
# restrictive proxy may refuse; the same pinned file is served by
# raw.githubusercontent.com. CMake skips its own download when the file exists.
STB="$BUILD/_deps/stb/stb_image.h"
STB_SHA256=c54b15a689e6a1f32c75e2ec23afa442e3e0e37e894b73c1974d08679b20dd5c
check_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    echo "$1  $2" | sha256sum -c --quiet -
  else
    echo "$1  $2" | shasum -a 256 -c --quiet -
  fi
}
if [ ! -f "$STB" ]; then
  mkdir -p "$(dirname "$STB")"
  if curl -fsS -o "$STB.part" \
      "https://raw.githubusercontent.com/nothings/stb/0bc88af4de5fb022db643c2d8e549a0927749354/stb_image.h" &&
     check_sha256 "$STB_SHA256" "$STB.part"; then
    mv "$STB.part" "$STB"
  else
    rm -f "$STB.part"   # let CMake try its own download
  fi
fi

LAUNCHER=()
command -v ccache >/dev/null && LAUNCHER=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache)
if [ ! -f "$BUILD/build.ninja" ]; then
  cmake -S "$REPO" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Debug \
    "-DCMAKE_CXX_FLAGS_DEBUG=-O1 -g0" "-DCMAKE_C_FLAGS_DEBUG=-O1 -g0" "${LAUNCHER[@]}" \
    -DSM3DL_ENABLE_VULKAN_RENDERER=OFF \
    -DTHREE_DS_RECOMP_ENABLE_SSSR=OFF -DTHREE_DS_RECOMP_ENABLE_CACAO=OFF \
    > "$BUILD/configure.log" 2>&1 || { tail -30 "$BUILD/configure.log"; exit 1; }
fi

BUILD_TARGETS=()
if [ "$ALL" = 1 ]; then
  TESTS+=("${NEIGHBOURS[@]}")
  # Compiles gfx_opengl_pica.cpp and the rest of the runtime library without the dump.
  BUILD_TARGETS+=(three_ds_recomp_runtime)
fi
ninja -C "$BUILD" -j "$JOBS" "${TESTS[@]}" "${BUILD_TARGETS[@]}" > "$BUILD/build.log" 2>&1 || { grep -vE '^\[' "$BUILD/build.log" | tail -60; exit 1; }

failed=0
for test in "${TESTS[@]}"; do
  if "$BUILD/$test" > "$BUILD/$test.log" 2>&1; then
    echo "  ok    $test"
  else
    echo "  FAIL  $test"; tail -5 "$BUILD/$test.log" | sed 's/^/        /'; failed=1
  fi
done
if [ -f "$REPO/port/mac-ab-bench.sh" ]; then
  if bash "$REPO/port/mac-ab-bench.sh" --self-test > "$BUILD/mac_ab_bench_tests.log" 2>&1; then
    echo "  ok    mac-ab-bench.sh --self-test"
  else
    echo "  FAIL  mac-ab-bench.sh --self-test"; tail -10 "$BUILD/mac_ab_bench_tests.log" | sed 's/^/        /'; failed=1
  fi
fi
if python3 "$REPO/port/patch-switch-libgcc-unwind.py" --self-test > "$BUILD/patch_switch_libgcc_unwind_tests.log" 2>&1; then
  echo "  ok    patch-switch-libgcc-unwind.py --self-test"
else
  echo "  FAIL  patch-switch-libgcc-unwind.py --self-test"; tail -10 "$BUILD/patch_switch_libgcc_unwind_tests.log" | sed 's/^/        /'; failed=1
fi
if python3 "$REPO/kit/test_kit.py" > "$BUILD/kit_tests.log" 2>&1; then
  echo "  ok    kit/test_kit.py"
else
  echo "  FAIL  kit/test_kit.py"; tail -10 "$BUILD/kit_tests.log" | sed 's/^/        /'; failed=1
fi
# The generated code's struct offsets (Rust abi.rs, C++ static_asserts, and TestMemoryTranslatorOffsets agree, B54).
if (cd "$REPO/tools/sm3dl/native_a32_runtime" && python3 -m unittest discover -s . -p 'test_*.py') > "$BUILD/aot_python_tests.log" 2>&1; then
  echo "  ok    native_a32_runtime ABI offset tests ($(grep -o 'Ran [0-9]* tests' "$BUILD/aot_python_tests.log")$(grep -o 'skipped=[0-9]*' "$BUILD/aot_python_tests.log" | sed 's/^/, /; s/$/: no starboard-recomp checkout/'))"
else
  echo "  FAIL  native_a32_runtime ABI offset tests"; tail -15 "$BUILD/aot_python_tests.log" | sed 's/^/        /'; failed=1
fi
if command -v cargo >/dev/null 2>&1 && [ -f "$REPO/tools/sm3dl/native_a32_runtime/rust_aot/Cargo.toml" ]; then
  if cargo test --manifest-path "$REPO/tools/sm3dl/native_a32_runtime/rust_aot/Cargo.toml" > "$BUILD/rust_aot_tests.log" 2>&1; then
    echo "  ok    rust_aot & starboard_kit_tools (cargo test: menu defaults, PICA shaders, release manifest, console log tools)"
  else
    echo "  FAIL  rust_aot (cargo test)"; tail -15 "$BUILD/rust_aot_tests.log" | sed 's/^/        /'; failed=1
  fi
fi

if [ "$WIRING" = 1 ]; then
  # The compile command of a source that is always part of sm3dl_native_game.
  ninja -C "$BUILD" -t commands sm3dl_native_game > "$BUILD/game-commands.txt"
  COMMAND=$(grep -m1 'sm3dl_game_language.cpp' "$BUILD/game-commands.txt" |
            sed -e 's/^ccache //' -e 's/ -MD .*$//' || true)
  [ -n "$COMMAND" ] || { echo "cannot find the game target's compile command" >&2; exit 1; }
  for file in sm3dl_native_a32_window.cpp sm3dl_native_a32_window_setup.cpp \
              sm3dl_native_a32_window_frame.cpp sm3dl_native_a32_window_input.cpp \
              sm3dl_native_a32_window_savestate.cpp sm3dl_native_a32_candidate_dispatch.cpp; do
    if (cd "$BUILD" && eval "$COMMAND -DSM3DL_NATIVE_A32_WINDOW_AVAILABLE=1 \
          -fsyntax-only \
          $REPO/tools/sm3dl/native_game_runtime/$file") > "$BUILD/syntax-$file.log" 2>&1; then
      echo "  ok    syntax $file"
    else
      echo "  FAIL  syntax $file"; grep -E 'error' "$BUILD/syntax-$file.log" | head -10 | sed 's/^/        /'; failed=1
    fi
  done
  for file in sm3dl_native_a32_window_setup.cpp sm3dl_native_a32_candidate_dispatch.cpp; do
    if (cd "$BUILD" && eval "$COMMAND -DSM3DL_NATIVE_A32_WINDOW_AVAILABLE=1 \
          -DSM3DL_WHOLE_AOT_PRODUCT_MODE=1 -fsyntax-only \
          $REPO/tools/sm3dl/native_game_runtime/$file") > "$BUILD/syntax-product-$file.log" 2>&1; then
      echo "  ok    syntax-product $file"
    else
      echo "  FAIL  syntax-product $file"; grep -E 'error' "$BUILD/syntax-product-$file.log" | head -10 | sed 's/^/        /'; failed=1
    fi
  done
fi
exit "$failed"
