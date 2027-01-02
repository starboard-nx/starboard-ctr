#!/usr/bin/env bash
# port/fast-switch-dev.sh: ultra-fast incremental Switch developer build loop
# (designed for Apple Silicon Mac mini M4 Pro and Linux dev workstations).
#
# Why this exists:
#   - Accepts a raw decrypted dump (.3ds/.cci/.cia/.cxi) OR an extracted folder.
#   - Extracts once via host-native Rust starboard-kit-tools (<0.5 s, zero Rosetta).
#   - Keeps a persistent Switch CMake+Ninja build tree (OUT_DIR/build) AND cached
#     direct ELF64 .o AOT shards (OUT_DIR/aot) compiled natively on all host cores.
#   - Editing 1 C++ runtime/renderer file recompiles ONLY that 1 .cpp + direct-links
#     the cached .o shards (no 6-min prebuilt rebuild, no 108 MB ar archive!) -> ~3-5 s!
#   - Editing Rust AOT codegen rebuilds sm3dl-aot-gen incrementally (~1.5 s), re-emits
#     all 17,876 functions natively (~0.4-0.8 s on M4 Pro!), and links in ~3 s!
#   - Stages a complete playable SD card folder (OUT_DIR/sd/switch/sm3dl/) including
#     game files, process manifest, resources.o2r, and non-destructive default configs.
#
# Usage:
#   port/fast-switch-dev.sh <DUMP_FILE_OR_DIR> [OUT_DIR]
#
# Options (env vars):
#   FORCE_AOT=1            Force re-running sm3dl-aot-gen (auto when Rust binary changes)
#   REBUILD_RUST=0         Skip incremental `cargo build --release` check
#   USE_NATIVE_DEVKITPRO=0 Force containerized devkitA64 even if DEVKITPRO is installed
#   SEND_TO=auto|IP        Push built sm3dl.nro straight to the Switch via kit/send.sh
#   RUN_RYUJINX=SECONDS    On macOS, launch port/mac-ryujinx-test.sh after building
#   SWITCH_HEAP_MB=0       Heap size in MiB (0 = all console RAM; 1024/2048 for emulator)
#   JOBS=N                 Ninja parallelism (default: auto)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(dirname "$HERE")

abs_existing() {
  local target=$1
  while [ -L "$target" ]; do
    local dir link
    dir=$(cd -P "$(dirname "$target")" && pwd -P)
    link=$(readlink "$target")
    case "$link" in
      /*) target=$link ;;
      *)  target=$dir/$link ;;
    esac
  done
  if [ -d "$target" ]; then
    (cd -P "$target" && pwd -P)
  else
    printf '%s/%s\n' "$(cd -P "$(dirname "$target")" && pwd -P)" "$(basename "$target")"
  fi
}

hash_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

DUMP_ARG=${1:?usage: port/fast-switch-dev.sh <DUMP_FILE_OR_DIR> [OUT_DIR]}
OUT_DIR=${2:-"$REPO/../sm3dl-switch-dev"}
[ -e "$DUMP_ARG" ] || { echo "error: no such dump file or folder: $DUMP_ARG" >&2; exit 2; }
DUMP_SRC=$(abs_existing "$DUMP_ARG")
mkdir -p "$OUT_DIR"
OUT_DIR=$(cd "$OUT_DIR" && pwd -P)

T0=$(date +%s)
elapsed() { echo "$(( $(date +%s) - T0 ))s"; }
HOST_CPUS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)

# 1. Host-native Rust AOT compiler + kit tools (Apple Silicon arm64 / Linux native cores)
RUST_WS="$REPO/tools/sm3dl/native_a32_runtime/rust_aot"
AOT_BIN="$RUST_WS/target/release/sm3dl-aot-gen"
KIT_TOOLS_BIN="$RUST_WS/target/release/starboard-kit-tools"
if [ "${REBUILD_RUST:-1}" != "0" ] && command -v cargo >/dev/null 2>&1; then
  cargo build --release --quiet --manifest-path "$RUST_WS/Cargo.toml" \
    --bin sm3dl-aot-gen --bin starboard-kit-tools
fi
[ -x "$AOT_BIN" ] || {
  echo "error: missing $AOT_BIN (install cargo/rustc or run kit/build-rust-aot.sh)" >&2
  exit 1
}

# 2. Extract raw dump (.3ds/.cci/.cia/.cxi) once natively if needed (stamp-cached).
# Set ANY_TITLE=1 when bringing up another 3DS title outside kit/supported.json.
EXTRACT_ARGS=(--supported "$REPO/kit/supported.json")
AOT_EXTRA_ARGS=()
if [ "${ANY_TITLE:-0}" = "1" ]; then
  EXTRACT_ARGS=(--allow-any)
  AOT_EXTRA_ARGS=(--no-sm3dl-defaults)
fi
GAME_DIR=""
if [ -d "$DUMP_SRC" ]; then
  for req in code.bin exheader.bin romfs.bin; do
    [ -f "$DUMP_SRC/$req" ] || { echo "error: missing $DUMP_SRC/$req" >&2; exit 2; }
  done
  if [ -f "$DUMP_SRC/icon.jpg" ] && [ -f "$DUMP_SRC/title.txt" ] && [ -d "$DUMP_SRC/exefs" ]; then
    GAME_DIR="$DUMP_SRC"
  else
    GAME_DIR="$OUT_DIR/game"
    mkdir -p "$GAME_DIR"
    if [ -x "$KIT_TOOLS_BIN" ] && [ -d "$DUMP_SRC/exefs" ]; then
      echo "[+$(elapsed)] Checking/staging dump folder via native starboard-kit-tools..."
      "$KIT_TOOLS_BIN" extract-dump "${EXTRACT_ARGS[@]}" "$DUMP_SRC" "$GAME_DIR"
    else
      GAME_DIR="$DUMP_SRC"
    fi
  fi
else
  GAME_DIR="$OUT_DIR/game"
  mkdir -p "$GAME_DIR"
  echo "[+$(elapsed)] Extracting dump natively via starboard-kit-tools..."
  if [ -x "$KIT_TOOLS_BIN" ]; then
    "$KIT_TOOLS_BIN" extract-dump "${EXTRACT_ARGS[@]}" "$DUMP_SRC" "$GAME_DIR"
  else
    python3 -I "$REPO/kit/extract_dump.py" "$DUMP_SRC" "$GAME_DIR"
  fi
fi

NRO_TITLE="Super Mario 3D Land"
[ -f "$GAME_DIR/title.txt" ] && NRO_TITLE=$(cat "$GAME_DIR/title.txt")
NRO_ICON="$REPO/res/switch/icon.jpg"
[ -f "$GAME_DIR/icon.jpg" ] && NRO_ICON="$GAME_DIR/icon.jpg"

# 3. Re-emit direct ELF64 .o shards natively on host if code.bin or sm3dl-aot-gen changed.
AOT_DIR="$OUT_DIR/aot"
mkdir -p "$AOT_DIR"
SHARDS="${WHOLE_AOT_SHARDS:-16}"
SAMPLE_PROF=0
case "${SM3DL_AOT_SAMPLE_PROFILE:-}" in
  1|true|TRUE|yes|YES|on|ON) SAMPLE_PROF=1; AOT_EXTRA_ARGS+=(--aot-sample-profile) ;;
esac
NO_WCACHE=0
case "${SM3DL_AOT_NO_WCACHE:-}" in
  1|true|TRUE|yes|YES|on|ON) NO_WCACHE=1; AOT_EXTRA_ARGS+=(--no-wcache) ;;
esac
ZA_OUTLINE=0
case "${SM3DL_AOT_ZA_OUTLINE:-}" in
  1|true|TRUE|yes|YES|on|ON) ZA_OUTLINE=1 ;;
esac
case "${SM3DL_AOT_NO_ZA_OUTLINE:-}" in
  1|true|TRUE|yes|YES|on|ON) ZA_OUTLINE=0 ;;
esac
if [ "$ZA_OUTLINE" = "1" ]; then
  AOT_EXTRA_ARGS+=(--za-outline)
fi
AOT_STAMP="$(hash_file "$AOT_BIN"):$(hash_file "$GAME_DIR/code.bin"):${SHARDS}:${ANY_TITLE:-0}:${SAMPLE_PROF}:${NO_WCACHE}:za${ZA_OUTLINE}"
if [ "${FORCE_AOT:-0}" = "1" ] || [ ! -f "$AOT_DIR/sm3dl_whole_aot_generated.cpp" ] || \
   [ "$(cat "$AOT_DIR/.dev-stamp" 2>/dev/null || true)" != "$AOT_STAMP" ]; then
  echo "[+$(elapsed)] Emitting ELF64 .o shards natively ($HOST_CPUS host threads, $SHARDS shards, sample_profile=$SAMPLE_PROF, wcache=$((1-NO_WCACHE)), za_outline=$ZA_OUTLINE)..."
  "$AOT_BIN" --code "$GAME_DIR/code.bin" --exheader "$GAME_DIR/exheader.bin" \
    --profile title --write-program-dir "$OUT_DIR" \
    --shards "$SHARDS" --jobs "$HOST_CPUS" \
    ${AOT_EXTRA_ARGS[@]+"${AOT_EXTRA_ARGS[@]}"} \
    --out-dir "$AOT_DIR"
  printf '%s\n' "$AOT_STAMP" > "$AOT_DIR/.dev-stamp"
else
  echo "[+$(elapsed)] Rust ELF64 .o shards up to date (set FORCE_AOT=1 to regenerate)."
fi

# 4. Pick native DEVKITPRO (zero Docker/Rosetta on Apple Silicon macOS & Linux!) or container.
BUILD_DIR="$OUT_DIR/build"
mkdir -p "$BUILD_DIR/sem_registro_a32" "$OUT_DIR/sd/switch/sm3dl"

COMMIT=$(git -C "$REPO" rev-parse --short=7 HEAD 2>/dev/null || echo dev)
VERSION="0.1.0-${COMMIT}"
HEAP_MB="${SWITCH_HEAP_MB:-0}"
JOBS="${JOBS:-$HOST_CPUS}"

NATIVE_DKP="${DEVKITPRO:-}"
if [ -z "$NATIVE_DKP" ] && [ -d /opt/devkitpro ]; then
  NATIVE_DKP=/opt/devkitpro
fi

if [ "${USE_NATIVE_DEVKITPRO:-1}" != "0" ] && [ -n "$NATIVE_DKP" ] && \
   [ -x "$NATIVE_DKP/devkitA64/bin/aarch64-none-elf-g++" ] && [ -f "$NATIVE_DKP/cmake/Switch.cmake" ]; then
  export DEVKITPRO="$NATIVE_DKP"
  export PATH="$DEVKITPRO/devkitA64/bin:$DEVKITPRO/tools/bin:$DEVKITPRO/portlibs/switch/bin:$PATH"
  echo "[+$(elapsed)] Using native DEVKITPRO=$DEVKITPRO ($JOBS jobs)..."
  if command -v sha256sum >/dev/null 2>&1; then
    UAM_STAMP=$(cat "$REPO/tools/sm3dl/uam/fetch-uam.sh" \
                    "$REPO/tools/sm3dl/uam/uam-switch-library.patch" \
                    "$REPO/tools/sm3dl/uam/uam-switch-perf.patch" \
                    "$REPO/tools/sm3dl/uam/switch-cross.ini" \
                    "$REPO/tools/sm3dl/uam/build-uam-inside.sh" | sha256sum | awk '{print $1}')
  else
    UAM_STAMP=$(cat "$REPO/tools/sm3dl/uam/fetch-uam.sh" \
                    "$REPO/tools/sm3dl/uam/uam-switch-library.patch" \
                    "$REPO/tools/sm3dl/uam/uam-switch-perf.patch" \
                    "$REPO/tools/sm3dl/uam/switch-cross.ini" \
                    "$REPO/tools/sm3dl/uam/build-uam-inside.sh" | shasum -a 256 | awk '{print $1}')
  fi
  if [ ! -s "$OUT_DIR/uam/lib/libuam.a" ] || [ "$(cat "$OUT_DIR/uam/.uam-stamp" 2>/dev/null || true)" != "$UAM_STAMP" ]; then
    bash "$REPO/tools/sm3dl/uam/fetch-uam.sh" "$OUT_DIR/uam-src"
    bash "$REPO/tools/sm3dl/uam/build-uam-inside.sh" "$OUT_DIR/uam-src" "$OUT_DIR/uam-build" "$OUT_DIR/uam"
    printf '%s\n' "$UAM_STAMP" > "$OUT_DIR/uam/.uam-stamp"
  fi
  CMAKE_CFG_STAMP="${HEAP_MB}:${SHARDS}"
  if [ ! -f "$BUILD_DIR/build.ninja" ] || [ "$(cat "$BUILD_DIR/.cfg-stamp" 2>/dev/null || true)" != "$CMAKE_CFG_STAMP" ]; then
    KT_CMAKE_ARGS=()
    [ -x "$KIT_TOOLS_BIN" ] && KT_CMAKE_ARGS=(-DSM3DL_KIT_TOOLS_BIN="$KIT_TOOLS_BIN")
    if [ "${STARBOARD_NO_CCACHE:-0}" != "1" ] && command -v ccache >/dev/null 2>&1; then
      KT_CMAKE_ARGS+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
    fi
    cmake -S "$REPO" -B "$BUILD_DIR" -G Ninja \
      -DCMAKE_TOOLCHAIN_FILE="$DEVKITPRO/cmake/Switch.cmake" \
      -DCMAKE_BUILD_TYPE=Release \
      -DSM3DL_ENABLE_VULKAN_RENDERER=OFF -DSM3DL_WHOLE_AOT_PRODUCT_MODE=OFF -DSM3DL_DIRECT_AOT_PLUGIN=OFF \
      -DSM3DL_REQUIRE_WHOLE_AOT=ON -DSM3DL_REBUILD_WHOLE_AOT=ON -DSM3DL_REGENERATE_WHOLE_AOT=OFF \
      -DSM3DL_WHOLE_AOT_LEAN_STATS=ON -DSM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS=OFF \
      -DSM3DL_WHOLE_AOT_PROFILE_MODE=none -DSM3DL_WHOLE_AOT_THINLTO=OFF \
      -DSM3DL_WHOLE_AOT_GENERATED_DIR="$AOT_DIR" \
      -DSM3DL_WHOLE_AOT_PROGRAM="$OUT_DIR/aot_program.json" \
      -DSM3DL_WHOLE_AOT_SELECTION="$OUT_DIR/functions.json" \
      -DSM3DL_WHOLE_AOT_CODE_BIN="$GAME_DIR/code.bin" \
      -DSM3DL_WHOLE_AOT_EXHEADER="$GAME_DIR/exheader.bin" \
      -DSM3DL_A32_AOT_GENERATED_DIR="$BUILD_DIR/sem_registro_a32" \
      -DSM3DL_UAM_DIR="$OUT_DIR/uam" \
      -DSM3DL_SWITCH_HEAP_MB="$HEAP_MB" \
      -DSM3DL_SWITCH_NRO_NAME="$NRO_TITLE" \
      -DSM3DL_SWITCH_NRO_AUTHOR="sm3dl dev" \
      -DSM3DL_SWITCH_NRO_ICON="$NRO_ICON" \
      -DSM3DL_SWITCH_NRO_VERSION="$VERSION" \
      "${KT_CMAKE_ARGS[@]}"
    printf '%s\n' "$CMAKE_CFG_STAMP" > "$BUILD_DIR/.cfg-stamp"
  fi
  ninja -C "$BUILD_DIR" -j"$JOBS" sm3dl_native_game_nro
else
  # Containerized devkitA64 (works out of the box on macOS Apple Silicon & Linux)
  C=""
  USERNS=""
  for cand in "${CONTAINER_ENGINE:-}" podman docker; do
    [ -n "$cand" ] || continue
    if command -v "$cand" >/dev/null 2>&1 && "$cand" info >/dev/null 2>&1; then
      C=$cand
      if [ "$cand" = "podman" ]; then USERNS="--userns=keep-id"; else USERNS="--user $(id -u):$(id -g)"; fi
      break
    fi
  done
  [ -n "$C" ] || { echo "error: need native DEVKITPRO (/opt/devkitpro) or running podman/docker" >&2; exit 1; }

  KIT="$REPO/kit"
  if command -v sha256sum >/dev/null 2>&1; then
    KIT_HASH=$(cat "$KIT/Containerfile" "$KIT/fetch-deps.sh" | sha256sum | cut -c1-12)
  else
    KIT_HASH=$(cat "$KIT/Containerfile" "$KIT/fetch-deps.sh" | shasum -a 256 | cut -c1-12)
  fi
  HOST_ARCH=$(uname -m 2>/dev/null || echo x86_64)
  PLAT_ARGS=()
  # Native ARM64 container by default on ARM hosts (as kit/build.sh since 2026-12-08); KIT_NATIVE_ARM64=0 for the AMD64 one.
  if [ "${KIT_NATIVE_ARM64:-1}" = "1" ] && { [ "$HOST_ARCH" = "arm64" ] || [ "$HOST_ARCH" = "aarch64" ]; }; then
    IMAGE=${IMAGE:-sm3dl-kit:2-$KIT_HASH-arm64}
    if [ "${REBUILD_IMAGE:-0}" = "1" ] || ! "$C" image inspect "$IMAGE" >/dev/null 2>&1; then
      echo "[+$(elapsed)] Building native ARM64 kit container $IMAGE (zero Rosetta)..."
      "$C" build \
        --build-arg "BASE_IMAGE=docker.io/devkitpro/devkita64@sha256:645416b7ca52cbeccec64423d8a536e7f856521eceb964d4e7feeff54c5001f4" \
        -f "$KIT/Containerfile" -t "$IMAGE" "$KIT"
    fi
  else
    IMAGE=${IMAGE:-sm3dl-kit:2-$KIT_HASH}
    if ! "$C" image inspect "$IMAGE" >/dev/null 2>&1; then
      if "$C" image inspect sm3dl-kit:2 >/dev/null 2>&1; then
        IMAGE=sm3dl-kit:2
      else
        echo "error: build the kit container once via kit/build.sh first (or install native devkitPro)" >&2
        exit 1
      fi
    fi
    case "$HOST_ARCH" in
      x86_64|amd64) ;;
      *) PLAT_ARGS=(--platform linux/amd64) ;;
    esac
  fi
  CONTAINER_ICON="/repo/res/switch/icon.jpg"
  [ -f "$GAME_DIR/icon.jpg" ] && CONTAINER_ICON="/game/icon.jpg"
  echo "[+$(elapsed)] Building incrementally in $IMAGE ($JOBS jobs)..."
  "$C" run --rm ${PLAT_ARGS[@]+"${PLAT_ARGS[@]}"} $USERNS --security-opt label=disable \
    -v "$REPO:/repo:ro" -v "$GAME_DIR:/game:ro" -v "$OUT_DIR:/out" \
    -e HOME=/out/.home -e JOBS="$JOBS" -e HEAP_MB="$HEAP_MB" -e SHARDS="$SHARDS" -e VERSION="$VERSION" \
    -e NRO_TITLE="$NRO_TITLE" -e CONTAINER_ICON="$CONTAINER_ICON" \
    -e STARBOARD_NO_CCACHE="${STARBOARD_NO_CCACHE:-0}" \
    "$IMAGE" bash -lc '
set -euo pipefail
mkdir -p /out/.home /out/build/sem_registro_a32
DEPS=${SM3DL_DEPS_DIR:-/opt/sm3dl-deps}
UAM_STAMP=$(cat /repo/tools/sm3dl/uam/fetch-uam.sh \
                /repo/tools/sm3dl/uam/uam-switch-library.patch \
                /repo/tools/sm3dl/uam/uam-switch-perf.patch \
                /repo/tools/sm3dl/uam/switch-cross.ini \
                /repo/tools/sm3dl/uam/build-uam-inside.sh | sha256sum | awk "{print \$1}")
if [ ! -s /out/uam/lib/libuam.a ] || [ "$(cat /out/uam/.uam-stamp 2>/dev/null || true)" != "$UAM_STAMP" ]; then
  UAM_SOURCE_DIR="$DEPS/uam" bash /repo/tools/sm3dl/uam/fetch-uam.sh /out/uam-src
  bash /repo/tools/sm3dl/uam/build-uam-inside.sh /out/uam-src /out/uam-build /out/uam
  printf "%s\n" "$UAM_STAMP" > /out/uam/.uam-stamp
fi
CMAKE_CFG_STAMP="${HEAP_MB}:${SHARDS}"
if [ ! -f /out/build/build.ninja ] || [ "$(cat /out/build/.cfg-stamp 2>/dev/null || true)" != "$CMAKE_CFG_STAMP" ]; then
  EXTRA=()
  if [ "${STARBOARD_NO_CCACHE:-0}" != "1" ] && command -v ccache >/dev/null 2>&1; then
    export CCACHE_DIR="${CCACHE_DIR:-/out/ccache}"
    mkdir -p "$CCACHE_DIR"
    EXTRA+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
  fi
  if [ -d "$DEPS/imgui" ]; then
    PATCH=/repo/runtime/three_ds_recomp/cmake/dependencies/patches/imgui-fixes-and-config.patch
    PATCH_HASH=$(sha256sum "$PATCH" | awk "{print \$1}")
    if [ ! -f /out/deps/imgui/.patch-sha256 ] || [ "$(cat /out/deps/imgui/.patch-sha256)" != "$PATCH_HASH" ]; then
      rm -rf /out/deps/imgui
      mkdir -p /out/deps
      cp -a "$DEPS/imgui" /out/deps/imgui
      git -C /out/deps/imgui init -q && git -C /out/deps/imgui apply "$PATCH" && rm -rf /out/deps/imgui/.git
      printf "%s\n" "$PATCH_HASH" > /out/deps/imgui/.patch-sha256
    fi
    EXTRA+=(
      -DFETCHCONTENT_FULLY_DISCONNECTED=ON
      -DFETCHCONTENT_SOURCE_DIR_IMGUI=/out/deps/imgui
      -DFETCHCONTENT_SOURCE_DIR_THREADPOOL="$DEPS/threadpool"
      -DFETCHCONTENT_SOURCE_DIR_PRISM="$DEPS/prism"
      -DFETCHCONTENT_SOURCE_DIR_MONOCYPHER="$DEPS/monocypher"
      -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$DEPS/nlohmann_json"
      -DFETCHCONTENT_SOURCE_DIR_TINYXML2="$DEPS/tinyxml2"
      -DFETCHCONTENT_SOURCE_DIR_LIBZIP="$DEPS/libzip"
      -DFETCHCONTENT_SOURCE_DIR_SPDLOG="$DEPS/spdlog"
      -DFETCHCONTENT_SOURCE_DIR_ZSTD="$DEPS/zstd"
      -DSM3DL_STB_IMAGE_HEADER="$DEPS/stb/stb_image.h"
    )
  fi
  cmake -S /repo -B /out/build -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$DEVKITPRO/cmake/Switch.cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSM3DL_ENABLE_VULKAN_RENDERER=OFF -DSM3DL_WHOLE_AOT_PRODUCT_MODE=OFF -DSM3DL_DIRECT_AOT_PLUGIN=OFF \
    -DSM3DL_REQUIRE_WHOLE_AOT=ON -DSM3DL_REBUILD_WHOLE_AOT=ON -DSM3DL_REGENERATE_WHOLE_AOT=OFF \
    -DSM3DL_WHOLE_AOT_LEAN_STATS=ON -DSM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS=OFF \
    -DSM3DL_WHOLE_AOT_PROFILE_MODE=none -DSM3DL_WHOLE_AOT_THINLTO=OFF \
    -DSM3DL_WHOLE_AOT_GENERATED_DIR=/out/aot \
    -DSM3DL_WHOLE_AOT_PROGRAM=/out/aot_program.json \
    -DSM3DL_WHOLE_AOT_SELECTION=/out/functions.json \
    -DSM3DL_WHOLE_AOT_CODE_BIN=/game/code.bin \
    -DSM3DL_WHOLE_AOT_EXHEADER=/game/exheader.bin \
    -DSM3DL_A32_AOT_GENERATED_DIR=/out/build/sem_registro_a32 \
    -DSM3DL_UAM_DIR=/out/uam \
    -DSM3DL_SWITCH_HEAP_MB="$HEAP_MB" \
    -DSM3DL_SWITCH_NRO_NAME="$NRO_TITLE" \
    -DSM3DL_SWITCH_NRO_AUTHOR="sm3dl dev" \
    -DSM3DL_SWITCH_NRO_ICON="$CONTAINER_ICON" \
    -DSM3DL_SWITCH_NRO_VERSION="$VERSION" \
    "${EXTRA[@]}"
  printf "%s\n" "$CMAKE_CFG_STAMP" > /out/build/.cfg-stamp
fi
ninja -C /out/build -j"$JOBS" sm3dl_native_game_nro
'
fi

# 5. Stage complete playable SD card folder (non-destructive to savedata/config).
SD="$OUT_DIR/sd/switch/sm3dl"
mkdir -p "$SD/game/exefs" "$SD/config" "$SD/savedata" "$SD/logs" "$SD/shadercache"
install -m 0644 "$BUILD_DIR/sm3dl_native_game.nro" "$SD/sm3dl.nro"
printf '%s\n' "$VERSION" > "$SD/version.txt"
{
  echo "version: $VERSION"
  echo "built: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "game code: Rust translator (sm3dl-aot-gen), object files; host-native fast-switch-dev"
  echo "translator: sm3dl-aot-gen run on the host, sha256 $( { sha256sum "$AOT_BIN" 2>/dev/null || shasum -a 256 "$AOT_BIN"; } | awk '{print $1}')"
  echo "plugin mode: 0"
  echo "prebuilt runtime: none (fast-switch-dev incremental build)"
} > "$SD/logs/build-info.txt"
for f in code.bin exheader.bin romfs.bin; do
  cmp -s "$GAME_DIR/$f" "$SD/game/$f" 2>/dev/null || install -m 0644 "$GAME_DIR/$f" "$SD/game/$f"
done
if [ -d "$GAME_DIR/exefs" ]; then
  for ef in "$GAME_DIR/exefs/"*; do
    [ -f "$ef" ] || continue
    bn=$(basename "$ef")
    cmp -s "$ef" "$SD/game/exefs/$bn" 2>/dev/null || install -m 0644 "$ef" "$SD/game/exefs/$bn"
  done
fi
if [ ! -f "$SD/game/sm3dl_native_process_manifest.json" ] || \
   [ "$SD/game/code.bin" -nt "$SD/game/sm3dl_native_process_manifest.json" ]; then
  if [ -x "$KIT_TOOLS_BIN" ]; then
    ( cd "$SD/game" && "$KIT_TOOLS_BIN" process-manifest --relative-paths \
        --exheader exheader.bin --code-bin code.bin --romfs-image romfs.bin \
        --exefs-dir exefs --output sm3dl_native_process_manifest.json >/dev/null )
  else
    ( cd "$SD/game" && python3 -E -s "$REPO/tools/sm3dl/native_a32_runtime/build_process_manifest.py" \
        --exheader exheader.bin --code-bin code.bin --romfs-image romfs.bin \
        --exefs-dir exefs --output sm3dl_native_process_manifest.json >/dev/null )
  fi
fi
if [ ! -f "$SD/resources.o2r" ] || \
   [ "$REPO/runtime/three_ds_recomp/src/fast/shaders/opengl/default.shader.glsl" -nt "$SD/resources.o2r" ]; then
  R_TMP=$(mktemp -d)
  mkdir -p "$R_TMP/shaders/opengl"
  install -m 0644 "$REPO/runtime/three_ds_recomp/src/fast/shaders/opengl/default.shader.glsl" "$R_TMP/shaders/opengl/"
  if command -v cmake >/dev/null 2>&1; then
    ( cd "$R_TMP" && cmake -E tar cf resources.o2r --format=zip shaders )
  elif command -v zip >/dev/null 2>&1; then
    ( cd "$R_TMP" && zip -qr resources.o2r shaders )
  fi
  [ -f "$R_TMP/resources.o2r" ] && install -m 0644 "$R_TMP/resources.o2r" "$SD/resources.o2r"
  rm -rf "$R_TMP"
fi
for f in "$REPO/kit/config-defaults/"*; do
  [ -e "$f" ] || continue
  [ -e "$SD/config/$(basename "$f")" ] || install -m 0644 "$f" "$SD/config/"
done

echo "[+$(elapsed)] Ready: $SD/sm3dl.nro ($(du -h "$SD/sm3dl.nro" | awk '{print $1}'))"

if [ -n "${RUN_RYUJINX:-}" ] && [ -x "$HERE/mac-ryujinx-test.sh" ]; then
  NRO="$SD/sm3dl.nro" SD_SRC="$SD" bash "$HERE/mac-ryujinx-test.sh" "$RUN_RYUJINX"
fi

if [ -n "${SEND_TO:-}" ]; then
  if [ "$SEND_TO" = "auto" ] || [ "$SEND_TO" = "1" ]; then
    exec bash "$REPO/kit/send.sh" "$OUT_DIR"
  else
    exec bash "$REPO/kit/send.sh" "$OUT_DIR" "$SEND_TO"
  fi
fi
