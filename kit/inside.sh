#!/usr/bin/env bash
# kit/inside.sh DUMP OUT: the whole build, inside the kit's container (kit/build.sh starts it).
# Writes OUT/sd/switch/sm3dl/ (copy OUT/sd/switch to the SD card's switch folder) and keeps its
# work in OUT/.work (delete it to start from scratch; a second run reuses what it can).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DUMP=$1; OUT=${2%/}; OUT=${OUT:-/}; JOBS=${JOBS:-$(nproc)}
DEPS=${SM3DL_DEPS_DIR:-/opt/sm3dl-deps}
ASM_MODE_ENV=${WHOLE_AOT_ASM_MODE:-}
# The default is the fastest build that keeps the full build's game speed: all game
# code compiled directly to AArch64 ELF64 object files by the Rust translator (sm3dl-aot-gen), no profile download.
# WHOLE_AOT_ASM_MODE=none emits portable C++ shards via sm3dl-aot-gen --emit-cpp.
KIT_DEFAULT_ASM_MODE="all"
PROFILE_ASM_MODE=""
if [ -f "$REPO/kit/profile/profile.json" ]; then
  PROFILE_ASM_MODE=$(python3 -I - "$REPO/kit/profile/profile.json" <<'PY'
import json, sys
opts = json.load(open(sys.argv[1], encoding="utf-8")).get("generator_options", [])
mode = ""
for i, opt in enumerate(opts):
    if opt == "--aarch64-asm-mode" and i + 1 < len(opts):
        mode = str(opts[i + 1])
    elif opt.startswith("--aarch64-asm-mode="):
        mode = opt.split("=", 1)[1]
print(mode)
PY
  )
fi
# PGO_DEFAULT_ASM_MODE is the mode of the profile's training build (none when profile.json names no mode).
PGO_DEFAULT_ASM_MODE=${PROFILE_ASM_MODE:-none}
ASM_MODE=${ASM_MODE_ENV:-${PROFILE_ASM_MODE:-$KIT_DEFAULT_ASM_MODE}}
case "$ASM_MODE" in
  none|all) ;;
  *) echo "unsupported WHOLE_AOT_ASM_MODE=$ASM_MODE (expected all or none)" >&2; exit 2 ;;
esac
HOT_SHARDS_OVERRIDE=${WHOLE_AOT_HOT_SHARDS:-}
MAX_HOT_FNS_OVERRIDE=${WHOLE_AOT_MAX_HOT_FUNCTIONS:-}
if [ -n "$HOT_SHARDS_OVERRIDE" ]; then
  case "$HOT_SHARDS_OVERRIDE" in *[!0-9]*) echo "invalid WHOLE_AOT_HOT_SHARDS: $HOT_SHARDS_OVERRIDE" >&2; exit 2 ;; esac
fi
if [ -n "$MAX_HOT_FNS_OVERRIDE" ]; then
  case "$MAX_HOT_FNS_OVERRIDE" in *[!0-9]*) echo "invalid WHOLE_AOT_MAX_HOT_FUNCTIONS: $MAX_HOT_FNS_OVERRIDE" >&2; exit 2 ;; esac
fi
COLD_OPT_CHECK=${WHOLE_AOT_COLD_OPT_LEVEL:-Og}
case "$COLD_OPT_CHECK" in
  none|Og|O1|Os|O0) ;;
  *) echo "unsupported WHOLE_AOT_COLD_OPT_LEVEL=$COLD_OPT_CHECK (expected none, Og, O1, Os, or O0)" >&2; exit 2 ;;
esac
if [ -n "${WHOLE_AOT_COLD_SHARD_START:-}" ]; then
  case "$WHOLE_AOT_COLD_SHARD_START" in *[!0-9]*) echo "invalid WHOLE_AOT_COLD_SHARD_START: $WHOLE_AOT_COLD_SHARD_START" >&2; exit 2 ;; esac
fi

W=$OUT/.work; mkdir -p "$W/home"
A32=$REPO/tools/sm3dl/native_a32_runtime
STARBOARD_TITLE_NAME=${STARBOARD_TITLE_NAME:-Super Mario 3D Land}
STARBOARD_TITLE_SLUG=${STARBOARD_TITLE_SLUG:-sm3dl}
STARBOARD_SD_DIR=${STARBOARD_SD_DIR:-switch/$STARBOARD_TITLE_SLUG}
STARBOARD_NRO_NAME=${STARBOARD_NRO_NAME:-$STARBOARD_TITLE_SLUG.nro}
STARBOARD_PLUGIN_NAME=${STARBOARD_PLUGIN_NAME:-${STARBOARD_TITLE_SLUG}_title_aot.so}
STARBOARD_MANIFEST_NAME=${STARBOARD_MANIFEST_NAME:-${STARBOARD_TITLE_SLUG}_native_process_manifest.json}
if [ -f "$REPO/kit/ui.sh" ]; then
  # shellcheck source=kit/ui.sh
  . "$REPO/kit/ui.sh"
fi
if [ "${STARBOARD_BANNER_SHOWN:-0}" != "1" ] && type sb_banner >/dev/null 2>&1; then
  sb_banner "$STARBOARD_TITLE_NAME" "Switch Build Kit"
fi
T0=$(date +%s)
fmt_elapsed() {
  local dt=$(( $(date +%s) - T0 ))
  printf '%dm %02ds' $(( dt / 60 )) $(( dt % 60 ))
}
step() {
  local msg=$*
  if type sb_step >/dev/null 2>&1; then
    case "$msg" in
      [0-9]/*\ *)
        sb_step "${msg%% *}" "${msg#* }" "$(date +%H:%M:%S), $(fmt_elapsed)"
        return
        ;;
    esac
    sb_step ">>" "$msg" "$(date +%H:%M:%S), $(fmt_elapsed)"
  else
    printf '\n[%s, %s] %s\n' "$(date +%H:%M:%S)" "$(fmt_elapsed)" "$msg"
  fi
}

KIT_TOOLS=""
find_kit_tools() {
  [ "${KIT_RUST_TOOLS:-1}" != "0" ] || { KIT_TOOLS=""; return 0; }
  local _cand
  for _cand in \
    "${STARBOARD_KIT_TOOLS:-}" \
    /opt/sm3dl-aot/starboard-kit-tools \
    "${PREBUILT:+$PREBUILT/bin/starboard-kit-tools}"; do
    if [ -n "$_cand" ] && [ -x "$_cand" ] && "$_cand" --help >/dev/null 2>&1; then
      KIT_TOOLS="$_cand"
      return 0
    fi
  done
}
PREBUILT=""
find_kit_tools

step "1/7 Reading your dump"
SUPPORTED_JSON=${STARBOARD_SUPPORTED_JSON:-$REPO/kit/supported.json}
if [ -n "$KIT_TOOLS" ]; then
  "$KIT_TOOLS" extract-dump --supported "$SUPPORTED_JSON" "$DUMP" "$W/game"
elif [ -n "${STARBOARD_SUPPORTED_JSON:-}" ]; then
  python3 -I "$REPO/kit/extract_dump.py" --supported "$SUPPORTED_JSON" "$DUMP" "$W/game"
else
  python3 -I "$REPO/kit/extract_dump.py" "$DUMP" "$W/game"
fi

GCC_NOW=$(aarch64-none-elf-gcc -dumpfullversion 2>/dev/null || true)
GXX_NOW=$(aarch64-none-elf-g++ --version 2>/dev/null | head -n 1 || true)

# Pre-fetch the verified prebuilt Switch runtime archive before AOT codegen when
# building a static NRO so any bundled Rust binaries ($PREBUILT/bin/sm3dl-aot-gen
# and $PREBUILT/bin/starboard-kit-tools) are discovered automatically without
# adding rustup to kit/Containerfile.
PREBUILT_FETCHED=0
if [ "${PLUGIN_MODE:-0}" != "1" ] && [ -f "$REPO/kit/fetch-release-files.sh" ] && [ -f "$REPO/kit/runtime-fingerprint.py" ]; then
  step "2/7 Preparing the Switch runtime"
  if [ -n "$KIT_TOOLS" ]; then
    EXPECTED_FP=$("$KIT_TOOLS" runtime-fingerprint "$REPO")
  else
    EXPECTED_FP=$(python3 -I "$REPO/kit/runtime-fingerprint.py" "$REPO")
  fi
  bash "$REPO/kit/fetch-release-files.sh" prebuilt "$REPO" "$W" "$EXPECTED_FP" "$GXX_NOW" "$W/.prebuilt.path"
  PREBUILT=$(cat "$W/.prebuilt.path")
  rm -f "$W/.prebuilt.path"
  PREBUILT_FETCHED=1
  [ -n "$KIT_TOOLS" ] || find_kit_tools
fi

# Check whether the host (kit/build.sh's host-native step, e.g. native arm64 Rust on
# Apple Silicon) already compiled direct ELF64 .o shards into $W/cpp for this exact code.bin.
_want_sample_profile=0
case "${SM3DL_AOT_SAMPLE_PROFILE:-}" in
  1|true|TRUE|yes|YES|on|ON) _want_sample_profile=1 ;;
esac
HOST_AOT_VALID=0
if [ -n "${SM3DL_HOST_AOT_CODE_SHA256:-}" ] && \
   [ "$ASM_MODE" = "all" ] && \
   [ -f "$W/cpp/sm3dl_whole_aot_generated.cpp" ] && [ -f "$W/cpp/sm3dl_whole_aot_shard_00.o" ]; then
  _code_sha=$(sha256sum "$W/game/code.bin" | awk '{print $1}')
  if [ "$_code_sha" = "$SM3DL_HOST_AOT_CODE_SHA256" ]; then
    HOST_AOT_VALID=1
  fi
fi

# Zero-dependency Rust AOT compiler (Crate 2 discover + Crate 3 direct ELF64 .o or --emit-cpp).
RUST_AOT_GEN=""
if [ "$HOST_AOT_VALID" = "0" ]; then
  for _cand in \
    "${SM3DL_AOT_GEN:-}" \
    /opt/sm3dl-aot/sm3dl-aot-gen \
    "${PREBUILT:+$PREBUILT/bin/sm3dl-aot-gen}"; do
    if [ -n "$_cand" ] && [ -x "$_cand" ] && _cand_help=$("$_cand" --help 2>&1); then
      if [ "$_want_sample_profile" = "1" ] && ! printf '%s\n' "$_cand_help" | grep -Fq -- '--aot-sample-profile'; then
        continue
      fi
      if [ "$ASM_MODE" = "none" ] && ! printf '%s\n' "$_cand_help" | grep -Fq -- '--emit-cpp'; then
        continue
      fi
      RUST_AOT_GEN="$_cand"
      break
    fi
  done
  if [ -z "$RUST_AOT_GEN" ]; then
    if [ "$_want_sample_profile" = "1" ]; then
      echo "error: no sm3dl-aot-gen supporting --aot-sample-profile found; rebuild it with 'bash kit/build-rust-aot.sh'" >&2
    else
      echo "error: the sm3dl-aot-gen translator was not found. Install Rust (https://rustup.rs) so kit/build.sh or kit\\build.cmd" >&2
      echo "       builds it from starboard-recomp, run 'bash kit/build-rust-aot.sh', or pass PREBUILT_DIR=..." >&2
    fi
    exit 1
  fi
fi

PGO_GEN_SHA256="" PGO_GCC="" PGO_CODE_SHA256="" PGO_PROG_SHA256="" PGO_SEL_SHA256=""
# The compiler the profile and the prebuilt runtime must have been made with: GCC's counter files
# do not apply across compiler versions, and the toolchain image is brought up to date when built.
if [ -f "$REPO/kit/profile/profile.json" ]; then
  _pgo_meta=()
  while IFS= read -r _line; do
    _pgo_meta+=("$_line")
  done < <(python3 -I - "$REPO/kit/profile/profile.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(d.get("generated_sha256", ""))
print(d.get("gcc_version", ""))
print(d.get("code_sha256", ""))
print(d.get("program_sha256", ""))
print(d.get("selection_sha256", ""))
PY
  )
  PGO_GEN_SHA256=${_pgo_meta[0]:-}
  PGO_GCC=${_pgo_meta[1]:-}
  PGO_CODE_SHA256=${_pgo_meta[2]:-}
  PGO_PROG_SHA256=${_pgo_meta[3]:-}
  PGO_SEL_SHA256=${_pgo_meta[4]:-}
fi

PROFILE_BUNDLE=""
if [ "$HOST_AOT_VALID" = "1" ]; then
  step "3/7 Using host-native Rust direct ELF64 .o shards (verified code.bin SHA-256)"
elif [ "$ASM_MODE" = "all" ]; then
  step "3/7 Finding functions & compiling to AArch64 ELF64 .o ($JOBS jobs, Rust)"
  rm -rf "$W/cpp.tmp"; mkdir -p "$W/cpp.tmp"
  _rust_aot_extra=()
  [ "$_want_sample_profile" = "1" ] && _rust_aot_extra+=(--aot-sample-profile)
  if [ -n "${STARBOARD_GAME_CONFIG:-}" ] && [ -f "$STARBOARD_GAME_CONFIG" ]; then
    _rust_aot_extra+=(--game-config "$STARBOARD_GAME_CONFIG")
  fi
  "$RUST_AOT_GEN" --code "$W/game/code.bin" --exheader "$W/game/exheader.bin" \
    --profile title --write-program-dir "$W" \
    --shards "${WHOLE_AOT_SHARDS:-16}" --jobs "$JOBS" \
    ${_rust_aot_extra[@]+"${_rust_aot_extra[@]}"} \
    --out-dir "$W/cpp.tmp" > "$W/generate.log" 2>&1
  cp "$W/generate.log" "$W/discover.log"
else
  step "3/7 Finding functions & translating to C++ ($JOBS jobs, Rust --emit-cpp)"
  bash "$REPO/kit/fetch-release-files.sh" profile "$REPO" "$W" "$W/.profile-bundle.path"
  PROFILE_BUNDLE=$(cat "$W/.profile-bundle.path")
  rm -f "$W/.profile-bundle.path"
  rm -rf "$W/cpp.tmp"; mkdir -p "$W/cpp.tmp"
  _rust_cpp_extra=()
  if [ -n "${STARBOARD_GAME_CONFIG:-}" ] && [ -f "$STARBOARD_GAME_CONFIG" ]; then
    _rust_cpp_extra+=(--game-config "$STARBOARD_GAME_CONFIG")
  fi
  "$RUST_AOT_GEN" --emit-cpp --code "$W/game/code.bin" --exheader "$W/game/exheader.bin" \
    --profile title --write-program-dir "$W" \
    --shards "${WHOLE_AOT_SHARDS:-256}" --jobs "$JOBS" \
    --native-vfp-aarch64 --vfp-zero-aware --no-block-entry-hooks \
    ${_rust_cpp_extra[@]+"${_rust_cpp_extra[@]}"} \
    --out-dir "$W/cpp.tmp" > "$W/generate.log" 2>&1
  cp "$W/generate.log" "$W/discover.log"
fi
# Only the files whose content changed are replaced (new time stamps), so a second run recompiles
# only the pieces that changed (an unchanged run recompiles nothing). Use same-FS mv instead of cp
# to avoid copying 50-108 MB of ELF64 .o shards.
if [ "$HOST_AOT_VALID" != "1" ]; then
  if [ -d "$W/cpp" ]; then
    declare -A _kept_cpp=()
    for f in "$W/cpp.tmp"/*; do
      [ -e "$f" ] || continue
      b=${f##*/}
      _kept_cpp["$b"]=1
      cmp -s "$f" "$W/cpp/$b" || mv -f "$f" "$W/cpp/$b"
    done
    for f in "$W/cpp"/*; do
      [ -e "$f" ] || continue
      b=${f##*/}
      [ -n "${_kept_cpp[$b]:-}" ] || rm -f "$f"
    done
    rm -rf "$W/cpp.tmp"
  else
    mv "$W/cpp.tmp" "$W/cpp"
  fi
fi

# The profile: only for generated C++ identical to the training build's.
PROFILE_ARGS=(-DSM3DL_WHOLE_AOT_PROFILE_MODE=none)
PGO_STAGED_DIR=""
if [ -n "$KIT_TOOLS" ]; then
  actual=$("$KIT_TOOLS" generated-digest "$W/cpp")
else
  actual=$(python3 -I "$REPO/kit/generated_digest.py" "$W/cpp")
fi
PGO_GCC_OK=1
[ -n "$PGO_GCC" ] && [ "$PGO_GCC" != "$GCC_NOW" ] && PGO_GCC_OK=0

stage_pgo_profile() {
  rm -rf "$W/profile"; mkdir -p "$W/profile"
  local prefix="CMakeFiles#sm3dl_native_whole_aot.dir#$(printf '%s' "${W#/}/cpp" | tr '/' '#')#"
  local f b
  for f in "$PROFILE_BUNDLE/gcda/"*.gcda; do
    b=$(basename "$f")
    case "$b" in CMakeFiles#*) cp "$f" "$W/profile/$b" ;; *) cp "$f" "$W/profile/$prefix$b" ;; esac
  done
  PROFILE_ARGS=(-DSM3DL_WHOLE_AOT_PROFILE_MODE=use -DSM3DL_WHOLE_AOT_PROFILE_FILE="$W/profile")
  PGO_STAGED_DIR="$W/profile"
  local profile_sum
  profile_sum=$(cat "$REPO/kit/profile/profile.json" "$PROFILE_BUNDLE/gcda/"*.gcda | sha256sum | cut -c1-64)
  if [ -f "$W/profile.sha256" ] && [ "$(cat "$W/profile.sha256")" != "$profile_sum" ]; then
    touch "$W/cpp/"*
  fi
  echo "$profile_sum" > "$W/profile.sha256"
}

if [ "$ASM_MODE" = "all" ]; then
  if [ -f "$W/profile.sha256" ] && [ "$(cat "$W/profile.sha256")" != "asm-all" ]; then
    touch "$W/cpp/"*
  fi
  echo "asm-all" > "$W/profile.sha256"
  if [ "$HOST_AOT_VALID" = "1" ]; then
    echo "  mode: host-native Rust ARM32 -> AArch64 ELF64 .o (zero Rosetta/emulation; HOST_RUST_AOT=0 disables)"
  else
    echo "  mode: direct Rust ARM32 -> AArch64 ELF64 .o (zero .S assembly)"
  fi
elif [ -n "$PROFILE_BUNDLE" ] && [ "$PGO_GEN_SHA256" = "$actual" ] && [ "$PGO_GCC_OK" = 1 ]; then
  stage_pgo_profile
  echo "  profile: matches this game version and generator ($(ls "$W/profile" | wc -l) files)"
elif [ "${KIT_ALLOW_NO_PROFILE:-0}" = "1" ]; then
  if [ -f "$W/profile.sha256" ] && [ "$(cat "$W/profile.sha256")" != "none" ]; then
    touch "$W/cpp/"*
  fi
  echo "none" > "$W/profile.sha256"
  echo "  profile: not applied (generated $actual); building without PGO (slower game code)"
elif [ "$PGO_GCC_OK" = 0 ]; then
  echo "profile: made with GCC $PGO_GCC, but this toolchain has GCC $GCC_NOW (devkitPro updated it)." >&2
  echo "The profile does not apply to another compiler version, and the game code would be about" >&2
  echo "twice as slow without it. Use a newer version of this repository (with a profile for this" >&2
  echo "compiler), or set KIT_ALLOW_NO_PROFILE=1 to build without it." >&2
  exit 1
else
  echo "profile: does NOT match this translation (expected $PGO_GEN_SHA256, got $actual)." >&2
  echo "The game code would be about twice as slow without it. Use the supported game version and" >&2
  echo "the repository's own generator, or set KIT_ALLOW_NO_PROFILE=1 to build without it." >&2
  exit 1
fi

# The homebrew menu shows this version: the source commit names the code a tester built.
# The source commit: from git, or (a ZIP downloaded from GitHub has no .git) from kit/source-commit,
# which git archive fills in through export-subst (.gitattributes).
COMMIT=$(git -c safe.directory='*' -C "$REPO" rev-parse --short=7 HEAD 2>/dev/null || true)
if [ -z "$COMMIT" ]; then
  # Filled in only in an archive made by git; otherwise it still reads $Format:%h$.
  SOURCE_COMMIT=$(head -n 1 "$REPO/kit/source-commit" 2>/dev/null || true)
  case "$SOURCE_COMMIT" in
    *Format*) ;;
    *) COMMIT=$(printf '%s' "$SOURCE_COMMIT" | tr -cd '0-9a-f' | cut -c1-7) ;;
  esac
fi
VERSION="0.1.0-${COMMIT:-local}"

if [ "${PLUGIN_MODE:-0}" = "1" ]; then
  step "4/7 Preparing the dump-free Switch runtime NRO (plugin mode)"
  bash "$REPO/kit/fetch-release-files.sh" switch-nro "$REPO" "$W" "$W/.switch-nro.path"
  RUNTIME_NRO=$(cat "$W/.switch-nro.path")
  rm -f "$W/.switch-nro.path"
  if [ -f "$W/switch-runtime/.nro-version" ]; then
    VERSION=$(cat "$W/switch-runtime/.nro-version")
  fi

  step "5/7 Skipping CMake configure (building $STARBOARD_PLUGIN_NAME plugin directly)"

  step "6/7 Building $STARBOARD_PLUGIN_NAME with $JOBS jobs"
  PLUGIN_ARGS=(
    --generated-dir "$W/cpp"
    --out "$W/$STARBOARD_PLUGIN_NAME"
    --jobs "$JOBS"
    --no-block-entry-hooks
    --gcse-memory-kb "${WHOLE_AOT_GCSE_MEMORY_KB:-32768}"
    --cold-opt-level "${WHOLE_AOT_COLD_OPT_LEVEL:-Og}"
    --work-dir "$W/plugin-work"
  )
  if [ -n "${WHOLE_AOT_COLD_SHARD_START:-}" ]; then
    PLUGIN_ARGS+=(--cold-shard-start "$WHOLE_AOT_COLD_SHARD_START")
  fi
  if [ "${WHOLE_AOT_PCH:-ON}" != "OFF" ]; then
    PLUGIN_ARGS+=(--pch)
  fi
  if [ -n "$PGO_STAGED_DIR" ]; then
    PLUGIN_ARGS+=(--pgo-use "$PGO_STAGED_DIR")
  fi
  if [ -d "$DEPS/nlohmann_json/include" ]; then
    PLUGIN_ARGS+=(--nlohmann-inc "$DEPS/nlohmann_json/include")
  fi
  bash "$REPO/port/jitmod/link-title-plugin.sh" "${PLUGIN_ARGS[@]}"
  BUILT_NRO="$RUNTIME_NRO"
  BUILT_PLUGIN="$W/$STARBOARD_PLUGIN_NAME"
else
  if [ "$PREBUILT_FETCHED" != "1" ]; then
    step "4/7 Preparing the Switch runtime"
    if [ -n "$KIT_TOOLS" ]; then
      EXPECTED_FP=$("$KIT_TOOLS" runtime-fingerprint "$REPO")
    else
      EXPECTED_FP=$(python3 -I "$REPO/kit/runtime-fingerprint.py" "$REPO")
    fi
    bash "$REPO/kit/fetch-release-files.sh" prebuilt "$REPO" "$W" "$EXPECTED_FP" "$GXX_NOW" "$W/.prebuilt.path"
    PREBUILT=$(cat "$W/.prebuilt.path")
    rm -f "$W/.prebuilt.path"
    [ -n "$KIT_TOOLS" ] || find_kit_tools
  fi

  if [ -z "$PREBUILT" ]; then
    UAM_STAMP=$(cat "$REPO/tools/sm3dl/uam/fetch-uam.sh" \
                    "$REPO/tools/sm3dl/uam/uam-switch-library.patch" \
                    "$REPO/tools/sm3dl/uam/uam-switch-perf.patch" \
                    "$REPO/tools/sm3dl/uam/switch-cross.ini" \
                    "$REPO/tools/sm3dl/uam/build-uam-inside.sh" | sha256sum | awk '{print $1}')
    if [ ! -s "$W/uam/lib/libuam.a" ] || [ "$(cat "$W/uam/.uam-stamp" 2>/dev/null || true)" != "$UAM_STAMP" ]; then
      echo "  Building the console's shader compiler (UAM)..."
      UAM_SOURCE_DIR="${DEPS}/uam" bash "$REPO/tools/sm3dl/uam/fetch-uam.sh" "$W/uam-src"
      bash "$REPO/tools/sm3dl/uam/build-uam-inside.sh" "$W/uam-src" "$W/uam-build" "$W/uam"
      printf '%s\n' "$UAM_STAMP" > "$W/uam/.uam-stamp"
    fi
  fi

  step "5/7 Configuring"
  BUILD_MODE=$([ -n "$PREBUILT" ] && echo prebuilt || echo source)
  if [ -d "$W/build" ] && [ "$(cat "$W/build/.sm3dl-build-mode" 2>/dev/null || true)" != "$BUILD_MODE" ]; then
    rm -rf "$W/build"
  fi
  mkdir -p "$W/build/sem_registro_a32"
  printf '%s\n' "$BUILD_MODE" > "$W/build/.sm3dl-build-mode"
  if [ -n "$PREBUILT" ]; then
    PREBUILT_ID=$(printf '%s\n' "$PREBUILT" | cat - "$PREBUILT/manifest.json" | sha256sum | awk '{print $1}')
    if [ -f "$W/prebuilt.id" ] && [ "$(cat "$W/prebuilt.id" 2>/dev/null || true)" != "$PREBUILT_ID" ]; then
      rm -rf "$W/build/CMakeFiles/sm3dl_native_game.dir" \
        "$W/build/sm3dl_native_game.elf" "$W/build/sm3dl_native_game.nro"
    fi
    printf '%s\n' "$PREBUILT_ID" > "$W/prebuilt.id"
  else
    rm -f "$W/prebuilt.id"
  fi

  COMMON_CMAKE=(
    -DCMAKE_TOOLCHAIN_FILE="$DEVKITPRO/cmake/Switch.cmake"
    -DCMAKE_BUILD_TYPE=Release
    -DSM3DL_WHOLE_AOT_LEAN_STATS=ON
    -DSM3DL_WHOLE_AOT_ASM_DEBUG="$( [ "${ASM_DEBUG:-}" = 1 ] && echo ON || echo OFF )"
    -DSM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS=OFF
    "${PROFILE_ARGS[@]}"
    -DSM3DL_WHOLE_AOT_MAX_PARALLEL_COMPILES="$JOBS"
    -DSM3DL_WHOLE_AOT_GENERATED_DIR="$W/cpp"
    -DSM3DL_WHOLE_AOT_PCH="${WHOLE_AOT_PCH:-ON}"
    -DSM3DL_WHOLE_AOT_EXTRA_FLAGS="${WHOLE_AOT_EXTRA_FLAGS:-}"
    -DSM3DL_WHOLE_AOT_GCSE_MEMORY_KB="${WHOLE_AOT_GCSE_MEMORY_KB:-32768}"
    -DSM3DL_WHOLE_AOT_COLD_OPT_LEVEL="${WHOLE_AOT_COLD_OPT_LEVEL:-Og}"
    -DSM3DL_WHOLE_AOT_COLD_SHARD_START="${WHOLE_AOT_COLD_SHARD_START:-}"
    -DSM3DL_SWITCH_HEAP_MB=0
    -DSM3DL_SWITCH_NRO_NAME="$(cat "$W/game/title.txt")"
    -DSM3DL_SWITCH_NRO_AUTHOR="built with Starboard"
    -DSM3DL_SWITCH_NRO_ICON="$W/game/icon.jpg"
    -DSM3DL_SWITCH_NRO_VERSION="$VERSION"
    -DSM3DL_KIT_RUST_TOOLS="$( [ "${KIT_RUST_TOOLS:-1}" != "0" ] && echo ON || echo OFF )"
    -DSM3DL_KIT_TOOLS_BIN="$KIT_TOOLS"
  )
  if [ "${KIT_USE_CCACHE:-1}" != "0" ] && command -v ccache >/dev/null 2>&1; then
    export CCACHE_DIR="${CCACHE_DIR:-$W/ccache}"
    export CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-2G}"
    export CCACHE_NOHASHDIR=1
    mkdir -p "$CCACHE_DIR"
    COMMON_CMAKE+=(
      -DCMAKE_C_COMPILER_LAUNCHER=ccache
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
    )
  fi

  if [ -n "$PREBUILT" ]; then
    cmake -S "$REPO" -B "$W/build" -G Ninja \
      "${COMMON_CMAKE[@]}" \
      -DSM3DL_PREBUILT_RUNTIME_DIR="$PREBUILT" \
      > "$W/configure.log" 2>&1 \
      || { tail -30 "$W/configure.log"; exit 1; }
  else
    EXTRA_CMAKE=()
    if [ -d "$DEPS/imgui" ]; then
      PATCH="$REPO/runtime/three_ds_recomp/cmake/dependencies/patches/imgui-fixes-and-config.patch"
      PATCH_HASH=$(sha256sum "$PATCH" | awk '{print $1}')
      if [ ! -f "$W/deps/imgui/.patch-sha256" ] || [ "$(cat "$W/deps/imgui/.patch-sha256")" != "$PATCH_HASH" ]; then
        rm -rf "$W/deps/imgui"
        mkdir -p "$W/deps"
        cp -a "$DEPS/imgui" "$W/deps/imgui"
        git -C "$W/deps/imgui" init -q
        git -C "$W/deps/imgui" apply "$PATCH"
        rm -rf "$W/deps/imgui/.git"
        printf '%s\n' "$PATCH_HASH" > "$W/deps/imgui/.patch-sha256"
      fi
      EXTRA_CMAKE+=(
        -DFETCHCONTENT_FULLY_DISCONNECTED=ON
        -DFETCHCONTENT_SOURCE_DIR_IMGUI="$W/deps/imgui"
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
    cmake -S "$REPO" -B "$W/build" -G Ninja \
      "${COMMON_CMAKE[@]}" \
      -DSM3DL_ENABLE_VULKAN_RENDERER=OFF -DSM3DL_WHOLE_AOT_PRODUCT_MODE=OFF -DSM3DL_DIRECT_AOT_PLUGIN=OFF \
      -DSM3DL_REQUIRE_WHOLE_AOT=ON -DSM3DL_REBUILD_WHOLE_AOT=ON -DSM3DL_REGENERATE_WHOLE_AOT=OFF \
      -DSM3DL_WHOLE_AOT_THINLTO=OFF \
      -DSM3DL_WHOLE_AOT_PROGRAM="$W/aot_program.json" -DSM3DL_WHOLE_AOT_SELECTION="$W/functions.json" \
      -DSM3DL_WHOLE_AOT_CODE_BIN="$W/game/code.bin" -DSM3DL_WHOLE_AOT_EXHEADER="$W/game/exheader.bin" \
      -DSM3DL_A32_AOT_GENERATED_DIR="$W/build/sem_registro_a32" -DSM3DL_UAM_DIR="$W/uam" \
      "${EXTRA_CMAKE[@]}" \
      > "$W/configure.log" 2>&1 \
      || { tail -30 "$W/configure.log"; exit 1; }
  fi

  step "6/7 Compiling with $JOBS jobs (the longest step)"
  if [ -n "$KIT_TOOLS" ]; then
    "$KIT_TOOLS" ninja-progress "$W/build.log" -- \
      ninja -C "$W/build" -j"$JOBS" sm3dl_native_game_nro
  else
    python3 -I "$REPO/kit/ninja_progress.py" "$W/build.log" -- \
      ninja -C "$W/build" -j"$JOBS" sm3dl_native_game_nro
  fi
  BUILT_NRO="$W/build/sm3dl_native_game.nro"
  BUILT_PLUGIN=""
fi

step "7/7 Making the SD card folder"
D=$OUT/sd/$STARBOARD_SD_DIR
mkdir -p "$D/game/exefs" "$D/config" "$D/savedata" "$D/logs" "$D/shadercache"
install -m 0644 "$BUILT_NRO" "$D/$STARBOARD_NRO_NAME"
if [ -n "$BUILT_PLUGIN" ]; then
  install -m 0644 "$BUILT_PLUGIN" "$D/game/$STARBOARD_PLUGIN_NAME"
else
  rm -f "$D/game/$STARBOARD_PLUGIN_NAME"
fi
# The version (also in the Homebrew Menu); the game writes it into boot-status.txt, which bug reports carry.
printf '%s\n' "$VERSION" > "$D/version.txt"
# How this program was built, in the logs folder that bug reports carry (a default's state is always logged).
{
  echo "version: $VERSION"
  echo "built: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if [ "${HOST_AOT_VALID:-0}" = "1" ]; then
    echo "game code: host-native Rust translator (sm3dl-aot-gen), object files; HOST_RUST_AOT=0 uses container binary"
    echo "translator: sm3dl-aot-gen run on the host, sha256 ${SM3DL_HOST_AOT_GEN_SHA256:-unknown}"
  elif [ -n "${RUST_AOT_GEN:-}" ]; then
    if [ "$ASM_MODE" = "none" ]; then
      echo "game code: Rust translator (sm3dl-aot-gen --emit-cpp), C++ (WHOLE_AOT_ASM_MODE=none)"
    else
      echo "game code: Rust translator (sm3dl-aot-gen), object files"
    fi
    # which copy was used: a newer translator in the repository is not used while the prebuilt runtime bundles one
    _gen_from="the repository"
    case "$RUST_AOT_GEN" in /opt/*) _gen_from="the kit image" ;; esac
    if [ -n "${PREBUILT:-}" ]; then case "$RUST_AOT_GEN" in "$PREBUILT"/*) _gen_from="the prebuilt runtime" ;; esac; fi
    [ "$RUST_AOT_GEN" = "${SM3DL_AOT_GEN:-}" ] && _gen_from="SM3DL_AOT_GEN"
    echo "translator: sm3dl-aot-gen from $_gen_from, sha256 $(sha256sum "$RUST_AOT_GEN" | awk '{print $1}')"
  fi
  echo "plugin mode: ${PLUGIN_MODE:-0}"
  echo "kit container: $(uname -m) Linux"
  echo "prebuilt runtime: ${PREBUILT_ID:-none (built locally)}"
} > "$D/logs/build-info.txt"
for f in code.bin exheader.bin romfs.bin; do
  cmp -s "$W/game/$f" "$D/game/$f" || install -m 0644 "$W/game/$f" "$D/game/$f"
done
cp -f "$W/game/exefs/"* "$D/game/exefs/"
if [ -n "$KIT_TOOLS" ]; then
  ( cd "$D/game" && "$KIT_TOOLS" process-manifest --relative-paths \
      --exheader exheader.bin --code-bin code.bin --romfs-image romfs.bin \
      --exefs-dir exefs --output "$STARBOARD_MANIFEST_NAME" > /dev/null )
else
  ( cd "$D/game" && python3 -E -s "$A32/build_process_manifest.py" --exheader exheader.bin --code-bin code.bin \
      --romfs-image romfs.bin --exefs-dir exefs --output "$STARBOARD_MANIFEST_NAME" > /dev/null )
  python3 -I - "$D/game/$STARBOARD_MANIFEST_NAME" <<'PY'
import json, sys
path = sys.argv[1]
m = json.load(open(path)); s = m["source"]
s["code_bin_path"] = "code.bin"; s["exheader_path"] = "exheader.bin"; s["romfs_image_path"] = "romfs.bin"
if "exefs_directory" in s: s["exefs_directory"] = "exefs"
json.dump(m, open(path, "w"), indent=1)
PY
fi
R=$(mktemp -d); mkdir -p "$R/shaders/opengl"
install -m 0644 "$REPO/runtime/three_ds_recomp/src/fast/shaders/opengl/default.shader.glsl" "$R/shaders/opengl/"
( cd "$R" && cmake -E tar cf resources.o2r --format=zip shaders ) && install -m 0644 "$R/resources.o2r" "$D/resources.o2r"
rm -rf "$R"
# Default settings, only where the card has none (a second build keeps the player's choices).
CONFIG_DEFAULTS_DIR=${STARBOARD_CONFIG_DEFAULTS_DIR:-$REPO/kit/config-defaults}
for f in "$CONFIG_DEFAULTS_DIR/"*; do
  [ -e "$f" ] || continue
  [ -e "$D/config/$(basename "$f")" ] || install -m 0644 "$f" "$D/config/"
done
OUT_DISPLAY=${HOST_OUT_DISPLAY:-$OUT}
if type sb_ok >/dev/null 2>&1; then
  sb_ok "Done in $(fmt_elapsed)" "Copy the folder $OUT_DISPLAY/sd/$STARBOARD_SD_DIR to $STARBOARD_SD_DIR on your SD card"
else
  step "Done in $(fmt_elapsed): copy the folder $OUT_DISPLAY/sd/$STARBOARD_SD_DIR to $STARBOARD_SD_DIR on your SD card"
fi
