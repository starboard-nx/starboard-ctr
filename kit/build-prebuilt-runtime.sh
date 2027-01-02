#!/usr/bin/env bash
# Build and package the dump-free prebuilt Switch runtime archive inside the
# kit container (sm3dl-kit:2). Contains only the port's own Switch static
# libraries, third-party dependencies, UAM, patched libgcc unwind-dw2.o, and
# required headers -- zero game data or game-derived code.
#
# Usage:
#   kit/build-prebuilt-runtime.sh OUT_DIR [TAG]
#
# Writes:
#   OUT_DIR/prebuilt/                             unpacked archive directory
#   OUT_DIR/sm3dl-switch-runtime-<TAG>.tar.zst    compressed release archive
#   OUT_DIR/sm3dl-switch-runtime-<TAG>.tar.zst.sha256
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RECOMP_WS=${STARBOARD_RECOMP_DIR:-$REPO/../starboard-recomp}
OUT=${1:?usage: kit/build-prebuilt-runtime.sh OUT_DIR [TAG]}
TAG=${2:-$(git -c safe.directory='*' -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo dev)}
JOBS=${JOBS:-$(nproc)}
DEPS=${SM3DL_DEPS_DIR:-/opt/sm3dl-deps}
W=$OUT/.work-prebuilt
STAGE=$OUT/prebuilt
ARCHIVE=$OUT/sm3dl-switch-runtime-${TAG}.tar.zst

mkdir -p "$W/home" "$OUT"
T0=$(date +%s)
step() { printf '\n[%s, +%ds] %s\n' "$(date +%H:%M:%S)" $(( $(date +%s) - T0 )) "$*"; }

step "1/4 Building UAM for Switch"
UAM_STAMP=$(cat "$REPO/tools/sm3dl/uam/fetch-uam.sh" \
                "$REPO/tools/sm3dl/uam/uam-switch-library.patch" \
                "$REPO/tools/sm3dl/uam/uam-switch-perf.patch" \
                "$REPO/tools/sm3dl/uam/switch-cross.ini" \
                "$REPO/tools/sm3dl/uam/build-uam-inside.sh" | sha256sum | awk '{print $1}')
if [ ! -s "$W/uam/lib/libuam.a" ] || [ "$(cat "$W/uam/.uam-stamp" 2>/dev/null || true)" != "$UAM_STAMP" ]; then
  UAM_SOURCE_DIR="${DEPS}/uam" bash "$REPO/tools/sm3dl/uam/fetch-uam.sh" "$W/uam-src"
  bash "$REPO/tools/sm3dl/uam/build-uam-inside.sh" "$W/uam-src" "$W/uam-build" "$W/uam"
  printf '%s\n' "$UAM_STAMP" > "$W/uam/.uam-stamp"
fi

step "2/4 Configuring Switch runtime build (dump-free)"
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

# Discover runnable Rust kit tools (starboard-kit-tools) early so CMake uses it
# for libgcc unwind patching and we bundle it into the prebuilt archive alongside
# sm3dl-aot-gen (giving end users a 100% zero-Python Switch build).
KIT_TOOLS_BIN=""
for _cand in \
  "${SM3DL_KIT_TOOLS_BIN:-}" \
  /opt/sm3dl-aot/starboard-kit-tools \
  "$RECOMP_WS/target/x86_64-unknown-linux-musl/release/starboard-kit-tools" \
  "$RECOMP_WS/target/release/starboard-kit-tools"; do
  if [ -n "$_cand" ] && [ -x "$_cand" ] && "$_cand" --help >/dev/null 2>&1; then
    KIT_TOOLS_BIN="$_cand"
    break
  fi
done
if [ -n "$KIT_TOOLS_BIN" ]; then
  EXTRA_CMAKE+=(-DSM3DL_KIT_TOOLS_BIN="$KIT_TOOLS_BIN")
fi

# The archive is published: source paths in the objects (__FILE__ in asserts and logs) are
# recorded relative to the repository, so no path of the machine that built it is in them.
# They go in through CFLAGS/CXXFLAGS (CMake adds them to CMAKE_<LANG>_FLAGS on the first
# configure): the top-level CMakeLists.txt sets the Switch build's CMAKE_<LANG>_FLAGS_RELEASE
# itself, so flags given as -DCMAKE_<LANG>_FLAGS_RELEASE never reach a compile (the first try,
# 7ca2f966, left 39 of this machine's paths in the archive). Only this build gets the mapping:
# the kit's game build keeps its paths (its program never leaves the player's computer, and
# -ffile-prefix-map also maps the profile's paths).
PREFIX_MAP="-ffile-prefix-map=$REPO=src -ffile-prefix-map=$DEPS=deps -ffile-prefix-map=$W=build"
# A work folder configured without the mapping keeps its cached flags: configure it from the start.
if [ -f "$W/build/CMakeCache.txt" ] && ! grep "^CMAKE_CXX_FLAGS:" "$W/build/CMakeCache.txt" | grep -F -q -- "-ffile-prefix-map=$REPO=src"; then
  rm -f "$W/build/CMakeCache.txt"
fi
CFLAGS="$PREFIX_MAP" CXXFLAGS="$PREFIX_MAP" cmake -S "$REPO" -B "$W/build" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$DEVKITPRO/cmake/Switch.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSM3DL_ENABLE_VULKAN_RENDERER=OFF \
  -DSM3DL_WHOLE_AOT_PRODUCT_MODE=OFF \
  -DSM3DL_DIRECT_AOT_PLUGIN=OFF \
  -DSM3DL_REQUIRE_WHOLE_AOT=OFF \
  -DSM3DL_REBUILD_WHOLE_AOT=OFF \
  -DSM3DL_REGENERATE_WHOLE_AOT=OFF \
  -DSM3DL_WHOLE_AOT_LEAN_STATS=ON \
  -DSM3DL_WHOLE_AOT_BLOCK_ENTRY_HOOKS=OFF \
  -DSM3DL_WHOLE_AOT_PROFILE_MODE=none \
  -DSM3DL_WHOLE_AOT_THINLTO=OFF \
  -DSM3DL_UAM_DIR="$W/uam" \
  -DSM3DL_SWITCH_HEAP_MB=0 \
  "${EXTRA_CMAKE[@]}" \
  > "$W/configure.log" 2>&1 \
  || { tail -40 "$W/configure.log"; exit 1; }

step "3/4 Compiling prebuilt Switch runtime libraries with $JOBS jobs"
ninja -C "$W/build" -j"$JOBS" sm3dl_switch_prebuilt_runtime > "$W/build.log" 2>&1 \
  || { grep -m10 -B2 -A10 "error:" "$W/build.log" || tail -40 "$W/build.log"; exit 1; }

step "4/4 Packaging archive and verifying contents"
rm -rf "$STAGE"
mkdir -p "$STAGE/lib" "$STAGE/obj" "$STAGE/include"

if [ -n "$KIT_TOOLS_BIN" ]; then
  FINGERPRINT=$("$KIT_TOOLS_BIN" runtime-fingerprint "$REPO")
else
  FINGERPRINT=$(python3 -I "$REPO/kit/runtime-fingerprint.py" "$REPO")
fi
COMMIT=$(git -c safe.directory='*' -C "$REPO" rev-parse HEAD 2>/dev/null || echo "unknown")
COMPILER_VER=$(aarch64-none-elf-g++ --version | head -n 1)

# Optional zero-dependency Rust AOT compiler & kit tools binaries (~2.5 MB total):
# bundled when runnable in this container so end users get direct ELF64 .o builds
# and zero-Python kit tooling without adding rustup to Containerfile.
AOT_GEN_STAGE_REL=""
AOT_BIN_DIR=""
for _cand in \
  "${SM3DL_AOT_GEN_BIN:-}" \
  /opt/sm3dl-aot/sm3dl-aot-gen \
  "$RECOMP_WS/target/x86_64-unknown-linux-musl/release/sm3dl-aot-gen" \
  "$RECOMP_WS/target/release/sm3dl-aot-gen"; do
  if [ -n "$_cand" ] && [ -x "$_cand" ] && "$_cand" --help >/dev/null 2>&1; then
    mkdir -p "$STAGE/bin"
    install -m 0755 "$_cand" "$STAGE/bin/sm3dl-aot-gen"
    AOT_GEN_STAGE_REL="bin/sm3dl-aot-gen"
    AOT_BIN_DIR=$(dirname "$_cand")
    echo "  bundled runnable Rust AOT compiler: $AOT_GEN_STAGE_REL ($(du -h "$STAGE/$AOT_GEN_STAGE_REL" | cut -f1))"
    break
  fi
done

KIT_TOOLS_STAGE_REL=""
if [ -n "$KIT_TOOLS_BIN" ]; then
  mkdir -p "$STAGE/bin"
  install -m 0755 "$KIT_TOOLS_BIN" "$STAGE/bin/starboard-kit-tools"
  KIT_TOOLS_STAGE_REL="bin/starboard-kit-tools"
  [ -n "$AOT_BIN_DIR" ] || AOT_BIN_DIR=$(dirname "$KIT_TOOLS_BIN")
  echo "  bundled runnable Rust kit tools: $KIT_TOOLS_STAGE_REL ($(du -h "$STAGE/$KIT_TOOLS_STAGE_REL" | cut -f1))"
fi

# Bundle GPL-3.0, source offer, project notices, and all statically linked third-party licenses,
# including Rust stdlib + musl notices whenever Rust binaries are bundled in $STAGE/bin/.
cp -a "$REPO/LICENSES" "$STAGE/LICENSES"
[ -f "$REPO/SOURCE_OFFER.md" ] && cp -a "$REPO/SOURCE_OFFER.md" "$STAGE/SOURCE_OFFER.md"
mkdir -p "$STAGE/LICENSES/third_party"
RUST_BIN_LICENSES_CSV=""
if [ -n "$AOT_GEN_STAGE_REL" ] || [ -n "$KIT_TOOLS_STAGE_REL" ]; then
  for _lic_dir in \
    "${SM3DL_AOT_LICENSES_DIR:-}" \
    "${AOT_BIN_DIR:+$AOT_BIN_DIR/licenses}" \
    /opt/sm3dl-aot/licenses; do
    if [ -n "$_lic_dir" ] && [ -d "$_lic_dir" ]; then
      for _lf in "$_lic_dir"/*; do
        [ -f "$_lf" ] || continue
        _bn=$(basename "$_lf")
        [ -f "$STAGE/LICENSES/third_party/$_bn" ] || install -m 0644 "$_lf" "$STAGE/LICENSES/third_party/$_bn"
      done
    fi
  done
  if [ ! -f "$STAGE/LICENSES/third_party/rust-COPYRIGHT-library.html" ] && command -v rustc >/dev/null 2>&1; then
    _rsys=$(rustc --print sysroot 2>/dev/null || true)
    if [ -n "$_rsys" ] && [ -f "$_rsys/share/doc/rust/COPYRIGHT-library.html" ]; then
      install -m 0644 "$_rsys/share/doc/rust/COPYRIGHT-library.html" "$STAGE/LICENSES/third_party/rust-COPYRIGHT-library.html"
    fi
  fi
  _sample_bin="${AOT_GEN_STAGE_REL:+$STAGE/$AOT_GEN_STAGE_REL}"
  [ -n "$_sample_bin" ] || _sample_bin="$STAGE/$KIT_TOOLS_STAGE_REL"
  if [ ! -f "$STAGE/LICENSES/third_party/musl-COPYRIGHT.txt" ] && [ -f "$REPO/LICENSES/musl-COPYRIGHT.txt" ]; then
    if command -v file >/dev/null 2>&1 && file "$_sample_bin" 2>/dev/null | grep -qi "statically linked"; then
      install -m 0644 "$REPO/LICENSES/musl-COPYRIGHT.txt" "$STAGE/LICENSES/third_party/musl-COPYRIGHT.txt"
    fi
  fi
  for _rn in rust-COPYRIGHT-library.html musl-COPYRIGHT.txt; do
    if [ -f "$STAGE/LICENSES/third_party/$_rn" ]; then
      RUST_BIN_LICENSES_CSV="${RUST_BIN_LICENSES_CSV:+${RUST_BIN_LICENSES_CSV},}LICENSES/third_party/${_rn}"
    fi
  done
fi

python3 -I - "$W/build/sm3dl_switch_prebuilt_targets.json" "$STAGE" "$FINGERPRINT" "$COMMIT" "$COMPILER_VER" "$AOT_GEN_STAGE_REL" "$KIT_TOOLS_STAGE_REL" "$RUST_BIN_LICENSES_CSV" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path

meta = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
stage = Path(sys.argv[2])
fingerprint, commit, compiler_ver, aot_gen_rel, kit_tools_rel, rust_lics_csv = sys.argv[3:9]

libs_rel = []
seen = set()
lib_paths = list(meta["libraries"])
if meta.get("uam_library"):
    lib_paths.append(meta["uam_library"])

for src_str in lib_paths:
    src = Path(src_str)
    if not src.is_file():
        raise SystemExit(f"missing built library: {src}")
    name = src.name
    if name in seen:
        raise SystemExit(f"duplicate library basename: {name}")
    seen.add(name)
    shutil.copy2(src, stage / "lib" / name)
    libs_rel.append(f"lib/{name}")

unwind_src = Path(meta["unwind_obj"])
if not unwind_src.is_file():
    raise SystemExit(f"missing unwind object: {unwind_src}")
shutil.copy2(unwind_src, stage / "obj" / "unwind-dw2-nogcs.o")

asm_helpers_rel = ""
if meta.get("asm_helpers_lib"):
    ah_src = Path(meta["asm_helpers_lib"])
    if not ah_src.is_file():
        raise SystemExit(f"missing asm_helpers_lib: {ah_src}")
    shutil.copy2(ah_src, stage / "lib" / ah_src.name)
    asm_helpers_rel = f"lib/{ah_src.name}"

extra_objs_rel = []
seen_objs = {"unwind-dw2-nogcs.o"}
for obj_str in meta.get("extra_objs", []):
    if not obj_str:
        continue
    obj_src = Path(obj_str)
    if not obj_src.is_file():
        raise SystemExit(f"missing extra object: {obj_src}")
    name = obj_src.name
    if name in seen_objs:
        raise SystemExit(f"duplicate object basename: {name}")
    seen_objs.add(name)
    shutil.copy2(obj_src, stage / "obj" / name)
    extra_objs_rel.append(f"obj/{name}")

inc_root = stage / "include"

def copy_headers(dirs_spec: str, dest_sub: str = "", glob_pat: str | None = None) -> None:
    if not dirs_spec:
        return
    for raw_dir in dirs_spec.split(";"):
        if not raw_dir:
            continue
        src_dir = Path(raw_dir)
        if not src_dir.is_dir():
            continue
        dst = inc_root / dest_sub if dest_sub else inc_root
        dst.mkdir(parents=True, exist_ok=True)
        if glob_pat:
            for item in src_dir.glob(glob_pat):
                if item.is_file():
                    shutil.copy2(item, dst / item.name)
        else:
            for item in src_dir.iterdir():
                if item.is_dir():
                    shutil.copytree(item, dst / item.name, dirs_exist_ok=True)
                elif item.suffix in {".h", ".hpp", ".hh", ".inl", ".inc"}:
                    shutil.copy2(item, dst / item.name)

inc_dirs = meta["include_dirs"]
copy_headers(inc_dirs.get("nlohmann_json", ""))
copy_headers(inc_dirs.get("spdlog", ""))
copy_headers(inc_dirs.get("tinyxml2", ""), glob_pat="tinyxml2.h")
copy_headers(inc_dirs.get("stb", ""), glob_pat="stb_image.h")
copy_headers(inc_dirs.get("libzip", ""), glob_pat="zip*.h")
copy_headers(inc_dirs.get("threadpool", ""), glob_pat="*.hpp")

# ImGui headers (top-level + backends) go under include/imgui/ so paths match
# common.cmake's ${imgui_SOURCE_DIR} and ${imgui_SOURCE_DIR}/backends.
imgui_dirs = [Path(d) for d in inc_dirs.get("imgui", "").split(";") if d]
if imgui_dirs:
    imgui_top = imgui_dirs[0]
    dst_imgui = inc_root / "imgui"
    dst_imgui.mkdir(parents=True, exist_ok=True)
    for item in imgui_top.glob("*.h"):
        shutil.copy2(item, dst_imgui / item.name)
    backends_src = imgui_top / "backends"
    if backends_src.is_dir():
        dst_backends = dst_imgui / "backends"
        dst_backends.mkdir(parents=True, exist_ok=True)
        for item in backends_src.glob("*.h"):
            shutil.copy2(item, dst_backends / item.name)

if meta.get("uam_include_dir"):
    uam_hdr = Path(meta["uam_include_dir"]) / "uam_api.h"
    if uam_hdr.is_file():
        shutil.copy2(uam_hdr, inc_root / "uam_api.h")

manifest = {
    "format": "sm3dl_switch_prebuilt_runtime_v1",
    "runtime_fingerprint": fingerprint,
    "git_commit": commit,
    "compiler_version": compiler_ver,
    "block_entry_hooks": bool(meta["block_entry_hooks"]),
    "lean_stats": bool(meta.get("lean_stats", True)),
    "kit_support_bundled": bool(meta.get("kit_support_bundled", False)),
    "has_uam": bool(meta["has_uam"]),
    "unwind_obj": "obj/unwind-dw2-nogcs.o",
    "extra_objs": extra_objs_rel,
    "asm_helpers_lib": asm_helpers_rel,
    "aot_gen_bin": aot_gen_rel,
    "kit_tools_bin": kit_tools_rel,
    "rust_bin_licenses": [x for x in rust_lics_csv.split(",") if x],
    "libraries": libs_rel,
}
(stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"staged {len(libs_rel)} libraries + {len(extra_objs_rel)} entry objs + unwind-dw2-nogcs.o + headers -> {stage}")
PY

# Copy remaining statically linked C/C++ third-party dependency licenses into LICENSES/third_party/.
[ -f "$REPO/runtime/three_ds_recomp/LICENSE" ] && \
  cp -a "$REPO/runtime/three_ds_recomp/LICENSE" "$STAGE/LICENSES/third_party/libultraship-LICENSE.txt"
if [ -d "$DEPS" ]; then
  for dep_dir in "$DEPS"/*; do
    [ -d "$dep_dir" ] || continue
    dep_name=$(basename "$dep_dir")
    for lic in LICENSE LICENSE.txt LICENSE.MIT LICENCE.md COPYING; do
      if [ -f "$dep_dir/$lic" ]; then
        cp -a "$dep_dir/$lic" "$STAGE/LICENSES/third_party/${dep_name}-${lic}"
        break
      fi
    done
  done
fi
if [ ! -f "$STAGE/LICENSES/third_party/uam-LICENSE" ] && [ -f "$W/uam-src/LICENSE" ]; then
  cp -a "$W/uam-src/LICENSE" "$STAGE/LICENSES/third_party/uam-LICENSE"
fi

# Verify patched unwind object has zero FEAT_GCS instructions.
if [ -n "$KIT_TOOLS_BIN" ]; then
  "$KIT_TOOLS_BIN" check-elf "$STAGE/obj/unwind-dw2-nogcs.o"
else
  python3 -I "$REPO/port/patch-switch-libgcc-unwind.py" --check-elf "$STAGE/obj/unwind-dw2-nogcs.o"
fi

# Verify zero whole-AOT generated game symbols leaked into the prebuilt archive.
if aarch64-none-elf-nm -g --defined-only "$STAGE"/lib/*.a "$STAGE"/obj/*.o 2>/dev/null | grep -q "ExecuteSm3dlWholeAotFunction"; then
  echo "ERROR: generated whole-AOT symbol found in prebuilt archive!" >&2
  exit 1
fi

tar --sort=name --mtime='UTC 2026-01-01' --owner=0 --group=0 --numeric-owner \
  -C "$STAGE" -cf - . | zstd -T0 -12 -q -f -o "$ARCHIVE"
( cd "$OUT" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256" )

SHA256=$(awk '{print $1}' "${ARCHIVE}.sha256")
SIZE=$(du -h "$ARCHIVE" | cut -f1)
step "Done: $ARCHIVE ($SIZE, sha256=$SHA256, fingerprint=$FINGERPRINT)"
