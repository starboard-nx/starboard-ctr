#!/usr/bin/env bash
# build-uam-inside.sh UAM_SOURCE WORK OUT_DIR: the UAM build itself, in a container that has
# devkitA64, bison, flex, meson and mako (build-uam.sh and kit/inside.sh call it). UAM_SOURCE is
# a checkout of github.com/devkitPro/uam at the pinned commit with uam-switch-library.patch applied.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$1; WORK=$2; OUT=$3
rm -rf "$WORK"; mkdir -p "$WORK" "$OUT/include" "$OUT/lib"
# Apply the performance + thread-safety patch on a working copy so SM3DL_UAM_IDENTITY
# (hashed from fetch-uam.sh + uam-switch-library.patch) stays unchanged and $SRC stays untouched.
cp -a "$SRC" "$WORK/src"
if [ -f "$HERE/uam-switch-perf.patch" ]; then
  if ! patch -d "$WORK/src" -p1 -R --dry-run -s -f < "$HERE/uam-switch-perf.patch" >/dev/null 2>&1; then
    patch -d "$WORK/src" -p1 --forward < "$HERE/uam-switch-perf.patch" > "$WORK/patch.log" 2>&1 || { cat "$WORK/patch.log"; exit 1; }
  fi
fi
meson setup --cross-file "$HERE/switch-cross.ini" "$WORK/build" "$WORK/src" > "$WORK/meson.log" 2>&1 || { tail -20 "$WORK/meson.log"; exit 1; }
ninja -C "$WORK/build" -j"$(nproc)" > "$WORK/ninja.log" 2>&1 || { grep -m5 -A5 error "$WORK/ninja.log"; exit 1; }
B=/opt/devkitpro/devkitA64/bin/aarch64-none-elf
$B-ld -r --whole-archive "$WORK/build/libuam.a" -o "$WORK/uam_all.o"
# Every symbol UAM defines gets a prefix (the linker merges COMDAT groups - vtables, inline
# functions - by name, local or not, and UAM is a mesa fork like the GL driver the port also
# links), then all but the API are made local.
$B-nm --defined-only "$WORK/uam_all.o" | awk '{print $3}' | grep -v -x -e uam_compile_dksh -e uam_free -e '' \
  | sort -u | awk '{print $1" uamx_"$1}' > "$WORK/rename.txt"
$B-objcopy --redefine-syms="$WORK/rename.txt" "$WORK/uam_all.o"
$B-objcopy --keep-global-symbol=uam_compile_dksh --keep-global-symbol=uam_free "$WORK/uam_all.o"
rm -f "$OUT/lib/libuam.a"; $B-gcc-ar rcs "$OUT/lib/libuam.a" "$WORK/uam_all.o"
cp "$WORK/src/source/uam_api.h" "$OUT/include/"
echo "uam: $(du -h "$OUT/lib/libuam.a" | cut -f1), global symbols: $($B-nm -g --defined-only "$OUT/lib/libuam.a" | grep -c ' [TDBR] ')"
