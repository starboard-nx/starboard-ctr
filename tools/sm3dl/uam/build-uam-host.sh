#!/usr/bin/env bash
# build-uam-host.sh UAM_SOURCE WORK OUT_DIR [--arch arm64|x86_64]
# Builds devkitPro/uam as a native host static library (libuam.a) for Linux,
# macOS (arm64 or cross-compiled x86_64), or Windows (MSYS2 MinGW-w64).
# UAM_SOURCE must be a checkout prepared by fetch-uam.sh (with uam-switch-library.patch).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=${1:?usage: build-uam-host.sh UAM_SOURCE WORK OUT_DIR [--arch arm64|x86_64]}
WORK=${2:?usage: build-uam-host.sh UAM_SOURCE WORK OUT_DIR [--arch arm64|x86_64]}
OUT=${3:?usage: build-uam-host.sh UAM_SOURCE WORK OUT_DIR [--arch arm64|x86_64]}
shift 3

ARCH=""
while [ $# -gt 0 ]; do
  case "$1" in
    --arch)
      ARCH=${2:?--arch requires a value (arm64 or x86_64)}
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

rm -rf "$WORK"
mkdir -p "$WORK" "$OUT/include" "$OUT/lib"

# On macOS, /usr/bin/bison is GNU Bison 2.3 (2006), which is too old for Mesa's
# GLSL grammar. Prefer Homebrew bison if present.
if [ "$(uname -s)" = "Darwin" ]; then
  for d in /opt/homebrew/opt/bison/bin /usr/local/opt/bison/bin; do
    if [ -x "$d/bison" ]; then
      export PATH="$d:$PATH"
      break
    fi
  done
fi

# UAM 1.1.0's meson.build checks `from distutils.version import StrictVersion`
# for Mako >= 0.8.0, which Python 3.12+ removed from stdlib. Provide a tiny
# PYTHONPATH shim only when distutils.version is unavailable so we never have
# to modify uam-switch-library.patch (which keeps SM3DL_UAM_IDENTITY unchanged).
if ! python3 -c "from distutils.version import StrictVersion" >/dev/null 2>&1; then
  mkdir -p "$WORK/pyshim/distutils"
  cat > "$WORK/pyshim/distutils/__init__.py" <<'PYEOF'
PYEOF
  cat > "$WORK/pyshim/distutils/version.py" <<'PYEOF'
class StrictVersion:
    def __init__(self, vstring):
        parts = []
        for tok in str(vstring).split("."):
            digits = "".join(ch for ch in tok if ch.isdigit())
            parts.append(int(digits) if digits else 0)
        self.version = tuple(parts)

    def __gt__(self, other):
        return self.version > other.version

    def __ge__(self, other):
        return self.version >= other.version

    def __lt__(self, other):
        return self.version < other.version

    def __le__(self, other):
        return self.version <= other.version

    def __eq__(self, other):
        return self.version == other.version
PYEOF
  export PYTHONPATH="$WORK/pyshim${PYTHONPATH:+:$PYTHONPATH}"
fi

MESON_ARGS=()
OS_NAME=$(uname -s)
if [ "$OS_NAME" = "Darwin" ]; then
  TARGET_ARCH="${ARCH:-$(uname -m)}"
  HOST_ARCH="$(uname -m)"
  MIN_MACOS="11.0"
  if [ "$TARGET_ARCH" = "x86_64" ]; then
    MIN_MACOS="10.15"
  fi
  if [ "$TARGET_ARCH" != "$HOST_ARCH" ]; then
    CROSS_FILE="$WORK/darwin-${TARGET_ARCH}.ini"
    CPU_FAMILY="x86_64"
    if [ "$TARGET_ARCH" = "arm64" ]; then
      CPU_FAMILY="aarch64"
    fi
    cat > "$CROSS_FILE" <<EOF
[binaries]
c = 'clang'
cpp = 'clang++'
ar = 'ar'
strip = 'strip'

[built-in options]
c_args = ['-arch', '${TARGET_ARCH}', '-mmacosx-version-min=${MIN_MACOS}']
cpp_args = ['-arch', '${TARGET_ARCH}', '-mmacosx-version-min=${MIN_MACOS}']
c_link_args = ['-arch', '${TARGET_ARCH}', '-mmacosx-version-min=${MIN_MACOS}']
cpp_link_args = ['-arch', '${TARGET_ARCH}', '-mmacosx-version-min=${MIN_MACOS}']

[host_machine]
system = 'darwin'
cpu_family = '${CPU_FAMILY}'
cpu = '${TARGET_ARCH}'
endian = 'little'
EOF
    MESON_ARGS+=(--cross-file "$CROSS_FILE")
  else
    MESON_ARGS+=(
      "-Dc_args=['-arch','${TARGET_ARCH}','-mmacosx-version-min=${MIN_MACOS}']"
      "-Dcpp_args=['-arch','${TARGET_ARCH}','-mmacosx-version-min=${MIN_MACOS}']"
      "-Dc_link_args=['-arch','${TARGET_ARCH}','-mmacosx-version-min=${MIN_MACOS}']"
      "-Dcpp_link_args=['-arch','${TARGET_ARCH}','-mmacosx-version-min=${MIN_MACOS}']"
    )
  fi
fi

# Apply uam-switch-perf.patch on a working copy so SM3DL_UAM_IDENTITY (hashed
# from fetch-uam.sh + uam-switch-library.patch) stays unchanged and $SRC stays clean.
cp -a "$SRC" "$WORK/src"
if [ -f "$HERE/uam-switch-perf.patch" ]; then
  if ! patch -d "$WORK/src" -p1 -R --dry-run -s -f < "$HERE/uam-switch-perf.patch" >/dev/null 2>&1; then
    patch -d "$WORK/src" -p1 --forward < "$HERE/uam-switch-perf.patch" > "$WORK/patch.log" 2>&1 \
      || { cat "$WORK/patch.log" >&2; exit 1; }
  fi
fi

meson setup "$WORK/build" "$WORK/src" "${MESON_ARGS[@]}" > "$WORK/meson.log" 2>&1 \
  || { tail -40 "$WORK/meson.log" >&2; exit 1; }

JOBS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
ninja -C "$WORK/build" -j "$JOBS" libuam.a > "$WORK/ninja.log" 2>&1 \
  || { grep -m10 -A5 -i "error:" "$WORK/ninja.log" >&2 || tail -40 "$WORK/ninja.log" >&2; exit 1; }

cp "$WORK/build/libuam.a" "$OUT/lib/libuam.a"
cp "$WORK/src/source/uam_api.h" "$OUT/include/uam_api.h"
echo "host uam: $(du -h "$OUT/lib/libuam.a" | cut -f1) ($OUT/lib/libuam.a)"
