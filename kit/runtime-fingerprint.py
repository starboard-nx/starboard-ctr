#!/usr/bin/env python3
"""Compute a deterministic SHA-256 fingerprint of all Switch runtime sources.

Used to ensure a prebuilt Switch runtime archive matches the exact port runtime
sources in this checkout before linking. Works with or without a .git directory
and reads only tracked/source files (never build outputs or game dumps).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOTS = (
    "CMakeLists.txt",
    "CMake/runtime-cvars.cmake",
    "CMake/sm3dl_target_defaults.cmake",
    "CMake/starboard_ctr_runtime.cmake",
    "CMake/Utils.cmake",
    "CMake/sm3dl",
    "kit/Containerfile",
    "kit/build-prebuilt-runtime.sh",
    "kit/fetch-deps.sh",
    "port/patch-switch-libgcc-unwind.py",
    "runtime/sm3dl_module",
    "runtime/three_ds_recomp",
    "tools/ctr_services/y2r_service.h",
    "tools/sm3dl/native_a32_runtime/mass_cpp",
    "tools/sm3dl/native_a32_runtime/sm3dl_aot_architectural_state.h",
    "tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_aarch64.h",
    "tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_fast.h",
    "tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_ops.cpp",
    "tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_ops.h",
    "tools/sm3dl/native_a32_runtime/sm3dl_native_mtx3x4_kernel.h",
    "tools/sm3dl/native_a32_runtime/upstream/recomp",
    "tools/sm3dl/native_a32_runtime/upstream/sm3dl_a32_provenance.h",
    "tools/sm3dl/native_demo_host",
    "tools/sm3dl/native_game_runtime",
    "tools/sm3dl/native_pica_frontend",
    "tools/sm3dl/third_party",
    "tools/sm3dl/uam",
    "tools/sm3dl_release/cmake/TitleSupport.cmake",
    "tools/three_ds/input",
)

IGNORED_DIRS = {"__pycache__", ".git", "build"}
IGNORED_SUFFIXES = (".pyc", ".pyo", ".o", ".a", ".elf", ".nro")


def compute_fingerprint(repo: Path) -> str:
    digest = hashlib.sha256()
    paths: list[Path] = []
    for rel in ROOTS:
        target = repo / rel
        if target.is_file():
            paths.append(target)
        elif target.is_dir():
            for child in sorted(target.rglob("*")):
                if not child.is_file():
                    continue
                if any(part in IGNORED_DIRS for part in child.parts):
                    continue
                if child.suffix in IGNORED_SUFFIXES:
                    continue
                paths.append(child)
    for path in sorted(set(paths)):
        rel_posix = path.relative_to(repo).as_posix()
        data = path.read_bytes()
        digest.update(rel_posix.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def main() -> int:
    repo = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    print(compute_fingerprint(repo))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
