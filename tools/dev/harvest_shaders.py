#!/usr/bin/env python3
"""Automated Deko3D shader-pack harvester and v8 fast-math precompile helper.

Provides two workflows in one title-agnostic CLI:
  1. Scan a port's deko3d.txt / logs for any on-console shader compiles
     ('compiled on the console') and cross-check missing keys against the
     port's shadercache/deko3d-fast.pack and precompile-fast.stamp.
  2. Rebuild a port's shadercache/deko3d-fast.pack with SM3DL_SHADER_FAST=1
     using starboard-shader-pack (host binary or Podman builder container),
     baking recipe >= 8 fast-math Early-Z Maxwell shaders and validating the
     resulting DKP1 pack header, DKSH entries, Early-Z count, and stamp.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
from typing import Any, Callable, Sequence

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import analyze_hw_logs  # noqa: E402
import bench_uam_shaders as bench  # noqa: E402


DEFAULT_ROOT = SCRIPT_DIR.parents[2]
DKP1_MAGIC = 0x31504B44  # "DKP1"
DKP1_VERSION = 1
MIN_FAST_V8_RECIPE = 8

COMPILED_STAGE_RE = re.compile(
    r"shaders:\s+(vertex|fragment)\s+([0-9a-fA-F]{16})\s+compiled on the console in\s+([0-9.]+)\s+ms\s+\((\d+)\s+bytes\)"
)
FAILED_STAGE_RE = re.compile(
    r"shaders:\s+(vertex|fragment)\s+([0-9a-fA-F]{16})\s+could not be compiled on the console"
)
SUMMARY_COMPILE_RE = re.compile(
    r"programs\s+\(([^)]+)\):\s+compiled on the console\s+(\d+)\s+\((\d+)\s+ms in all,\s+"
    r"(\d+)\s+blocking\s*/\s*([0-9.]+)\s+ms wait\s*/\s*max\s+([0-9.]+)\s+ms,\s+"
    r"(\d+)\s+waits cut short,\s+(\d+)\s+failed\),\s+read from the card\s+(\d+),\s+"
    r"draws skipped while compiling\s+(\d+)"
)
COMPILED_DKSH_RE = re.compile(r"^([0-9a-fA-F]{16})\.dksh$")


def parse_precompile_stamp(text: str) -> dict[str, Any]:
    """Parse precompile-fast.stamp key=value fields (recipe, uam, fast, romfs, code)."""
    kv: dict[str, str] = {}
    for tok in text.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k.strip()] = v.strip()
    recipe = int(kv["recipe"]) if kv.get("recipe", "").isdigit() else 0
    fast = int(kv["fast"]) if kv.get("fast", "").isdigit() else 0
    romfs = int(kv["romfs"]) if kv.get("romfs", "").isdigit() else 0
    code = int(kv["code"]) if kv.get("code", "").isdigit() else 0
    uam = kv.get("uam", "")
    return {
        "present": bool(kv),
        "raw": text.strip(),
        "recipe": recipe,
        "uam": uam,
        "fast": fast,
        "romfs_bytes": romfs,
        "code_bytes": code,
        "is_fast_v8": recipe >= MIN_FAST_V8_RECIPE and fast == 1,
    }


def scan_deko3d_console_compiles(
    log_path: pathlib.Path,
    *,
    all_sessions: bool = False,
) -> dict[str, Any]:
    """Scan deko3d.txt (or a directory containing deko3d.txt) for on-console compiles."""
    target = log_path
    if target.is_dir():
        for cand in (target / "deko3d.txt", target / "logs" / "deko3d.txt"):
            if cand.is_file():
                target = cand
                break

    if not target.is_file():
        return {
            "present": False,
            "path": str(target),
            "console_compiles": 0,
            "console_compile_ms": 0,
            "blocking_compiles": 0,
            "compile_failures": 0,
            "card_shader_reads": 0,
            "draws_skipped_compiling": 0,
            "compiled_shaders": [],
            "failed_shaders": [],
            "missing_hashes": [],
        }

    raw = target.read_text(encoding="utf-8", errors="replace")
    text = raw if all_sessions else analyze_hw_logs.slice_latest_session(
        raw, ("deko3d:", "Deko3D", "shaders: fragment arithmetic")
    )

    compiled_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    failed_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    summary_compiles = 0
    summary_ms = 0
    blocking = 0
    failures = 0
    card_reads = 0
    skipped = 0

    for line in text.splitlines():
        m = COMPILED_STAGE_RE.search(line)
        if m:
            stage = m.group(1)
            h = m.group(2).lower()
            compiled_by_key[(stage, h)] = {
                "stage": stage,
                "hash": h,
                "ms": float(m.group(3)),
                "bytes": int(m.group(4)),
            }
            continue
        mf = FAILED_STAGE_RE.search(line)
        if mf:
            stage = mf.group(1)
            h = mf.group(2).lower()
            failed_by_key[(stage, h)] = {"stage": stage, "hash": h}
            continue
        ms = SUMMARY_COMPILE_RE.search(line)
        if ms:
            summary_compiles = max(summary_compiles, int(ms.group(2)))
            summary_ms = max(summary_ms, int(ms.group(3)))
            blocking = max(blocking, int(ms.group(4)))
            failures = max(failures, int(ms.group(8)))
            card_reads = max(card_reads, int(ms.group(9)))
            skipped = max(skipped, int(ms.group(10)))

    compiled_list = sorted(compiled_by_key.values(), key=lambda x: (x["stage"], x["hash"]))
    failed_list = sorted(failed_by_key.values(), key=lambda x: (x["stage"], x["hash"]))
    missing_hashes = sorted({c["hash"] for c in compiled_list} | {f["hash"] for f in failed_list})
    total_compiles = max(summary_compiles, len(compiled_list))
    total_failures = max(failures, len(failed_list))

    return {
        "present": True,
        "path": str(target),
        "console_compiles": total_compiles,
        "console_compile_ms": summary_ms,
        "blocking_compiles": blocking,
        "compile_failures": total_failures,
        "card_shader_reads": card_reads,
        "draws_skipped_compiling": skipped,
        "compiled_shaders": compiled_list,
        "failed_shaders": failed_list,
        "missing_hashes": missing_hashes,
    }


def inspect_dkp1_pack(pack_path: pathlib.Path) -> dict[str, Any]:
    """Parse a DKP1 shader pack and inspect its keys, stages, GPRs, scratch, and Early-Z count."""
    if not pack_path.is_file():
        return {"present": False, "path": str(pack_path), "valid": False, "error": "pack not found"}
    data = pack_path.read_bytes()
    if len(data) < 16:
        return {"present": True, "path": str(pack_path), "valid": False, "error": "pack shorter than 16-byte header"}

    magic, version, count, _reserved = struct.unpack_from("<4I", data, 0)
    if magic != DKP1_MAGIC:
        return {"present": True, "path": str(pack_path), "valid": False, "error": f"bad magic 0x{magic:08x}"}
    if version != DKP1_VERSION:
        return {"present": True, "path": str(pack_path), "valid": False, "error": f"unsupported version {version}"}

    table_end = 16 + count * 24
    if table_end > len(data):
        return {"present": True, "path": str(pack_path), "valid": False, "error": "entry table truncated"}

    keys: set[str] = set()
    vertex_count = 0
    fragment_count = 0
    early_z_fragments = 0
    max_gprs = 0
    max_scratch = 0
    invalid_blobs = 0

    for idx in range(count):
        key, offset, size, stage, _ = struct.unpack_from("<QIIII", data, 16 + idx * 24)
        keys.add(f"{key:016x}")
        if stage == 0:
            vertex_count += 1
        elif stage == 1:
            fragment_count += 1
        if offset < table_end or offset + size > len(data):
            invalid_blobs += 1
            continue
        try:
            m = bench.parse_dksh_metrics(data[offset : offset + size])
            max_gprs = max(max_gprs, int(m["gprs"]))
            max_scratch = max(max_scratch, int(m["scratch_bytes"]))
            if stage == 1 and m.get("early_z") is True:
                early_z_fragments += 1
        except ValueError:
            invalid_blobs += 1

    return {
        "present": True,
        "path": str(pack_path),
        "valid": invalid_blobs == 0,
        "size_bytes": len(data),
        "total_entries": count,
        "vertex_entries": vertex_count,
        "fragment_entries": fragment_count,
        "early_z_fragments": early_z_fragments,
        "max_gprs": max_gprs,
        "max_scratch_bytes": max_scratch,
        "invalid_blobs": invalid_blobs,
        "keys": keys,
    }


def inspect_shadercache_dir(
    shadercache_dir: pathlib.Path,
    *,
    compiled_hashes: Sequence[str] = (),
) -> dict[str, Any]:
    """Inspect deko3d-fast.pack, precompile-fast.stamp, and compiled/*.dksh in a shadercache dir."""
    pack_path = shadercache_dir / "deko3d-fast.pack"
    stamp_path = shadercache_dir / "precompile-fast.stamp"
    compiled_dir = shadercache_dir / "compiled"

    pack_info = inspect_dkp1_pack(pack_path)
    pack_keys: set[str] = set(pack_info.pop("keys", set()))

    stamp_info = (
        parse_precompile_stamp(stamp_path.read_text(encoding="utf-8", errors="replace"))
        if stamp_path.is_file()
        else {"present": False, "recipe": 0, "uam": "", "fast": 0, "is_fast_v8": False}
    )

    on_disk_compiled: list[str] = []
    if compiled_dir.is_dir():
        for p in sorted(compiled_dir.iterdir()):
            m = COMPILED_DKSH_RE.match(p.name)
            if m and p.is_file():
                on_disk_compiled.append(m.group(1).lower())

    want_hashes = sorted({h.lower() for h in compiled_hashes})
    still_missing = [h for h in want_hashes if h not in pack_keys]
    covered = [h for h in want_hashes if h in pack_keys]

    return {
        "shadercache_dir": str(shadercache_dir),
        "pack": pack_info,
        "stamp": stamp_info,
        "compiled_dir_dksh_count": len(on_disk_compiled),
        "compiled_dir_hashes": on_disk_compiled[:20],
        "covered_hashes": covered,
        "still_missing_hashes": still_missing,
    }


def resolve_port_paths(
    slug: str,
    *,
    root: pathlib.Path,
    work_dir: pathlib.Path,
    game_dir_override: pathlib.Path | None = None,
    romfs_override: pathlib.Path | None = None,
    code_override: pathlib.Path | None = None,
    logs_override: pathlib.Path | None = None,
    out_dir_override: pathlib.Path | None = None,
) -> dict[str, pathlib.Path | None]:
    """Resolve romfs.bin, code.bin, logs/deko3d.txt, and shadercache/ for a port slug."""
    ryu_base = pathlib.Path.home() / "Library" / "Application Support" / "Ryujinx" / "sdcard" / "switch" / slug
    candidate_game_dirs: list[pathlib.Path] = []
    if game_dir_override is not None:
        candidate_game_dirs.append(game_dir_override)
    candidate_game_dirs.extend([
        work_dir / f"{slug}-bringup" / "sd" / "switch" / slug / "game",
        work_dir / f"{slug}-bringup" / "game",
        root / f"{slug}-switch" / "work" / "sd" / "switch" / slug / "game",
        ryu_base / "game",
    ])

    romfs = romfs_override
    code = code_override
    for gdir in candidate_game_dirs:
        if romfs is None and (gdir / "romfs.bin").is_file():
            romfs = gdir / "romfs.bin"
        if code is None and (gdir / "code.bin").is_file():
            code = gdir / "code.bin"
        if romfs is not None and code is not None:
            break

    logs_path = logs_override
    if logs_path is None:
        for cand in (ryu_base / "logs" / "deko3d.txt", work_dir / f"{slug}-bringup" / "logs" / "deko3d.txt"):
            if cand.is_file():
                logs_path = cand
                break
        if logs_path is None:
            logs_path = ryu_base / "logs" / "deko3d.txt"

    out_dir = out_dir_override or (ryu_base / "shadercache")
    return {
        "romfs": romfs,
        "code": code,
        "logs": logs_path,
        "shadercache": out_dir,
    }


def _parse_shader_pack_info(output: str) -> dict[str, Any]:
    info: dict[str, Any] = {"uam_identity": "", "recipe_version": 0, "per_warp_scratch": 0}
    for line in output.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k == "uam_identity":
            info["uam_identity"] = v
        elif k in ("recipe_version", "per_warp_scratch") and v.isdigit():
            info[k] = int(v)
    return info


def _default_runner(cmd: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)


def rebuild_fast_v8_pack(
    slug: str,
    *,
    romfs_path: pathlib.Path,
    code_path: pathlib.Path,
    out_dir: pathlib.Path,
    work_dir: pathlib.Path,
    jobs: int = 0,
    shader_pack_bin: pathlib.Path | None = None,
    container: str = "starboard-dev-builder",
    dry_run: bool = False,
    runner: Callable[..., subprocess.CompletedProcess[str]] = _default_runner,
) -> dict[str, Any]:
    """Rebuild shadercache/deko3d-fast.pack + precompile-fast.stamp with SM3DL_SHADER_FAST=1."""
    if not romfs_path.is_file():
        raise FileNotFoundError(f"romfs.bin not found: {romfs_path}")
    if not code_path.is_file():
        raise FileNotFoundError(f"code.bin not found: {code_path}")

    out_pack = out_dir / "deko3d-fast.pack"
    out_stamp = out_dir / "precompile-fast.stamp"

    local_bin = shader_pack_bin
    if local_bin is None:
        found = shutil.which("starboard-shader-pack")
        if found:
            local_bin = pathlib.Path(found)

    plan_steps: list[str] = []
    if local_bin is not None:
        build_cmd = [
            str(local_bin),
            "--build",
            "--romfs", str(romfs_path),
            "--code", str(code_path),
            "--out-pack", str(out_pack),
            "--out-stamp", str(out_stamp),
            "--fast", "1",
        ]
        if jobs > 0:
            build_cmd.extend(["--jobs", str(jobs)])
        plan_steps.append(f"SM3DL_SHADER_FAST=1 {' '.join(build_cmd)}")
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "mode": f"host:{local_bin}",
                "out_pack": str(out_pack),
                "out_stamp": str(out_stamp),
                "plan": plan_steps,
            }

        info_proc = runner([str(local_bin), "--info"])
        if info_proc.returncode != 0:
            raise RuntimeError(f"starboard-shader-pack --info failed: {(info_proc.stderr or info_proc.stdout).strip()}")
        cli_info = _parse_shader_pack_info(info_proc.stdout)
        if cli_info["recipe_version"] < MIN_FAST_V8_RECIPE:
            raise RuntimeError(
                f"starboard-shader-pack recipe_version={cli_info['recipe_version']} < {MIN_FAST_V8_RECIPE} "
                f"(rebuild starboard-shader-pack from latest starboard-ctr first)"
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["SM3DL_SHADER_FAST"] = "1"
        proc = runner(build_cmd, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"starboard-shader-pack --build failed: {(proc.stderr or proc.stdout).strip()}")
        return {
            "ok": True,
            "dry_run": False,
            "mode": f"host:{local_bin}",
            "cli_info": cli_info,
            "build_output": proc.stdout.strip(),
            "out_pack": str(out_pack),
            "out_stamp": str(out_stamp),
            "plan": plan_steps,
        }

    # Container path: refresh /devbuild/host-shader-pack-build/starboard-shader-pack and build with SM3DL_SHADER_FAST=1.
    ctr_tmp = f"/tmp/starboard_harvest_{slug}_{os.getpid()}"
    ctr_pack = f"{ctr_tmp}/deko3d-fast.pack"
    ctr_stamp = f"{ctr_tmp}/precompile-fast.stamp"

    def _to_container_work_path(p: pathlib.Path) -> str | None:
        try:
            rel = p.resolve().relative_to(work_dir.resolve())
            return f"/work/{rel.as_posix()}"
        except ValueError:
            return None

    ctr_romfs = _to_container_work_path(romfs_path)
    ctr_code = _to_container_work_path(code_path)
    jobs_arg = f" --jobs {jobs}" if jobs > 0 else ""

    plan_steps.append(f"podman exec {container} ninja -C /devbuild/host-shader-pack-build starboard-shader-pack")
    plan_steps.append(f"podman exec {container} /devbuild/host-shader-pack-build/starboard-shader-pack --info (require recipe >= {MIN_FAST_V8_RECIPE})")
    if ctr_romfs is None:
        plan_steps.append(f"podman cp {romfs_path} {container}:{ctr_tmp}/romfs.bin")
        ctr_romfs = f"{ctr_tmp}/romfs.bin"
    if ctr_code is None:
        plan_steps.append(f"podman cp {code_path} {container}:{ctr_tmp}/code.bin")
        ctr_code = f"{ctr_tmp}/code.bin"
    plan_steps.append(
        f"podman exec -e SM3DL_SHADER_FAST=1 {container} "
        f"/devbuild/host-shader-pack-build/starboard-shader-pack --build "
        f"--romfs {ctr_romfs} --code {ctr_code} --out-pack {ctr_pack} --out-stamp {ctr_stamp} --fast 1{jobs_arg}"
    )
    plan_steps.append(f"podman cp {container}:{ctr_pack} -> {out_pack} and {ctr_stamp} -> {out_stamp}")

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "mode": f"podman:{container}",
            "out_pack": str(out_pack),
            "out_stamp": str(out_stamp),
            "plan": plan_steps,
        }

    # 1. Rebuild host shader-pack CLI inside builder container to guarantee latest v8 codegen.
    ninja_proc = runner([
        "podman", "exec", container, "ninja", "-C", "/devbuild/host-shader-pack-build", "starboard-shader-pack"
    ])
    if ninja_proc.returncode != 0:
        raise RuntimeError(
            f"failed refreshing starboard-shader-pack in {container}: "
            f"{(ninja_proc.stderr or ninja_proc.stdout).strip()}"
        )

    info_proc = runner([
        "podman", "exec", container, "/devbuild/host-shader-pack-build/starboard-shader-pack", "--info"
    ])
    if info_proc.returncode != 0:
        raise RuntimeError(f"starboard-shader-pack --info failed: {(info_proc.stderr or info_proc.stdout).strip()}")
    cli_info = _parse_shader_pack_info(info_proc.stdout)
    if cli_info["recipe_version"] < MIN_FAST_V8_RECIPE:
        raise RuntimeError(
            f"container starboard-shader-pack recipe_version={cli_info['recipe_version']} < {MIN_FAST_V8_RECIPE}"
        )

    mk = runner(["podman", "exec", container, "mkdir", "-p", ctr_tmp])
    if mk.returncode != 0:
        raise RuntimeError(f"mkdir {ctr_tmp} failed in {container}: {(mk.stderr or mk.stdout).strip()}")

    try:
        if ctr_romfs == f"{ctr_tmp}/romfs.bin":
            cp_r = runner(["podman", "cp", str(romfs_path), f"{container}:{ctr_romfs}"])
            if cp_r.returncode != 0:
                raise RuntimeError(f"podman cp romfs.bin failed: {(cp_r.stderr or cp_r.stdout).strip()}")
        if ctr_code == f"{ctr_tmp}/code.bin":
            cp_c = runner(["podman", "cp", str(code_path), f"{container}:{ctr_code}"])
            if cp_c.returncode != 0:
                raise RuntimeError(f"podman cp code.bin failed: {(cp_c.stderr or cp_c.stdout).strip()}")

        bcmd = [
            "podman", "exec", "-e", "SM3DL_SHADER_FAST=1", container,
            "/devbuild/host-shader-pack-build/starboard-shader-pack",
            "--build",
            "--romfs", ctr_romfs,
            "--code", ctr_code,
            "--out-pack", ctr_pack,
            "--out-stamp", ctr_stamp,
            "--fast", "1",
        ]
        if jobs > 0:
            bcmd.extend(["--jobs", str(jobs)])
        build_proc = runner(bcmd)
        if build_proc.returncode != 0:
            raise RuntimeError(
                f"starboard-shader-pack --build failed: {(build_proc.stderr or build_proc.stdout).strip()}"
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_pack = out_dir / f".deko3d-fast.pack.tmp.{os.getpid()}"
        tmp_stamp = out_dir / f".precompile-fast.stamp.tmp.{os.getpid()}"
        try:
            p1 = runner(["podman", "cp", f"{container}:{ctr_pack}", str(tmp_pack)])
            if p1.returncode != 0:
                raise RuntimeError(f"podman cp pack back failed: {(p1.stderr or p1.stdout).strip()}")
            p2 = runner(["podman", "cp", f"{container}:{ctr_stamp}", str(tmp_stamp)])
            if p2.returncode != 0:
                raise RuntimeError(f"podman cp stamp back failed: {(p2.stderr or p2.stdout).strip()}")
            os.replace(tmp_pack, out_pack)
            os.replace(tmp_stamp, out_stamp)
        finally:
            tmp_pack.unlink(missing_ok=True)
            tmp_stamp.unlink(missing_ok=True)
    finally:
        runner(["podman", "exec", container, "rm", "-rf", ctr_tmp])

    return {
        "ok": True,
        "dry_run": False,
        "mode": f"podman:{container}",
        "cli_info": cli_info,
        "build_output": build_proc.stdout.strip(),
        "out_pack": str(out_pack),
        "out_stamp": str(out_stamp),
        "plan": plan_steps,
    }


def format_harvest_summary(report: dict[str, Any]) -> str:
    slug = report["port"]
    status = "PASS" if report["passed"] else "FAIL"
    lines = [f"=== Starboard Shader Harvest & Pack ({slug}): {status} ==="]

    scan = report.get("log_scan") or {}
    if scan.get("present"):
        lines.append(
            f"logs ({scan['path']}): console_compiles={scan['console_compiles']} "
            f"({scan['console_compile_ms']}ms, blocking={scan['blocking_compiles']}, "
            f"failed={scan['compile_failures']}, skipped_draws={scan['draws_skipped_compiling']}, "
            f"card_reads={scan['card_shader_reads']})"
        )
        for item in (scan.get("compiled_shaders") or [])[:15]:
            lines.append(
                f"  [CONSOLE-COMPILE] {item['stage']:8s} {item['hash']} ({item['ms']:.0f}ms, {item['bytes']} B)"
            )
        for item in (scan.get("failed_shaders") or [])[:10]:
            lines.append(f"  [COMPILE-FAIL   ] {item['stage']:8s} {item['hash']}")
    else:
        lines.append(f"logs: none found at {scan.get('path', '-')}")

    rebuild = report.get("rebuild")
    if rebuild is not None:
        tag = "DRY-RUN" if rebuild.get("dry_run") else ("OK" if rebuild.get("ok") else "FAIL")
        lines.append(f"rebuild-fast-v8 ({rebuild.get('mode', '?')}): {tag}")
        if rebuild.get("build_output"):
            lines.append(f"  {rebuild['build_output']}")
        if rebuild.get("dry_run"):
            for step in rebuild.get("plan") or []:
                lines.append(f"  PLAN: {step}")

    cache = report.get("shadercache") or {}
    pack = cache.get("pack") or {}
    stamp = cache.get("stamp") or {}
    if pack.get("present"):
        lines.append(
            f"pack ({pack['path']}): valid={int(pack['valid'])} entries={pack.get('total_entries', 0)} "
            f"(vert={pack.get('vertex_entries', 0)}, frag={pack.get('fragment_entries', 0)}, "
            f"early_z_frag={pack.get('early_z_fragments', 0)}) max_gprs={pack.get('max_gprs', 0)} "
            f"max_scratch={pack.get('max_scratch_bytes', 0)}B size={pack.get('size_bytes', 0):,}B"
        )
    else:
        lines.append(f"pack: missing ({pack.get('path', '-')})")

    if stamp.get("present"):
        lines.append(
            f"stamp: recipe={stamp['recipe']} fast={stamp['fast']} uam={stamp['uam']} "
            f"fast_v8={'YES' if stamp['is_fast_v8'] else 'STALE'}"
        )
    if cache.get("still_missing_hashes"):
        lines.append(
            f"missing_in_pack ({len(cache['still_missing_hashes'])}): "
            + ", ".join(cache["still_missing_hashes"][:10])
        )
    if report.get("failures"):
        lines.append("failures:")
        for msg in report["failures"]:
            lines.append(f"  - {msg}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Scan deko3d.txt for on-console shader compiles and rebuild v8 fast-math deko3d-fast.pack."
    )
    ap.add_argument("port", help="Port slug (matching sdmc:/switch/<port>)")
    ap.add_argument("--logs", type=pathlib.Path, default=None, help="Path to deko3d.txt or logs/ directory")
    ap.add_argument("--all-sessions", action="store_true", help="Scan all sessions in deko3d.txt instead of latest only")
    ap.add_argument("--rebuild-fast-v8", action="store_true", help="Rebuild deko3d-fast.pack with SM3DL_SHADER_FAST=1 (v8 Early-Z)")
    ap.add_argument("--game-dir", type=pathlib.Path, default=None, help="Directory holding romfs.bin and code.bin")
    ap.add_argument("--romfs", type=pathlib.Path, default=None, help="Explicit path to romfs.bin")
    ap.add_argument("--code", type=pathlib.Path, default=None, help="Explicit path to code.bin")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None, help="Target shadercache/ directory")
    ap.add_argument("--jobs", type=int, default=0, help="Parallel UAM workers (0 = auto)")
    ap.add_argument("--shader-pack-bin", type=pathlib.Path, default=None, help="Optional host starboard-shader-pack binary")
    ap.add_argument("--container", default="starboard-dev-builder", help="Podman builder container name")
    ap.add_argument("--allow-missing", action="store_true", help="Exit 0 even if console compiles are detected")
    ap.add_argument("--dry-run", action="store_true", help="Preview rebuild commands without running them")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args(argv)

    root = pathlib.Path(os.environ.get("STARBOARD_ROOT") or DEFAULT_ROOT)
    work_dir = pathlib.Path(os.environ.get("STARBOARD_WORK") or (root / "sm3dl-switch" / "work"))
    paths = resolve_port_paths(
        args.port,
        root=root,
        work_dir=work_dir,
        game_dir_override=args.game_dir,
        romfs_override=args.romfs,
        code_override=args.code,
        logs_override=args.logs,
        out_dir_override=args.out_dir,
    )

    log_scan = scan_deko3d_console_compiles(paths["logs"], all_sessions=args.all_sessions)
    failures: list[str] = []
    rebuild_res: dict[str, Any] | None = None

    if args.rebuild_fast_v8:
        if paths["romfs"] is None or paths["code"] is None:
            print(
                f"error: could not locate romfs.bin and code.bin for '{args.port}' (pass --game-dir or --romfs/--code)",
                file=sys.stderr,
            )
            return 2
        try:
            rebuild_res = rebuild_fast_v8_pack(
                args.port,
                romfs_path=paths["romfs"],
                code_path=paths["code"],
                out_dir=paths["shadercache"],
                work_dir=work_dir,
                jobs=args.jobs,
                shader_pack_bin=args.shader_pack_bin,
                container=args.container,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            failures.append(f"rebuild-fast-v8 failed: {exc}")

    shadercache = inspect_shadercache_dir(
        paths["shadercache"],
        compiled_hashes=log_scan.get("missing_hashes") or (),
    )

    if args.rebuild_fast_v8 and not args.dry_run and not failures:
        if not shadercache["pack"].get("valid"):
            failures.append("rebuilt deko3d-fast.pack failed DKP1/DKSH validation")
        if not shadercache["stamp"].get("is_fast_v8"):
            failures.append(
                f"rebuilt stamp is not fast v8 (recipe={shadercache['stamp'].get('recipe')}, fast={shadercache['stamp'].get('fast')})"
            )
    elif not args.rebuild_fast_v8 and not args.allow_missing:
        if log_scan["console_compiles"] > 0:
            failures.append(
                f"detected {log_scan['console_compiles']} on-console shader compile(s) "
                f"(hashes={len(log_scan['missing_hashes'])})"
            )
        if log_scan["compile_failures"] > 0:
            failures.append(f"detected {log_scan['compile_failures']} shader compile failure(s)")
        if shadercache["stamp"].get("present") and not shadercache["stamp"].get("is_fast_v8"):
            failures.append(
                f"shadercache precompile-fast.stamp is stale (recipe={shadercache['stamp']['recipe']} < {MIN_FAST_V8_RECIPE})"
            )

    report: dict[str, Any] = {
        "port": args.port,
        "passed": len(failures) == 0,
        "failures": failures,
        "log_scan": log_scan,
        "rebuild": rebuild_res,
        "shadercache": shadercache,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_harvest_summary(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
