#!/usr/bin/env python3
"""Unit tests for tools/dev/harvest_shaders.py (synthetic logs, DKP1 packs, mocked rebuild)."""

from __future__ import annotations

import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

TOOLS_DEV = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DEV) not in sys.path:
    sys.path.insert(0, str(TOOLS_DEV))

import bench_uam_shaders as bench  # noqa: E402
import harvest_shaders as hs  # noqa: E402


def _make_dksh(prog_type: int, gprs: int, early_z: bool = False, scratch: int = 0) -> bytes:
    control = bytearray(256)
    struct.pack_into("<6I", control, 0, bench.DKSH_MAGIC, 24, 256, 256, 24, 1)
    struct.pack_into("<6I", control, 24, prog_type, 0x30, gprs, 0, 0, scratch)
    if prog_type == 1:
        control[24 + 25] = 1 if early_z else 0
    return bytes(control) + (b"\x00" * 256)


def _make_dkp1_pack(entries: list[tuple[int, int, bytes]]) -> bytes:
    ordered = sorted(entries, key=lambda x: x[0])
    header_sz = 16
    table_sz = len(ordered) * 24
    offset = header_sz + table_sz
    table = bytearray()
    blobs = bytearray()
    for key, stage, blob in ordered:
        table.extend(struct.pack("<QIIII", key, offset, len(blob), stage, 0))
        blobs.extend(blob)
        offset += len(blob)
    hdr = struct.pack("<4I", hs.DKP1_MAGIC, hs.DKP1_VERSION, len(ordered), 0)
    return hdr + bytes(table) + bytes(blobs)


class HarvestShadersTests(unittest.TestCase):
    def test_scan_deko3d_logs_catches_console_compiled_hashes_and_failures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = pathlib.Path(td) / "deko3d.txt"
            log.write_text(
                "deko3d: old session\n"
                "shaders: fragment 1111111111111111 compiled on the console in 50 ms (1024 bytes)\n"
                "deko3d: ready\n"
                "shaders: vertex 0123456789abcdef compiled on the console in 140 ms (4096 bytes)\n"
                "shaders: fragment fedcba9876543210 compiled on the console in 28 ms (2048 bytes)\n"
                "shaders: fragment aabbccddeeff0011 could not be compiled on the console\n"
                "programs (frame): compiled on the console 2 (168 ms in all, 1 blocking / 42.0 ms wait / max 42.0 ms, "
                "0 waits cut short, 1 failed), read from the card 24, draws skipped while compiling 3\n",
                encoding="utf-8",
            )
            res = hs.scan_deko3d_console_compiles(log)
            self.assertTrue(res["present"])
            self.assertEqual(res["console_compiles"], 2)
            self.assertEqual(res["console_compile_ms"], 168)
            self.assertEqual(res["blocking_compiles"], 1)
            self.assertEqual(res["compile_failures"], 1)
            self.assertEqual(res["draws_skipped_compiling"], 3)
            self.assertEqual(
                res["missing_hashes"],
                ["0123456789abcdef", "aabbccddeeff0011", "fedcba9876543210"],
            )
            # Old session hash must be excluded by latest-session slicing.
            self.assertNotIn("1111111111111111", res["missing_hashes"])

            all_res = hs.scan_deko3d_console_compiles(log, all_sessions=True)
            self.assertIn("1111111111111111", all_res["missing_hashes"])

    def test_inspect_dkp1_pack_stamp_and_missing_hash_crosscheck(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = pathlib.Path(td) / "shadercache"
            cache.mkdir()
            pack_bytes = _make_dkp1_pack([
                (0x0123456789ABCDEF, 0, _make_dksh(0, gprs=16)),
                (0x1122334455667788, 1, _make_dksh(1, gprs=24, early_z=True)),
                (0x2233445566778899, 1, _make_dksh(1, gprs=30, early_z=False)),
            ])
            (cache / "deko3d-fast.pack").write_bytes(pack_bytes)
            (cache / "precompile-fast.stamp").write_text(
                "recipe=8 uam=e876af5a8ae43fb2 fast=1 romfs=1024 code=512\n",
                encoding="utf-8",
            )
            info = hs.inspect_shadercache_dir(
                cache,
                compiled_hashes=["0123456789abcdef", "fedcba9876543210"],
            )
            self.assertTrue(info["pack"]["valid"])
            self.assertEqual(info["pack"]["total_entries"], 3)
            self.assertEqual(info["pack"]["vertex_entries"], 1)
            self.assertEqual(info["pack"]["fragment_entries"], 2)
            self.assertEqual(info["pack"]["early_z_fragments"], 1)
            self.assertEqual(info["pack"]["max_gprs"], 30)
            self.assertTrue(info["stamp"]["is_fast_v8"])
            self.assertEqual(info["covered_hashes"], ["0123456789abcdef"])
            self.assertEqual(info["still_missing_hashes"], ["fedcba9876543210"])

            # Stale recipe=7 stamp must be detected as not fast v8.
            stale = hs.parse_precompile_stamp("recipe=7 uam=e876af5a8ae43fb2 fast=1 romfs=1024 code=512\n")
            self.assertFalse(stale["is_fast_v8"])

    def test_rebuild_fast_v8_host_and_dry_run_enforces_fast_env_and_recipe_v8(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            romfs = root / "romfs.bin"
            code = root / "code.bin"
            romfs.write_bytes(b"IVFC" + b"\x00" * 60)
            code.write_bytes(b"\x00" * 64)
            out_dir = root / "shadercache"
            fake_bin = root / "starboard-shader-pack"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            # 1. Dry-run returns plan with SM3DL_SHADER_FAST=1 and --fast 1 without executing.
            dry = hs.rebuild_fast_v8_pack(
                "demo",
                romfs_path=romfs,
                code_path=code,
                out_dir=out_dir,
                work_dir=root,
                shader_pack_bin=fake_bin,
                dry_run=True,
            )
            self.assertTrue(dry["ok"])
            self.assertTrue(dry["dry_run"])
            self.assertIn("SM3DL_SHADER_FAST=1", dry["plan"][0])
            self.assertIn("--fast 1", dry["plan"][0])

            # 2. Live run with mocked runner verifies SM3DL_SHADER_FAST=1 env and rejects recipe < 8.
            seen_cmds: list[tuple[list[str], str | None]] = []

            def fake_runner_v7(cmd: list[str], *, env=None):
                seen_cmds.append((cmd, (env or {}).get("SM3DL_SHADER_FAST")))
                return subprocess.CompletedProcess(cmd, 0, stdout="uam_identity=abc\nrecipe_version=7\n", stderr="")

            with self.assertRaises(RuntimeError) as ctx:
                hs.rebuild_fast_v8_pack(
                    "demo",
                    romfs_path=romfs,
                    code_path=code,
                    out_dir=out_dir,
                    work_dir=root,
                    shader_pack_bin=fake_bin,
                    dry_run=False,
                    runner=fake_runner_v7,
                )
            self.assertIn("recipe_version=7 < 8", str(ctx.exception))

            seen_cmds.clear()

            def fake_runner_v8(cmd: list[str], *, env=None):
                seen_cmds.append((cmd, (env or {}).get("SM3DL_SHADER_FAST")))
                if "--info" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="uam_identity=abc\nrecipe_version=8\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="written=42 failed=0 uam=abc recipe=8\n", stderr="")

            ok = hs.rebuild_fast_v8_pack(
                "demo",
                romfs_path=romfs,
                code_path=code,
                out_dir=out_dir,
                work_dir=root,
                jobs=4,
                shader_pack_bin=fake_bin,
                dry_run=False,
                runner=fake_runner_v8,
            )
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["cli_info"]["recipe_version"], 8)
            build_call = [entry for entry in seen_cmds if "--build" in entry[0]][0]
            self.assertEqual(build_call[1], "1")
            self.assertIn("--fast", build_call[0])
            self.assertIn("--jobs", build_call[0])


if __name__ == "__main__":
    unittest.main()
