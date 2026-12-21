#!/usr/bin/env python3
"""Unit tests for the dump-free build kit scripts (kit/).

Builds synthetic NCSD (.3ds/.cci), NCCH (.cxi), CIA (.cia), SMDH, and folder
inputs using dummy bytes only — no game data, keys, or ROM files.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

KIT_DIR = Path(__file__).resolve().parent
REPO_DIR = KIT_DIR.parent
MEDIA_UNIT = 0x200


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_smdh(short_title: str = "SYNTHETIC TEST TITLE") -> bytes:
    buf = bytearray(0x24C0 + 48 * 48 * 2)
    buf[0:4] = b"SMDH"
    encoded = short_title.encode("utf-16-le")
    buf[8 + 0x200 : 8 + 0x200 + len(encoded)] = encoded
    # Fill 48x48 RGB565 icon with a deterministic gradient
    offset = 0x24C0
    for idx in range(48 * 48):
        r = idx % 32
        g = (idx // 32) % 64
        b = (idx // 64) % 32
        struct.pack_into("<H", buf, offset + idx * 2, (r << 11) | (g << 5) | b)
    return bytes(buf)


def _align(value: int, step: int) -> int:
    return (value + step - 1) & ~(step - 1)


def _build_synthetic_ncch(
    code: bytes,
    exheader: bytes,
    romfs: bytes,
    icon: bytes,
    *,
    banner: bytes = b"SYNTH_BANNER",
    corrupt_romfs_magic: bool = False,
) -> bytes:
    assert len(exheader) == 0x800
    # ExeFS layout: 0x200 header + .code + icon + banner (each padded to 0x200)
    exefs_header = bytearray(0x200)
    sections = [
        (b".code", code),
        (b"icon", icon),
        (b"banner", banner),
    ]
    exefs_body = bytearray()
    for idx, (sec_name, sec_data) in enumerate(sections):
        rel_off = len(exefs_body)
        struct.pack_into("<8sII", exefs_header, idx * 16, sec_name, rel_off, len(sec_data))
        exefs_body.extend(sec_data)
        pad = _align(len(exefs_body), MEDIA_UNIT) - len(exefs_body)
        exefs_body.extend(b"\0" * pad)
    exefs_blob = bytes(exefs_header) + bytes(exefs_body)

    romfs_padded = bytearray(romfs)
    if corrupt_romfs_magic:
        romfs_padded[0:4] = b"\xDE\xAD\xBE\xEF"
    pad_romfs = _align(len(romfs_padded), MEDIA_UNIT) - len(romfs_padded)
    romfs_padded.extend(b"\0" * pad_romfs)

    # Partition layout:
    # 0x0000: NCCH header (0x200)
    # 0x0200: ExHeader (0x800)
    # 0x0A00: ExeFS
    # next:   RomFS
    exefs_offset = 0x200 + 0x800
    romfs_offset = exefs_offset + len(exefs_blob)
    total_size = romfs_offset + len(romfs_padded)

    ncch_hdr = bytearray(0x200)
    ncch_hdr[0x100:0x104] = b"NCCH"
    struct.pack_into("<I", ncch_hdr, 0x104, total_size // MEDIA_UNIT)
    struct.pack_into("<Q", ncch_hdr, 0x118, 0x0004000000053F00)
    struct.pack_into("<I", ncch_hdr, 0x180, 0x400)  # ExHeader size (non-zero)
    ncch_hdr[0x18D] = 0x02  # executable flag
    ncch_hdr[0x18F] = 0x04  # NoCrypto
    struct.pack_into("<II", ncch_hdr, 0x1A0, exefs_offset // MEDIA_UNIT, len(exefs_blob) // MEDIA_UNIT)
    struct.pack_into("<II", ncch_hdr, 0x1B0, romfs_offset // MEDIA_UNIT, len(romfs_padded) // MEDIA_UNIT)

    return bytes(ncch_hdr) + exheader + exefs_blob + bytes(romfs_padded)


def _wrap_ncsd(ncch: bytes) -> bytes:
    part_offset = 0x4000
    hdr = bytearray(part_offset)
    hdr[0x100:0x104] = b"NCSD"
    struct.pack_into("<I", hdr, 0x104, (part_offset + len(ncch)) // MEDIA_UNIT)
    struct.pack_into("<II", hdr, 0x120, part_offset // MEDIA_UNIT, len(ncch) // MEDIA_UNIT)
    return bytes(hdr) + ncch


def _wrap_cia(ncch: bytes, *, encrypted: bool = False) -> bytes:
    header_size = 0x2020
    cert_size = 0xA00
    ticket_size = 0x350
    sig_type = 0x10001  # RSA-2048 SHA-256 (0x100 + 0x3C)
    sig_payload_size = 0x100 + 0x3C
    tmd_chunk_offset = 4 + sig_payload_size + 0xC4 + 64 * 0x24
    tmd_size = tmd_chunk_offset + 0x30

    header = bytearray(header_size)
    struct.pack_into(
        "<IHHIIIIQ",
        header,
        0,
        header_size,
        0,
        0,
        cert_size,
        ticket_size,
        tmd_size,
        0,
        len(ncch),
    )

    tmd = bytearray(tmd_size)
    struct.pack_into(">I", tmd, 0, sig_type)
    content_type = 1 if encrypted else 0
    struct.pack_into(">IHHQ", tmd, tmd_chunk_offset, 0, 0, content_type, len(ncch))

    out = bytearray()
    out.extend(header)
    out.extend(b"\0" * (_align(len(out), 64) - len(out)))
    out.extend(b"\0" * cert_size)
    out.extend(b"\0" * (_align(len(out), 64) - len(out)))
    out.extend(b"\0" * ticket_size)
    out.extend(b"\0" * (_align(len(out), 64) - len(out)))
    out.extend(tmd)
    out.extend(b"\0" * (_align(len(out), 64) - len(out)))
    out.extend(ncch)
    return bytes(out)


class TitleIdentityBoundaryTests(unittest.TestCase):
    """Shared runtime code takes a title's SD folder, file names and name from
    StarboardCtr::TitleHooks, so a second port never writes into the
    sm3dl folder or shows SM3DL's name. Only the files below may spell them."""

    # The title hook defaults, SM3DL's own hooks, the SD root of code that runs
    # before main() registers the hooks (#ifndef STARBOARD_SWITCH_ROOT_DIR
    # fallbacks and the deko3d default root), and SM3DL's save-folder guard.
    ALLOWED = {
        "tools/sm3dl/native_game_runtime/starboard_title_identity.h",
        "tools/sm3dl/native_game_runtime/starboard_title_hooks.h",
        "tools/sm3dl/native_game_runtime/sm3dl_title_hooks.h",
        "tools/sm3dl/native_game_runtime/sm3dl_native_a32_ctr_save_safety.h",
        "tools/sm3dl/native_game_runtime/sm3dl_switch_guard_alloc.cpp",
        "tools/sm3dl/native_game_runtime/sm3dl_whole_aot_gcov.h",
        "tools/sm3dl/native_pica_frontend/sm3dl_native_pica_tev_expressions.h",
        "runtime/three_ds_recomp/include/fast/backends/gfx_deko3d.h",
    }
    TITLE_LITERALS = re.compile(
        r'"[^"\n]*(?:switch/sm3dl\b|Super Mario 3D Land|sm3dl_native_game\.json|sm3dl_controls\.json|'
        r'\bsm3dl\.nro\b|sm3dl_title_aot\.so)[^"\n]*"'
    )

    @staticmethod
    def _code_part(line: str) -> str:
        # Drop a // comment outside string literals (enough for these files).
        in_string = False
        escaped = False
        for index, char in enumerate(line):
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = not in_string
            elif not in_string and line.startswith("//", index):
                return line[:index]
        return line

    def test_shared_code_takes_title_identity_from_hooks(self) -> None:
        listed = subprocess.run(
            ["git", "-C", str(REPO_DIR), "ls-files", "runtime", "tools"],
            capture_output=True, text=True, check=False,
        )
        if listed.returncode != 0:
            self.skipTest("not a git checkout")
        offenders = []
        for rel in listed.stdout.splitlines():
            if not rel.endswith((".cpp", ".h", ".hpp")) or "third_party" in rel or rel in self.ALLOWED:
                continue
            name = rel.rsplit("/", 1)[-1]
            if "_tests" in name or name.startswith("test_") or "/tests/" in rel:
                continue
            path = REPO_DIR / rel
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for number, line in enumerate(text.splitlines(), 1):
                stripped = line.lstrip()
                if stripped.startswith(("//", "*", "/*")):
                    continue
                if self.TITLE_LITERALS.search(self._code_part(line)):
                    offenders.append(f"{rel}:{number}: {stripped[:120]}")
        self.assertEqual(
            offenders, [],
            "title identity spelled in shared code; take it from StarboardCtr::GetTitleHooks().Identity:\n"
            + "\n".join(offenders),
        )

    def test_boundary_scan_sees_a_planted_literal(self) -> None:
        self.assertTrue(self.TITLE_LITERALS.search('std::ofstream f("sdmc:/switch/sm3dl/boot-status.txt");'))
        self.assertTrue(self.TITLE_LITERALS.search('name = "Super Mario 3D Land";'))
        self.assertFalse(self.TITLE_LITERALS.search(self._code_part('x = 1; // "sdmc:/switch/sm3dl/logs"')))
        self.assertFalse(self.TITLE_LITERALS.search('"sdmc:/switch/sm3dl_extra"'))


class ExtractDumpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_module("extract_dump", KIT_DIR / "extract_dump.py")
        cls.has_pil = importlib.util.find_spec("PIL") is not None

    def _make_inputs(self):
        code = b"\x00\x00\xA0\xE1" * 128
        exheader = bytearray(0x800)
        exheader[0:8] = b"TESTGAME"
        exheader[0x0D] = 0  # uncompressed .code
        romfs = b"IVFC" + (b"\x11" * 0x3FC)
        icon = _make_smdh("TEST GAME 3D")
        return code, bytes(exheader), romfs, icon

    def _run_extract_with_supported(self, dump_path: Path, out_dir: Path, code: bytes, exheader: bytes) -> int:
        fake_supported = json.dumps({
            "versions": [{
                "name": "Synthetic Test Region",
                "code_sha256": hashlib.sha256(code).hexdigest(),
                "exheader_sha256": hashlib.sha256(exheader).hexdigest(),
            }]
        })
        orig_read_text = Path.read_text

        def patched_read_text(path_self: Path, *args, **kwargs):
            if path_self == KIT_DIR / "supported.json":
                return fake_supported
            return orig_read_text(path_self, *args, **kwargs)

        with mock.patch.object(sys, "argv", ["extract_dump.py", str(dump_path), str(out_dir)]), \
             mock.patch.object(Path, "read_text", patched_read_text):
            return self.mod.main()

    def test_all_four_decrypted_formats_produce_identical_outputs(self) -> None:
        if not self.has_pil:
            self.skipTest("Pillow (PIL) not installed in host Python; run inside sm3dl-kit:2")
        code, exheader, romfs, icon = self._make_inputs()
        ncch = _build_synthetic_ncch(code, exheader, romfs, icon)
        ncsd = _wrap_ncsd(ncch)
        cia = _wrap_cia(ncch, encrypted=False)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cxi_path = tmp / "game.cxi"
            cci_path = tmp / "game.3ds"
            cia_path = tmp / "game.cia"
            dir_path = tmp / "game_dir"
            cxi_path.write_bytes(ncch)
            cci_path.write_bytes(ncsd)
            cia_path.write_bytes(cia)
            (dir_path / "exefs").mkdir(parents=True)
            (dir_path / "code.bin").write_bytes(code)
            (dir_path / "exheader.bin").write_bytes(exheader)
            (dir_path / "romfs.bin").write_bytes(romfs)
            (dir_path / "exefs" / "icon").write_bytes(icon)
            (dir_path / "exefs" / "banner").write_bytes(b"SYNTH_BANNER")

            outs = {}
            for label, inp in [("cxi", cxi_path), ("3ds", cci_path), ("cia", cia_path), ("dir", dir_path)]:
                out = tmp / f"out_{label}"
                rc = self._run_extract_with_supported(inp, out, code, exheader)
                self.assertEqual(rc, 0)
                outs[label] = out
                self.assertEqual((out / "code.bin").read_bytes(), code)
                self.assertEqual((out / "exheader.bin").read_bytes(), exheader)
                self.assertEqual((out / "romfs.bin").read_bytes(), romfs)
                self.assertEqual((out / "exefs" / "icon").read_bytes(), icon)
                self.assertEqual((out / "title.txt").read_text(), "Test Game 3D")
                self.assertTrue((out / "icon.jpg").is_file())

            from PIL import Image
            with Image.open(outs["3ds"] / "icon.jpg") as img:
                self.assertEqual(img.size, (256, 256))
            ref_icon_jpg = (outs["3ds"] / "icon.jpg").read_bytes()
            for label in ("cxi", "cia", "dir"):
                self.assertEqual((outs[label] / "icon.jpg").read_bytes(), ref_icon_jpg)

    def test_encrypted_cia_is_refused(self) -> None:
        code, exheader, romfs, icon = self._make_inputs()
        cia = _wrap_cia(_build_synthetic_ncch(code, exheader, romfs, icon), encrypted=True)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cia_path = tmp / "enc.cia"
            cia_path.write_bytes(cia)
            with self.assertRaises(SystemExit) as ctx:
                self._run_extract_with_supported(cia_path, tmp / "out", code, exheader)
            self.assertIn("encrypted", str(ctx.exception).lower())

    def test_encrypted_cxi_romfs_is_refused(self) -> None:
        code, exheader, romfs, icon = self._make_inputs()
        ncch = _build_synthetic_ncch(code, exheader, romfs, icon, corrupt_romfs_magic=True)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cxi_path = tmp / "enc.cxi"
            cxi_path.write_bytes(ncch)
            with self.assertRaises(SystemExit) as ctx:
                self._run_extract_with_supported(cxi_path, tmp / "out", code, exheader)
            self.assertIn("cannot read", str(ctx.exception).lower())

    def test_bad_inputs_produce_clean_system_exit(self) -> None:
        code, exheader, romfs, icon = self._make_inputs()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Truncated CIA
            trunc_cia = tmp / "short.cia"
            trunc_cia.write_bytes(b"\x00" * 12)
            with self.assertRaises(SystemExit) as ctx:
                self._run_extract_with_supported(trunc_cia, tmp / "o1", code, exheader)
            self.assertIn("truncated", str(ctx.exception).lower())

            # 2. Compressed archive (.zip)
            zip_path = tmp / "game.zip"
            zip_path.write_bytes(b"PK\x03\x04")
            with self.assertRaises(SystemExit) as ctx:
                self._run_extract_with_supported(zip_path, tmp / "o2", code, exheader)
            self.assertIn("extract it first", str(ctx.exception).lower())

            # 3. Folder missing exefs/
            bad_dir = tmp / "no_exefs"
            bad_dir.mkdir()
            (bad_dir / "code.bin").write_bytes(code)
            (bad_dir / "exheader.bin").write_bytes(exheader)
            (bad_dir / "romfs.bin").write_bytes(romfs)
            with self.assertRaises(SystemExit) as ctx:
                self._run_extract_with_supported(bad_dir, tmp / "o3", code, exheader)
            self.assertIn("exefs/", str(ctx.exception))

            # 4. Unsupported version hash reports SMDH region (both --check-only and extract) and cleans output
            na_icon = bytearray(icon)
            struct.pack_into("<I", na_icon, 0x2018, 1 << 1)  # North America
            ok_dir = tmp / "unsupported"
            (ok_dir / "exefs").mkdir(parents=True)
            (ok_dir / "code.bin").write_bytes(code)
            (ok_dir / "exheader.bin").write_bytes(exheader)
            (ok_dir / "romfs.bin").write_bytes(romfs)
            (ok_dir / "exefs" / "icon").write_bytes(bytes(na_icon))
            with mock.patch.object(sys, "argv", ["extract_dump.py", "--check-only", str(ok_dir)]):
                with self.assertRaises(SystemExit) as ctx_chk:
                    self.mod.main()
            self.assertIn("the release for North America", str(ctx_chk.exception))
            self.assertIn("not supported", str(ctx_chk.exception).lower())
            o4 = tmp / "o4"
            with mock.patch.object(sys, "argv", ["extract_dump.py", str(ok_dir), str(o4)]):
                with self.assertRaises(SystemExit) as ctx:
                    self.mod.main()
            self.assertIn("the release for North America", str(ctx.exception))
            self.assertIn("not supported", str(ctx.exception).lower())
            self.assertFalse(o4.exists())

            # 5. ExeFS section name containing path traversal is skipped safely
            if self.has_pil:
                bad_ncch = bytearray(_build_synthetic_ncch(code, exheader, romfs, icon))
                exefs_off = 0x200 + 0x800
                struct.pack_into("<8s", bad_ncch, exefs_off + 2 * 16, b"../evil\x00")
                bad_cxi = tmp / "traversal.cxi"
                bad_cxi.write_bytes(bytes(bad_ncch))
                o5 = tmp / "o5"
                rc = self._run_extract_with_supported(bad_cxi, o5, code, exheader)
                self.assertEqual(rc, 0)
                self.assertFalse((o5 / "evil").exists())
                self.assertFalse((tmp / "evil").exists())
                self.assertEqual(sorted(p.name for p in (o5 / "exefs").iterdir()), ["icon"])

            # 6. Out-of-bounds ExeFS section length is rejected cleanly without leaving partial output
            exefs_off = 0x200 + 0x800
            oob_ncch = bytearray(_build_synthetic_ncch(code, exheader, romfs, icon))
            struct.pack_into("<I", oob_ncch, exefs_off + 2 * 16 + 12, 0x7FFFFFFF)  # banner length OOB
            oob_cxi = tmp / "oob_banner.cxi"
            oob_cxi.write_bytes(bytes(oob_ncch))
            o6 = tmp / "o6"
            with self.assertRaises(SystemExit) as ctx_oob:
                self._run_extract_with_supported(oob_cxi, o6, code, exheader)
            self.assertIn("extends past the end of the image", str(ctx_oob.exception))
            self.assertFalse(o6.exists())

            oob_icon_ncch = bytearray(_build_synthetic_ncch(code, exheader, romfs, icon))
            struct.pack_into("<I", oob_icon_ncch, exefs_off + 1 * 16 + 12, 0x7FFFFFFF)  # icon length OOB
            oob_icon_cxi = tmp / "oob_icon.cxi"
            oob_icon_cxi.write_bytes(bytes(oob_icon_ncch))
            with mock.patch.object(sys, "argv", ["extract_dump.py", "--check-only", str(oob_icon_cxi)]):
                with self.assertRaises(SystemExit) as ctx_oob_icon:
                    self.mod.main()
            self.assertIn("extends past the end of the image", str(ctx_oob_icon.exception))

    def test_supported_option_in_the_forms_the_kit_scripts_pass(self) -> None:
        # kit/inside.sh runs "extract_dump.py --supported JSON DUMP OUT" for a game repo's own
        # supported.json whenever starboard-kit-tools is not in the container, which is step 1 of
        # every build (the prebuilt runtime that carries it is fetched in step 2). main() took only
        # DUMP OUT and stopped the build with its usage text (exit 64).
        mod = self.mod
        code, exheader, romfs, icon = self._make_inputs()
        env = {k: v for k, v in os.environ.items() if k != "STARBOARD_SUPPORTED_JSON"}
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, env, clear=True):
            tmp = Path(td)
            dump = tmp / "game"
            (dump / "exefs").mkdir(parents=True)
            (dump / "code.bin").write_bytes(code)
            (dump / "exheader.bin").write_bytes(exheader)
            (dump / "romfs.bin").write_bytes(romfs)
            (dump / "exefs" / "icon").write_bytes(icon)
            listed = tmp / "game repo (supported).json"
            listed.write_text(json.dumps({"versions": [{
                "name": "Game Repo Release",
                "code_sha256": hashlib.sha256(code).hexdigest(),
                "exheader_sha256": hashlib.sha256(exheader).hexdigest(),
            }]}))
            try:
                for argv in (["--supported", str(listed), "--check-only", str(dump)],
                             ["--check-only", "--supported", str(listed), str(dump)]):
                    mod.SUPPORTED_OVERRIDE = None
                    with mock.patch.object(sys, "argv", ["extract_dump.py", *argv]):
                        self.assertEqual(mod.main(), 0, argv)
                if self.has_pil:
                    out = tmp / "out"
                    mod.SUPPORTED_OVERRIDE = None
                    with mock.patch.object(sys, "argv",
                                           ["extract_dump.py", "--supported", str(listed), str(dump), str(out)]):
                        self.assertEqual(mod.main(), 0)
                    self.assertEqual((out / "code.bin").read_bytes(), code)
                # The kit's own list does not name this release: the option is what let it through.
                mod.SUPPORTED_OVERRIDE = None
                with mock.patch.object(sys, "argv", ["extract_dump.py", "--check-only", str(dump)]):
                    with self.assertRaises(SystemExit) as ctx:
                        mod.main()
                self.assertIn("not supported", str(ctx.exception))
                for argv in (["--supported", str(listed)], ["--supported"],
                             ["--check-only", str(dump), str(tmp / "o")], ["--supported", str(listed), str(dump)]):
                    mod.SUPPORTED_OVERRIDE = None
                    with mock.patch.object(sys, "argv", ["extract_dump.py", *argv]):
                        self.assertEqual(mod.main(), 64, argv)
            finally:
                mod.SUPPORTED_OVERRIDE = None

    def test_kit_scripts_call_extract_dump_in_forms_it_accepts(self) -> None:
        # Every python call of extract_dump.py in the kit scripts: options before the paths, only
        # --check-only and --supported JSON, then DUMP (with --check-only) or DUMP OUT.
        calls = []
        for script in ("inside.sh", "build.sh"):
            for line in (KIT_DIR / script).read_text().splitlines():
                if "extract_dump.py" in line and "python3" in line and not line.lstrip().startswith("#"):
                    tail = line.split("extract_dump.py", 1)[1].lstrip('"').split("||", 1)[0]
                    calls.append((script, tail.split()))
        self.assertEqual(len(calls), 3)
        for script, words in calls:
            check = "--check-only" in words
            rest = [w for w in words if w != "--check-only"]
            if rest[:1] == ["--supported"]:
                rest = rest[2:]
            self.assertFalse(any(w.startswith("--") for w in rest), (script, words))
            self.assertEqual(len(rest), 1 if check else 2, (script, words))

    def test_unsupported_dump_names_update_dlc_and_other_titles(self) -> None:
        mod = self.mod
        self.assertIsNone(mod.program_id_from_exheader(bytes(0x800)))
        self.assertIsNone(mod.program_id_from_exheader(bytes(0x100)))
        self.assertIsNone(mod.non_game_title_kind(0x0004000000053F00))
        self.assertEqual(mod.non_game_title_kind(0x0004000E00053F00), "an update package")
        self.assertEqual(mod.non_game_title_kind(0x0004008C00053F00), "downloadable content (DLC)")
        self.assertEqual(mod.non_game_title_kind(0x0004000200053F00), "a demo")
        self.assertEqual(mod.non_game_title_kind(0x0004013000001002), "not a game application")

        code, exheader, romfs, icon = self._make_inputs()
        with tempfile.TemporaryDirectory() as td:
            for program_id, expect in ((0x0004000E00053F00, "this file is an update package (title 0004000E00053F00)"),
                                       (0x0004008C00053F00, "this file is downloadable content (DLC)"),
                                       (0x0004000000053F00, "this copy of the game is this release, title 0004000000053F00")):
                dump = Path(td) / f"{program_id:016x}"
                (dump / "exefs").mkdir(parents=True)
                patched = bytearray(exheader)
                struct.pack_into("<Q", patched, 0x200, program_id)
                (dump / "code.bin").write_bytes(code)
                (dump / "exheader.bin").write_bytes(bytes(patched))
                (dump / "romfs.bin").write_bytes(romfs)
                (dump / "exefs" / "icon").write_bytes(icon)
                with mock.patch.object(sys, "argv", ["extract_dump.py", "--check-only", str(dump)]):
                    with self.assertRaises(SystemExit) as ctx:
                        mod.main()
                self.assertIn(expect, str(ctx.exception))
                self.assertIn("supported: ", str(ctx.exception))

    def test_container_agnostic_exheader_match_for_matching_code_and_title_id(self) -> None:
        mod = self.mod
        code, exheader, romfs, icon = self._make_inputs()
        code_sha = hashlib.sha256(code).hexdigest()
        cart_exh = bytearray(exheader)
        struct.pack_into("<Q", cart_exh, 0x200, 0x0004000000053F00)
        cia_exh = bytearray(cart_exh)
        cia_exh[0x0D] |= 0x02  # SDApplication flag differs between .3ds and .cia
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sup = tmp / "supported.json"
            sup.write_text(json.dumps({"versions": [{
                "name": "Europe, v0 (CTR-P-AREP, title 0004000000053F00)",
                "code_sha256": code_sha,
                "exheader_sha256": hashlib.sha256(bytes(cart_exh)).hexdigest(),
            }]}))
            dump = tmp / "cia_dump"
            (dump / "exefs").mkdir(parents=True)
            (dump / "code.bin").write_bytes(code)
            (dump / "exheader.bin").write_bytes(bytes(cia_exh))
            (dump / "romfs.bin").write_bytes(romfs)
            (dump / "exefs" / "icon").write_bytes(icon)
            mod.SUPPORTED_OVERRIDE = None
            with mock.patch.object(sys, "argv", ["extract_dump.py", "--supported", str(sup), "--check-only", str(dump)]):
                self.assertEqual(mod.main(), 0)
            # Mismatched title ID with identical code.bin must still be rejected.
            wrong_exh = bytearray(cia_exh)
            struct.pack_into("<Q", wrong_exh, 0x200, 0x0004000000F00001)
            (dump / "exheader.bin").write_bytes(bytes(wrong_exh))
            mod.SUPPORTED_OVERRIDE = None
            with mock.patch.object(sys, "argv", ["extract_dump.py", "--supported", str(sup), "--check-only", str(dump)]):
                with self.assertRaises(SystemExit) as ctx:
                    mod.main()
            self.assertIn("not supported yet", str(ctx.exception))
            self.assertIn("exheader.bin sha256", str(ctx.exception))
            mod.SUPPORTED_OVERRIDE = None

    def test_extract_dump_reuses_unchanged_and_reextracts_on_change(self) -> None:
        if not self.has_pil:
            self.skipTest("Pillow (PIL) not installed in host Python; run inside sm3dl-kit:2")
        code, exheader, romfs, icon = self._make_inputs()
        ncch = _build_synthetic_ncch(code, exheader, romfs, icon)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cxi_path = tmp / "game.cxi"
            cxi_path.write_bytes(ncch)
            out = tmp / "extracted"
            self.assertEqual(self._run_extract_with_supported(cxi_path, out, code, exheader), 0)
            self.assertTrue((out / ".extract-stamp.json").is_file())
            # Plant a sentinel file inside out; a cache hit must leave it untouched.
            sentinel = out / ".reuse-sentinel"
            sentinel.write_text("kept", encoding="utf-8")
            self.assertEqual(self._run_extract_with_supported(cxi_path, out, code, exheader), 0)
            self.assertTrue(sentinel.is_file())
            # Mutate the dump (same size, different romfs bytes) -> must re-extract and drop sentinel.
            romfs2 = b"IVFC" + (b"\x22" * 0x3FC)
            cxi_path.write_bytes(_build_synthetic_ncch(code, exheader, romfs2, icon))
            self.assertEqual(self._run_extract_with_supported(cxi_path, out, code, exheader), 0)
            self.assertFalse(sentinel.exists())
            self.assertEqual((out / "romfs.bin").read_bytes(), romfs2)

    def test_extract_dump_handles_read_only_source_directory(self) -> None:
        if not self.has_pil:
            self.skipTest("Pillow (PIL) not installed in host Python; run inside sm3dl-kit:2")
        code, exheader, romfs, icon = self._make_inputs()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dump_dir = tmp / "ro_dump"
            (dump_dir / "exefs").mkdir(parents=True)
            (dump_dir / "code.bin").write_bytes(code)
            (dump_dir / "exheader.bin").write_bytes(exheader)
            (dump_dir / "romfs.bin").write_bytes(romfs)
            (dump_dir / "exefs" / "icon").write_bytes(icon)
            os.chmod(dump_dir / "exefs" / "icon", 0o444)
            os.chmod(dump_dir / "exefs", 0o555)
            out = tmp / "extracted"
            try:
                self.assertEqual(self._run_extract_with_supported(dump_dir, out, code, exheader), 0)
                # Ensure extracted exefs/ stayed writable so a subsequent re-extraction can replace it.
                (out / ".extract-stamp.json").unlink()
                self.assertEqual(self._run_extract_with_supported(dump_dir, out, code, exheader), 0)
            finally:
                os.chmod(dump_dir / "exefs", 0o755)
                os.chmod(dump_dir / "exefs" / "icon", 0o644)


class KitHelperTests(unittest.TestCase):
    def test_generated_digest_ignores_non_cpp_h_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "b.cpp").write_text("int b() { return 2; }\n", encoding="utf-8")
            (d / "a.h").write_text("int b();\n", encoding="utf-8")
            out1 = subprocess.check_output(
                [sys.executable, "-I", str(KIT_DIR / "generated_digest.py"), str(d)],
                text=True,
            ).strip()
            (d / "whole_aot_cpp_manifest.json").write_text('{"x": 1}\n', encoding="utf-8")
            out2 = subprocess.check_output(
                [sys.executable, "-I", str(KIT_DIR / "generated_digest.py"), str(d)],
                text=True,
            ).strip()
            self.assertEqual(out1, out2)
            self.assertEqual(len(out1), 64)
            (d / "b.cpp").write_text("int b() { return 3; }\n", encoding="utf-8")
            out3 = subprocess.check_output(
                [sys.executable, "-I", str(KIT_DIR / "generated_digest.py"), str(d)],
                text=True,
            ).strip()
            self.assertNotEqual(out1, out3)

    def test_runtime_fingerprint_stability_and_sensitivity(self) -> None:
        fp_mod = _load_module("runtime_fingerprint", KIT_DIR / "runtime-fingerprint.py")
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td)
            (fake / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
            (fake / "kit").mkdir()
            (fake / "kit" / "Containerfile").write_text("FROM scratch\n", encoding="utf-8")
            (fake / "kit" / "prebuilt.json").write_text('{"url": ""}\n', encoding="utf-8")
            (fake / "README.md").write_text("hello\n", encoding="utf-8")
            hdr_dir = fake / "tools" / "sm3dl" / "native_a32_runtime"
            hdr_dir.mkdir(parents=True)
            (hdr_dir / "sm3dl_native_mtx3x4_kernel.h").write_text("// v1\n", encoding="utf-8")
            fp1 = fp_mod.compute_fingerprint(fake)
            # Editing non-runtime metadata files must NOT change fingerprint
            (fake / "kit" / "prebuilt.json").write_text('{"url": "https://example.invalid/a.tar.zst"}\n', encoding="utf-8")
            (fake / "README.md").write_text("updated docs\n", encoding="utf-8")
            fp2 = fp_mod.compute_fingerprint(fake)
            self.assertEqual(fp1, fp2)
            # Editing a runtime build file MUST change fingerprint
            (fake / "kit" / "Containerfile").write_text("FROM scratch\nRUN true\n", encoding="utf-8")
            fp3 = fp_mod.compute_fingerprint(fake)
            self.assertNotEqual(fp1, fp3)
            # Editing a runtime-included A32 header MUST change fingerprint
            (hdr_dir / "sm3dl_native_mtx3x4_kernel.h").write_text("// v2\n", encoding="utf-8")
            fp4 = fp_mod.compute_fingerprint(fake)
            self.assertNotEqual(fp3, fp4)

    def test_pack_profile_deterministic_and_audits_inputs(self) -> None:
        if shutil.which("zstd") is None:
            self.skipTest("zstd not installed on host; run inside sm3dl-kit:2")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "src"
            (src / "gcda").mkdir(parents=True)
            (src / "gcda" / "sm3dl_whole_aot_shard_000.gcda").write_bytes(b"adcg" + b"\x00" * 60)
            (src / "hot-functions.txt").write_text(
                "00292354  # Execute_direct_target_00292354_00292354 12345\n",
                encoding="utf-8",
            )
            out1 = tmp / "out1"
            out2 = tmp / "out2"
            subprocess.run(["bash", str(KIT_DIR / "pack-profile.sh"), str(src), str(out1), "t1"], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["bash", str(KIT_DIR / "pack-profile.sh"), str(src), str(out2), "t1"], check=True, stdout=subprocess.DEVNULL)
            sha1 = (out1 / "sm3dl-pgo-profile-t1.tar.zst.sha256").read_text().split()[0]
            sha2 = (out2 / "sm3dl-pgo-profile-t1.tar.zst.sha256").read_text().split()[0]
            self.assertEqual(sha1, sha2)

            # Reject bad magic in .gcda
            bad_gcda = tmp / "bad_gcda"
            (bad_gcda / "gcda").mkdir(parents=True)
            (bad_gcda / "gcda" / "bad.gcda").write_bytes(b"NOPE" + b"\x00" * 32)
            (bad_gcda / "hot-functions.txt").write_text("00292354\n", encoding="utf-8")
            res = subprocess.run(
                ["bash", str(KIT_DIR / "pack-profile.sh"), str(bad_gcda), str(tmp / "o_bad1"), "t1"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)

            # Reject non-address line in hot-functions.txt
            bad_hot = tmp / "bad_hot"
            (bad_hot / "gcda").mkdir(parents=True)
            (bad_hot / "gcda" / "ok.gcda").write_bytes(b"adcg" + b"\x00" * 32)
            (bad_hot / "hot-functions.txt").write_text("not_an_address\n", encoding="utf-8")
            res = subprocess.run(
                ["bash", str(KIT_DIR / "pack-profile.sh"), str(bad_hot), str(tmp / "o_bad2"), "t1"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)

            # Reject stray non-.gcda file inside gcda/
            bad_stray = tmp / "bad_stray"
            (bad_stray / "gcda").mkdir(parents=True)
            (bad_stray / "gcda" / "ok.gcda").write_bytes(b"adcg" + b"\x00" * 32)
            (bad_stray / "gcda" / "notes.txt").write_text("stray\n", encoding="utf-8")
            (bad_stray / "hot-functions.txt").write_text("00292354\n", encoding="utf-8")
            res = subprocess.run(
                ["bash", str(KIT_DIR / "pack-profile.sh"), str(bad_stray), str(tmp / "o_bad3"), "t1"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)

    def test_extract_dump_check_only_without_pillow(self) -> None:
        mod = _load_module("extract_dump_chk", KIT_DIR / "extract_dump.py")
        code = b"\x00\x00\xA0\xE1" * 128
        exheader = bytearray(0x800)
        exheader[0:8] = b"TESTGAME"
        romfs = b"IVFC" + (b"\x11" * 0x3FC)
        icon = _make_smdh("CHECK ONLY TEST")
        ncch = _build_synthetic_ncch(code, bytes(exheader), romfs, icon)
        ncsd = _wrap_ncsd(ncch)
        cia = _wrap_cia(ncch, encrypted=False)
        enc_cia = _wrap_cia(ncch, encrypted=True)
        fake_supported = json.dumps({
            "versions": [{
                "name": "Synthetic CheckOnly",
                "code_sha256": hashlib.sha256(code).hexdigest(),
                "exheader_sha256": hashlib.sha256(bytes(exheader)).hexdigest(),
            }]
        })
        orig_read_text = Path.read_text

        def patched_read_text(path_self: Path, *args, **kwargs):
            if path_self == KIT_DIR / "supported.json":
                return fake_supported
            return orig_read_text(path_self, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_cxi = tmp / "g.cxi"; p_cxi.write_bytes(ncch)
            p_3ds = tmp / "g.3ds"; p_3ds.write_bytes(ncsd)
            p_cia = tmp / "g.cia"; p_cia.write_bytes(cia)
            p_enc = tmp / "enc.cia"; p_enc.write_bytes(enc_cia)
            p_dir = tmp / "dir"
            (p_dir / "exefs").mkdir(parents=True)
            (p_dir / "code.bin").write_bytes(code)
            (p_dir / "exheader.bin").write_bytes(bytes(exheader))
            (p_dir / "romfs.bin").write_bytes(romfs)
            (p_dir / "exefs" / "icon").write_bytes(icon)

            for path in (p_cxi, p_3ds, p_cia, p_dir):
                with mock.patch.object(sys, "argv", ["extract_dump.py", "--check-only", str(path)]), \
                     mock.patch.object(Path, "read_text", patched_read_text):
                    self.assertEqual(mod.main(), 0)

            with mock.patch.object(sys, "argv", ["extract_dump.py", "--check-only", str(p_enc)]), \
                 mock.patch.object(Path, "read_text", patched_read_text):
                with self.assertRaises(SystemExit) as ctx:
                    mod.main()
                self.assertIn("encrypted", str(ctx.exception).lower())

    def test_ninja_progress_milestones_noop_and_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Normal build progress + linking stage
            log1 = tmp / "build1.log"
            res1 = subprocess.run(
                [
                    sys.executable, "-I", str(KIT_DIR / "ninja_progress.py"), str(log1), "--",
                    sys.executable, "-c",
                    "print('[1/10] Building CXX object cmake_pch.hxx.gch')\n"
                    "print('[5/10] Building CXX object shard_001.o')\n"
                    "print('[9/10] Linking CXX executable sm3dl_native_game.elf')\n"
                    "print('[10/10] Generating sm3dl_native_game.nro')\n",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res1.returncode, 0, res1.stderr)
            self.assertIn("[ 1/10]", res1.stdout)
            self.assertIn("building precompiled header", res1.stdout)
            self.assertIn("linking sm3dl_native_game.elf", res1.stdout)
            self.assertIn("packaging sm3dl.nro", res1.stdout)
            self.assertIn("[10/10] 100%", res1.stdout)
            self.assertIn("shard_001.o", log1.read_text(encoding="utf-8"))

            # 2. Up-to-date no-op
            log2 = tmp / "build2.log"
            res2 = subprocess.run(
                [
                    sys.executable, "-I", str(KIT_DIR / "ninja_progress.py"), str(log2), "--",
                    sys.executable, "-c", "print('ninja: no work to do.')",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res2.returncode, 0)
            self.assertIn("Up to date", res2.stdout)

            # 3. Failure excerpt + exit code propagation
            log3 = tmp / "build3.log"
            res3 = subprocess.run(
                [
                    sys.executable, "-I", str(KIT_DIR / "ninja_progress.py"), str(log3), "--",
                    sys.executable, "-c",
                    "import sys\n"
                    "print('[1/2] Building CXX object foo.o')\n"
                    "print('foo.cpp:12:5: error: undeclared identifier bar')\n"
                    "sys.exit(1)\n",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res3.returncode, 1)
            self.assertIn("error: undeclared identifier bar", res3.stderr)
            self.assertNotIn("ran out of memory", res3.stderr)

            # 4. OOM kill prints actionable JOBS / VM memory hint
            log4 = tmp / "build4.log"
            res4 = subprocess.run(
                [
                    sys.executable, "-I", str(KIT_DIR / "ninja_progress.py"), str(log4), "--",
                    sys.executable, "-c",
                    "import sys\n"
                    "print('[1/2] Building CXX object shard_000.o')\n"
                    "print('aarch64-none-elf-g++: fatal error: Killed signal terminated program cc1plus')\n"
                    "sys.exit(1)\n",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res4.returncode, 1)
            self.assertIn("Killed signal terminated program cc1plus", res4.stderr)
            self.assertIn("ran out of memory", res4.stderr)
            self.assertIn("JOBS=2", res4.stderr)


class BuildShTests(unittest.TestCase):
    def _make_mock_bin(self, root: Path, *, info_rc: int = 0, inspect_rc: int = 1) -> tuple[Path, Path]:
        bin_dir = root / "bin"
        bin_dir.mkdir(parents=True)
        log_file = root / "docker.log"
        # Provide a minimal clean PATH containing our mock docker and essential POSIX tools
        # without picking up any real podman on the host.
        for tool in ("bash", "dirname", "basename", "mkdir", "cat", "sha256sum", "shasum",
                     "cut", "df", "awk", "getconf", "readlink", "id", "printf", "uname", "sed"):
            found = shutil.which(tool)
            if found:
                (bin_dir / tool).symlink_to(found)
        docker_script = bin_dir / "docker"
        docker_script.write_text(
            "#!/usr/bin/env bash\n"
            f'printf "%s\\n" "$*" >> "{log_file}"\n'
            'case "$1" in\n'
            f"  info) exit {info_rc} ;;\n"
            f"  image) exit {inspect_rc} ;;\n"
            "  build) exit 0 ;;\n"
            "  run) exit 0 ;;\n"
            "esac\n"
            "exit 0\n",
            encoding="utf-8",
        )
        docker_script.chmod(0o755)
        return bin_dir, log_file

    def test_build_sh_mounts_symlinks_spaces_and_containerfile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_dir, log_file = self._make_mock_bin(tmp, info_rc=0, inspect_rc=1)
            out_dir = tmp / "my out dir"
            out_dir.mkdir()
            real_dump = out_dir / "My Game Dump.3ds"
            real_dump.write_bytes(b"FAKE")
            link_dump = tmp / "link to dump.3ds"
            link_dump.symlink_to(real_dump)
            profile_arch = tmp / "pgo.tar.zst"
            profile_arch.write_bytes(b"ZSTD")

            env = {
                "PATH": str(bin_dir),
                "HOME": str(tmp),
                "JOBS": "2",
                "KIT_MIN_FREE_GB": "0",
                "SKIP_PREFLIGHT": "1",
                "PROFILE_ARCHIVE": str(profile_arch),
            }
            res = subprocess.run(
                ["bash", str(KIT_DIR / "build.sh"), str(link_dump), str(out_dir)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            calls = log_file.read_text(encoding="utf-8").splitlines()
            build_calls = [c for c in calls if c.startswith("build ")]
            run_calls = [c for c in calls if c.startswith("run ")]
            self.assertEqual(len(build_calls), 1, calls)
            self.assertIn(f"-f {KIT_DIR / 'Containerfile'}", build_calls[0])
            self.assertEqual(len(run_calls), 1, calls)
            run_cmd = run_calls[0]
            self.assertIn(f"-v {REPO_DIR.resolve()}:/repo:ro", run_cmd)
            self.assertIn(f"-v {out_dir.resolve()}:/out", run_cmd)
            self.assertIn(f"-v {out_dir.resolve()}:/dump:ro", run_cmd)
            self.assertIn("/dump/My Game Dump.3ds /out", run_cmd)
            self.assertIn(f"-v {profile_arch.resolve()}:/pgo-profile.tar.zst:ro", run_cmd)

            # Second run with cached image (inspect_rc=0) must skip docker build.
            bin_dir2, log_file2 = self._make_mock_bin(tmp / "cached", info_rc=0, inspect_rc=0)
            env2 = dict(env, PATH=str(bin_dir2))
            res2 = subprocess.run(
                ["bash", str(KIT_DIR / "build.sh"), str(link_dump), str(out_dir)],
                env=env2,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res2.returncode, 0, res2.stderr + res2.stdout)
            calls2 = log_file2.read_text(encoding="utf-8").splitlines()
            self.assertFalse(any(c.startswith("build ") for c in calls2), calls2)

    def test_build_sh_reports_stopped_daemon(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_dir, _ = self._make_mock_bin(tmp, info_rc=1, inspect_rc=1)
            dump = tmp / "g.3ds"
            dump.write_bytes(b"FAKE")
            res = subprocess.run(
                ["bash", str(KIT_DIR / "build.sh"), str(dump), str(tmp / "out")],
                env={"PATH": str(bin_dir), "HOME": str(tmp), "KIT_MIN_FREE_GB": "0", "SKIP_PREFLIGHT": "1"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("not running", res.stderr.lower())

    def test_build_sh_platform_on_arm64_host(self) -> None:
        # Since 2026-12-08 ARM hosts build the kit image from devkitPro's ARM64 image and run it natively;
        # KIT_NATIVE_ARM64=0 runs the AMD64 image emulated (--platform linux/amd64), as before.
        for native in ("", "0"):
            with self.subTest(KIT_NATIVE_ARM64=native or "unset"), tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                bin_dir, log_file = self._make_mock_bin(tmp, info_rc=0, inspect_rc=1)
                # Replace uname symlink with a mock reporting Apple Silicon arm64
                (bin_dir / "uname").unlink()
                (bin_dir / "uname").write_text("#!/usr/bin/env bash\necho arm64\n", encoding="utf-8")
                (bin_dir / "uname").chmod(0o755)
                dump = tmp / "g.3ds"
                dump.write_bytes(b"FAKE")
                env = {"PATH": str(bin_dir), "HOME": str(tmp), "JOBS": "2", "KIT_MIN_FREE_GB": "0", "SKIP_PREFLIGHT": "1"}
                if native:
                    env["KIT_NATIVE_ARM64"] = native
                res = subprocess.run(
                    ["bash", str(KIT_DIR / "build.sh"), str(dump), str(tmp / "out")],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
                calls = log_file.read_text(encoding="utf-8").splitlines()
                build_calls = [c for c in calls if c.startswith("build ")]
                run_calls = [c for c in calls if c.startswith("run ")]
                self.assertEqual(len(build_calls), 1, calls)
                self.assertEqual(len(run_calls), 1, calls)
                if native == "0":
                    self.assertIn("--platform linux/amd64", build_calls[0])
                    self.assertIn("--platform linux/amd64", run_calls[0])
                    self.assertNotIn("BASE_IMAGE=", build_calls[0])
                else:
                    self.assertNotIn("--platform", build_calls[0])
                    self.assertNotIn("--platform", run_calls[0])
                    self.assertIn("BASE_IMAGE=docker.io/devkitpro/devkita64@sha256:645416b7", build_calls[0])
                    self.assertIn("-arm64", build_calls[0])

    def test_build_sh_native_arm64_container_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_dir, log_file = self._make_mock_bin(tmp, info_rc=0, inspect_rc=1)
            (bin_dir / "uname").unlink()
            (bin_dir / "uname").write_text("#!/usr/bin/env bash\necho arm64\n", encoding="utf-8")
            (bin_dir / "uname").chmod(0o755)
            dump = tmp / "g.3ds"
            dump.write_bytes(b"FAKE")
            res = subprocess.run(
                ["bash", str(KIT_DIR / "build.sh"), str(dump), str(tmp / "out")],
                env={
                    "PATH": str(bin_dir),
                    "HOME": str(tmp),
                    "JOBS": "2",
                    "KIT_MIN_FREE_GB": "0",
                    "SKIP_PREFLIGHT": "1",
                    "KIT_NATIVE_ARM64": "1",
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            calls = log_file.read_text(encoding="utf-8").splitlines()
            build_calls = [c for c in calls if c.startswith("build ")]
            run_calls = [c for c in calls if c.startswith("run ")]
            self.assertEqual(len(build_calls), 1, calls)
            self.assertNotIn("--platform linux/amd64", build_calls[0])
            self.assertIn(
                "--build-arg BASE_IMAGE=docker.io/devkitpro/devkita64@sha256:645416b7ca52cbeccec64423d8a536e7f856521eceb964d4e7feeff54c5001f4",
                build_calls[0],
            )
            self.assertIn("-arm64", build_calls[0])
            self.assertEqual(len(run_calls), 1, calls)
            self.assertNotIn("--platform linux/amd64", run_calls[0])
            self.assertIn("-arm64", run_calls[0])

    def test_build_sh_preflight_rejects_bad_dumps_before_docker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_dir, log_file = self._make_mock_bin(tmp, info_rc=0, inspect_rc=1)
            # Symlink real python3 so host pre-flight runs extract_dump.py --check-only
            (bin_dir / "python3").symlink_to(sys.executable)

            # 1. Compressed archive rejected immediately without touching docker
            z = tmp / "game.zip"
            z.write_bytes(b"PK\x03\x04")
            r1 = subprocess.run(
                ["bash", str(KIT_DIR / "build.sh"), str(z), str(tmp / "o1")],
                env={"PATH": str(bin_dir), "HOME": str(tmp), "KIT_MIN_FREE_GB": "0"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r1.returncode, 2)
            self.assertIn("extract it first", r1.stderr.lower())
            self.assertFalse(log_file.exists())

            # 2. Incomplete dump folder rejected immediately without touching docker
            bad_dir = tmp / "incomplete"
            bad_dir.mkdir()
            (bad_dir / "code.bin").write_bytes(b"x")
            r2 = subprocess.run(
                ["bash", str(KIT_DIR / "build.sh"), str(bad_dir), str(tmp / "o2")],
                env={"PATH": str(bin_dir), "HOME": str(tmp), "KIT_MIN_FREE_GB": "0"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r2.returncode, 2)
            self.assertIn("exheader.bin", r2.stderr)
            self.assertFalse(log_file.exists())

            # 3. Encrypted .cia rejected by --check-only before docker build
            code = b"\x00\x00\xA0\xE1" * 16
            exh = bytes(0x800)
            enc_cia = tmp / "enc.cia"
            enc_cia.write_bytes(_wrap_cia(_build_synthetic_ncch(code, exh, b"IVFC" + b"\x00" * 0x3FC, _make_smdh()), encrypted=True))
            r3 = subprocess.run(
                ["bash", str(KIT_DIR / "build.sh"), str(enc_cia), str(tmp / "o3")],
                env={"PATH": str(bin_dir), "HOME": str(tmp), "KIT_MIN_FREE_GB": "0"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r3.returncode, 2)
            self.assertIn("encrypted", r3.stderr.lower())
            self.assertFalse(log_file.exists())

    def test_build_sh_falls_back_from_stopped_podman_to_docker_and_handles_df_spaces(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_dir, log_file = self._make_mock_bin(tmp, info_rc=0, inspect_rc=0)
            # Install a stopped podman ahead of working docker.
            (bin_dir / "podman").write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
            (bin_dir / "podman").chmod(0o755)
            # Mock df -Pk with spaces in both filesystem and mount-point columns (20 GB available).
            (bin_dir / "df").unlink(missing_ok=True)
            (bin_dir / "df").write_text(
                "#!/usr/bin/env bash\n"
                "echo 'Filesystem 1024-blocks Used Available Capacity Mounted on'\n"
                "echo '//nas/my share 52428800 31457280 20971520 60% /Volumes/My Drive/out'\n",
                encoding="utf-8",
            )
            (bin_dir / "df").chmod(0o755)
            dump = tmp / "g.3ds"
            dump.write_bytes(b"FAKE")
            res = subprocess.run(
                ["bash", str(KIT_DIR / "build.sh"), str(dump), str(tmp / "my out")],
                env={"PATH": str(bin_dir), "HOME": str(tmp), "JOBS": "2", "KIT_MIN_FREE_GB": "8", "SKIP_PREFLIGHT": "1"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            calls = log_file.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any(c.startswith("run ") for c in calls), calls)

    def test_build_sh_interactive_drag_drop_escapes_and_tilde(self) -> None:
        import os
        import pty

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_dir, log_file = self._make_mock_bin(tmp, info_rc=0, inspect_rc=0)
            dump_dir = tmp / "Downloads"
            dump_dir.mkdir()
            nointro = dump_dir / "Super Mario 3D Land (Europe).3ds"
            nointro.write_bytes(b"FAKE")
            escaped = str(nointro).replace(" ", r"\ ").replace("(", r"\(").replace(")", r"\)")
            out_dir = tmp / "out"

            def run_tty(line: str) -> tuple[int, str]:
                master_fd, slave_fd = pty.openpty()
                try:
                    proc = subprocess.Popen(
                        ["bash", str(KIT_DIR / "build.sh")],
                        stdin=slave_fd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        cwd=str(tmp),
                        env={"PATH": str(bin_dir), "HOME": str(tmp), "JOBS": "2", "KIT_MIN_FREE_GB": "0", "SKIP_PREFLIGHT": "1"},
                        text=True,
                    )
                    os.close(slave_fd)
                    slave_fd = -1
                    os.write(master_fd, (line + "\n").encode("utf-8"))
                    out, _ = proc.communicate(timeout=15)
                    return proc.returncode, out
                finally:
                    if slave_fd >= 0:
                        os.close(slave_fd)
                    os.close(master_fd)

            rc1, out1 = run_tty(escaped)
            self.assertEqual(rc1, 0, out1)
            calls1 = log_file.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("/dump/Super Mario 3D Land (Europe).3ds /out" in c for c in calls1), calls1)
            self.assertTrue(out_dir.is_dir())

            log_file.unlink()
            rc2, out2 = run_tty("~/Downloads/Super Mario 3D Land (Europe).3ds")
            self.assertEqual(rc2, 0, out2)
            calls2 = log_file.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("/dump/Super Mario 3D Land (Europe).3ds /out" in c for c in calls2), calls2)

            log_file.unlink()
            rc3, out3 = run_tty(r"~/Downloads/Super\ Mario\ 3D\ Land\ \(Europe\).3ds")
            self.assertEqual(rc3, 0, out3)
            calls3 = log_file.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("/dump/Super Mario 3D Land (Europe).3ds /out" in c for c in calls3), calls3)


class WindowsKitStaticTests(unittest.TestCase):
    def test_build_ps1_runs_the_host_translator_under_pwsh(self) -> None:
        # Runs kit/build.ps1 for real (PowerShell 7) with a fake container engine and a
        # fake translator: the shards are made on the host and the container is told
        # the code.bin hash. STARBOARD_TEST_PWSH names a pwsh outside PATH.
        pwsh = os.environ.get("STARBOARD_TEST_PWSH") or shutil.which("pwsh")
        if not pwsh or os.name == "nt":
            self.skipTest("pwsh not installed")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_bin = tmp / "bin"
            fake_bin.mkdir()
            (fake_bin / "docker").write_text(
                "#!/bin/bash\n"
                'case "$1" in\n'
                '  info) [ "$2" = "--format" ] && { case "$3" in *OSType*) echo linux;; *) echo "17179869184 8";; esac; }; exit 0;;\n'
                '  run) printf "%s\\n" "$@" > "$FAKE_DOCKER_LOG"; exit 0;;\n'
                "esac\n"
                "exit 0\n")
            ws = tmp / "starboard-recomp"
            (ws / "target" / "release").mkdir(parents=True)
            (ws / "Cargo.toml").write_text("[workspace]\n")
            (ws / "target" / "release" / "sm3dl-aot-gen").write_text(
                "#!/bin/bash\n"
                'if [ "$1" = "--help" ]; then echo "usage"; exit 0; fi\n'
                'printf "%s\\n" "$@" > "$FAKE_AOT_LOG"\n'
                'out=""; while [ $# -gt 0 ]; do [ "$1" = "--out-dir" ] && out="$2"; shift; done\n'
                'mkdir -p "$out"; : > "$out/sm3dl_whole_aot_generated.cpp"; : > "$out/sm3dl_whole_aot_shard_00.o"\n')
            for tool in (fake_bin / "docker", ws / "target" / "release" / "sm3dl-aot-gen"):
                tool.chmod(0o755)
            dump = tmp / "my dump"
            (dump / "exefs").mkdir(parents=True)
            code = b"\x00\x00\xa0\xe1" * 64
            (dump / "code.bin").write_bytes(code)
            (dump / "exheader.bin").write_bytes(bytes(0x800))
            (dump / "romfs.bin").write_bytes(b"IVFC")
            env = dict(os.environ, PATH=f"{fake_bin}:{os.environ.get('PATH', '')}",
                       FAKE_DOCKER_LOG=str(tmp / "run.txt"), FAKE_AOT_LOG=str(tmp / "aot.txt"),
                       SKIP_PREFLIGHT="1", KIT_MIN_FREE_GB="1", CONTAINER_ENGINE="docker",
                       IMAGE="fake:1", STARBOARD_RECOMP_DIR=str(ws), NO_COLOR="1")
            for opt_out in ("", "0"):
                env["HOST_RUST_AOT"] = opt_out
                out = tmp / f"out{opt_out}"
                proc = subprocess.run([pwsh, "-NoProfile", "-File", str(KIT_DIR / "build.ps1"), str(dump), str(out)],
                                      env=env, capture_output=True, text=True, timeout=300)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                run_args = (tmp / "run.txt").read_text().splitlines()
                self.assertEqual(run_args[-4:], ["bash", "/repo/kit/inside.sh", "/dump", "/out"])
                self.assertEqual(run_args[run_args.index("--security-opt") + 1], "label=disable")
                code_sha = hashlib.sha256(code).hexdigest()
                if opt_out == "0":
                    self.assertFalse(any(a.startswith("SM3DL_HOST_AOT") for a in run_args))
                    continue
                self.assertIn(f"SM3DL_HOST_AOT_CODE_SHA256={code_sha}", run_args)
                self.assertTrue(any(a.startswith("SM3DL_HOST_AOT_GEN_SHA256=") for a in run_args))
                aot_args = (tmp / "aot.txt").read_text().splitlines()
                self.assertEqual(aot_args[aot_args.index("--code") + 1], str(dump / "code.bin"))
                self.assertEqual(aot_args[aot_args.index("--out-dir") + 1], str(out / ".work" / "cpp"))
                self.assertEqual(aot_args[aot_args.index("--profile") + 1], "title")
                (tmp / "aot.txt").unlink()

    def test_windows_kit_disables_selinux_labels_like_build_sh(self) -> None:
        # A Podman machine (Hyper-V on Windows, macOS) runs Fedora CoreOS with SELinux enforcing:
        # without label=disable the container could not read the mounted repo (bash:
        # /repo/kit/inside.sh: Permission denied, seen running build.ps1 under pwsh on Fedora).
        self.assertIn("--security-opt label=disable", (KIT_DIR / "build.sh").read_text())
        self.assertIn('"--security-opt", "label=disable"', (KIT_DIR / "build.ps1").read_text())

    def test_windows_kit_translates_on_the_host_like_build_sh(self) -> None:
        # The kit image has no translator: both entry points translate on the host and
        # hand the container the same verified-shard variables.
        ps1 = (KIT_DIR / "build.ps1").read_text(encoding="ascii")
        sh = (KIT_DIR / "build.sh").read_text(encoding="utf-8")
        for name in ("HOST_RUST_AOT", "HOST_SM3DL_AOT_GEN", "STARBOARD_RECOMP_DIR",
                     "SM3DL_HOST_AOT_CODE_SHA256", "SM3DL_HOST_AOT_GEN_SHA256"):
            self.assertIn(name, sh, name)
            self.assertIn(name, ps1, name)
        for flag in ("--profile", "--write-program-dir", "--shards", "--out-dir", "extract-dump"):
            self.assertIn(f'"{flag}"' if flag.startswith("--") else flag, ps1, flag)
        self.assertIn("--bin sm3dl-aot-gen --bin starboard-kit-tools", ps1)

    def test_windows_scripts_ascii_crlf_and_ps51_compatible(self) -> None:
        import re

        ps1_raw = (KIT_DIR / "build.ps1").read_bytes()
        cmd_raw = (KIT_DIR / "build.cmd").read_bytes()
        self.assertTrue(all(b < 128 for b in ps1_raw), "kit/build.ps1 must be pure ASCII for PowerShell 5.1")
        self.assertTrue(all(b < 128 for b in cmd_raw), "kit/build.cmd must be pure ASCII")
        self.assertIn(b"\r\n", cmd_raw, "kit/build.cmd must use CRLF line endings")

        ps1_text = ps1_raw.decode("ascii")
        # Strip block comments (<# ... #>), line comments (# ...), and quoted strings before token checks.
        no_block = re.sub(r"<#.*?#>", "", ps1_text, flags=re.DOTALL)
        code_lines = []
        for line in no_block.splitlines():
            stripped = re.sub(r'"(?:`.|[^"])*"|\'(?:\'\'|[^\'])*\'', '""', line)
            stripped = re.sub(r"#.*$", "", stripped)
            code_lines.append(stripped)
        code = "\n".join(code_lines)

        # Windows PowerShell 5.1 rejects PowerShell 7 numeric suffixes (63L, 0x200L, 1u, etc.)
        # and PowerShell 7 pipeline/null-coalescing operators (&&, ||, ??, ?.).
        bad_suffix = re.findall(r"(?<![A-Za-z0-9_$])(?:0[xX][0-9A-Fa-f]+|\d+)[lLuUnN]\b", code)
        self.assertEqual(bad_suffix, [], f"PowerShell 7-only numeric suffixes break PS 5.1: {bad_suffix}")
        for op in ("&&", "||", "??"):
            self.assertNotIn(op, code, f"PowerShell 7-only operator {op!r} breaks PS 5.1")
        self.assertEqual(code.count("{"), code.count("}"), "unbalanced braces in kit/build.ps1")
        self.assertEqual(code.count("("), code.count(")"), "unbalanced parens in kit/build.ps1")

        # Verify every `& $Runtime` call in kit/build.ps1 runs with ErrorActionPreference="Continue"
        # so Windows PowerShell 5.1 does not abort on Docker BuildKit / container stderr progress lines.
        cur_eap = "Continue"
        for lineno, line in enumerate(ps1_text.splitlines(), 1):
            m_eap = re.search(r'\$ErrorActionPreference\s*=\s*"(Stop|Continue)"', line)
            if m_eap:
                cur_eap = m_eap.group(1)
            elif re.search(r'\$ErrorActionPreference\s*=\s*\$PrevEap', line):
                cur_eap = "Stop"
            if "& $Runtime" in line:
                self.assertEqual(
                    cur_eap,
                    "Continue",
                    f"kit/build.ps1:{lineno}: `& $Runtime` under ErrorActionPreference=Stop aborts on Docker stderr in PS 5.1",
                )
        self.assertIn('Join-Path $OutFull "sd\\switch\\sm3dl"', ps1_text)
        self.assertNotIn('Join-Path $OutDir "sd\\switch\\sm3dl"', ps1_text)
        # Ensure paths containing square brackets (e.g. "[Decrypted]") are never treated as wildcards.
        self.assertNotRegex(code, r"\b(?:Test-Path|Resolve-Path)\b(?!\s+-LiteralPath\b)")
        self.assertNotIn("New-Item", code)
        for var in (
            "WHOLE_AOT_COLD_OPT_LEVEL",
            "WHOLE_AOT_COLD_SHARD_START",
            "WHOLE_AOT_ASM_MODE",
            "WHOLE_AOT_HOT_SHARDS",
            "WHOLE_AOT_MAX_HOT_FUNCTIONS",
            "PLUGIN_MODE",
            "SWITCH_NRO",
            "SWITCH_NRO_SHA256",
            "SWITCH_RELEASE_MANIFEST",
            "SWITCH_RELEASE_MANIFEST_URL",
        ):
            self.assertIn(var, ps1_text, f"kit/build.ps1 must forward {var}")


class SwitchReleaseManifestTests(unittest.TestCase):
    @staticmethod
    def _kit_tools_bin() -> Path | None:
        recomp = Path(os.environ.get("STARBOARD_RECOMP_DIR") or REPO_DIR.parent / "starboard-recomp")
        cand = recomp / "target" / "release" / "starboard-kit-tools"
        if not (cand.is_file() and os.access(cand, os.X_OK)):
            return None
        try:
            res = subprocess.run([str(cand), "--help"], capture_output=True, check=False)
            return cand if res.returncode == 0 else None
        except OSError:
            return None

    @staticmethod
    def _make_synthetic_nro(body_size: int = 0x400, *, with_aset: bool = True) -> bytes:
        buf = bytearray(body_size)
        buf[0x10:0x14] = b"NRO0"
        struct.pack_into("<I", buf, 0x18, body_size)
        if with_aset:
            aset = bytearray(0x80)
            aset[0:4] = b"ASET"
            buf.extend(aset)
        return bytes(buf)

    def test_rust_pack_switch_release_manifest_cli_roundtrip(self) -> None:
        kt = self._kit_tools_bin()
        if kt is None:
            self.skipTest("starboard-kit-tools release binary not built (run kit/build-rust-aot.sh)")
        nro_bytes = bytearray(self._make_synthetic_nro(0x400, with_aset=True))
        marker = b"SM3DL_SWITCH_ABI=2/3\x00"
        nro_bytes[0x100 : 0x100 + len(marker)] = marker
        url = "https://github.com/example/sm3dl-switch/releases/download/v0.2.0/sm3dl.nro"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            nro_path = tmp / "sm3dl.nro"
            manifest_path = tmp / "sm3dl-switch-release.json"
            nro_path.write_bytes(bytes(nro_bytes))
            r_emit = subprocess.run(
                [
                    str(kt),
                    "pack-switch-release-manifest",
                    "--nro", str(nro_path),
                    "--out", str(manifest_path),
                    "--version", "0.2.0",
                    "--nro-url", url,
                    "--notes", "Synthetic CLI test",
                    "--write-sha256",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_emit.returncode, 0, r_emit.stderr + r_emit.stdout)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["version"], "0.2.0")
            self.assertEqual((manifest["title_plugin_abi"], manifest["memory_write_obs_abi"]), (2, 3))
            self.assertEqual(manifest["nro_sha256"], hashlib.sha256(nro_bytes).hexdigest())
            self.assertTrue((tmp / "sm3dl.nro.sha256").is_file())

            r_ok = subprocess.run(
                [str(kt), "pack-switch-release-manifest", "--nro", str(nro_path), "--verify", str(manifest_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr + r_ok.stdout)

            nro_bytes[-1] ^= 0xFF
            nro_path.write_bytes(bytes(nro_bytes))
            r_bad = subprocess.run(
                [str(kt), "pack-switch-release-manifest", "--nro", str(nro_path), "--verify", str(manifest_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_bad.returncode, 2)


class FetchReleaseFilesTests(unittest.TestCase):
    """Test kit/fetch-release-files.sh against a local http.server without a game dump."""

    @staticmethod
    def _make_tar_zst(src_dir: Path, out_archive: Path) -> str:
        with subprocess.Popen(
            ["tar", "-C", str(src_dir), "-cf", "-", "."],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as tar_cmd:
            assert tar_cmd.stdout is not None and tar_cmd.stderr is not None
            zstd_res = subprocess.run(
                ["zstd", "-q", "-f", "-o", str(out_archive)],
                stdin=tar_cmd.stdout,
                capture_output=True,
                check=False,
            )
            tar_cmd.stdout.close()
            tar_err = tar_cmd.stderr.read()
            tar_rc = tar_cmd.wait()
        if tar_rc != 0 or zstd_res.returncode != 0:
            raise RuntimeError(
                f"tar/zstd failed: tar={tar_rc} ({tar_err!r}) zstd={zstd_res.returncode} ({zstd_res.stderr!r})"
            )
        return hashlib.sha256(out_archive.read_bytes()).hexdigest()

    @staticmethod
    def _start_http_server(root: Path):
        import functools
        import http.server
        import threading

        requests_log: list[str] = []

        class CountingHandler(http.server.SimpleHTTPRequestHandler):
            def do_GET(self) -> None:
                requests_log.append(self.path)
                super().do_GET()

            def log_message(self, format: str, *args) -> None:
                pass

        handler = functools.partial(CountingHandler, directory=str(root))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread, requests_log

    def _run_fetch(self, args: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        import os

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/tmp"),
            "KIT_CURL_RETRIES": "0",
            "KIT_CURL_CONNECT_TIMEOUT": "5",
        }
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(KIT_DIR / "fetch-release-files.sh"), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_profile_download_verify_cache_refresh_and_failures(self) -> None:
        if not shutil.which("zstd") or not shutil.which("curl"):
            self.skipTest("zstd and curl required; run inside sm3dl-kit:2")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            srv_root = tmp / "www"
            srv_root.mkdir()

            def make_profile_archive(name: str, marker: bytes) -> tuple[Path, str]:
                src = tmp / f"src_{name}"
                (src / "gcda").mkdir(parents=True)
                (src / "gcda" / "shard_000.gcda").write_bytes(marker)
                (src / "hot-functions.txt").write_text("0x00100000\n", encoding="utf-8")
                arch = srv_root / name
                return arch, self._make_tar_zst(src, arch)

            _, sha1 = make_profile_archive("pgo-v1.tar.zst", b"GCDA_V1")
            _, sha2 = make_profile_archive("pgo-v2.tar.zst", b"GCDA_V2")

            server, thread, reqs = self._start_http_server(srv_root)
            try:
                base_url = f"http://127.0.0.1:{server.server_address[1]}"
                fake_repo = tmp / "repo"
                (fake_repo / "kit" / "profile").mkdir(parents=True)
                profile_json = fake_repo / "kit" / "profile" / "profile.json"

                def write_profile_json(url: str, sha: str) -> None:
                    profile_json.write_text(
                        json.dumps({"archive_url": url, "archive_sha256": sha}),
                        encoding="utf-8",
                    )

                # 1. Good archive: downloaded once, verified, unpacked.
                w_ok = tmp / "w_ok"
                res_file = tmp / "res_ok.txt"
                write_profile_json(f"{base_url}/pgo-v1.tar.zst", sha1)
                r1 = self._run_fetch(["profile", str(fake_repo), str(w_ok), str(res_file)])
                self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
                self.assertIn("Verified PGO profile archive.", r1.stdout)
                self.assertEqual(res_file.read_text(encoding="utf-8"), str(w_ok / "pgo-profile"))
                self.assertEqual((w_ok / "pgo-profile" / "gcda" / "shard_000.gcda").read_bytes(), b"GCDA_V1")
                self.assertEqual(reqs, ["/pgo-v1.tar.zst"])

                # 2. Second run: cached copy reused with zero HTTP requests.
                reqs.clear()
                r2 = self._run_fetch(["profile", str(fake_repo), str(w_ok), str(res_file)])
                self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
                self.assertIn("Reusing cached PGO profile.", r2.stdout)
                self.assertEqual(reqs, [], "second run must not re-download cached profile")

                # 3. Changed archive_sha256: triggers a fresh download and replaces cached profile.
                write_profile_json(f"{base_url}/pgo-v2.tar.zst", sha2)
                r3 = self._run_fetch(["profile", str(fake_repo), str(w_ok), str(res_file)])
                self.assertEqual(r3.returncode, 0, r3.stdout + r3.stderr)
                self.assertIn("Verified PGO profile archive.", r3.stdout)
                self.assertEqual(reqs, ["/pgo-v2.tar.zst"])
                self.assertEqual((w_ok / "pgo-profile" / "gcda" / "shard_000.gcda").read_bytes(), b"GCDA_V2")

                # 4. Wrong SHA-256: refused and nothing left behind.
                w_bad = tmp / "w_bad"
                res_bad = tmp / "res_bad.txt"
                write_profile_json(f"{base_url}/pgo-v1.tar.zst", "0" * 64)
                r4 = self._run_fetch(["profile", str(fake_repo), str(w_bad), str(res_bad)])
                self.assertNotEqual(r4.returncode, 0)
                self.assertIn("PGO profile archive checksum mismatch.", r4.stderr)
                self.assertIn("profile: PGO profile archive is not available.", r4.stderr)
                for leftover in ("pgo-profile", "pgo-profile.tmp", "pgo-profile.tar.zst", "pgo-profile.tar.zst.part"):
                    self.assertFalse((w_bad / leftover).exists(), f"leftover {leftover} after bad SHA-256")

                # 5. HTTP 404: clean kit error message and nothing left behind.
                w_404 = tmp / "w_404"
                write_profile_json(f"{base_url}/missing.tar.zst", sha1)
                r5 = self._run_fetch(["profile", str(fake_repo), str(w_404), str(res_bad)])
                self.assertNotEqual(r5.returncode, 0)
                self.assertIn("Could not download PGO profile archive.", r5.stderr)
                self.assertIn("profile: PGO profile archive is not available.", r5.stderr)
                for leftover in ("pgo-profile", "pgo-profile.tmp", "pgo-profile.tar.zst", "pgo-profile.tar.zst.part"):
                    self.assertFalse((w_404 / leftover).exists(), f"leftover {leftover} after 404")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_prebuilt_download_verify_cache_refresh_and_failures(self) -> None:
        if not shutil.which("zstd") or not shutil.which("curl"):
            self.skipTest("zstd and curl required; run inside sm3dl-kit:2")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            srv_root = tmp / "www"
            srv_root.mkdir()
            expected_fp = "a" * 64
            gxx_now = "aarch64-none-elf-g++ (devkitA64 release 30) 16.1.0"

            def make_prebuilt_archive(
                name: str, marker: bytes, *, compiler: str = gxx_now, old_mtime: int | None = None
            ) -> tuple[Path, str]:
                src = tmp / f"src_{name}"
                (src / "obj").mkdir(parents=True)
                (src / "lib").mkdir(parents=True)
                (src / "obj" / "unwind-dw2-nogcs.o").write_bytes(b"OBJ")
                lib_path = src / "lib" / "libtest.a"
                lib_path.write_bytes(marker)
                if old_mtime is not None:
                    os.utime(lib_path, (old_mtime, old_mtime))
                manifest = {
                    "format": "sm3dl_switch_prebuilt_runtime_v1",
                    "runtime_fingerprint": expected_fp,
                    "compiler_version": compiler,
                    "unwind_obj": "obj/unwind-dw2-nogcs.o",
                    "libraries": ["lib/libtest.a"],
                }
                (src / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                arch = srv_root / name
                return arch, self._make_tar_zst(src, arch)

            _, sha1 = make_prebuilt_archive("prebuilt-v1.tar.zst", b"LIB_V1")
            _, sha2 = make_prebuilt_archive("prebuilt-v2.tar.zst", b"LIB_V2", old_mtime=1577836800)
            _, sha_old_gcc = make_prebuilt_archive(
                "prebuilt-oldgcc.tar.zst",
                b"LIB_OLD",
                compiler="aarch64-none-elf-g++ (devkitA64 release 29) 15.2.0",
            )

            server, thread, reqs = self._start_http_server(srv_root)
            try:
                base_url = f"http://127.0.0.1:{server.server_address[1]}"
                fake_repo = tmp / "repo"
                (fake_repo / "kit").mkdir(parents=True)
                prebuilt_json = fake_repo / "kit" / "prebuilt.json"

                def write_prebuilt_json(url: str, sha: str, fp: str = expected_fp) -> None:
                    prebuilt_json.write_text(
                        json.dumps({"url": url, "sha256": sha, "runtime_fingerprint": fp}),
                        encoding="utf-8",
                    )

                # 1. Good archive: downloaded once, verified, unpacked.
                w_ok = tmp / "w_ok"
                res_file = tmp / "res_ok.txt"
                write_prebuilt_json(f"{base_url}/prebuilt-v1.tar.zst", sha1)
                r1 = self._run_fetch(["prebuilt", str(fake_repo), str(w_ok), expected_fp, gxx_now, str(res_file)])
                self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
                self.assertIn("Verified prebuilt Switch runtime.", r1.stdout)
                self.assertEqual(res_file.read_text(encoding="utf-8"), str(w_ok / "prebuilt"))
                self.assertEqual((w_ok / "prebuilt" / "lib" / "libtest.a").read_bytes(), b"LIB_V1")
                self.assertEqual(reqs, ["/prebuilt-v1.tar.zst"])

                # 2. Second run: cached copy reused with zero HTTP requests.
                reqs.clear()
                r2 = self._run_fetch(["prebuilt", str(fake_repo), str(w_ok), expected_fp, gxx_now, str(res_file)])
                self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
                self.assertIn("Reusing cached prebuilt Switch runtime.", r2.stdout)
                self.assertEqual(reqs, [], "second run must not re-download cached prebuilt runtime")

                # 3. Changed sha256: triggers a fresh download, updates cached prebuilt runtime,
                #    and refreshes unpacked mtimes (tar -m) so Ninja always relinks even if the
                #    archive was built before the user's previous local build.
                write_prebuilt_json(f"{base_url}/prebuilt-v2.tar.zst", sha2)
                r3 = self._run_fetch(["prebuilt", str(fake_repo), str(w_ok), expected_fp, gxx_now, str(res_file)])
                self.assertEqual(r3.returncode, 0, r3.stdout + r3.stderr)
                self.assertIn("Verified prebuilt Switch runtime.", r3.stdout)
                self.assertEqual(reqs, ["/prebuilt-v2.tar.zst"])
                lib_v2 = w_ok / "prebuilt" / "lib" / "libtest.a"
                self.assertEqual(lib_v2.read_bytes(), b"LIB_V2")
                self.assertGreater(lib_v2.stat().st_mtime, 1700000000)

                # 4. Wrong SHA-256: refused, falls back cleanly, nothing left behind.
                w_bad = tmp / "w_bad"
                res_bad = tmp / "res_bad.txt"
                write_prebuilt_json(f"{base_url}/prebuilt-v1.tar.zst", "f" * 64)
                r4 = self._run_fetch(["prebuilt", str(fake_repo), str(w_bad), expected_fp, gxx_now, str(res_bad)])
                self.assertEqual(r4.returncode, 0, r4.stdout + r4.stderr)
                self.assertIn("Prebuilt archive checksum mismatch; falling back to building from source.", r4.stderr)
                self.assertEqual(res_bad.read_text(encoding="utf-8"), "")
                for leftover in ("prebuilt", "prebuilt.tmp", "prebuilt.tar.zst", "prebuilt.tar.zst.part"):
                    self.assertFalse((w_bad / leftover).exists(), f"leftover {leftover} after bad SHA-256")

                # 5. HTTP 404: falls back cleanly with kit message, nothing left behind.
                w_404 = tmp / "w_404"
                write_prebuilt_json(f"{base_url}/missing-prebuilt.tar.zst", sha1)
                r5 = self._run_fetch(["prebuilt", str(fake_repo), str(w_404), expected_fp, gxx_now, str(res_bad)])
                self.assertEqual(r5.returncode, 0, r5.stdout + r5.stderr)
                self.assertIn("Could not download prebuilt runtime; falling back to building from source.", r5.stderr)
                self.assertEqual(res_bad.read_text(encoding="utf-8"), "")
                for leftover in ("prebuilt", "prebuilt.tmp", "prebuilt.tar.zst", "prebuilt.tar.zst.part"):
                    self.assertFalse((w_404 / leftover).exists(), f"leftover {leftover} after 404")

                # 6. Mismatched compiler inside manifest.json: refused and cleaned up.
                w_gcc = tmp / "w_gcc"
                write_prebuilt_json(f"{base_url}/prebuilt-oldgcc.tar.zst", sha_old_gcc)
                r6 = self._run_fetch(["prebuilt", str(fake_repo), str(w_gcc), expected_fp, gxx_now, str(res_bad)])
                self.assertEqual(r6.returncode, 0, r6.stdout + r6.stderr)
                self.assertIn("Prebuilt runtime archive failed verification; falling back to building from source.", r6.stderr)
                self.assertEqual(res_bad.read_text(encoding="utf-8"), "")
                for leftover in ("prebuilt", "prebuilt.tmp", "prebuilt.tar.zst", "prebuilt.tar.zst.part"):
                    self.assertFalse((w_gcc / leftover).exists(), f"leftover {leftover} after compiler mismatch")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


class SendShTests(unittest.TestCase):
    @staticmethod
    def _make_mock_bin(tmp: Path, *, inspect_rc: int = 0) -> tuple[Path, Path]:
        import shlex

        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        log_file = tmp / "docker.log"
        docker_script = bin_dir / "docker"
        docker_script.write_text(
            f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> {shlex.quote(str(log_file))}
case "${{1:-}}" in
  info) exit 0 ;;
  image) exit {inspect_rc} ;;
  run) exit 0 ;;
  *) exit 0 ;;
esac
""",
            encoding="utf-8",
        )
        docker_script.chmod(0o755)
        for tool in ("bash", "cat", "cut", "dirname", "basename", "id", "mkdir", "pwd", "readlink", "sha256sum", "shasum", "uname", "awk", "df", "nproc"):
            found = shutil.which(tool)
            if found:
                (bin_dir / tool).symlink_to(found)
        return bin_dir, log_file

    def test_send_sh_explicit_ip_auto_discovery_custom_path_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_dir, log_file = self._make_mock_bin(tmp, inspect_rc=0)
            out_dir = tmp / "my out"
            nro_dir = out_dir / "sd" / "switch" / "sm3dl"
            nro_dir.mkdir(parents=True)
            (nro_dir / "sm3dl.nro").write_bytes(b"NRO0")
            env = {"PATH": str(bin_dir), "HOME": str(tmp)}

            # 1. Explicit OUT_DIR + IP
            r1 = subprocess.run(
                ["bash", str(KIT_DIR / "send.sh"), str(out_dir), "192.168.1.50"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            calls1 = log_file.read_text(encoding="utf-8").splitlines()
            run1 = [c for c in calls1 if c.startswith("run ")][-1]
            self.assertIn("--network host", run1)
            self.assertIn(f"-v {nro_dir.resolve()}:/send:ro", run1)
            self.assertIn("/opt/devkitpro/tools/bin/nxlink -a 192.168.1.50 -p sm3dl/sm3dl.nro -r 10 /send/sm3dl.nro", run1)

            # 2. Auto-discovery (no IP) + custom --path / --retries
            log_file.unlink()
            r2 = subprocess.run(
                ["bash", str(KIT_DIR / "send.sh"), "--path", "sm3dl/sm3dl-new.nro", "--retries", "5", str(out_dir)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
            run2 = [c for c in log_file.read_text(encoding="utf-8").splitlines() if c.startswith("run ")][-1]
            self.assertIn("--network host", run2)
            self.assertNotIn(" -a ", run2)
            self.assertIn("/opt/devkitpro/tools/bin/nxlink -p sm3dl/sm3dl-new.nro -r 5 /send/sm3dl.nro", run2)

            # 3. Single IP argument uses default ./out
            default_out = tmp / "out" / "sd" / "switch" / "sm3dl"
            default_out.mkdir(parents=True)
            (default_out / "sm3dl.nro").write_bytes(b"NRO0")
            log_file.unlink()
            r3 = subprocess.run(
                ["bash", str(KIT_DIR / "send.sh"), "10.0.0.9"],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r3.returncode, 0, r3.stderr + r3.stdout)
            run3 = [c for c in log_file.read_text(encoding="utf-8").splitlines() if c.startswith("run ")][-1]
            self.assertIn("/opt/devkitpro/tools/bin/nxlink -a 10.0.0.9 -p sm3dl/sm3dl.nro -r 10 /send/sm3dl.nro", run3)

            # 3b. Single 'auto' argument uses default ./out + UDP auto-discovery
            log_file.unlink()
            r3b = subprocess.run(
                ["bash", str(KIT_DIR / "send.sh"), "auto"],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r3b.returncode, 0, r3b.stderr + r3b.stdout)
            run3b = [c for c in log_file.read_text(encoding="utf-8").splitlines() if c.startswith("run ")][-1]
            self.assertNotIn(" -a ", run3b)
            self.assertIn("/opt/devkitpro/tools/bin/nxlink -p sm3dl/sm3dl.nro -r 10 /send/sm3dl.nro", run3b)

            # 3c. Symlinked direct .nro file resolves target directory for /send mount
            nro_link = tmp / "latest.nro"
            nro_link.symlink_to(nro_dir / "sm3dl.nro")
            log_file.unlink()
            r3c = subprocess.run(
                ["bash", str(KIT_DIR / "send.sh"), str(nro_link), "192.168.1.55"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r3c.returncode, 0, r3c.stderr + r3c.stdout)
            run3c = [c for c in log_file.read_text(encoding="utf-8").splitlines() if c.startswith("run ")][-1]
            self.assertIn(f"-v {nro_dir.resolve()}:/send:ro", run3c)
            self.assertIn("/opt/devkitpro/tools/bin/nxlink -a 192.168.1.55 -p sm3dl/sm3dl.nro -r 10 /send/sm3dl.nro", run3c)

            # 4. Path traversal rejected; missing NRO rejected
            r_bad_path = subprocess.run(
                ["bash", str(KIT_DIR / "send.sh"), "--path", "../evil.nro", str(out_dir)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(r_bad_path.returncode, 0)
            r_missing = subprocess.run(
                ["bash", str(KIT_DIR / "send.sh"), str(tmp / "missing_out")],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(r_missing.returncode, 0)

    def test_send_sh_native_nxlink_and_arm64_image(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_dir, log_file = self._make_mock_bin(tmp, inspect_rc=0)
            out_dir = tmp / "out"
            nro_dir = out_dir / "sd" / "switch" / "sm3dl"
            nro_dir.mkdir(parents=True)
            nro_path = nro_dir / "sm3dl.nro"
            nro_path.write_bytes(b"NRO0")

            # 1. Native host nxlink under DEVKITPRO runs directly without container
            fake_dkp = tmp / "dkp"
            (fake_dkp / "tools" / "bin").mkdir(parents=True)
            nxlink_log = tmp / "nxlink.log"
            nxlink_bin = fake_dkp / "tools" / "bin" / "nxlink"
            nxlink_bin.write_text(f"#!/usr/bin/env bash\necho \"$*\" >> {nxlink_log}\n", encoding="utf-8")
            nxlink_bin.chmod(0o755)
            env_native = {"PATH": str(bin_dir), "HOME": str(tmp), "DEVKITPRO": str(fake_dkp)}
            r_native = subprocess.run(
                ["bash", str(KIT_DIR / "send.sh"), str(out_dir), "192.168.1.99"],
                env=env_native,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_native.returncode, 0, r_native.stderr + r_native.stdout)
            self.assertIn(f"-a 192.168.1.99 -p sm3dl/sm3dl.nro -r 10 {nro_path.resolve()}", nxlink_log.read_text(encoding="utf-8"))
            self.assertFalse(log_file.exists(), "container should not be invoked when native nxlink is present")

            # 2. On arm64 host (simulated via uname stub), USE_CONTAINER=1 picks sm3dl-kit:2-<hash>-arm64 without --platform
            arm_bin = tmp / "arm_bin"
            arm_bin.mkdir()
            uname_stub = arm_bin / "uname"
            uname_stub.write_text("#!/usr/bin/env bash\nif [ \"$1\" = \"-m\" ]; then echo arm64; else echo Darwin; fi\n", encoding="utf-8")
            uname_stub.chmod(0o755)
            env_arm = {
                "PATH": f"{arm_bin}:{bin_dir}",
                "HOME": str(tmp),
                "DEVKITPRO": str(fake_dkp),
                "USE_CONTAINER": "1",
            }
            r_arm = subprocess.run(
                ["bash", str(KIT_DIR / "send.sh"), str(out_dir), "192.168.1.88"],
                env=env_arm,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_arm.returncode, 0, r_arm.stderr + r_arm.stdout)
            run_arm = [c for c in log_file.read_text(encoding="utf-8").splitlines() if c.startswith("run ")][-1]
            self.assertIn("-arm64", run_arm)
            self.assertNotIn("--platform linux/amd64", run_arm)

    def test_build_sh_send_to_triggers_send_sh_after_build(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_dir, log_file = self._make_mock_bin(tmp, inspect_rc=0)
            dump = tmp / "game.3ds"
            dump.write_bytes(b"FAKE")
            out_dir = tmp / "out"
            nro_dir = out_dir / "sd" / "switch" / "sm3dl"
            nro_dir.mkdir(parents=True)
            (nro_dir / "sm3dl.nro").write_bytes(b"NRO0")
            res = subprocess.run(
                ["bash", str(KIT_DIR / "build.sh"), str(dump), str(out_dir)],
                env={
                    "PATH": str(bin_dir),
                    "HOME": str(tmp),
                    "JOBS": "2",
                    "KIT_MIN_FREE_GB": "0",
                    "SKIP_PREFLIGHT": "1",
                    "SEND_TO": "192.168.1.77",
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            runs = [c for c in log_file.read_text(encoding="utf-8").splitlines() if c.startswith("run ")]
            self.assertEqual(len(runs), 2, runs)
            self.assertIn("bash /repo/kit/inside.sh", runs[0])
            self.assertIn("/opt/devkitpro/tools/bin/nxlink -a 192.168.1.77 -p sm3dl/sm3dl.nro", runs[1])


class PluginModeTests(unittest.TestCase):
    """Test dump-free switch-nro fetching and fast-build / plugin-mode env forwarding."""

    def test_fetch_switch_nro_manifest_cache_and_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            srv_root = tmp / "srv"
            srv_root.mkdir()
            fake_repo = tmp / "repo"
            (fake_repo / "kit").mkdir(parents=True)

            good_nro_bytes = SwitchReleaseManifestTests._make_synthetic_nro(0x400, with_aset=True)
            good_nro = srv_root / "sm3dl-0.2.0.nro"
            good_nro.write_bytes(good_nro_bytes)
            good_sha = hashlib.sha256(good_nro_bytes).hexdigest()

            bad_aset_bytes = bytearray(good_nro_bytes)
            bad_aset_bytes[0x400:0x404] = b"NOPE"
            bad_aset_nro = srv_root / "sm3dl-bad-aset.nro"
            bad_aset_nro.write_bytes(bytes(bad_aset_bytes))
            bad_aset_sha = hashlib.sha256(bytes(bad_aset_bytes)).hexdigest()

            server, thread, reqs = FetchReleaseFilesTests._start_http_server(srv_root)
            try:
                base_url = f"http://127.0.0.1:{server.server_address[1]}"

                def write_manifest(name: str, overrides: dict[str, object] | None = None) -> Path:
                    payload: dict[str, object] = {
                        "schema_version": 1,
                        "version": "0.2.0",
                        "title_plugin_abi": 2,
                        "memory_write_obs_abi": 3,
                        "nro_url": f"{base_url}/sm3dl-0.2.0.nro",
                        "nro_sha256": good_sha,
                        "nro_size": len(good_nro_bytes),
                    }
                    if overrides:
                        payload.update(overrides)
                    p = srv_root / name
                    p.write_text(json.dumps(payload), encoding="utf-8")
                    return p

                def run_fetch(w_dir: Path, res_file: Path, extra_env: dict[str, str]):
                    env = {
                        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "HOME": str(tmp),
                        "KIT_CURL_RETRIES": "0",
                        "KIT_CURL_CONNECT_TIMEOUT": "5",
                        **extra_env,
                    }
                    return subprocess.run(
                        ["bash", str(KIT_DIR / "fetch-release-files.sh"), "switch-nro", str(fake_repo), str(w_dir), str(res_file)],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )

                # 1. Manifest URL happy path: downloads manifest + NRO, verifies NRO0/ASET/SHA-256.
                write_manifest("release-ok.json")
                w1 = tmp / "w1"
                res1 = tmp / "res1.txt"
                r1 = run_fetch(w1, res1, {"SWITCH_RELEASE_MANIFEST_URL": f"{base_url}/release-ok.json"})
                self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
                self.assertIn("Verified dump-free Switch runtime NRO (0.2.0", r1.stdout)
                cached = Path(res1.read_text(encoding="utf-8"))
                self.assertEqual(cached, w1 / "switch-runtime" / "sm3dl.nro")
                self.assertEqual(cached.read_bytes(), good_nro_bytes)
                self.assertEqual((w1 / "switch-runtime" / ".nro-version").read_text(encoding="utf-8").strip(), "0.2.0")
                self.assertEqual(reqs, ["/release-ok.json", "/sm3dl-0.2.0.nro"])

                # 2. Second run with local manifest reuses cached NRO with zero HTTP requests.
                reqs.clear()
                local_man = srv_root / "release-ok.json"
                r2 = run_fetch(w1, res1, {"SWITCH_RELEASE_MANIFEST": str(local_man)})
                self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
                self.assertIn("Reusing cached dump-free Switch runtime NRO", r2.stdout)
                self.assertEqual(reqs, [])

                # 3. Local SWITCH_NRO override: valid passes, wrong SHA-256 or bad NRO0 magic fails.
                r3_ok = run_fetch(tmp / "w3", res1, {"SWITCH_NRO": str(good_nro), "SWITCH_NRO_SHA256": good_sha})
                self.assertEqual(r3_ok.returncode, 0, r3_ok.stdout + r3_ok.stderr)
                self.assertEqual(res1.read_text(encoding="utf-8"), str(good_nro))
                r3_bad_sha = run_fetch(tmp / "w3b", res1, {"SWITCH_NRO": str(good_nro), "SWITCH_NRO_SHA256": "0" * 64})
                self.assertNotEqual(r3_bad_sha.returncode, 0)
                not_nro = tmp / "junk.nro"
                not_nro.write_bytes(b"JUNK" * 64)
                r3_bad_magic = run_fetch(tmp / "w3c", res1, {"SWITCH_NRO": str(not_nro)})
                self.assertNotEqual(r3_bad_magic.returncode, 0)

                # 4. Incompatible title_plugin_abi / memory_write_obs_abi / schema_version rejected.
                for tag, bad_fields in [
                    ("bad-plugin-abi", {"title_plugin_abi": 99}),
                    ("bad-obs-abi", {"memory_write_obs_abi": 2}),
                    ("bad-schema", {"schema_version": 2}),
                ]:
                    man = write_manifest(f"{tag}.json", bad_fields)
                    r_bad = run_fetch(tmp / f"w_{tag}", res1, {"SWITCH_RELEASE_MANIFEST": str(man)})
                    self.assertNotEqual(r_bad.returncode, 0, f"{tag} should fail: {r_bad.stdout}{r_bad.stderr}")

                # 5. SHA-256 mismatch and corrupt ASET magic leave no .part file behind.
                man_sha = write_manifest("bad-sha.json", {"nro_sha256": "a" * 64})
                w_sha = tmp / "w_sha"
                r_sha = run_fetch(w_sha, res1, {"SWITCH_RELEASE_MANIFEST": str(man_sha)})
                self.assertNotEqual(r_sha.returncode, 0)
                self.assertFalse((w_sha / "switch-runtime" / "sm3dl.nro.part").exists())

                man_aset = write_manifest(
                    "bad-aset.json",
                    {
                        "nro_url": f"{base_url}/sm3dl-bad-aset.nro",
                        "nro_sha256": bad_aset_sha,
                        "nro_size": len(bad_aset_bytes),
                    },
                )
                w_aset = tmp / "w_aset"
                r_aset = run_fetch(w_aset, res1, {"SWITCH_RELEASE_MANIFEST": str(man_aset)})
                self.assertNotEqual(r_aset.returncode, 0)
                self.assertFalse((w_aset / "switch-runtime" / "sm3dl.nro.part").exists())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_build_sh_forwards_fast_build_and_plugin_mode_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_dir, log_file = SendShTests._make_mock_bin(tmp, inspect_rc=0)
            dump = tmp / "game.3ds"
            dump.write_bytes(b"FAKE")
            nro = tmp / "runtime.nro"
            nro.write_bytes(b"NRO0")
            man = tmp / "release.json"
            man.write_text("{}", encoding="utf-8")
            out_dir = tmp / "out"
            res = subprocess.run(
                ["bash", str(KIT_DIR / "build.sh"), str(dump), str(out_dir)],
                env={
                    "PATH": str(bin_dir),
                    "HOME": str(tmp),
                    "JOBS": "2",
                    "KIT_MIN_FREE_GB": "0",
                    "SKIP_PREFLIGHT": "1",
                    "WHOLE_AOT_COLD_OPT_LEVEL": "Og",
                    "WHOLE_AOT_COLD_SHARD_START": "100",
                    "WHOLE_AOT_ASM_MODE": "all",
                    "WHOLE_AOT_HOT_SHARDS": "40",
                    "WHOLE_AOT_MAX_HOT_FUNCTIONS": "250",
                    "PLUGIN_MODE": "1",
                    "SWITCH_NRO": str(nro),
                    "SWITCH_NRO_SHA256": "b" * 64,
                    "SWITCH_RELEASE_MANIFEST": str(man),
                    "SWITCH_RELEASE_MANIFEST_URL": "https://github.com/example/repo/releases/latest/download/sm3dl-switch-release.json",
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            run_line = [c for c in log_file.read_text(encoding="utf-8").splitlines() if c.startswith("run ")][-1]
            for expected in (
                "-e WHOLE_AOT_COLD_OPT_LEVEL=Og",
                "-e WHOLE_AOT_COLD_SHARD_START=100",
                "-e WHOLE_AOT_ASM_MODE=all",
                "-e WHOLE_AOT_HOT_SHARDS=40",
                "-e WHOLE_AOT_MAX_HOT_FUNCTIONS=250",
                "-e PLUGIN_MODE=1",
                f"-v {nro.resolve()}:/switch-runtime.nro:ro -e SWITCH_NRO=/switch-runtime.nro",
                f"-v {man.resolve()}:/switch-release.json:ro -e SWITCH_RELEASE_MANIFEST=/switch-release.json",
                "-e SWITCH_NRO_SHA256=" + ("b" * 64),
                "-e SWITCH_RELEASE_MANIFEST_URL=https://github.com/example/repo/releases/latest/download/sm3dl-switch-release.json",
            ):
                self.assertIn(expected, run_line)

    def test_inside_sh_validates_fast_build_options_early(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "out"
            cases = [
                ({"WHOLE_AOT_ASM_MODE": "bogus"}, "WHOLE_AOT_ASM_MODE"),
                ({"WHOLE_AOT_HOT_SHARDS": "abc"}, "WHOLE_AOT_HOT_SHARDS"),
                ({"WHOLE_AOT_MAX_HOT_FUNCTIONS": "-5"}, "WHOLE_AOT_MAX_HOT_FUNCTIONS"),
                ({"WHOLE_AOT_COLD_OPT_LEVEL": "O9"}, "WHOLE_AOT_COLD_OPT_LEVEL"),
                ({"WHOLE_AOT_COLD_SHARD_START": "xyz"}, "WHOLE_AOT_COLD_SHARD_START"),
            ]
            for extra_env, token in cases:
                res = subprocess.run(
                    ["bash", str(KIT_DIR / "inside.sh"), str(tmp / "nonexistent.3ds"), str(out_dir)],
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp), **extra_env},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 2, f"{extra_env}: {res.stdout}{res.stderr}")
                self.assertIn(token, res.stderr)
                self.assertFalse(out_dir.exists(), f"{extra_env} should fail before creating out dir")

    def test_inside_sh_profile_json_asm_mode_and_gen_options(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_repo = tmp / "repo"
            (fake_repo / "kit" / "profile").mkdir(parents=True)
            a32 = fake_repo / "tools" / "sm3dl" / "native_a32_runtime"
            a32.mkdir(parents=True)
            shutil.copy2(KIT_DIR / "inside.sh", fake_repo / "kit" / "inside.sh")
            (fake_repo / "kit" / "inside.sh").chmod(0o755)

            # 1. Invalid --aarch64-asm-mode inside profile.json is rejected early before OUT exists.
            (fake_repo / "kit" / "profile" / "profile.json").write_text(
                json.dumps({"generator_options": ["--shards", "256", "--aarch64-asm-mode", "bogus"]}),
                encoding="utf-8",
            )
            bad_out = tmp / "out_bad"
            r_bad = subprocess.run(
                ["bash", str(fake_repo / "kit" / "inside.sh"), str(tmp / "dump.3ds"), str(bad_out)],
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_bad.returncode, 2, r_bad.stdout + r_bad.stderr)
            self.assertIn("WHOLE_AOT_ASM_MODE=bogus", r_bad.stderr)
            self.assertFalse(bad_out.exists())

            # 2. Stub pipeline up through sm3dl-aot-gen to verify Rust ELF64 .o (all) and --emit-cpp (none).
            (fake_repo / "kit" / "extract_dump.py").write_text(
                "import pathlib, sys\n"
                "d = pathlib.Path(sys.argv[2]); d.mkdir(parents=True, exist_ok=True)\n"
                "(d / 'code.bin').write_bytes(b'CODE'); (d / 'exheader.bin').write_bytes(b'EXH')\n",
                encoding="utf-8",
            )
            fetch_log = tmp / "fetch_called"
            (fake_repo / "kit" / "fetch-release-files.sh").write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f"echo \"$1\" >> {str(fetch_log)!r}\n"
                "printf '%s' \"${FAKE_BUNDLE:-}\" > \"$4\"\n",
                encoding="utf-8",
            )
            (fake_repo / "kit" / "fetch-release-files.sh").chmod(0o755)
            args_log = tmp / "gen_args.json"
            fake_rust = tmp / "fake_sm3dl_aot_gen.sh"
            fake_rust.write_text(
                "#!/usr/bin/env bash\n"
                'if [ "${1:-}" = "--help" ]; then echo "  --emit-cpp  --aot-sample-profile"; exit 0; fi\n'
                f'python3 -c "import json,sys; open({str(args_log)!r}, \'w\').write(json.dumps(sys.argv[1:]))" "$@"\n'
                "exit 42\n",
                encoding="utf-8",
            )
            fake_rust.chmod(0o755)
            (fake_repo / "kit" / "profile" / "profile.json").write_text(
                json.dumps({"generator_options": ["--shards", "256"]}),
                encoding="utf-8",
            )

            def run_gen(case_name: str, extra_env: dict[str, str]) -> list[str]:
                args_log.unlink(missing_ok=True)
                fetch_log.unlink(missing_ok=True)
                res = subprocess.run(
                    ["bash", str(fake_repo / "kit" / "inside.sh"), str(tmp / "dump.3ds"), str(tmp / f"out_{case_name}")],
                    env={
                        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "HOME": str(tmp),
                        "JOBS": "2",
                        "SM3DL_AOT_GEN": str(fake_rust),
                        **extra_env,
                    },
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 42, f"{case_name}: {res.stdout}{res.stderr}")
                return json.loads(args_log.read_text(encoding="utf-8"))

            # Default mode: direct Rust ELF64 .o shards, no profile fetch.
            argv_kitdef = run_gen("kit_default", {})
            self.assertNotIn("--emit-cpp", argv_kitdef)
            self.assertEqual(argv_kitdef[argv_kitdef.index("--shards") + 1], "16")
            self.assertNotIn("profile", fetch_log.read_text(encoding="utf-8") if fetch_log.exists() else "")

            # Explicit WHOLE_AOT_ASM_MODE=none: Rust --emit-cpp full C++ shards.
            argv_none = run_gen("kit_none", {"WHOLE_AOT_ASM_MODE": "none"})
            self.assertIn("--emit-cpp", argv_none)
            self.assertIn("--native-vfp-aarch64", argv_none)
            self.assertIn("--vfp-zero-aware", argv_none)
            self.assertIn("--no-block-entry-hooks", argv_none)
            self.assertEqual(argv_none[argv_none.index("--shards") + 1], "256")
            self.assertIn("profile", fetch_log.read_text(encoding="utf-8") if fetch_log.exists() else "")

            # Missing sm3dl-aot-gen fails cleanly with build-rust-aot.sh hint.
            r_missing = subprocess.run(
                ["bash", str(fake_repo / "kit" / "inside.sh"), str(tmp / "dump.3ds"), str(tmp / "out_missing")],
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp), "JOBS": "2"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_missing.returncode, 1, r_missing.stdout + r_missing.stderr)
            self.assertIn("build-rust-aot.sh", r_missing.stderr)


class PrebuiltKitSupportTests(unittest.TestCase):
    def test_static_whole_aot_decl_matches_generated_header(self) -> None:
        decl_path = REPO_DIR / "tools" / "sm3dl" / "native_game_runtime" / "sm3dl_whole_aot_generated_decl.h"
        self.assertTrue(decl_path.is_file(), f"missing {decl_path}")
        registry_candidates = [
            REPO_DIR
            / "tools"
            / "sm3dl"
            / "native_a32_runtime"
            / "rust_aot"
            / "crates"
            / "starboard_arm32_to_a64"
            / "src"
            / "registry.rs",
            REPO_DIR.parent
            / "starboard-recomp"
            / "crates"
            / "starboard_arm32_to_a64"
            / "src"
            / "registry.rs",
        ]
        recomp_env = os.environ.get("STARBOARD_RECOMP_DIR")
        if recomp_env:
            registry_candidates.insert(
                0,
                Path(recomp_env) / "crates" / "starboard_arm32_to_a64" / "src" / "registry.rs",
            )
        registry_rs = next((p for p in registry_candidates if p.is_file()), None)
        if registry_rs is None:
            self.skipTest("standalone starboard-ctr checkout without sibling starboard-recomp")
        m = re.search(
            r'pub fn render_header\(\) -> String \{\s*r#"(.*?)"#\s*\.to_string\(\)\s*\}',
            registry_rs.read_text(encoding="utf-8"),
            re.DOTALL,
        )
        self.assertIsNotNone(m, f"could not locate render_header() raw string in {registry_rs}")
        expected = m.group(1)
        self.assertEqual(decl_path.read_text(encoding="utf-8"), expected)

    def test_verify_prebuilt_dir_validates_extra_objs_and_asm_helpers(self) -> None:
        fetch_script = KIT_DIR / "fetch-release-files.sh"
        expected_fp = "b" * 64
        gxx_now = "aarch64-none-elf-g++ (devkitA64 release 30) 16.1.0"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pb = tmp / "prebuilt"
            (pb / "lib").mkdir(parents=True)
            (pb / "obj").mkdir(parents=True)
            (pb / "lib" / "libtest.a").write_bytes(b"LIB")
            (pb / "lib" / "libsm3dl_switch_asm_helpers.a").write_bytes(b"AH")
            (pb / "obj" / "unwind-dw2-nogcs.o").write_bytes(b"UNW")
            (pb / "obj" / "sm3dl_native_game.cpp.obj").write_bytes(b"MAIN")
            manifest = {
                "format": "sm3dl_switch_prebuilt_runtime_v1",
                "runtime_fingerprint": expected_fp,
                "compiler_version": gxx_now,
                "block_entry_hooks": False,
                "lean_stats": True,
                "kit_support_bundled": True,
                "unwind_obj": "obj/unwind-dw2-nogcs.o",
                "extra_objs": ["obj/sm3dl_native_game.cpp.obj"],
                "asm_helpers_lib": "lib/libsm3dl_switch_asm_helpers.a",
                "libraries": ["lib/libtest.a"],
            }
            (pb / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            def check_local() -> str:
                res_file = tmp / "res.txt"
                res_file.unlink(missing_ok=True)
                r = subprocess.run(
                    ["bash", str(fetch_script), "prebuilt", str(tmp), str(tmp / "w"), expected_fp, gxx_now, str(res_file)],
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PREBUILT_DIR": str(pb)},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                return res_file.read_text(encoding="utf-8")

            self.assertEqual(check_local(), str(pb))

            # Missing extra_objs file must fail verification and fall back.
            (pb / "obj" / "sm3dl_native_game.cpp.obj").unlink()
            self.assertEqual(check_local(), "")
            (pb / "obj" / "sm3dl_native_game.cpp.obj").write_bytes(b"MAIN")
            self.assertEqual(check_local(), str(pb))

            # Missing asm_helpers_lib file must fail verification and fall back.
            (pb / "lib" / "libsm3dl_switch_asm_helpers.a").unlink()
            self.assertEqual(check_local(), "")

    def test_runtime_fingerprint_covers_bundled_kit_support_and_cmake_asm_flag(self) -> None:
        fp_mod = _load_module("runtime_fingerprint_cov", KIT_DIR / "runtime-fingerprint.py")
        roots = set(fp_mod.ROOTS)
        self.assertIn("CMake/sm3dl", roots)
        self.assertIn("CMake/starboard_ctr_runtime.cmake", roots)
        self.assertIn("tools/sm3dl/native_game_runtime", roots)
        self.assertIn("kit/build-prebuilt-runtime.sh", roots)
        for cmake_rel in ("CMake/sm3dl/prebuilt_switch.cmake", "CMake/sm3dl/native_runtime.cmake"):
            text = (REPO_DIR / cmake_rel).read_text(encoding="utf-8")
            self.assertIn("$<$<COMPILE_LANGUAGE:ASM>:-x;assembler>", text, cmake_rel)
            self.assertIn("asm_no_block_entry_hooks", text, cmake_rel)
            self.assertIn("asm_lean_stats", text, cmake_rel)
            self.assertIn("sm3dl_whole_aot_shard_*.o", text, cmake_rel)
            self.assertIn("EXTERNAL_OBJECT TRUE", text, cmake_rel)

        plugin_text = (REPO_DIR / "port" / "jitmod" / "link-title-plugin.sh").read_text(encoding="utf-8")
        self.assertIn("sm3dl_whole_aot_shard_*.o", plugin_text)
        self.assertIn("OBJ_SHARD_LIST", plugin_text)

    def test_inside_sh_rust_aot_auto_detect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_repo = tmp / "repo"
            a32 = fake_repo / "tools" / "sm3dl" / "native_a32_runtime"
            (fake_repo / "kit" / "profile").mkdir(parents=True)
            a32.mkdir(parents=True)
            (fake_repo / "kit" / "inside.sh").write_text(
                (KIT_DIR / "inside.sh").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (fake_repo / "kit" / "extract_dump.py").write_text(
                "import sys, pathlib\n"
                "out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)\n"
                "(out / 'code.bin').write_bytes(b'\\0' * 16)\n"
                "(out / 'exheader.bin').write_bytes(b'\\0' * 64)\n",
                encoding="utf-8",
            )
            (fake_repo / "kit" / "profile" / "profile.json").write_text(
                json.dumps({"generator_options": ["--shards", "16"]}),
                encoding="utf-8",
            )
            rust_log = tmp / "rust_args.json"
            fake_rust = tmp / "fake_sm3dl_aot_gen.sh"
            fake_rust.write_text(
                "#!/usr/bin/env bash\n"
                'if [ "${1:-}" = "--help" ]; then exit 0; fi\n'
                f'python3 -c "import json,sys; open({str(rust_log)!r}, \'w\').write(json.dumps(sys.argv[1:]))" "$@"\n'
                "exit 43\n",
                encoding="utf-8",
            )
            fake_rust.chmod(0o755)
            (tmp / "dump.3ds").write_bytes(b"dump")

            base_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(tmp),
                "JOBS": "2",
                "SM3DL_AOT_GEN": str(fake_rust),
            }
            # Default ASM_MODE=all with runnable sm3dl-aot-gen selects Rust one-shot mode.
            r_rust = subprocess.run(
                ["bash", str(fake_repo / "kit" / "inside.sh"), str(tmp / "dump.3ds"), str(tmp / "out_rust")],
                env=base_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_rust.returncode, 43, f"{r_rust.stdout}{r_rust.stderr}")
            r_argv = json.loads(rust_log.read_text(encoding="utf-8"))
            self.assertIn("--write-program-dir", r_argv)
            self.assertIn("--out-dir", r_argv)
            self.assertIn("--shards", r_argv)

            # Host-native pre-compiled .o shards skip container codegen when SHA-256 matches,
            # and fall back to container sm3dl-aot-gen when SHA-256 mismatches.
            code_sha = hashlib.sha256(b"\0" * 16).hexdigest()
            out_host = tmp / "out_host"
            (out_host / ".work" / "cpp").mkdir(parents=True)
            (out_host / ".work" / "cpp" / "sm3dl_whole_aot_generated.cpp").write_text("// ok\n", encoding="utf-8")
            (out_host / ".work" / "cpp" / "sm3dl_whole_aot_shard_00.o").write_bytes(b"\x7fELF")
            (fake_repo / "kit" / "generated_digest.py").write_text("print('0'*64)\n", encoding="utf-8")
            (fake_repo / "kit" / "fetch-release-files.sh").write_text(
                "#!/usr/bin/env bash\n"
                'if [ "$1" = "prebuilt" ]; then printf "%s" "$PREBUILT_DIR" > "$6"; exit 0; fi\n'
                "exit 44\n",
                encoding="utf-8",
            )
            (fake_repo / "kit" / "runtime-fingerprint.py").write_text("print('fp')\n", encoding="utf-8")
            if rust_log.exists():
                rust_log.unlink()
            r_host_hit = subprocess.run(
                ["bash", str(fake_repo / "kit" / "inside.sh"), str(tmp / "dump.3ds"), str(out_host)],
                env={**base_env, "SM3DL_HOST_AOT_CODE_SHA256": code_sha, "PLUGIN_MODE": "1"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_host_hit.returncode, 44, f"{r_host_hit.stdout}{r_host_hit.stderr}")
            self.assertFalse(rust_log.exists(), "host-native SHA match must skip container sm3dl-aot-gen")
            self.assertIn("host-native Rust", r_host_hit.stdout)

            # Mismatched host SHA must NOT skip container sm3dl-aot-gen.
            r_host_miss = subprocess.run(
                ["bash", str(fake_repo / "kit" / "inside.sh"), str(tmp / "dump.3ds"), str(out_host)],
                env={**base_env, "SM3DL_HOST_AOT_CODE_SHA256": "deadbeef" * 8, "PLUGIN_MODE": "1"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_host_miss.returncode, 43, f"{r_host_miss.stdout}{r_host_miss.stderr}")
            self.assertTrue(rust_log.exists(), "host SHA mismatch must re-run container sm3dl-aot-gen")

            # Prebuilt-bundled $PREBUILT/bin/sm3dl-aot-gen is auto-discovered without SM3DL_AOT_GEN!
            prebuilt_dir = tmp / "fake_prebuilt"
            (prebuilt_dir / "bin").mkdir(parents=True)
            shutil.copy2(fake_rust, prebuilt_dir / "bin" / "sm3dl-aot-gen")
            (prebuilt_dir / "bin" / "sm3dl-aot-gen").chmod(0o755)
            rust_log.unlink()
            env_prebuilt = {k: v for k, v in base_env.items() if k != "SM3DL_AOT_GEN"}
            env_prebuilt["PREBUILT_DIR"] = str(prebuilt_dir)
            r_pb = subprocess.run(
                ["bash", str(fake_repo / "kit" / "inside.sh"), str(tmp / "dump.3ds"), str(tmp / "out_pb")],
                env=env_prebuilt,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_pb.returncode, 43, f"{r_pb.stdout}{r_pb.stderr}")
            self.assertTrue(rust_log.exists(), "must auto-discover $PREBUILT/bin/sm3dl-aot-gen")

            # SM3DL_AOT_SAMPLE_PROFILE=1: old sm3dl-aot-gen (without --aot-sample-profile in --help)
            # fails cleanly with upgrade instructions, while a newer binary forwards --aot-sample-profile.
            rust_log.unlink(missing_ok=True)
            r_sp_old = subprocess.run(
                ["bash", str(fake_repo / "kit" / "inside.sh"), str(tmp / "dump.3ds"), str(tmp / "out_sp_old")],
                env={**base_env, "SM3DL_AOT_SAMPLE_PROFILE": "1"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_sp_old.returncode, 1, f"{r_sp_old.stdout}{r_sp_old.stderr}")
            self.assertIn("--aot-sample-profile", r_sp_old.stderr)
            self.assertFalse(rust_log.exists(), "old sm3dl-aot-gen lacking --aot-sample-profile must not be invoked")

            fake_rust.write_text(
                "#!/usr/bin/env bash\n"
                'if [ "${1:-}" = "--help" ]; then echo "  --aot-sample-profile"; exit 0; fi\n'
                f'python3 -c "import json,sys; open({str(rust_log)!r}, \'w\').write(json.dumps(sys.argv[1:]))" "$@"\n'
                "exit 43\n",
                encoding="utf-8",
            )
            fake_rust.chmod(0o755)
            r_sp_new = subprocess.run(
                ["bash", str(fake_repo / "kit" / "inside.sh"), str(tmp / "dump.3ds"), str(tmp / "out_sp_new")],
                env={**base_env, "SM3DL_AOT_SAMPLE_PROFILE": "1"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_sp_new.returncode, 43, f"{r_sp_new.stdout}{r_sp_new.stderr}")
            sp_argv = json.loads(rust_log.read_text(encoding="utf-8"))
            self.assertIn("--aot-sample-profile", sp_argv)

        for cmake_rel in ("CMake/sm3dl/prebuilt_switch.cmake", "CMake/sm3dl/native_runtime.cmake"):
            text = (REPO_DIR / cmake_rel).read_text(encoding="utf-8")
            self.assertIn("_sm3dl_direct_link_obj_shards", text, cmake_rel)

    def test_inside_uses_starboard_kit_tools_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_repo = tmp / "repo"
            (fake_repo / "kit").mkdir(parents=True)
            shutil.copy2(KIT_DIR / "inside.sh", fake_repo / "kit" / "inside.sh")
            (fake_repo / "kit" / "supported.json").write_text('{"versions":[]}\n', encoding="utf-8")
            (fake_repo / "kit" / "runtime-fingerprint.py").write_text("print('py_fp')\n", encoding="utf-8")
            (fake_repo / "kit" / "extract_dump.py").write_text(
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[2])\n"
                "out.mkdir(parents=True, exist_ok=True)\n"
                "(out / 'code.bin').write_bytes(b'py_code')\n"
                "(out / 'exheader.bin').write_bytes(b'py_exh')\n",
                encoding="utf-8",
            )
            (fake_repo / "kit" / "fetch-release-files.sh").write_text(
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$4" > "$3/.seen_fp"\n'
                "exit 55\n",
                encoding="utf-8",
            )
            (fake_repo / "kit" / "fetch-release-files.sh").chmod(0o755)

            kt_log = tmp / "kt_calls.txt"
            fake_kt = tmp / "starboard-kit-tools"
            fake_kt.write_text(
                "#!/usr/bin/env bash\n"
                'if [ "${1:-}" = "--help" ]; then exit 0; fi\n'
                f'printf "%s\\n" "$*" >> "{kt_log}"\n'
                'case "$1" in\n'
                '  extract-dump)\n'
                '    out="${@: -1}"\n'
                '    mkdir -p "$out"\n'
                '    printf "rs_code" > "$out/code.bin"\n'
                '    printf "rs_exh" > "$out/exheader.bin"\n'
                '    ;;\n'
                '  runtime-fingerprint) echo "rust_fp" ;;\n'
                'esac\n',
                encoding="utf-8",
            )
            fake_kt.chmod(0o755)
            (tmp / "dump.3ds").write_bytes(b"fake")

            base_env = {
                "PATH": os.environ.get("PATH", ""),
                "HOME": str(tmp),
                "STARBOARD_KIT_TOOLS": str(fake_kt),
            }
            out_rs = tmp / "out_rs"
            r_rs = subprocess.run(
                ["bash", str(fake_repo / "kit" / "inside.sh"), str(tmp / "dump.3ds"), str(out_rs)],
                env=base_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_rs.returncode, 55, f"{r_rs.stdout}{r_rs.stderr}")
            self.assertEqual((out_rs / ".work" / ".seen_fp").read_text(encoding="utf-8").strip(), "rust_fp")
            self.assertEqual((out_rs / ".work" / "game" / "code.bin").read_bytes(), b"rs_code")
            calls = kt_log.read_text(encoding="utf-8")
            self.assertIn("extract-dump --supported", calls)
            self.assertIn("runtime-fingerprint", calls)

            # KIT_RUST_TOOLS=0 cleanly falls back to Python.
            out_py = tmp / "out_py"
            r_py = subprocess.run(
                ["bash", str(fake_repo / "kit" / "inside.sh"), str(tmp / "dump.3ds"), str(out_py)],
                env={**base_env, "KIT_RUST_TOOLS": "0"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_py.returncode, 55, f"{r_py.stdout}{r_py.stderr}")
            self.assertEqual((out_py / ".work" / ".seen_fp").read_text(encoding="utf-8").strip(), "py_fp")
            self.assertEqual((out_py / ".work" / "game" / "code.bin").read_bytes(), b"py_code")

        self.assertIn('"kit_tools_bin": kit_tools_rel', (KIT_DIR / "build-prebuilt-runtime.sh").read_text(encoding="utf-8"))
        for cmake_rel in ("CMake/sm3dl/prebuilt_switch.cmake", "CMake/sm3dl/game.cmake"):
            text = (REPO_DIR / cmake_rel).read_text(encoding="utf-8")
            self.assertIn("SM3DL_KIT_RUST_TOOLS", text, cmake_rel)
            self.assertIn("SM3DL_KIT_TOOLS_BIN", text, cmake_rel)
        nr_text = (REPO_DIR / "CMake/sm3dl/native_runtime.cmake").read_text(encoding="utf-8")
        self.assertIn("SM3DL_WHOLE_AOT_RUST_CPP", nr_text)


def _fnv1a64(text: str) -> int:
    """Compute the 64-bit FNV-1a digest matching starboard_kit_tools."""
    h = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * 0x0100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


# Opaque 64-bit FNV-1a hashes of restricted non-public or unrelated third-party
# title identifiers so public CI catches accidental leaks without embedding
# plaintext identifiers in source.
_FORBIDDEN_TOKEN_HASHES = frozenset({
    0x06B3F3409FA3CA0E, 0x07154E48176B5FFF, 0x07FB1A19175C197A, 0x0DF08C4A091E6913,
    0x0DF596118C006EAE, 0x138B77E41F2C2D78, 0x1A0C9F1921CE32D5, 0x1CA192E424705AE3,
    0x1F098CFBED5233DC, 0x235749B2B3B757FD, 0x258F998D86D2D610, 0x25C8940C26AE5FA1,
    0x2E6168E42E9CF3B9, 0x3584DA067AA389EB, 0x3683B85F59200F5A, 0x3731412934CB8AEC,
    0x3BEA02BD2D97BEFC, 0x41361849CA145CF1, 0x42BEC3982CD9F610, 0x4626DB9AF0EB3DF8,
    0x4870CCA4D1304B67, 0x49F7CC5F087D65AD, 0x4A4CB349CF5963DC, 0x4D180049287CF2A9,
    0x4FE0C268B1AB9CB2, 0x5362EE49D49DC7A7, 0x5C448F9CA6F3E942, 0x6BDD3FCBCD86C031,
    0x6E512453829A06AC, 0x70BD346CEF3C36F9, 0x729CE5E456B19270, 0x77477549EF92BA0E,
    0x7BB320E45BF5F63B, 0x8167359C2C4917D9, 0x8167489C2C493822, 0x81674B9C2C493D3B,
    0x84905E83AAD1EE23, 0x8ABA5ABEAB4AC05E, 0x8B85F96A3D793A7E, 0x8DE0DC8674FDA417, 0x8E1EBD967E729539,
    0x8ED3BE7E89D57A30, 0x910D09414D236F6E, 0x9734F89683B6F904, 0x98DF54163A3E9D4A,
    0x9E981396878991EF, 0xA1F5EF163F83A435, 0xA5D015674266205A, 0xB043190F371FB6D0,
    0xB33D28D32651AD49, 0xB959540F3C641A9B, 0xC3A1ECFB7C91BFEA, 0xC49665314A5F254B,
    0xC4F4F399381753DE, 0xC7082DFCD304E686, 0xCCB881CB06CE59C4, 0xCDB69F1A8350AC7E,
    0xCDFA0C6CAE834426, 0xCF0FA60324DC708A, 0xD0AA017B690DB9A8, 0xD22FE8A2A31D33E4,
    0xD233E8A2A3211CBB, 0xD41B9CCB0AA0F2AF, 0xE647F2CB152983E5, 0xE731D55CDDA9F4B2,
    0xEC02FC611815F6C7, 0xEDBED60F5A30415D, 0xFAA9DEA300523F3C, 0xFC70BCD1194DDB48,
    0xFDD7B4A2BBF04EB0,
})

_FORBIDDEN_BIGRAM_HASHES = frozenset({
    0x0821E3CC7F8C7C81, 0x150659CF4E6D3606, 0x1D7423BD3F26A763, 0x1E2C819A0509F5F3,
    0x290CD75A66F0C755, 0x3E1FCBFB380A74E0, 0x43775AC27F419C70, 0x4A7B47255A2EC6E9,
    0x52F5EDBC20E6674C, 0x56F88C61D67587EC, 0x576A43DA5C71B034, 0x5D97FDB6353AE09B,
    0x5E9F3DA123ADC297, 0x63A82882FC15B60C, 0x63F923080E00CD0F, 0x64B9C04A365A1ACF,
    0x74BDBA6B64DC53C1, 0x75096314F6C04C71, 0x79D5763A87994C81, 0x7C4608BFB78CCE1B,
    0x9B29CDD55CE8A438, 0xA9E1497F0AC3D024, 0xABB41BDABAEFF48A, 0xAE7346647C55FDF6,
    0xB55F91DC16C26957, 0xB962309900D0870A, 0xC6A5299B01D9C955, 0xC6B8002BEE67BC72,
    0xC7ECC63746E2B7C4, 0xC99BCDCAE7C2BE68, 0xCD7BED7F1F33BBF0, 0xDBB89A0C683FEC42,
    0xDC7B32D1E8048805, 0xDCFDB10401A17F64, 0xDF913601D3BAE73B, 0xE723617F2DA37D0B,
    0xE8E6A4A818265948, 0xEB0EA94C42DC07AB, 0xEB9AE7558529708D, 0xED2292C99312E19B,
    0xF35801EB519DB9F6, 0xF9101FADD5B34D98,
})

_PRIVACY_SCAN_EXTENSIONS = frozenset({
    ".h", ".hpp", ".c", ".cpp", ".cc", ".inc", ".glsl",
    ".py", ".sh", ".ps1", ".cmake", ".txt", ".md", ".json", ".yml", ".yaml",
})

_ASCII_ALNUM_RUN_RE = re.compile(r"[A-Za-z0-9]+")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")
_HEX_UNDERSCORE_RUN_RE = re.compile(r"[0-9A-Fa-f_]+")


def _tokenise_ascii_words(text: str) -> list[str]:
    words: list[str] = []
    for chunk in _ASCII_ALNUM_RUN_RE.findall(text):
        for part in _CAMEL_BOUNDARY_RE.split(chunk):
            words.append(part.lower())
    return words


def _scan_text_for_forbidden_hashes(
    text: str,
    token_hashes: frozenset[int] = _FORBIDDEN_TOKEN_HASHES,
    bigram_hashes: frozenset[int] = _FORBIDDEN_BIGRAM_HASHES,
) -> list[str]:
    reasons: list[str] = []
    words = _tokenise_ascii_words(text)
    for word in words:
        if _fnv1a64(word) in token_hashes:
            reasons.append("matched restricted identifier token")
            continue
        if word.startswith("0x"):
            hex_part = word[2:]
            trimmed_int = hex_part.rstrip("ul")
            if (hex_part and _fnv1a64(hex_part) in token_hashes) or (
                trimmed_int and _fnv1a64(trimmed_int) in token_hashes
            ):
                reasons.append("matched restricted identifier token")
    for first, second in zip(words, words[1:]):
        if _fnv1a64(f"{first} {second}") in bigram_hashes:
            reasons.append("matched restricted identifier phrase")
    for run in _HEX_UNDERSCORE_RUN_RE.findall(text):
        compact = run.replace("_", "").lower()
        if len(compact) == 16 and _fnv1a64(compact) in token_hashes:
            reasons.append("matched restricted 64-bit title ID")
    return reasons


class PrivacyGuardTests(unittest.TestCase):
    def test_fnv1a64_matches_reference_vectors(self):
        self.assertEqual(_fnv1a64(""), 0xCBF29CE484222325)
        self.assertEqual(_fnv1a64("foobar"), 0x85944171F73967E8)

    def test_privacy_guard_detects_synthetic_patterns(self):
        synthetic_tokens = frozenset({
            _fnv1a64("canaryalpha"),
            _fnv1a64("delta"),
            _fnv1a64("0000123456789abc"),
            _fnv1a64("00998877"),
        })
        synthetic_bigrams = frozenset({
            _fnv1a64("echo foxtrot"),
        })
        self.assertEqual(
            _scan_text_for_forbidden_hashes(
                "clean baseline comment", synthetic_tokens, synthetic_bigrams
            ),
            [],
        )
        self.assertIn(
            "matched restricted identifier token",
            _scan_text_for_forbidden_hashes(
                "// camelDeltaCase 0x00998877U", synthetic_tokens, synthetic_bigrams
            ),
        )
        self.assertIn(
            "matched restricted identifier phrase",
            _scan_text_for_forbidden_hashes(
                "prefix echo_foxtrot suffix", synthetic_tokens, synthetic_bigrams
            ),
        )
        self.assertIn(
            "matched restricted 64-bit title ID",
            _scan_text_for_forbidden_hashes(
                "const uint64_t id = 0x0000_1234_5678_9ABCULL;",
                synthetic_tokens,
                synthetic_bigrams,
            ),
        )

    def test_repo_contains_no_private_or_third_party_title_references(self):
        git_result = subprocess.run(
            ["git", "-C", str(REPO_DIR), "ls-files", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            text=True,
            check=False,
        )
        if git_result.returncode == 0:
            candidate_rels = git_result.stdout.splitlines()
        else:
            candidate_rels = [
                p.relative_to(REPO_DIR).as_posix()
                for p in REPO_DIR.rglob("*")
                if p.is_file()
            ]

        violations: list[str] = []
        scanned = 0
        for rel in candidate_rels:
            rel_path = Path(rel)
            if not rel_path.parts:
                continue
            if rel_path.parts[0] == "LICENSES" or "third_party" in rel_path.parts:
                continue
            if (
                rel_path.suffix.lower() not in _PRIVACY_SCAN_EXTENSIONS
                and rel_path.name != "CMakeLists.txt"
            ):
                continue
            full_path = REPO_DIR / rel_path
            if not full_path.is_file():
                continue
            raw = full_path.read_bytes()
            if b"\x00" in raw:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            scanned += 1
            for reason in _scan_text_for_forbidden_hashes(rel) + _scan_text_for_forbidden_hashes(text):
                violations.append(f"{rel}: {reason}")

        self.assertGreater(scanned, 1000, "unexpectedly few files scanned by privacy guard")
        self.assertEqual(
            violations,
            [],
            "restricted third-party or non-public title references detected:\n"
            + "\n".join(violations[:25]),
        )


if __name__ == "__main__":
    unittest.main()
