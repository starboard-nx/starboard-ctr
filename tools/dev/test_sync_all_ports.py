#!/usr/bin/env python3
"""Unit tests for tools/dev/sync_all_ports.py (synthetic git repos, zero live builds)."""

from __future__ import annotations

import io
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

TOOLS_DEV = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DEV) not in sys.path:
    sys.path.insert(0, str(TOOLS_DEV))

import sync_all_ports as sap  # noqa: E402


def _git(repo: pathlib.Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(path: pathlib.Path, filename: str = "README.md", content: str = "init\n") -> str:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "test@example.invalid")
    _git(path, "config", "user.name", "Test")
    (path / filename).write_text(content, encoding="utf-8")
    _git(path, "add", filename)
    _git(path, "commit", "-q", "-m", "initial")
    return _git(path, "rev-parse", "HEAD")


def _make_valid_nro(version: str = "0.5.0-dev.a1b2c") -> bytes:
    body = bytearray(0x400)
    body[0x10:0x14] = b"NRO0"
    struct.pack_into("<I", body, 0x18, len(body))
    icon_img = Image.new("RGB", (256, 256), (30, 140, 220))
    buf = io.BytesIO()
    icon_img.save(buf, format="JPEG", progressive=False, quality=85)
    icon_bytes = buf.getvalue()
    nacp = bytearray(0x4000)
    ver_b = version.encode("ascii")[:15]
    nacp[0x3060 : 0x3060 + len(ver_b)] = ver_b
    icon_off = 0x38
    nacp_off = icon_off + len(icon_bytes)
    aset = struct.pack("<4sIQQQQQQ", b"ASET", 0, icon_off, len(icon_bytes), nacp_off, len(nacp), 0, 0)
    return bytes(body) + aset + icon_bytes + bytes(nacp)


class SyncAllPortsTests(unittest.TestCase):
    def test_pin_parsing_and_precedence(self) -> None:
        pins = sap.parse_pins(["port_a=aa482d37", "port_b=deadbeef"])
        self.assertEqual(pins, {"port_a": "aa482d37", "port_b": "deadbeef"})
        self.assertEqual(sap.resolve_target_ctr_commit("port_a", "11223344", pins), ("aa482d37", True))
        self.assertEqual(sap.resolve_target_ctr_commit("port_c", "11223344", pins), ("11223344", False))
        with self.assertRaises(ValueError):
            sap.parse_pins(["missing_equals"])
        with self.assertRaises(ValueError):
            sap.parse_pins(["port_a="])

    def test_dirty_tree_refusal_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            work = root / "work"
            stage = root / "staging"
            ctr_repo = root / "starboard-ctr"
            sha1 = _init_git_repo(ctr_repo, "engine.txt", "v1\n")
            (ctr_repo / "engine.txt").write_text("v2\n", encoding="utf-8")
            _git(ctr_repo, "add", "engine.txt")
            _git(ctr_repo, "commit", "-q", "-m", "v2")
            sha2 = _git(ctr_repo, "rev-parse", "HEAD")

            # Clean port repo (port_a) with real git submodule deps/starboard-ctr and valid NRO.
            port_a = root / "port_a-switch"
            _init_git_repo(port_a, "CMakeLists.txt", "project(port_a)\n")
            (port_a / "kit").mkdir()
            (port_a / "kit" / "starboard-game.json").write_text('{"slug":"port_a"}\n', encoding="utf-8")
            _git(port_a, "add", "kit/starboard-game.json")
            _git(port_a, "commit", "-q", "-m", "add kit")
            _git(port_a, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(ctr_repo), "deps/starboard-ctr")
            _git(port_a / "deps" / "starboard-ctr", "checkout", "-q", "--detach", sha1)
            _git(port_a, "add", ".gitmodules", "deps/starboard-ctr")
            _git(port_a, "commit", "-q", "-m", "add starboard-ctr submodule")

            nro_a = sap.resolve_console_nro(work, "port_a")
            nro_a.parent.mkdir(parents=True, exist_ok=True)
            nro_a.write_bytes(_make_valid_nro("0.5.1-dev.abcde"))

            # Dirty port repo (port_b).
            port_b = root / "port_b-switch"
            _init_git_repo(port_b, "CMakeLists.txt", "project(port_b)\n")
            (port_b / "kit").mkdir()
            (port_b / "kit" / "starboard-game.json").write_text('{"slug":"port_b"}\n', encoding="utf-8")
            _git(port_b, "add", "kit/starboard-game.json")
            _git(port_b, "commit", "-q", "-m", "add kit")
            (port_b / "CMakeLists.txt").write_text("# dirty uncommitted edit\n", encoding="utf-8")

            self.assertEqual(sap.discover_ports(root), ["port_a", "port_b"])

            # Dry-run on clean port_a pinned to sha1 must succeed without touching files or staging.
            r_dry = sap.sync_one_port(
                "port_a",
                root=root,
                work_dir=work,
                ctr_repo=ctr_repo,
                target_ctr_sha=sha1,
                is_pinned=True,
                stage_dir=stage,
                dry_run=True,
            )
            self.assertTrue(r_dry["ok"], r_dry)
            self.assertEqual(r_dry["tests"], "DRY-RUN")
            self.assertEqual(r_dry["hygiene"], "DRY-PASS")
            self.assertEqual(r_dry["nacp_version"], "0.5.1-dev.abcde")
            self.assertIn("(pin)", r_dry["ctr"])
            self.assertFalse((stage / "port_a.nro").exists())

            # Dirty port_b must be refused even in dry-run AND live mode.
            r_dirty = sap.sync_one_port(
                "port_b",
                root=root,
                work_dir=work,
                ctr_repo=ctr_repo,
                target_ctr_sha=sha2,
                is_pinned=False,
                stage_dir=stage,
                dry_run=False,
            )
            self.assertFalse(r_dirty["ok"])
            self.assertEqual(r_dirty["tests"], "REFUSED")
            self.assertIn("dirty working tree", r_dirty["error"])

            # Live sync on port_a to sha2 (with fake starboard-dev.sh test runner and skip_build=True)
            # bumps deps/starboard-ctr, commits, verifies NRO hygiene, and stages port_a.nro.
            invoked: list[list[str]] = []

            def fake_runner(cmd: list[str], **kwargs):
                invoked.append(cmd)
                if cmd and cmd[0].endswith("starboard-dev.sh"):
                    return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
                return sap._run_cmd(cmd, **kwargs)

            r_live = sap.sync_one_port(
                "port_a",
                root=root,
                work_dir=work,
                ctr_repo=ctr_repo,
                target_ctr_sha=sha2,
                is_pinned=False,
                stage_dir=stage,
                dry_run=False,
                skip_build=True,
                push=False,
                runner=fake_runner,
            )
            self.assertTrue(r_live["ok"], r_live)
            self.assertEqual(r_live["tests"], "PASS")
            self.assertEqual(r_live["hygiene"], "PASS")
            self.assertEqual(r_live["ctr"], sha2[:8])
            self.assertFalse(r_live["pushed"])
            self.assertTrue((stage / "port_a.nro").is_file())
            self.assertEqual(_git(port_a / "deps" / "starboard-ctr", "rev-parse", "HEAD"), sha2)
            self.assertFalse(any("push" in c for c in invoked))

    def test_markdown_table_formatting(self) -> None:
        rows = [
            {
                "port": "sm3dl",
                "commit": "1234abcd",
                "ctr": "a124fe12",
                "nacp_version": "0.4.3-dev.1234a",
                "tests": "PASS",
                "hygiene": "PASS",
                "size_bytes": 25459905,
                "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            },
            {
                "port": "port_a",
                "commit": "deadbeef",
                "ctr": "aa482d37 (pin)",
                "nacp_version": "-",
                "tests": "REFUSED",
                "hygiene": "REFUSED",
                "size_bytes": None,
                "sha256": "-",
            },
        ]
        table = sap.format_markdown_table(rows)
        lines = table.splitlines()
        self.assertEqual(
            lines[0],
            "| Port | Commit | CTR | NACP Version | Tests | Hygiene | Size | SHA-256 |",
        )
        self.assertIn("| sm3dl | 1234abcd | a124fe12 | 0.4.3-dev.1234a | PASS | PASS | 25,459,905 B | 0123456789ab |", lines[2])
        self.assertIn("| port_a | deadbeef | aa482d37 (pin) | - | REFUSED | REFUSED | - | - |", lines[3])

    def test_resolve_default_work_dir_matches_starboard_dev(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td)
            root = base / "starboard-nx"
            root.mkdir()
            parent_work = base / "sm3dl-switch" / "work"
            sibling_work = root / "sm3dl-switch" / "work"

            # Neither exists: defaults to $ROOT/../sm3dl-switch/work.
            self.assertEqual(sap.resolve_default_work_dir(root), parent_work)

            # Only sibling exists: falls back cleanly to $ROOT/sm3dl-switch/work.
            sibling_work.mkdir(parents=True)
            self.assertEqual(sap.resolve_default_work_dir(root), sibling_work)

            # Parent work exists (matching starboard-dev.sh): preferred over sibling.
            parent_work.mkdir(parents=True)
            self.assertEqual(sap.resolve_default_work_dir(root), parent_work)


if __name__ == "__main__":
    unittest.main()
