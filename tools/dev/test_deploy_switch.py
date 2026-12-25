#!/usr/bin/env python3
"""Unit tests for tools/dev/deploy_switch.py (mock FTP, no live Switch network)."""

from __future__ import annotations

import io
import pathlib
import struct
import sys
import tempfile
import unittest

from PIL import Image

TOOLS_DEV = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DEV) not in sys.path:
    sys.path.insert(0, str(TOOLS_DEV))

import deploy_switch as ds  # noqa: E402


def _make_synthetic_nro(
    *,
    version: str = "0.5.0-dev.a1b2c",
    valid_icon: bool = True,
    extra_body: bytes = b"",
) -> bytes:
    body = bytearray(0x400)
    body[0x10:0x14] = b"NRO0"
    nro_size = len(body) + len(extra_body)
    pad = (-nro_size) & 0xF
    nro_size += pad
    struct.pack_into("<I", body, 0x18, nro_size)
    nro0 = bytes(body) + extra_body + (b"\x00" * pad)

    if valid_icon:
        icon_img = Image.new("RGB", (256, 256), (30, 120, 210))
        buf = io.BytesIO()
        icon_img.save(buf, format="JPEG", progressive=False, quality=85)
        icon_bytes = buf.getvalue()
    else:
        icon_bytes = b"BAD_ICON"

    nacp = bytearray(0x4000)
    vb = version.encode("ascii")[:15]
    nacp[0x3060 : 0x3060 + len(vb)] = vb
    icon_off = 0x38
    nacp_off = icon_off + len(icon_bytes)
    aset = struct.pack("<4sIQQQQQQ", b"ASET", 0, icon_off, len(icon_bytes), nacp_off, len(nacp), 0, 0)
    return nro0 + aset + icon_bytes + bytes(nacp)


class _FakeFtp:
    def __init__(self, *, corrupt_remote_size: bool = False) -> None:
        self.connected = False
        self.corrupt_remote_size = corrupt_remote_size
        self.created_dirs: list[str] = []
        self.stored: dict[str, bytes] = {}
        self.commands: list[str] = []

    def connect(self, host: str, port: int, timeout: float = 15.0) -> None:
        self.connected = True
        self.commands.append(f"CONNECT {host}:{port}")

    def login(self) -> None:
        self.commands.append("LOGIN")

    def set_pasv(self, val: bool) -> None:
        self.commands.append(f"PASV {val}")

    def mkd(self, path: str) -> None:
        self.created_dirs.append(path)
        self.commands.append(f"MKD {path}")

    def storbinary(self, cmd: str, fh, blocksize: int = 65536) -> None:
        self.commands.append(cmd)
        assert cmd.startswith("STOR ")
        remote = cmd[5:]
        self.stored[remote] = fh.read()

    def size(self, remote: str) -> int:
        self.commands.append(f"SIZE {remote}")
        raw_len = len(self.stored[remote])
        return raw_len - 1 if self.corrupt_remote_size else raw_len

    def delete(self, *args, **kwargs):
        raise AssertionError("deploy_switch must never delete remote files")

    def rmd(self, *args, **kwargs):
        raise AssertionError("deploy_switch must never remove directories")

    def quit(self) -> None:
        self.commands.append("QUIT")


class DeploySwitchTests(unittest.TestCase):
    def test_whitelist_and_remote_path_enforcement(self) -> None:
        allowed = frozenset({"sm3dl", "port_a", "port_b"})
        self.assertEqual(ds.validate_slug_and_remote_path("sm3dl", allowed), "/switch/sm3dl/sm3dl.nro")
        self.assertEqual(ds.validate_slug_and_remote_path("port_a", allowed), "/switch/port_a/port_a.nro")

        for bad in ("unknown_slug", "../savedata", "savedata", "config", "sm3dl/extra", "", ".."):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                ds.validate_slug_and_remote_path(bad, allowed)

        with self.assertRaises(ValueError):
            ds.validate_slug_and_remote_path("sm3dl", frozenset())

    def test_hygiene_refusal_blocks_before_ftp_connect(self) -> None:
        allowed = frozenset({"port_a", "port_b"})
        fake_ftp = _FakeFtp()
        with tempfile.TemporaryDirectory() as td:
            staging = pathlib.Path(td)
            # Release version (no -dev.<sha>) must be refused unless --allow-release-version.
            (staging / "port_a.nro").write_bytes(_make_synthetic_nro(version="0.5.0"))
            # Host leak + FEAT_GCS + bad icon must be refused.
            gcs = struct.pack("<III", 4, 16, 5) + b"GNU\x00" + struct.pack("<IIII", 0xC0000000, 4, 0x4, 0)
            leak = b"/" + b"Users" + b"/synthetic_builder/work"
            (staging / "port_b.nro").write_bytes(
                _make_synthetic_nro(version="0.5.0-dev.12345", valid_icon=False, extra_body=gcs + leak)
            )

            report = ds.deploy_verified_nros(
                ["port_a", "port_b"],
                staging_dir=staging,
                allowed_slugs=allowed,
                ftp_factory=lambda: fake_ftp,
            )
            self.assertFalse(report["passed"])
            self.assertFalse(report["ftp_connected"])
            self.assertFalse(fake_ftp.connected)
            self.assertEqual(fake_ftp.stored, {})

            # Release version passes dry-run when allow_release_version=True.
            r_rel = ds.deploy_verified_nros(
                ["port_a"],
                staging_dir=staging,
                allowed_slugs=allowed,
                allow_release_version=True,
                dry_run=True,
                ftp_factory=lambda: fake_ftp,
            )
            self.assertTrue(r_rel["passed"], r_rel)
            self.assertFalse(fake_ftp.connected)
            self.assertEqual(r_rel["items"][0]["status"], "DRY-RUN")

    def test_verified_upload_and_size_mismatch_detection(self) -> None:
        allowed = frozenset({"port_a"})
        with tempfile.TemporaryDirectory() as td:
            staging = pathlib.Path(td)
            nro_bytes = _make_synthetic_nro(version="0.5.2-dev.abcde")
            (staging / "port_a.nro").write_bytes(nro_bytes)

            ftp_ok = _FakeFtp()
            res = ds.deploy_verified_nros(
                ["port_a"],
                staging_dir=staging,
                allowed_slugs=allowed,
                host="192.0.2.10",
                port=5000,
                ftp_factory=lambda: ftp_ok,
            )
            self.assertTrue(res["passed"], res)
            self.assertTrue(res["ftp_connected"])
            self.assertEqual(list(ftp_ok.stored.keys()), ["/switch/port_a/port_a.nro"])
            self.assertEqual(ftp_ok.created_dirs, ["/switch", "/switch/port_a"])
            self.assertEqual(ftp_ok.stored["/switch/port_a/port_a.nro"], nro_bytes)
            table = ds.format_deploy_table(res)
            self.assertIn("0.5.2-dev.abcde", table)
            self.assertIn("/switch/port_a/port_a.nro", table)
            self.assertIn("VERIFIED", table)

            # Remote byte-size mismatch must fail cleanly.
            ftp_bad = _FakeFtp(corrupt_remote_size=True)
            res_bad = ds.deploy_verified_nros(
                ["port_a"],
                staging_dir=staging,
                allowed_slugs=allowed,
                ftp_factory=lambda: ftp_bad,
            )
            self.assertFalse(res_bad["passed"])
            self.assertEqual(res_bad["items"][0]["status"], "SIZE-MISMATCH")


if __name__ == "__main__":
    unittest.main()
