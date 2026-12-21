#!/usr/bin/env python3
"""Unit tests for inspect_3ds_layouts.py and annotate_ui_draws.py."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotate_ui_draws as annot
import inspect_3ds_layouts as layouts


def _build_section(magic: bytes, body: bytes) -> bytes:
    total = 8 + len(body)
    return magic + struct.pack("<I", total) + body


def _build_synthetic_layout(magic: bytes, w: float, h: float, is_flyt: bool) -> bytes:
    lyt1 = _build_section(b"lyt1", struct.pack("<4sff", b"\x00\x00\x00\x00", w, h))
    # txl1 with 1 texture name
    tex_name = b"hud_icon.bclim\x00\x00"
    txl1_body = struct.pack("<HHI", 1, 0, 4) + tex_name
    txl1 = _build_section(b"txl1", txl1_body)

    name_len = 24 if is_flyt else 16
    # Root pan1 centered at (0, 0), size (w, h), origin center
    root_origin = 0x00 if is_flyt else 4
    root_name = b"RootPane".ljust(name_len, b"\x00")
    root_body = struct.pack("<BBBB", 1, root_origin, 255, 0) + root_name + (b"\x00" * 8)
    root_body += struct.pack("<10f", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, w, h)
    pan1 = _build_section(b"pan1", root_body)
    pas1 = _build_section(b"pas1", b"")

    # Child pic1 at (+40, +20) from center -> screen (w/2 + 40, h/2 - 20), size 60x30, origin center
    child_origin = 0x00 if is_flyt else 4
    child_name = b"HudIcon".ljust(name_len, b"\x00")
    child_body = struct.pack("<BBBB", 1, child_origin, 255, 0) + child_name + (b"\x00" * 8)
    child_body += struct.pack("<10f", 40.0, 20.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 60.0, 30.0)
    pic1 = _build_section(b"pic1", child_body)
    pae1 = _build_section(b"pae1", b"")

    sections = lyt1 + txl1 + pan1 + pas1 + pic1 + pae1
    hdr_size = 20
    total_size = hdr_size + len(sections)
    header = magic + b"\xff\xfe" + struct.pack("<HIIHH", hdr_size, 0x02020000, total_size, 6, 0)
    return header + sections


def _build_synthetic_sarc(entries: list[tuple[str, bytes]]) -> bytes:
    # Little-endian SARC with SFAT + SFNT + data block.
    sfnt_names = bytearray()
    name_offsets = []
    for name, _ in entries:
        name_offsets.append(len(sfnt_names))
        sfnt_names.extend(name.encode("ascii") + b"\x00")
        while len(sfnt_names) % 4 != 0:
            sfnt_names.append(0)

    data_blob = bytearray()
    data_spans = []
    for _, payload in entries:
        while len(data_blob) % 4 != 0:
            data_blob.append(0)
        start = len(data_blob)
        data_blob.extend(payload)
        data_spans.append((start, len(data_blob)))

    sfat_hdr = b"SFAT" + struct.pack("<HHI", 12, len(entries), 0x00000065)
    sfat_nodes = bytearray()
    for i, (start, end) in enumerate(data_spans):
        flags = 0x01000000 | (name_offsets[i] // 4)
        sfat_nodes.extend(struct.pack("<IIII", i + 1, flags, start, end))
    sfnt = b"SFNT" + struct.pack("<HH", 8, 0) + bytes(sfnt_names)
    data_offset = 20 + len(sfat_hdr) + len(sfat_nodes) + len(sfnt)
    while data_offset % 4 != 0:
        sfnt += b"\x00"
        data_offset += 1
    file_size = data_offset + len(data_blob)
    sarc_hdr = b"SARC" + struct.pack("<HHIII", 20, 0xFEFF, file_size, data_offset, 0x0100)
    return sarc_hdr + sfat_hdr + bytes(sfat_nodes) + sfnt + bytes(data_blob)


def _compress_yaz0_literals(raw: bytes) -> bytes:
    # Valid Yaz0 stream using literal-copy chunks (all flag bits = 1).
    out = bytearray(b"Yaz0" + struct.pack(">I", len(raw)) + b"\x00" * 8)
    pos = 0
    while pos < len(raw):
        chunk = raw[pos : pos + 8]
        out.append(0xFF)
        out.extend(chunk)
        pos += len(chunk)
    return bytes(out)


class DevLayoutToolsTests(unittest.TestCase):
    def test_parse_bclyt_and_bflyt_bounds(self) -> None:
        clyt = _build_synthetic_layout(b"CLYT", 400.0, 240.0, is_flyt=False)
        rep = layouts.parse_layout(clyt, "top.bclyt")
        self.assertIsNotNone(rep)
        assert rep is not None
        self.assertEqual(rep.screen, "top")
        self.assertEqual(rep.textures, ["hud_icon.bclim"])
        self.assertEqual(len(rep.panes), 2)
        child = rep.panes[1]
        self.assertEqual(child.name, "HudIcon")
        self.assertEqual(child.parent, "RootPane")
        # Center (200+40=240, 120-20=100), size 60x30 -> [210, 85, 270, 115]
        self.assertAlmostEqual(child.left, 210.0)
        self.assertAlmostEqual(child.top, 85.0)
        self.assertAlmostEqual(child.right, 270.0)
        self.assertAlmostEqual(child.bottom, 115.0)

        flyt = _build_synthetic_layout(b"FLYT", 320.0, 240.0, is_flyt=True)
        rep2 = layouts.parse_layout(flyt, "bot.bflyt")
        self.assertIsNotNone(rep2)
        assert rep2 is not None
        self.assertEqual(rep2.screen, "bottom")
        child2 = rep2.panes[1]
        # Center (160+40=200, 120-20=100), size 60x30 -> [170, 85, 230, 115]
        self.assertAlmostEqual(child2.left, 170.0)
        self.assertAlmostEqual(child2.top, 85.0)
        self.assertAlmostEqual(child2.right, 230.0)
        self.assertAlmostEqual(child2.bottom, 115.0)

    def test_yaz0_and_sarc_roundtrip(self) -> None:
        flyt = _build_synthetic_layout(b"FLYT", 320.0, 240.0, is_flyt=True)
        sarc = _build_synthetic_sarc([("blyt/sample.bflyt", flyt)])
        yaz0 = _compress_yaz0_literals(sarc)
        dec = layouts.decompress_yaz0(yaz0)
        self.assertEqual(dec, sarc)
        entries = layouts.unpack_sarc(dec)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0][0], "blyt/sample.bflyt")
        self.assertEqual(entries[0][1], flyt)

    def test_annotate_ui_draws_png_and_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_png = os.path.join(tmp, "in.png")
            out_png = os.path.join(tmp, "out.png")
            draws_path = os.path.join(tmp, "ui_draws.jsonl")

            w, h = 160, 90
            rgb = bytearray(w * h * 3)
            annot.encode_png_rgb(in_png, w, h, rgb)
            rw, rh, decoded = annot.decode_png_rgb(in_png)
            self.assertEqual((rw, rh), (w, h))
            self.assertEqual(len(decoded), w * h * 3)

            recs = [
                {
                    "frame": 120,
                    "pass": "upper",
                    "action": "relocate",
                    "rule": 0,
                    "src": [10.0, 10.0, 90.0, 50.0],
                    "dst": [20.0, 15.0, 100.0, 55.0],
                    "wide_side": -1.0,
                    "wide_stretch": False,
                    "tex0_w": 64,
                    "tex0_h": 32,
                    "vtx": 4,
                    "is_3d": False,
                },
                {
                    "frame": 120,
                    "pass": "lower",
                    "action": "lift",
                    "rule": 1,
                    "src": [0.0, 180.0, 80.0, 240.0],
                    "tex0_w": 128,
                    "tex0_h": 64,
                    "vtx": 4,
                    "is_3d": False,
                },
            ]
            with open(draws_path, "w", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")

            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "annotate_ui_draws.py")
            res = subprocess.run(
                [sys.executable, script, "--draws", draws_path, "--png", in_png, "--out-png", out_png],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("# UI Draws Frame 120", res.stdout)
            self.assertIn("relocate", res.stdout)
            self.assertIn("lift", res.stdout)
            self.assertTrue(os.path.isfile(out_png))
            ow, oh, out_rgb = annot.decode_png_rgb(out_png)
            self.assertEqual((ow, oh), (w, h))
            # Annotated output must have non-black pixels from the bounding boxes/labels.
            self.assertTrue(any(b != 0 for b in out_rgb))


if __name__ == "__main__":
    unittest.main()
