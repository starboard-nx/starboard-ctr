#!/usr/bin/env python3
"""Unit tests for tools/dev/check_frame_glitches.py."""

from __future__ import annotations

import io
import math
import pathlib
import struct
import sys
import tempfile
import time
import unittest

from PIL import Image, ImageDraw

TOOLS_DEV = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DEV) not in sys.path:
    sys.path.insert(0, str(TOOLS_DEV))

import check_frame_glitches as cfg  # noqa: E402


def _make_textured_scene(width: int, height: int, pan_x: int = 0) -> Image.Image:
    """Create a rich synthetic scene with sky, terrain bands, and landmarks."""
    img = Image.new("RGB", (width, height), (36, 62, 110))
    draw = ImageDraw.Draw(img)
    # Sky gradient bands and ground plane.
    draw.rectangle([0, height // 2, width, height], fill=(58, 92, 52))
    # Repeating vertical pillars/rocks that scroll cleanly with pan_x.
    step = 96
    for k in range(-2, width // step + 4):
        x0 = k * step - (pan_x % step)
        draw.rectangle([x0, height // 2 - 48, x0 + 36, height // 2 + 48], fill=(120, 112, 98))
        draw.rectangle([x0 + 48, height // 4, x0 + 72, height // 4 + 28], fill=(185, 200, 220))
    return img


def _draw_hud_and_prop(
    img: Image.Image,
    *,
    show_prop: bool = True,
    show_hud: bool = True,
    pulse_alpha: float = 1.0,
    hollow_modal: bool = False,
) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    # 64x64 localized world prop / HUD icon.
    if show_prop:
        draw.rectangle([320, 180, 384, 244], fill=(235, 210, 65))
    # Smoothly pulsing bottom-center prompt ("Press A" style fade).
    if show_hud:
        v = int(58 + (235 - 58) * max(0.0, min(1.0, pulse_alpha)))
        draw.rectangle([540, 620, 740, 660], fill=(v, v, max(52, v - 10)))
    # Optional hollow modal outline glitch (bright rectangle outline).
    if hollow_modal:
        draw.rectangle([420, 220, 860, 500], outline=(250, 250, 250), width=8)
    return out


def _make_synthetic_nro(
    *,
    version: str = "0.4.3-dev.a1b2c",
    valid_icon: bool = True,
    extra_body: bytes = b"",
) -> bytes:
    body = bytearray(0x400)
    body[0x10:0x14] = b"NRO0"
    nro_size = len(body) + len(extra_body)
    # Align NRO size to 16 bytes.
    pad = (-nro_size) & 0xF
    nro_size += pad
    struct.pack_into("<I", body, 0x18, nro_size)
    nro0 = bytes(body) + extra_body + (b"\x00" * pad)

    if valid_icon:
        icon_img = Image.new("RGB", (256, 256), (40, 120, 210))
        buf = io.BytesIO()
        icon_img.save(buf, format="JPEG", progressive=False, quality=85)
        icon_bytes = buf.getvalue()
    else:
        icon_bytes = b"NOT_A_JPEG"

    nacp = bytearray(0x4000)
    ver_bytes = version.encode("utf-8")[:15]
    nacp[0x3060 : 0x3060 + len(ver_bytes)] = ver_bytes

    icon_off = 0x38
    nacp_off = icon_off + len(icon_bytes)
    aset = struct.pack(
        "<4sIQQQQQQ",
        b"ASET",
        0,
        icon_off,
        len(icon_bytes),
        nacp_off,
        len(nacp),
        0,
        0,
    )
    return nro0 + aset + icon_bytes + bytes(nacp)


class FrameGlitchDetectorTests(unittest.TestCase):
    def test_catches_1_frame_black_flash(self) -> None:
        frames = []
        for i in range(12):
            if i == 6:
                img = Image.new("RGB", (1280, 720), (0, 0, 0))
            else:
                img = _draw_hud_and_prop(_make_textured_scene(1280, 720, pan_x=i * 3))
            frames.append(cfg.make_luma_frame(i, f"f{i:03d}.png", img))
        res = cfg.detect_glitches_from_luma_frames(frames)
        self.assertGreater(res["glitch_count"], 0)
        self.assertEqual(len(res["black_flashes"]), 1)
        self.assertEqual(res["black_flashes"][0]["start_index"], 6)
        self.assertEqual(res["black_flashes"][0]["length"], 1)

    def test_catches_1_frame_localized_64x64_dropout(self) -> None:
        frames = []
        for i in range(12):
            # Also pan camera slightly so the detector must catch localized drop during motion!
            img = _draw_hud_and_prop(
                _make_textured_scene(1280, 720, pan_x=i * 2),
                show_prop=(i != 5),
            )
            frames.append(cfg.make_luma_frame(i, f"f{i:03d}.png", img))
        res = cfg.detect_glitches_from_luma_frames(frames)
        self.assertEqual(len(res["black_flashes"]), 0)
        self.assertGreaterEqual(len(res["tile_anomalies"]), 1)
        self.assertEqual(res["tile_anomalies"][0]["start_index"], 5)
        self.assertEqual(res["tile_anomalies"][0]["length"], 1)

    def test_catches_2_frame_localized_hollow_outline_and_hud_blink(self) -> None:
        frames = []
        for i in range(16):
            img = _draw_hud_and_prop(
                _make_textured_scene(1280, 720, pan_x=0),
                show_hud=not (i in (7, 8)),
                hollow_modal=(i in (7, 8)),
            )
            frames.append(cfg.make_luma_frame(i, f"f{i:03d}.png", img))
        res = cfg.detect_glitches_from_luma_frames(frames)
        self.assertGreater(res["glitch_count"], 0)
        matched = [
            ev
            for ev in res["tile_anomalies"] + res["full_frame_anomalies"]
            if ev["start_index"] == 7 and ev["end_index"] == 8 and ev["length"] == 2
        ]
        self.assertTrue(matched, f"expected 2-frame burst at 7..8, got {res['anomalies']}")

    def test_smooth_pan_and_pulsing_fade_have_zero_false_positives(self) -> None:
        frames = []
        for i in range(40):
            pulse = 0.5 + 0.5 * math.sin(i * 0.22)
            img = _draw_hud_and_prop(
                _make_textured_scene(1280, 720, pan_x=i * 6),
                show_prop=True,
                show_hud=True,
                pulse_alpha=pulse,
            )
            frames.append(cfg.make_luma_frame(i, f"f{i:03d}.png", img))
        res = cfg.detect_glitches_from_luma_frames(frames)
        self.assertEqual(res["glitch_count"], 0, f"unexpected false positives: {res['anomalies']}")

    def test_300_frames_speed_under_two_seconds(self) -> None:
        base = _draw_hud_and_prop(_make_textured_scene(320, 180, pan_x=0))
        sample = cfg.make_luma_frame(0, "f000.png", base)
        frames = [
            cfg.LumaFrame(index=i, label=f"f{i:03d}.png", image=sample.image, mean_luma=sample.mean_luma)
            for i in range(300)
        ]
        t0 = time.monotonic()
        res = cfg.detect_glitches_from_luma_frames(frames)
        dt = time.monotonic() - t0
        self.assertEqual(res["glitch_count"], 0)
        self.assertLess(dt, 2.0, f"300-frame scan took {dt:.2f}s (expected < 2.0s)")


class TelemetryAndNroGateTests(unittest.TestCase):
    def test_telemetry_gate_passes_clean_and_catches_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            logs = pathlib.Path(td) / "logs"
            logs.mkdir()
            (logs / "perf.txt").write_text(
                "session_start\n"
                "host_frames=150 fps=60.0 superseded_frames=1\n"
                "host_frames=300 fps=60.0 superseded_frames=0\n"
            )
            (logs / "hitches.txt").write_text("session_start\n")
            (logs / "deko3d.txt").write_text(
                "deko3d: ready\n"
                "programs (frame): compiled on the console 0 (0 ms in all, 0 blocking / 0.0 ms wait / max 0.0 ms, 0 waits cut short, 0 failed), read from the card 12, draws skipped while compiling 0\n"
                "resources (frame): draws prepared=100 rejected=0; textures created=10 evicted=0 live=12 MiB predecoded=10 etc2=0 replacements=5 (8 MiB) failures=0\n"
                "pica (frame): draws issued=100; failures=0\n"
            )
            clean = cfg.check_telemetry(logs)
            self.assertTrue(clean["passed"], clean)

            # Inject steady-state superseded_frames, thin_frame, eviction, console compile, UI fallback.
            (logs / "perf.txt").write_text(
                "session_start\n"
                "host_frames=150 fps=60.0 superseded_frames=0\n"
                "host_frames=300 fps=60.0 superseded_frames=3\n"
            )
            (logs / "hitches.txt").write_text("session_start\nthin_frame frame=305 draws=2\n")
            (logs / "deko3d.txt").write_text(
                "deko3d: ready\n"
                "texpack: 128x64 fmt=0 ui=1 hash=0011223344556677 state=missing repl=0x0\n"
                "programs (frame): compiled on the console 2 (120 ms in all, 0 blocking / 0.0 ms wait / max 0.0 ms, 0 waits cut short, 0 failed), read from the card 12, draws skipped while compiling 0\n"
                "resources (frame): draws prepared=100 rejected=0; textures created=10 evicted=1 live=12 MiB predecoded=10 etc2=0 replacements=5 (8 MiB) failures=2\n"
            )
            bad = cfg.check_telemetry(logs)
            self.assertFalse(bad["passed"])
            joined = "\n".join(bad["failures"])
            self.assertIn("superseded_frames=3", joined)
            self.assertIn("thin_frame count=1", joined)
            self.assertIn("evicted=1", joined)
            self.assertIn("compiled on the console=2", joined)
            self.assertIn("failures=2", joined)
            self.assertIn("native fallbacks=1", joined)

    def test_nro_hygiene_gate_checks_version_icon_leaks_and_gcs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            good_nro = root / "good.nro"
            good_nro.write_bytes(_make_synthetic_nro(version="0.4.3-dev.a1b2c"))
            res = cfg.check_nro_hygiene(good_nro)
            self.assertTrue(res["passed"], res)

            rel_nro = root / "release.nro"
            rel_nro.write_bytes(_make_synthetic_nro(version="0.4.3"))
            self.assertFalse(cfg.check_nro_hygiene(rel_nro)["passed"])
            self.assertTrue(cfg.check_nro_hygiene(rel_nro, allow_release_version=True)["passed"])

            # Plant synthetic FEAT_GCS note + synthetic host path string + invalid icon.
            gcs_note = struct.pack("<III", 4, 16, 5) + b"GNU\x00" + struct.pack("<IIII", 0xC0000000, 4, 0x4, 0)
            host_leak = b"/" + b"Users" + b"/synthetic_builder/repo"
            bad_nro = root / "bad.nro"
            bad_nro.write_bytes(_make_synthetic_nro(version="0.4.3-dev.12345", valid_icon=False, extra_body=gcs_note + host_leak))
            bad = cfg.check_nro_hygiene(bad_nro)
            self.assertFalse(bad["passed"])
            joined = "\n".join(bad["failures"])
            self.assertIn("invalid NRO icon", joined)
            self.assertIn("host path leak", joined)
            self.assertIn("FEAT_GCS=1", joined)


if __name__ == "__main__":
    unittest.main()
