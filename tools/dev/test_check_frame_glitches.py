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
        self.assertEqual(res["motion_freeze_count"], 0)
        self.assertLess(dt, 2.0, f"300-frame scan took {dt:.2f}s (expected < 2.0s)")

    def test_catches_1_frame_freeze_during_smooth_pan(self) -> None:
        # Smooth camera pan with frame 7 duplicating frame 6 (1-frame drop/freeze).
        pan_positions = [0, 10, 20, 30, 40, 50, 60, 60, 70, 80, 90, 100]
        frames = [
            cfg.make_luma_frame(
                i,
                f"f{i:03d}.png",
                _draw_hud_and_prop(_make_textured_scene(1280, 720, pan_x=px)),
            )
            for i, px in enumerate(pan_positions)
        ]
        res = cfg.detect_glitches_from_luma_frames(frames)
        self.assertEqual(res["motion_freeze_count"], 1, res["motion_freezes"])
        ev = res["motion_freezes"][0]
        self.assertEqual(ev["start_index"], 7)
        self.assertEqual(ev["end_index"], 7)
        self.assertEqual(ev["length"], 1)
        self.assertLessEqual(ev["mad_freeze_max"], cfg.DEFAULT_FREEZE_EPS)
        self.assertGreaterEqual(ev["mad_prev"], cfg.DEFAULT_MOTION_THRESH)
        self.assertGreaterEqual(ev["mad_next"], cfg.DEFAULT_MOTION_THRESH)

        # Verify run_gate fails when --check-motion-freezes is enabled and passes when disabled.
        with tempfile.TemporaryDirectory() as td:
            fdir = pathlib.Path(td)
            for i, px in enumerate(pan_positions):
                _draw_hud_and_prop(_make_textured_scene(320, 180, pan_x=px)).save(fdir / f"f{i:03d}.png")
            r_warn = cfg.run_gate(fdir, check_motion_freezes=False)
            self.assertTrue(r_warn["passed"], r_warn)
            self.assertEqual(r_warn["visual"]["motion_freeze_count"], 1)
            r_strict = cfg.run_gate(fdir, check_motion_freezes=True, max_motion_freezes=0)
            self.assertFalse(r_strict["passed"])
            self.assertIn("mid-motion freezes=1", "\n".join(r_strict["failures"]))
            self.assertIn("motion_freezes=1", cfg.format_human_summary(r_strict))

    def test_static_menu_screen_has_zero_motion_freeze_false_positives(self) -> None:
        base = _draw_hud_and_prop(_make_textured_scene(640, 360, pan_x=0))
        frames = [cfg.make_luma_frame(i, f"menu_{i:03d}.png", base) for i in range(20)]
        res = cfg.detect_glitches_from_luma_frames(frames)
        self.assertEqual(res["glitch_count"], 0)
        self.assertEqual(res["motion_freeze_count"], 0)

        # Transition from static menu into pan, and pan back into static menu: zero freezes.
        mixed_positions = [0, 0, 0, 0, 12, 24, 36, 48, 60, 60, 60, 60]
        mixed_frames = [
            cfg.make_luma_frame(
                i,
                f"mix_{i:03d}.png",
                _draw_hud_and_prop(_make_textured_scene(640, 360, pan_x=px)),
            )
            for i, px in enumerate(mixed_positions)
        ]
        res_mixed = cfg.detect_glitches_from_luma_frames(mixed_frames)
        self.assertEqual(res_mixed["motion_freeze_count"], 0, res_mixed["motion_freezes"])

    def _make_bottom_screen_popup(self, width: int = 320, height: int = 180) -> Image.Image:
        """Simulate a rogue 3DS bottom-screen / dialog box on dark background."""
        img = Image.new("RGB", (width, height), (8, 8, 12))
        draw = ImageDraw.Draw(img)
        # Centered bright 4:3 lower-screen dialog card with header bar and buttons.
        x0, y0, x1, y1 = width // 4, height // 6, (3 * width) // 4, (5 * height) // 6
        draw.rectangle([x0, y0, x1, y1], fill=(228, 224, 212), outline=(40, 40, 48), width=3)
        draw.rectangle([x0 + 6, y0 + 6, x1 - 6, y0 + 26], fill=(55, 110, 210))
        draw.rectangle([x0 + 24, y1 - 32, x0 + 72, y1 - 12], fill=(200, 70, 60))
        draw.rectangle([x1 - 72, y1 - 32, x1 - 24, y1 - 12], fill=(60, 165, 80))
        return img

    def test_catches_cold_boot_1_and_2_frame_bottom_screen_popup_across_transition(self) -> None:
        black = Image.new("RGB", (320, 180), (0, 0, 0))
        white_logo = Image.new("RGB", (320, 180), (248, 248, 250))
        ImageDraw.Draw(white_logo).rectangle([110, 70, 210, 110], fill=(210, 40, 40))
        popup = self._make_bottom_screen_popup(320, 180)

        # 1-frame rogue bottom-screen popup between cold-boot black and white logo.
        seq1 = [black, black, black, popup, white_logo, white_logo, white_logo]
        frames1 = [cfg.make_luma_frame(i, f"boot1_{i:03d}.png", im) for i, im in enumerate(seq1)]
        res1 = cfg.detect_glitches_from_luma_frames(frames1)
        self.assertGreater(res1["glitch_count"], 0, "missed 1-frame cold-boot bottom-screen popup")
        self.assertTrue(
            any(ev["start_index"] == 3 and ev["length"] == 1 for ev in res1["anomalies"]),
            f"expected 1-frame glitch at index 3, got {res1['anomalies']}",
        )

        # 2-frame rogue bottom-screen popup between cold-boot black and white logo.
        seq2 = [black, black, black, popup, popup, white_logo, white_logo, white_logo]
        frames2 = [cfg.make_luma_frame(i, f"boot2_{i:03d}.png", im) for i, im in enumerate(seq2)]
        res2 = cfg.detect_glitches_from_luma_frames(frames2)
        self.assertGreater(res2["glitch_count"], 0, "missed 2-frame cold-boot bottom-screen popup")
        self.assertTrue(
            any(ev["start_index"] == 3 and ev["end_index"] == 4 and ev["length"] == 2 for ev in res2["anomalies"]),
            f"expected 2-frame glitch at 3..4, got {res2['anomalies']}",
        )

        # 1-frame rogue bottom-screen clobber during an active pipe fade-out (NSMB2 c6_002112 f=125).
        course = _draw_hud_and_prop(_make_textured_scene(320, 180, pan_x=0))
        fade_seq = []
        for step in range(10):
            alpha = step / 9.0
            if step == 5:
                fade_seq.append(popup)
            else:
                fade_seq.append(Image.blend(course, black, alpha))
        frames_pipe = [cfg.make_luma_frame(i, f"pipe_{i:03d}.png", im) for i, im in enumerate(fade_seq)]
        res_pipe = cfg.detect_glitches_from_luma_frames(frames_pipe)
        self.assertGreater(res_pipe["glitch_count"], 0, "missed 1-frame raw bottom-screen clobber mid-fade")
        self.assertTrue(
            any(ev["start_index"] == 5 and ev["length"] == 1 for ev in res_pipe["anomalies"]),
            f"expected 1-frame glitch at fade index 5, got {res_pipe['anomalies']}",
        )

    def test_clean_fades_crossfades_wipes_and_hard_cuts_have_zero_false_positives(self) -> None:
        black = Image.new("RGB", (320, 180), (0, 0, 0))
        white = Image.new("RGB", (320, 180), (255, 255, 255))
        scene_a = _draw_hud_and_prop(_make_textured_scene(320, 180, pan_x=0))
        scene_b = _draw_hud_and_prop(_make_textured_scene(320, 180, pan_x=42), show_prop=False)

        # 1) Clean fade black -> white (held 4 frames) -> scene_a (including non-linear gamma curve).
        fade_imgs = [black, black]
        for s in range(1, 10):
            t = (s / 10.0) ** 1.6
            fade_imgs.append(Image.blend(black, white, t))
        fade_imgs.extend([white, white, white, white])
        for s in range(1, 10):
            fade_imgs.append(Image.blend(white, scene_a, s / 10.0))
        fade_imgs.extend([scene_a, scene_a])
        res_fade = cfg.detect_glitches_from_luma_frames(
            [cfg.make_luma_frame(i, f"fade_{i:03d}.png", im) for i, im in enumerate(fade_imgs)]
        )
        self.assertEqual(res_fade["glitch_count"], 0, f"fade false positive: {res_fade['anomalies']}")

        # 2) Clean crossfade + hard cut.
        cross_imgs = [scene_a, scene_a]
        for s in range(1, 8):
            cross_imgs.append(Image.blend(scene_a, scene_b, s / 8.0))
        cross_imgs.extend([scene_b, scene_b, scene_b, black, black, black, black, white, white, white])
        res_cross = cfg.detect_glitches_from_luma_frames(
            [cfg.make_luma_frame(i, f"cross_{i:03d}.png", im) for i, im in enumerate(cross_imgs)]
        )
        self.assertEqual(res_cross["glitch_count"], 0, f"crossfade/cut false positive: {res_cross['anomalies']}")

        # 3) Clean circular iris wipe closing to black over 12 frames.
        iris_imgs = [scene_a, scene_a]
        for s in range(1, 13):
            radius = int(200 * (1.0 - s / 12.0))
            mask = Image.new("L", (320, 180), 0)
            if radius > 0:
                ImageDraw.Draw(mask).ellipse(
                    [160 - radius, 90 - radius, 160 + radius, 90 + radius], fill=255
                )
            iris_imgs.append(Image.composite(scene_a, black, mask))
        iris_imgs.extend([black, black])
        res_iris = cfg.detect_glitches_from_luma_frames(
            [cfg.make_luma_frame(i, f"iris_{i:03d}.png", im) for i, im in enumerate(iris_imgs)]
        )
        self.assertEqual(res_iris["glitch_count"], 0, f"iris wipe false positive: {res_iris['anomalies']}")

        # 4) Clean horizontal wipe over 10 frames and fast scrolling pan (16 px/frame).
        wipe_imgs = [scene_a, scene_a]
        for s in range(1, 10):
            cut_x = int(320 * s / 10)
            frame_img = scene_a.copy()
            frame_img.paste(scene_b.crop((0, 0, cut_x, 180)), (0, 0))
            wipe_imgs.append(frame_img)
        wipe_imgs.extend([scene_b, scene_b])
        res_wipe = cfg.detect_glitches_from_luma_frames(
            [cfg.make_luma_frame(i, f"wipe_{i:03d}.png", im) for i, im in enumerate(wipe_imgs)]
        )
        self.assertEqual(res_wipe["glitch_count"], 0, f"horizontal wipe false positive: {res_wipe['anomalies']}")

        fast_pan_imgs = [
            _draw_hud_and_prop(_make_textured_scene(1280, 720, pan_x=i * 14))
            for i in range(20)
        ]
        res_fast_pan = cfg.detect_glitches_from_luma_frames(
            [cfg.make_luma_frame(i, f"fpan_{i:03d}.png", im) for i, im in enumerate(fast_pan_imgs)]
        )
        self.assertEqual(res_fast_pan["glitch_count"], 0, f"fast pan false positive: {res_fast_pan['anomalies']}")
        self.assertEqual(len(res_fast_pan["overlay_spikes"]), 0)

    def test_catches_localized_1_frame_cold_boot_popup_on_dark_fade(self) -> None:
        # Dark screen gradually warming up (luma 0 -> 10 -> 20...) with a 1-frame
        # small localized UI dialog box popping up in the lower half at frame 4.
        frames = []
        for i in range(10):
            v = min(60, i * 6)
            img = Image.new("RGB", (320, 180), (v, v, v))
            if i == 4:
                ImageDraw.Draw(img).rectangle([110, 110, 210, 160], fill=(220, 220, 220))
            frames.append(cfg.make_luma_frame(i, f"dark_{i:03d}.png", img))
        res = cfg.detect_glitches_from_luma_frames(frames)
        self.assertGreater(res["glitch_count"], 0, "missed localized 1-frame popup during dark fade-in")
        self.assertTrue(
            any(ev["start_index"] == 4 and ev["length"] == 1 for ev in res["anomalies"]),
            f"expected 1-frame glitch at index 4, got {res['anomalies']}",
        )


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

    def test_pacing_and_interpolation_telemetry_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            logs = pathlib.Path(td) / "logs"
            logs.mkdir()
            (logs / "perf.txt").write_text(
                "session_start\n"
                "host_frames=150 fps=59.5 step_frames=75 transitions=75 trans_unmatched=20 "
                "micro_17=2 repeats=5 other_frames=0 gpu_late=1 superseded_frames=0\n"
                "host_frames=300 fps=60.0 step_frames=75 transitions=75 trans_unmatched=3 "
                "micro_17=2 repeats=1 other_frames=1 gpu_late=1 superseded_frames=0\n"
                "host_frames=450 fps=60.0 step_frames=75 transitions=75 trans_unmatched=3 "
                "micro_17=2 repeats=0 other_frames=0 gpu_late=1 superseded_frames=0\n"
            )
            # Warmup hitch at frame 40 must be ignored when steady_start_frame=150.
            (logs / "hitches.txt").write_text(
                "session_start\n"
                "frame=40 dt_ms=22.4 guest_ms=18.0 game_ms=19.0 gpu_ms=8.0\n"
                "frame=260 dt_ms=16.5 guest_ms=6.0 game_ms=7.0 gpu_ms=10.0\n"
            )
            clean = cfg.check_telemetry(
                logs,
                max_trans_unmatched_pct=5.0,
                max_steady_hitches=0,
                max_steady_micro_17=0,
                max_steady_repeats=0,
                max_steady_gpu_late=0,
            )
            self.assertTrue(clean["passed"], clean)
            self.assertAlmostEqual(clean["metrics"]["steady_trans_unmatched_pct"], 4.0, places=2)
            self.assertEqual(clean["metrics"]["steady_hitches"], 0)
            self.assertEqual(clean["metrics"]["steady_micro_17"], 0)
            self.assertEqual(clean["metrics"]["steady_repeats"], 0)
            self.assertEqual(clean["metrics"]["steady_gpu_late"], 0)

            # Regress steady trans_unmatched (24/150 = 16%), micro_17, repeats, gpu_late, and dt_ms > 16.7.
            (logs / "perf.txt").write_text(
                "session_start\n"
                "host_frames=150 fps=60.0 steps=75 trans_unmatched=2 micro_17=1 repeats=0 other_frames=0 gpu_late=0\n"
                "host_frames=300 fps=58.0 steps=75 trans_unmatched=12 micro_17=4 repeats=3 other_frames=0 gpu_late=2\n"
                "host_frames=450 fps=57.0 steps=75 trans_unmatched=12 micro_17=6 repeats=2 other_frames=0 gpu_late=5\n"
            )
            (logs / "hitches.txt").write_text(
                "session_start\n"
                "frame=40 dt_ms=25.0 guest_ms=20.0\n"
                "frame=220 dt_ms=17.4 gpu_ms=17.1\n"
                "frame=340 dt_ms=19.2 gpu_ms=18.5\n"
            )
            bad = cfg.check_telemetry(
                logs,
                max_trans_unmatched_pct=10.0,
                max_steady_hitches=1,
                max_steady_micro_17=2,
                max_steady_repeats=1,
                max_steady_gpu_late=1,
            )
            self.assertFalse(bad["passed"])
            joined = "\n".join(bad["failures"])
            self.assertIn("steady trans_unmatched=24/150 (16.00% > 10.00%)", joined)
            self.assertIn("steady micro_17=5 (max 2)", joined)
            self.assertIn("steady gameplay repeats=5 (max 1)", joined)
            self.assertIn("steady gpu_late=5 (max 1)", joined)
            self.assertIn("steady hitches (dt>16.7ms, frame>=150)=2 (max 1", joined)


if __name__ == "__main__":
    unittest.main()
