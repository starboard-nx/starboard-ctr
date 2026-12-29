#!/usr/bin/env python3
"""Unit tests for tools/dev/analyze_burst_capture.py."""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest

TOOLS_DEV = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DEV) not in sys.path:
    sys.path.insert(0, str(TOOLS_DEV))

import analyze_burst_capture as abc_tool  # noqa: E402

try:
    from PIL import Image  # noqa: F401
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False

WIDTH = 64
HEIGHT = 48
BLOCKS = (WIDTH // 8) * (HEIGHT // 8)


def _gray_frame(luma_rows):
    """RGBA8 frame from rows of luma values (R = G = B = luma, A = 255)."""
    out = bytearray()
    for row in luma_rows:
        for value in row:
            out += bytes((value, value, value, 255))
    return bytes(out)


def _pan_rows(shift):
    """Smooth triangle-wave ramp (slope 2 luma per pixel) panned by shift."""
    def tri(p):
        p %= 64
        return p if p < 32 else 63 - p
    return [[2 * tri(x + shift) for x in range(WIDTH)] for _y in range(HEIGHT)]


def _pan_frames(count):
    return [_pan_rows(t) for t in range(count)]


def _burst(rows_per_frame, first_index=0, indices=None, dropped=0, capacity=None):
    frames = [_gray_frame(rows) for rows in rows_per_frame]
    if indices is None:
        indices = [first_index + i for i in range(len(frames))]
    metas = [abc_tool.FrameMeta(index, 0.5 * i, 0) for i, index in enumerate(indices)]
    data = abc_tool.build_burst(WIDTH, HEIGHT, frames, metas, dropped_count=dropped, meta_capacity=capacity)
    return abc_tool.parse_burst_bytes(data)


class FormatTests(unittest.TestCase):
    # The same golden bytes are asserted by the C++ host test
    # (gfx_deko3d_burst_recorder_tests.cpp).
    GOLDEN_HEADER = bytes.fromhex(
        "5342555253543031" "01000000" "04000000" "02000000" "01000000" "03000000" "02000000" "05000000" "00000000"
    )
    GOLDEN_META = bytes.fromhex("0807060504030201" "0000c03f" "01000080")

    def _golden_file(self):
        frames = [bytes((i * 7 + 3 + 32 * f) & 0xFF for i in range(32)) for f in range(3)]
        metas = [
            abc_tool.FrameMeta(0x0102030405060708, 1.5, 0x80000001),
            abc_tool.FrameMeta(0x0102030405060709, 16.25, 0),
            abc_tool.FrameMeta(0x010203040506070B, 0.0, abc_tool.FLAG_AFTER_DROP),
        ]
        return abc_tool.build_burst(4, 2, frames, metas, dropped_count=2, meta_capacity=5), frames, metas

    def test_golden_bytes_and_round_trip(self):
        data, frames, metas = self._golden_file()
        self.assertEqual(len(data), 216)
        self.assertEqual(data[:40], self.GOLDEN_HEADER)
        self.assertEqual(data[40:56], self.GOLDEN_META)
        self.assertEqual(data[40 + 3 * 16:120], bytes(32))
        burst = abc_tool.parse_burst_bytes(data)
        self.assertEqual((burst.width, burst.height), (4, 2))
        self.assertEqual(burst.frame_count, 3)
        self.assertEqual(burst.dropped_count, 2)
        self.assertEqual(burst.meta_capacity, 5)
        self.assertEqual(burst.metas, metas)
        self.assertEqual([burst.frame_rgba(i) for i in range(3)], frames)
        with self.assertRaises(IndexError):
            burst.frame_rgba(3)

    def test_rejects_malformed_files(self):
        data, _frames, _metas = self._golden_file()

        def patched(offset, value):
            raw = bytearray(data)
            raw[offset] = value
            return bytes(raw)

        bad = {
            "magic": patched(0, ord("X")),
            "version": patched(8, 2),
            "zero width": patched(12, 0),
            "pixel format": patched(20, 2),
            "frame count above capacity": patched(24, 6),
            "frame count vs size": patched(24, 2),
            "capacity vs size": patched(32, 4),
            "reserved": patched(36, 1),
            "frame order": patched(40 + 16, 0x0B),
            "unused meta": patched(40 + 3 * 16, 1),
            "truncated": data[:-1],
            "trailing": data + b"\x00",
            "short header": data[:39],
            "empty": b"",
        }
        for name, raw in bad.items():
            with self.subTest(name=name):
                with self.assertRaises(abc_tool.BurstFormatError):
                    abc_tool.parse_burst_bytes(raw)
        # The dropped counter is free-form.
        self.assertEqual(abc_tool.parse_burst_bytes(patched(28, 9)).dropped_count, 9)

    def test_build_burst_validates_input(self):
        with self.assertRaises(ValueError):
            abc_tool.build_burst(4, 2, [bytes(31)])
        with self.assertRaises(ValueError):
            abc_tool.build_burst(4, 2, [bytes(32)], meta_capacity=0)
        with self.assertRaises(ValueError):
            abc_tool.build_burst(4, 2, [bytes(32)], metas=[])

    def test_luma_weights(self):
        rgba = bytes((255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 0, 255))
        self.assertEqual(abc_tool.luma_plane(rgba), bytes((77, 149, 29, 255, 0)))
        self.assertEqual(abc_tool.luma_plane(_gray_frame([list(range(256))])), bytes(range(256)))


class MetricTests(unittest.TestCase):
    def test_smooth_pan_is_clean(self):
        report = abc_tool.analyze(_burst(_pan_frames(12), first_index=100))
        self.assertEqual(report["frame_count"], 12)
        self.assertEqual((report["first_frame_index"], report["last_frame_index"]), (100, 111))
        glitch = report["glitch"]
        self.assertEqual(glitch["evaluated_triplets"], 10)
        self.assertEqual(glitch["skipped_triplets"], 0)
        self.assertEqual(glitch["max_fraction"], 0.0)
        self.assertEqual(glitch["mean_fraction"], 0.0)
        self.assertEqual(glitch["offending_frames"], [])
        self.assertEqual(glitch["frames"], [])
        shimmer = report["shimmer"]
        self.assertEqual(shimmer["block_count"], BLOCKS)
        self.assertEqual(shimmer["mean_flip_rate"], 0.0)
        self.assertEqual(shimmer["shimmering_blocks"], 0)
        self.assertEqual(shimmer["top_blocks"], [])
        self.assertEqual(report["duplicates"], {"count": 0, "frame_indices": []})
        self.assertEqual(report["busy_ms"], {"mean": 2.75, "max": 5.5})

    def test_smooth_pan_is_clean_even_at_threshold_zero_for_shimmer(self):
        # A pan steps every pixel the same way each frame except at the ramp
        # peaks, where the step is 2 luma: still below any sane threshold.
        report = abc_tool.analyze(_burst(_pan_frames(8)), glitch_threshold=2, shimmer_threshold=2)
        self.assertEqual(report["glitch"]["frames"], [])
        self.assertEqual(report["shimmer"]["mean_flip_rate"], 0.0)

    def test_one_frame_flash_is_caught_at_frame_and_block(self):
        frames = _pan_frames(12)
        flash_position = 6
        block_x, block_y = 3, 2
        for y in range(block_y * 8, block_y * 8 + 8):
            for x in range(block_x * 8, block_x * 8 + 8):
                frames[flash_position][y][x] = 255
        report = abc_tool.analyze(_burst(frames, first_index=100))
        glitch = report["glitch"]
        self.assertEqual(glitch["offending_frames"], [106])
        self.assertEqual(glitch["evaluated_triplets"], 10)
        self.assertEqual(glitch["max_fraction"], 64 / (WIDTH * HEIGHT))
        self.assertEqual(glitch["mean_fraction"], 64 / (WIDTH * HEIGHT) / 10)
        self.assertEqual(glitch["frames"], [{
            "frame_index": 106,
            "position": 6,
            "pixels": 64,
            "fraction": 64 / (WIDTH * HEIGHT),
            "offending": True,
            "largest_cluster": {
                "blocks": 1,
                "pixels": 64,
                "block_x0": 3,
                "block_y0": 2,
                "block_x1": 3,
                "block_y1": 2,
                "peak_block": [3, 2],
                "peak_block_pixels": 64,
                "x": 24,
                "y": 16,
            },
        }])
        # A flash moves the block mean, so it is not shimmer.
        self.assertEqual(report["shimmer"]["mean_flip_rate"], 0.0)
        self.assertEqual(report["shimmer"]["top_blocks"], [])
        self.assertEqual(report["duplicates"]["count"], 0)

    def test_flash_cluster_spans_connected_blocks_and_ignores_specks(self):
        frames = _pan_frames(6)
        # 16x8 flash over blocks (1,4) and (2,4), plus 4 more pixels in (2,5):
        # one cluster of three blocks. A lone 3-pixel speck sits far away.
        for y in range(32, 40):
            for x in range(8, 24):
                frames[2][y][x] = 255
        for x in range(16, 20):
            frames[2][40][x] = 255
        for x in range(56, 59):
            frames[4][0][x] = 255
        report = abc_tool.analyze(_burst(frames))
        glitch = report["glitch"]
        self.assertEqual(glitch["offending_frames"], [2])
        self.assertEqual([f["frame_index"] for f in glitch["frames"]], [2, 4])
        big, speck = glitch["frames"]
        self.assertEqual(big["pixels"], 132)
        self.assertEqual(big["largest_cluster"]["blocks"], 3)
        self.assertEqual(big["largest_cluster"]["pixels"], 132)
        self.assertEqual(
            [big["largest_cluster"][k] for k in ("block_x0", "block_y0", "block_x1", "block_y1")], [1, 4, 2, 5])
        self.assertEqual(big["largest_cluster"]["peak_block"], [1, 4])
        self.assertEqual(big["largest_cluster"]["peak_block_pixels"], 64)
        self.assertFalse(speck["offending"])
        self.assertEqual(speck["pixels"], 3)
        self.assertEqual(speck["largest_cluster"]["peak_block"], [7, 0])
        self.assertEqual(glitch["max_fraction"], 132 / (WIDTH * HEIGHT))
        # Lowering the cluster floor turns the speck into an offender too.
        strict = abc_tool.analyze(_burst(frames), min_cluster_pixels=3)
        self.assertEqual(strict["glitch"]["offending_frames"], [2, 4])

    def test_checkerboard_shimmer_is_caught(self):
        block_x, block_y = 5, 1
        frames = []
        for t in range(10):
            rows = [[80] * WIDTH for _y in range(HEIGHT)]
            for y in range(block_y * 8, block_y * 8 + 8):
                for x in range(block_x * 8, block_x * 8 + 8):
                    rows[y][x] = 200 if (x + y + t) % 2 == 0 else 40
            frames.append(rows)
        report = abc_tool.analyze(_burst(frames))
        shimmer = report["shimmer"]
        self.assertEqual(shimmer["evaluated_triplets"], 8)
        self.assertEqual(shimmer["shimmering_blocks"], 1)
        self.assertEqual(shimmer["mean_flip_rate"], 1.0 / BLOCKS)
        self.assertEqual(shimmer["top_blocks"], [{
            "block_x": 5,
            "block_y": 1,
            "x": 40,
            "y": 8,
            "flips": 64 * 8,
            "flip_rate": 1.0,
        }])
        # Every interior frame differs from both of its (identical) neighbours
        # inside that block, so the glitch metric points at the same block.
        self.assertEqual(report["glitch"]["offending_frames"], list(range(1, 9)))
        for frame in report["glitch"]["frames"]:
            self.assertEqual(frame["largest_cluster"]["peak_block"], [5, 1])
            self.assertEqual(frame["pixels"], 64)
        self.assertEqual(report["duplicates"]["count"], 0)

    def test_shimmer_needs_an_otherwise_static_block(self):
        # The whole block blinks 40 <-> 200: every pixel flips sign, but the
        # block mean moves with it, so this is not shimmer.
        frames = []
        for t in range(8):
            rows = [[80] * WIDTH for _y in range(HEIGHT)]
            for y in range(8):
                for x in range(8):
                    rows[y][x] = 200 if t % 2 == 0 else 40
            frames.append(rows)
        report = abc_tool.analyze(_burst(frames))
        self.assertEqual(report["shimmer"]["mean_flip_rate"], 0.0)
        self.assertEqual(report["shimmer"]["shimmering_blocks"], 0)
        # With the static gate opened wide the same input does count.
        loose = abc_tool.analyze(_burst(frames), static_threshold=255.0)
        self.assertEqual(loose["shimmer"]["top_blocks"][0]["flip_rate"], 1.0)
        self.assertEqual((loose["shimmer"]["top_blocks"][0]["block_x"],
                          loose["shimmer"]["top_blocks"][0]["block_y"]), (0, 0))

    def test_duplicate_frame_is_caught(self):
        frames = _pan_frames(10)
        frames[5] = [list(row) for row in frames[4]]
        report = abc_tool.analyze(_burst(frames, first_index=300))
        self.assertEqual(report["duplicates"], {"count": 1, "frame_indices": [305]})
        self.assertEqual(report["glitch"]["offending_frames"], [])
        self.assertEqual(report["glitch"]["frames"], [])
        self.assertEqual(report["shimmer"]["mean_flip_rate"], 0.0)
        # Three identical frames in a row are two duplicates.
        frames[6] = [list(row) for row in frames[4]]
        report = abc_tool.analyze(_burst(frames, first_index=300))
        self.assertEqual(report["duplicates"], {"count": 2, "frame_indices": [305, 306]})

    def test_triplets_across_dropped_frames_are_skipped(self):
        frames = _pan_frames(8)
        for y in range(8):
            for x in range(8):
                frames[4][y][x] = 255
        # Frame 5 of the capture was dropped: stored indices jump 4 -> 6.
        indices = [0, 1, 2, 3, 4, 6, 7, 8]
        report = abc_tool.analyze(_burst(frames, indices=indices, dropped=1, capacity=9))
        self.assertEqual(report["dropped_count"], 1)
        self.assertEqual(report["glitch"]["evaluated_triplets"], 4)
        self.assertEqual(report["glitch"]["skipped_triplets"], 2)
        # The flash sits next to the gap, so no consecutive triplet covers it.
        self.assertEqual(report["glitch"]["offending_frames"], [])
        # Without the gap the same pixels are reported.
        contiguous = abc_tool.analyze(_burst(frames))
        self.assertEqual(contiguous["glitch"]["offending_frames"], [4])

    def test_short_and_empty_captures(self):
        for count in (0, 1, 2):
            with self.subTest(count=count):
                report = abc_tool.analyze(_burst(_pan_frames(count)))
                self.assertEqual(report["frame_count"], count)
                self.assertEqual(report["glitch"]["evaluated_triplets"], 0)
                self.assertEqual(report["glitch"]["mean_fraction"], 0.0)
                self.assertEqual(report["shimmer"]["mean_flip_rate"], 0.0)
                self.assertEqual(report["duplicates"]["count"], 0)
                self.assertIn("frames=%d" % count, abc_tool.format_summary(report))

    def test_partial_edge_blocks(self):
        # 12x10: the right and bottom blocks are 4 and 2 pixels wide / tall.
        width, height = 12, 10
        frames = []
        for t in range(5):
            rows = [[60] * width for _y in range(height)]
            for y in range(8, 10):
                for x in range(8, 12):
                    rows[y][x] = 220 if (x + y + t) % 2 == 0 else 20
            frames.append(bytes(b for row in rows for v in row for b in (v, v, v, 255)))
        burst = abc_tool.parse_burst_bytes(abc_tool.build_burst(width, height, frames))
        report = abc_tool.analyze(burst)
        self.assertEqual(report["shimmer"]["block_count"], 4)
        self.assertEqual(report["shimmer"]["top_blocks"], [{
            "block_x": 1, "block_y": 1, "x": 8, "y": 8, "flips": 8 * 3, "flip_rate": 1.0,
        }])
        self.assertEqual(report["shimmer"]["mean_flip_rate"], 0.25)


class CliTests(unittest.TestCase):
    def _write_flash_capture(self, directory):
        frames = _pan_frames(6)
        for y in range(16, 24):
            for x in range(24, 32):
                frames[3][y][x] = 255
        metas = [abc_tool.FrameMeta(50 + i, 1.0, abc_tool.FLAG_HALF_SCALE) for i in range(6)]
        path = os.path.join(directory, "capture.sburst")
        with open(path, "wb") as handle:
            handle.write(abc_tool.build_burst(WIDTH, HEIGHT, [_gray_frame(f) for f in frames], metas))
        return path

    def test_cli_writes_json_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_flash_capture(directory)
            json_path = os.path.join(directory, "report.json")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = abc_tool.main([path, "--json", json_path])
            self.assertEqual(code, 0)
            with open(json_path, "rb") as handle:
                raw = handle.read()
            raw.decode("ascii")
            report = json.loads(raw)
            with abc_tool.open_burst(path) as burst:
                self.assertEqual(report, json.loads(json.dumps(abc_tool.analyze(burst))))
            self.assertEqual(report["glitch"]["offending_frames"], [53])
            text = stdout.getvalue()
            self.assertEqual(text.splitlines(), [
                "SBURST01 64x48 frames=6 (indices 50..55) dropped=0",
                "glitch: triplets=4 skipped=0 max_fraction=0.020833 mean_fraction=0.005208 offending_frames=1",
                "  frame 53: fraction=0.020833 cluster=64px/1blk peak_block=(3,2) px=(24,16)",
                "shimmer: mean_flip_rate=0.000000 shimmering_blocks=0 of 48",
                "duplicates: 0",
                "busy_ms: mean=1.000 max=1.000",
            ])
            text.encode("ascii")

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_flash_capture(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(abc_tool.main([path, "--quiet", "--fail-on-findings"]), 3)
                self.assertEqual(
                    abc_tool.main([path, "--quiet", "--fail-on-findings", "--min-cluster-pixels", "65"]), 0)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(abc_tool.main([path, "--json", "-"]), 0)
            self.assertEqual(json.loads(stdout.getvalue())["glitch"]["offending_frames"], [53])
            bad = os.path.join(directory, "bad.sburst")
            with open(bad, "wb") as handle:
                handle.write(b"not a burst file")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(abc_tool.main([bad]), 2)
                self.assertEqual(abc_tool.main([os.path.join(directory, "missing.sburst")]), 2)
            self.assertIn("error:", stderr.getvalue())

    @unittest.skipUnless(HAVE_PIL, "PIL not installed")
    def test_cli_png_export(self):
        from PIL import Image as PilImage
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_flash_capture(directory)
            out_dir = os.path.join(directory, "png")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(abc_tool.main([path, "--export-png", out_dir]), 0)
            self.assertEqual(sorted(os.listdir(out_dir)),
                             ["frame_00000052.png", "frame_00000053.png", "frame_00000054.png"])
            with PilImage.open(os.path.join(out_dir, "frame_00000053.png")) as image:
                self.assertEqual(image.size, (WIDTH, HEIGHT))
                self.assertEqual(image.getpixel((24, 16)), (255, 255, 255, 255))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(abc_tool.main([path, "--export-png", out_dir, "--export-all", "--quiet"]), 0)
            self.assertEqual(len(os.listdir(out_dir)), 6)


if __name__ == "__main__":
    unittest.main()
