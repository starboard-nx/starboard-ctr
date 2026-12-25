#!/usr/bin/env python3
"""Unit tests for tools/dev/pull_switch_session.py (synthetic fixtures, no live Switch)."""

from __future__ import annotations

import pathlib
import struct
import sys
import tempfile
import unittest

TOOLS_DEV = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DEV) not in sys.path:
    sys.path.insert(0, str(TOOLS_DEV))

import check_frame_glitches as cfg  # noqa: E402
import pull_switch_session as pss  # noqa: E402


class _FakeReadOnlyFtp:
    """Mock FTP server that raises immediately if any write/delete method is touched."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.commands: list[str] = []

    def mlsd(self, remote_dir: str):
        self.commands.append(f"MLSD {remote_dir}")
        prefix = remote_dir.rstrip("/") + "/"
        seen: dict[str, str] = {}
        for path in self.files:
            if not path.startswith(prefix):
                continue
            rest = path[len(prefix) :]
            if "/" in rest:
                child = rest.split("/", 1)[0]
                seen[child] = "dir"
            else:
                seen[rest] = "file"
        for name, ftype in sorted(seen.items()):
            yield name, {"type": ftype}

    def retrbinary(self, cmd: str, callback, blocksize: int = 65536) -> None:
        self.commands.append(cmd)
        assert cmd.startswith("RETR ")
        remote = cmd[5:]
        if remote not in self.files:
            raise OSError(f"550 missing {remote}")
        callback(self.files[remote])

    def storbinary(self, *args, **kwargs):
        raise AssertionError("read-only FTP puller must never call storbinary")

    def delete(self, *args, **kwargs):
        raise AssertionError("read-only FTP puller must never call delete")

    def mkd(self, *args, **kwargs):
        raise AssertionError("read-only FTP puller must never call mkd")


class PullSwitchSessionTests(unittest.TestCase):
    def test_parse_session_logs_and_compact_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            logs = pathlib.Path(td) / "logs"
            logs.mkdir()
            (logs / "perf.txt").write_text(
                "session_start\n"
                "host_frames=150 fps=58.0 pictures_fps=58.0 gpu_ms_step=12.0 rt_ms_step=4.0 "
                "drs_scale=4.5 superseded_frames=1 trans_unmatched=0 hold_2=0 hold_3=0 hold_4p=0 interp_dropped=0 gpu_late=2\n"
                "dkperf host_frames=150 frames=150 gpu_ms=11.0 scene_ms=9.5 tail_ms=1.1\n"
                "host_frames=300 fps=60.0 pictures_fps=60.0 gpu_ms_step=14.0 rt_ms_step=5.0 "
                "drs_scale=2.5 superseded_frames=0 trans_unmatched=2 hold_2=1 hold_3=0 hold_4p=0 interp_dropped=3 gpu_late=5\n"
                "dkperf host_frames=300 frames=150 gpu_ms=13.5 scene_ms=11.5 tail_ms=1.3\n"
                "host_frames=450 fps=60.0 pictures_fps=60.0 gpu_ms_step=16.0 rt_ms_step=6.0 "
                "drs_scale=2.5 superseded_frames=0 trans_unmatched=1 hold_2=0 hold_3=0 hold_4p=0 interp_dropped=0 gpu_late=5\n"
                "dkperf host_frames=450 frames=150 gpu_ms=14.0 scene_ms=12.0 tail_ms=1.2\n"
            )
            (logs / "hitches.txt").write_text(
                "session_start\n"
                "thin_frame frame=220 draws=3\n"
                "frame=310 dt_ms=42.5 guest_ms=8.0 game_ms=10.0 rt_ms=14.0 gpu_ms=18.2 fs_ms=0.0 drs=2.50\n"
                "frame=412 dt_ms=26.4 guest_ms=22.0 game_ms=23.0 rt_ms=2.0 gpu_ms=8.0 fs_ms=0.0 drs=2.50\n"
            )
            (logs / "deko3d.txt").write_text(
                "deko3d: ready\n"
                "programs (frame): compiled on the console 1 (180 ms in all, 0 blocking / 0.0 ms wait / max 0.0 ms, 0 waits cut short, 0 failed), read from the card 12, draws skipped while compiling 0\n"
                "resources (frame): draws prepared=1000 rejected=0; textures created=120 evicted=2 live=380 MiB predecoded=100 etc2=0 replacements=95 (340 MiB) failures=0\n"
                "pica (frame): draws issued=1000; raw_copies=500 derived=250 alpha_zero_drop_draws=100 depth_only_draws=0; targets=7 (127 MiB) live=7 (127 MiB, peak 127 MiB) displays=9 failures=0\n"
            )

            summary = pss.parse_session_logs(logs)
            self.assertEqual(summary["windows"], 3)
            self.assertEqual(summary["host_frames"], 450)
            self.assertAlmostEqual(summary["gpu_ms_step_avg"], 14.0, places=2)
            self.assertAlmostEqual(summary["gpu_ms_step_max"], 16.0, places=2)
            self.assertAlmostEqual(summary["rt_ms_step_avg"], 5.0, places=2)
            self.assertEqual(summary["superseded_frames"], 1)
            self.assertEqual(summary["steady_superseded_frames"], 0)
            self.assertEqual(summary["thin_frame"], 1)
            self.assertEqual(summary["trans_unmatched"], 3)
            self.assertEqual(summary["replacements_count"], 95)
            self.assertEqual(summary["replacements_mib"], 340)
            self.assertEqual(summary["evicted"], 2)
            self.assertEqual(summary["targets_count"], 7)
            self.assertEqual(summary["targets_mib"], 127)
            self.assertEqual(summary["raw_copies"], 500)
            self.assertEqual(summary["derived"], 250)
            self.assertEqual(summary["console_compiles"], 1)
            self.assertEqual(summary["drs_scale_dist"]["2.50x"]["windows"], 2)
            self.assertEqual(summary["drs_scale_dist"]["4.50x"]["windows"], 1)
            self.assertEqual(len(summary["top_hitches"]), 2)
            self.assertEqual(summary["top_hitches"][0]["frame"], 310)

            report = pss.format_compact_report("demo", summary)
            lines = report.splitlines()
            self.assertLessEqual(len(lines), 25)
            self.assertIn("drs_scale: 2.50x:67%(2) 4.50x:33%(1)", report)
            self.assertIn("replacements=95 (340 MiB)", report)
            self.assertIn("evicted=2", report)
            self.assertIn("thin_frame=1", report)
            self.assertIn("trans_unmatched=3", report)

    def test_readonly_ftp_pull_and_since_filtering(self) -> None:
        fake_ftp = _FakeReadOnlyFtp(
            {
                "/switch/demo/logs/perf.txt": b"session_start\nhost_frames=150 fps=60.0\n",
                "/switch/demo/config/fxaa": b"1\n",
                "/switch/demo/boot-status.txt": b"status=launching\n",
                "/Nintendo/Album/2026/12/24/2026122410000000-old.mp4": b"OLD",
                "/Nintendo/Album/2026/12/25/2026122512000000-before.mp4": b"BEFORE",
                "/Nintendo/Album/2026/12/25/2026122514050000-after.mp4": b"AFTER_MP4",
                "/Nintendo/Album/2026/12/25/2026122514060000-after.jpg": b"AFTER_JPG",
            }
        )
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td)
            pulled = pss.pull_switch_tree_readonly(
                fake_ftp,
                "demo",
                out,
                since="20261225140000",
                pull_media=True,
            )
            self.assertIn("perf.txt", pulled["logs"])
            self.assertIn("boot-status.txt", pulled["logs"])
            self.assertEqual(pulled["config"], ["fxaa"])
            names = sorted(pathlib.Path(p).name for p in pulled["media"])
            self.assertEqual(names, ["2026122514050000-after.mp4", "2026122514060000-after.jpg"])
            # 2026/12/24 directory must have been pruned without even listing it.
            self.assertFalse(any("2026/12/24" in c for c in fake_ftp.commands))

    def test_av_luma_stream_roundtrip_into_glitch_detector(self) -> None:
        w, h, count = 160, 90, 8
        pts = [i / 60.0 for i in range(count)]
        header = struct.pack("<III", w, h, count) + struct.pack(f"<{count}d", *pts)
        body = bytearray()
        for i in range(count):
            val = 0 if i == 4 else 110
            body.extend(bytes([val]) * (w * h))
        frames = pss.decode_av_luma_stream(header + bytes(body), label_prefix="clip:f")
        self.assertEqual(len(frames), count)
        res = cfg.detect_glitches_from_luma_frames(frames)
        self.assertEqual(len(res["black_flashes"]), 1)
        self.assertEqual(res["black_flashes"][0]["start_index"], 4)


if __name__ == "__main__":
    unittest.main()
