#!/usr/bin/env python3
"""Unit tests for tools/dev/parse_ryujinx_report.py."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_ryujinx_report as prr


class ParseRyujinxReportTests(unittest.TestCase):
    def test_parse_crop_spec_valid(self) -> None:
        self.assertEqual(
            prr.parse_crop_spec("join_pill:1420,900,480,170"),
            ("join_pill", 1420, 900, 480, 170),
        )

    def test_parse_crop_spec_rejects_bad_inputs(self) -> None:
        for bad in ["no_colon", ":1,2,3,4", "pill:1,2,3", "pill:-1,0,10,10", "pill:0,0,0,10"]:
            with self.assertRaises(ValueError):
                prr.parse_crop_spec(bad)

    def test_parse_coop_probe_line(self) -> None:
        line = "COOP_PROBE f=380 st=Active sp=1 rev=1 bnc=3 bmp=1 sf=0 cf=0 p1y=-1212.5"
        parsed = prr.parse_coop_probe_line(line)
        self.assertEqual(parsed["f"], 380)
        self.assertEqual(parsed["st"], "Active")
        self.assertEqual(parsed["bnc"], 3)
        self.assertEqual(parsed["bmp"], 1)
        self.assertEqual(parsed["sf"], 0)
        self.assertEqual(parsed["cf"], 0)
        self.assertAlmostEqual(parsed["p1y"], -1212.5)

    def test_build_report_parses_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "logs"))
            os.makedirs(os.path.join(tmp, "shots"))
            with open(os.path.join(tmp, "boot-status.txt"), "w") as fh:
                fh.write("status=completed\nstage=runtime_window_closed\n")
            with open(os.path.join(tmp, "logs", "stderr.log"), "w") as fh:
                fh.write(
                    "SM3DL_BOOT_MAIN patch_cache=hit patch_ms=1.8 plugin_ms=94.2\n"
                    "SM3DL_LANGUAGE detected=5 configured=auto active=de(3) switch_sys=3\n"
                    "SM3DL_BOOT stage=runtime_loop ms=420\n"
                    "SM3DL_BOOT stage=preparation_done ms=485\n"
                    "SM3DL_STAGE: enter stage=FirstStage (world=W1 idx=1 course=1)\n"
                    "SM3DL_STAGE: enter stage=FirstStage (world=W1 idx=1 course=1)\n"
                    "COOP_PROBE f=120 sp=1 rev=0 bnc=0 bmp=0 sf=0 cf=0\n"
                    "COOP_PROBE f=300 sp=1 rev=1 bnc=2 bmp=1 sf=0 cf=0\n"
                    "SM3DL_STAGE: exit\n"
                )
            with open(os.path.join(tmp, "logs", "perf.txt"), "w") as fh:
                fh.write("fps=60.0 frame_ms=16.6\n")
            with open(os.path.join(tmp, "logs", "hitches.txt"), "w") as fh:
                fh.write("frame=10 ms=18.2\n")

            rc = prr.main(["--out-dir", tmp, "--game", "sm3dl", "--nro", "sm3dl.nro"])
            self.assertEqual(rc, 0)
            with open(os.path.join(tmp, "run_report.json")) as fh:
                rep = json.load(fh)
            self.assertEqual(rep["boot_status"]["status"], "completed")
            self.assertEqual(rep["hitch_lines"], 1)
            tel = rep["telemetry"]
            self.assertEqual(tel["coop_probe_count"], 2)
            self.assertEqual(tel["coop_probe_last"]["bnc"], 2)
            self.assertEqual(tel["coop_probe_last"]["bmp"], 1)
            self.assertEqual(tel["coop_probe_last"]["sf"], 0)
            self.assertEqual(len(tel["stage_transitions"]), 2)
            self.assertEqual(tel["boot_ms"], 485)
            self.assertEqual(tel["boot_main"]["patch_cache"], "hit")
            self.assertEqual(tel["language"]["active"], "de")
            self.assertEqual(tel["fatal_or_error_count"], 0)
            self.assertEqual(tel["perf_tail"], ["fps=60.0 frame_ms=16.6"])

    def test_fatal_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "logs"))
            with open(os.path.join(tmp, "ryujinx.err.log"), "w") as fh:
                fh.write("ok line\nGuestFault at pc=0x00100000\nSIGSEGV received\n")
            tel = prr.parse_telemetry(tmp)
            self.assertEqual(tel["fatal_or_error_count"], 2)
            self.assertEqual(len(tel["fatal_or_error_samples"]), 2)


if __name__ == "__main__":
    unittest.main()
