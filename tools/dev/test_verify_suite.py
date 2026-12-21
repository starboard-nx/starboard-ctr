#!/usr/bin/env python3
"""Unit tests for tools/dev/verify_suite.py."""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verify_suite as vs  # noqa: E402


class VerifySuiteTest(unittest.TestCase):
    def test_evaluate_pass_and_fail_gates(self) -> None:
        scenario = {
            "name": "w1_1",
            "min_shots": 2,
            "max_fatals": 0,
            "max_raw_copies": 0,
            "require_stage_substr": "FirstStage",
            "require_drs": True,
        }
        good_run = {
            "boot_status": {"status": "completed"},
            "shot_count": 3,
            "telemetry": {
                "fatal_or_error_count": 0,
                "stage_transitions": ["SM3DL_STAGE: enter stage=FirstStage (world=W1 idx=1 course=1)"],
            },
        }
        good_hw = {
            "deko3d": {"present": True, "raw_copies": 0},
            "perf": {"present": True, "windows": 2, "gx_holds": 0, "drs_enabled": 1},
        }
        ok, reasons = vs.evaluate_scenario_result(scenario, good_run, good_hw, 0)
        self.assertTrue(ok, reasons)
        self.assertEqual(reasons, [])

        bad_run = {
            "boot_status": {"status": "completed"},
            "shot_count": 1,
            "telemetry": {"fatal_or_error_count": 1, "stage_transitions": []},
        }
        bad_hw = {
            "deko3d": {"present": True, "raw_copies": 4},
            "perf": {"present": True, "windows": 2, "gx_holds": 2, "drs_enabled": 0},
        }
        ok2, reasons2 = vs.evaluate_scenario_result(scenario, bad_run, bad_hw, 0)
        self.assertFalse(ok2)
        for token in ("fatals=1>0", "shots=1<2", "missing_stage=FirstStage", "raw_copies=4>0", "gx_holds=2", "drs=0"):
            self.assertIn(token, reasons2)


if __name__ == "__main__":
    unittest.main()
