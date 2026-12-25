#!/usr/bin/env python3
"""Unit tests for tools/dev/run_port_gate.py and kit/gate-scenarios.json (no Ryujinx launch)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

TOOLS_DEV = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DEV.parents[1]
if str(TOOLS_DEV) not in sys.path:
    sys.path.insert(0, str(TOOLS_DEV))

import run_port_gate as rpg  # noqa: E402


class RunPortGateTests(unittest.TestCase):
    def test_builtin_gate_scenarios_json_validates_cleanly(self) -> None:
        manifest_path = REPO_ROOT / "kit" / "gate-scenarios.json"
        self.assertTrue(manifest_path.is_file(), f"missing {manifest_path}")
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = rpg.validate_manifest(raw)
        self.assertEqual(manifest["slug"], "sm3dl")
        self.assertGreaterEqual(len(manifest["scenarios"]), 2)
        names = [s["name"] for s in manifest["scenarios"]]
        self.assertIn("title_boot_docked", names)
        self.assertIn("gameplay_docked_60fps", names)
        table = rpg.format_list_table(manifest)
        self.assertIn("gameplay_docked_60fps", table)
        self.assertIn("180:1:270", table)

    def test_schema_validation_rejects_bad_manifests(self) -> None:
        base = {
            "schema_version": 1,
            "slug": "demo",
            "scenarios": [
                {
                    "name": "s1",
                    "profile": "docked",
                    "frames": 180,
                    "capture_range": {"start": 100, "step": 1, "end": 160},
                }
            ],
        }
        m = rpg.validate_manifest(base)
        self.assertEqual(m["scenarios"][0]["shots"], "100:1:160")

        # Invalid schema_version
        with self.assertRaises(rpg.SchemaError):
            rpg.validate_manifest({**base, "schema_version": 99})
        # Invalid profile
        with self.assertRaises(rpg.SchemaError):
            rpg.validate_manifest({
                **base,
                "scenarios": [{**base["scenarios"][0], "profile": "tabletop"}],
            })
        # Invalid capture_range (end < start)
        with self.assertRaises(rpg.SchemaError):
            rpg.validate_manifest({
                **base,
                "scenarios": [{**base["scenarios"][0], "capture_range": {"start": 200, "step": 1, "end": 100}}],
            })
        # Unknown threshold key
        with self.assertRaises(rpg.SchemaError):
            rpg.validate_manifest({
                **base,
                "scenarios": [{**base["scenarios"][0], "thresholds": {"bogus_key": 1}}],
            })
        # Duplicate scenario names
        with self.assertRaises(rpg.SchemaError):
            rpg.validate_manifest({
                **base,
                "scenarios": [base["scenarios"][0], base["scenarios"][0]],
            })

    def test_command_construction_and_dry_run(self) -> None:
        manifest = rpg.validate_manifest({
            "schema_version": 1,
            "slug": "demo",
            "defaults": {
                "profile": "docked",
                "config": {"hitch_threshold_ms": "17.0"},
                "thresholds": {
                    "check_motion_freezes": True,
                    "max_motion_freezes": 0,
                    "max_trans_unmatched_pct": 5.0,
                    "max_steady_hitches": 0,
                },
            },
            "scenarios": [
                {
                    "name": "handheld_pan",
                    "profile": "handheld",
                    "savestate": "pan.state",
                    "frames": 260,
                    "secs": 45,
                    "capture_range": {"start": 150, "step": 1, "end": 240},
                    "config": {"shader_fast": "1", "fps60": "1"},
                    "thresholds": {"check_nro": True},
                },
            ],
        })
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "pan.state").write_bytes(b"STATE")
            nro = root / "demo.nro"
            nro.write_bytes(b"NRO")
            out_root = root / "out"
            lock_path = root / "test_ryujinx.lock"

            dry = rpg.run_scenarios(
                manifest,
                manifest_dir=root,
                work_dir=root,
                nro=nro,
                out_root=out_root,
                dry_run=True,
                lock_file=lock_path,
            )
            self.assertTrue(dry["passed"], dry)
            self.assertFalse(lock_path.exists(), "dry-run must not touch Ryujinx lock file")
            r0 = dry["results"][0]
            self.assertEqual(r0["status"], "DRY-RUN")
            self.assertIn("--handheld", r0["ryujinx_cmd"])
            self.assertIn("--switch-profile", r0["ryujinx_cmd"])
            self.assertIn("150:1:240", r0["ryujinx_cmd"])
            self.assertIn("shader_fast=1", r0["ryujinx_cmd"])
            self.assertIn("hitch_threshold_ms=17.0", r0["ryujinx_cmd"])
            self.assertIn("--check-motion-freezes", r0["gate_cmd"])
            self.assertIn("--max-trans-unmatched-pct", r0["gate_cmd"])
            self.assertIn("--max-steady-hitches", r0["gate_cmd"])
            self.assertIn("--nro", r0["gate_cmd"])

            # Mocked live execution verifies flock coordination + PASS/FAIL aggregation.
            calls: list[list[str]] = []

            def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
                calls.append(cmd)
                if any("run-ryujinx.sh" in tok for tok in cmd):
                    return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
                payload = {
                    "passed": True,
                    "visual": {"glitch_count": 0, "motion_freeze_count": 0},
                    "telemetry": {"passed": True},
                    "failures": [],
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

            live = rpg.run_scenarios(
                manifest,
                manifest_dir=root,
                work_dir=root,
                nro=nro,
                out_root=out_root,
                dry_run=False,
                lock_file=lock_path,
                runner=fake_runner,
            )
            self.assertTrue(live["passed"], live)
            self.assertEqual(live["passed_count"], 1)
            self.assertEqual(len(calls), 2)
            self.assertTrue(lock_path.is_file())
            self.assertTrue((out_root / "gate_summary.json").is_file())
            summary = rpg.format_run_summary(live)
            self.assertIn("PASS (1/1)", summary)


if __name__ == "__main__":
    unittest.main()
