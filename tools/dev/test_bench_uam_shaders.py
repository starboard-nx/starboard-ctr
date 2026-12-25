#!/usr/bin/env python3
"""Unit tests for tools/dev/bench_uam_shaders.py (pure synthetic fixtures, no uam/podman required)."""

from __future__ import annotations

import pathlib
import struct
import sys
import unittest

TOOLS_DEV = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DEV) not in sys.path:
    sys.path.insert(0, str(TOOLS_DEV))

import bench_uam_shaders as bench  # noqa: E402


def _make_synthetic_dksh(
    *,
    prog_type: int = 1,
    num_gprs: int = 28,
    per_warp_scratch: int = 0,
    early_z: bool = True,
    code_sz: int = 1024,
    constbuf1_off: int = 0,
    constbuf1_sz: int = 0,
) -> bytes:
    control_sz = 256
    hdr = struct.pack("<6I", bench.DKSH_MAGIC, 24, control_sz, code_sz, 24, 1)
    prog = bytearray(64)
    struct.pack_into(
        "<6I",
        prog,
        0,
        prog_type,
        0x30 if prog_type != 5 else 0,
        num_gprs,
        constbuf1_off,
        constbuf1_sz,
        per_warp_scratch,
    )
    if prog_type == 1:
        prog[25] = 1 if early_z else 0
    control = bytearray(control_sz)
    control[0:24] = hdr
    control[24:88] = prog
    return bytes(control) + (b"\x00" * code_sz)


class BenchUamShadersTests(unittest.TestCase):
    def test_maxwell_occupancy_curve_and_cliffs(self) -> None:
        self.assertEqual(bench.maxwell_sm_occupancy_pct(24), 100.0)
        self.assertEqual(bench.maxwell_sm_occupancy_pct(32), 100.0)
        # Crossing 32 GPRs drops from 100% -> 75%.
        self.assertEqual(bench.maxwell_sm_occupancy_pct(33), 75.0)
        self.assertEqual(bench.maxwell_sm_occupancy_pct(48), 62.5)
        self.assertEqual(bench.maxwell_sm_occupancy_pct(64), 50.0)
        # Crossing 64 GPRs drops from 50% -> 43.75%.
        self.assertEqual(bench.maxwell_sm_occupancy_pct(65), 43.75)
        self.assertEqual(bench.maxwell_sm_occupancy_pct(128), 25.0)

    def test_parse_dksh_and_tgsi_metrics(self) -> None:
        dksh = _make_synthetic_dksh(
            prog_type=1,
            num_gprs=30,
            per_warp_scratch=512,
            early_z=True,
            code_sz=2048,
            constbuf1_off=1536,
            constbuf1_sz=64,
        )
        m = bench.parse_dksh_metrics(dksh, raw_code_bytes=1280)
        self.assertEqual(m["stage"], "frag")
        self.assertEqual(m["code_bytes"], 1280)
        self.assertEqual(m["gprs"], 30)
        self.assertEqual(m["sm_occupancy_pct"], 100.0)
        self.assertEqual(m["scratch_bytes"], 512)
        self.assertTrue(m["early_z"])
        self.assertEqual(m["constbuf1_bytes"], 64)

        # Fallback code_bytes estimation when raw_code_bytes is omitted.
        m_est = bench.parse_dksh_metrics(dksh)
        self.assertEqual(m_est["code_bytes"], 1536 - 0x80)

        tgsi = """FRAG
DCL IN[0].xy, GENERIC[0], PERSPECTIVE
DCL OUT[0], COLOR
  0: TEX TEMP[0], IN[0].xyyy, SAMP[0], 2D
  1: FSNE TEMP[1].x, TEMP[0].wwww, IMM[0].xxxx
  2: UIF TEMP[1].xxxx
  3:   TXL TEMP[2], IN[0].xyyy, SAMP[1], 2D
  4:   MAD TEMP[0].xyz, TEMP[0].xyzz, TEMP[2].xyzz, TEMP[1].xxxx
  5: ELSE
  6:   KILL_IF TEMP[0].wwww
  7: ENDIF
  8: MOV OUT[0], TEMP[0]
  9: END
"""
        tm = bench.parse_tgsi_metrics(tgsi)
        self.assertEqual(tm["tgsi_ops"], 9)
        self.assertEqual(tm["tex_ops"], 2)
        self.assertEqual(tm["branches"], 2)  # UIF + KILL_IF
        self.assertEqual(tm["discards"], 1)

    def test_compare_benchmarks_gates_cliffs_scratch_code_and_early_z(self) -> None:
        baseline = [
            {
                "name": "scanout_ao_fsh",
                "stage": "frag",
                "ok": True,
                "code_bytes": 2000,
                "gprs": 30,
                "sm_occupancy_pct": 100.0,
                "scratch_bytes": 0,
                "early_z": True,
                "tgsi_ops": 120,
                "tex_ops": 9,
                "branches": 4,
            },
            {
                "name": "scanout_post_fsh",
                "stage": "frag",
                "ok": True,
                "code_bytes": 8000,
                "gprs": 56,
                "sm_occupancy_pct": 56.25,
                "scratch_bytes": 0,
                "early_z": False,
                "tgsi_ops": 400,
                "tex_ops": 12,
                "branches": 10,
            },
        ]

        # Small improvement / within 10% budget passes cleanly.
        improved = [
            {**baseline[0], "code_bytes": 2150, "gprs": 32},
            {**baseline[1], "code_bytes": 7600, "gprs": 48, "sm_occupancy_pct": 62.5},
        ]
        ok_cmp = bench.compare_benchmarks(improved, baseline)
        self.assertTrue(ok_cmp["passed"], ok_cmp)
        table = bench.format_table(improved, backend="test", comparison=ok_cmp)
        self.assertIn("Baseline compare: PASS", table)

        # Crossing 32-GPR cliff, 64-GPR cliff, >10% code growth, scratch > 0, and losing Early-Z must fail.
        regressed = [
            {
                **baseline[0],
                "code_bytes": 2300,  # +15% > 10%
                "gprs": 34,          # crossed 32 cliff
                "sm_occupancy_pct": 75.0,
                "scratch_bytes": 256,
                "early_z": False,
            },
            {
                **baseline[1],
                "code_bytes": 8100,
                "gprs": 66,          # crossed 64 cliff
                "sm_occupancy_pct": 43.75,
            },
        ]
        bad_cmp = bench.compare_benchmarks(regressed, baseline)
        self.assertFalse(bad_cmp["passed"])
        joined = "\n".join(bad_cmp["regressions"])
        self.assertIn("32-GPR occupancy cliff", joined)
        self.assertIn("64-GPR occupancy cliff", joined)
        self.assertIn("per-warp scratch=256B", joined)
        self.assertIn("code bytes regressed +15.00%", joined)
        self.assertIn("lost hardware Early-Z", joined)

    def test_collect_default_shaders_finds_all_real_scanout_sources(self) -> None:
        shaders = bench.collect_default_shaders()
        names = [s["name"] for s in shaders]
        for expected in (
            "scanout_post_fsh",
            "scanout_ao_fsh",
            "scanout_bloom_down_fsh",
            "scanout_bloom_blur_fsh",
            "scanout_fxaa_fsh",
            "pica_opaque_lit_fast",
            "pica_alphacut_tev_fast",
            "pica_multilight_fog_fast",
        ):
            self.assertIn(expected, names)


if __name__ == "__main__":
    unittest.main()
