#!/usr/bin/env python3
"""Unit tests for tools/dev/analyze_hw_logs.py."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import analyze_hw_logs as triage  # noqa: E402


class AnalyzeHwLogsTest(unittest.TestCase):
    def test_latest_session_slicing_and_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs = pathlib.Path(tmp) / "logs"
            logs.mkdir()
            (logs / "hitches.txt").write_text(
                "session_start program=old.nro\n"
                "frame=10 dt_ms=99.0 cause=shader prog_ms=90.0\n"
                "session_start program=new.nro\n"
                "frame=100 dt_ms=38.0 cause=render guest_ms=7.0 game_ms=8.5 shgen_ms=37.9 prog_new=0\n"
                "frame=1000 dt_ms=31.0 cause=render guest_ms=0.5 game_ms=1.4 fs_n=2 fs_kb=32 fs_ms=30.8\n"
                "frame=1645 dt_ms=30.5 cause=render guest_ms=0.5 game_ms=1.4 fs_n=2 fs_kb=32 fs_ms=30.2\n"
                "frame=2290 dt_ms=31.2 cause=render guest_ms=0.5 game_ms=1.4 fs_n=2 fs_kb=32 fs_ms=30.9\n"
                "frame=2935 dt_ms=30.9 cause=render guest_ms=0.5 game_ms=1.4 fs_n=2 fs_kb=32 fs_ms=30.4\n"
                "frame=3500 dt_ms=60.0 cause=logica guest_ms=5.0 game_ms=65.0\n"
            )
            (logs / "perf.txt").write_text(
                "host_frames=150 fps=60.0 guest=5.0 rt_ms_step=1.5 plan_worker_ms=1.0 drs=1 drs_scale=4.5 drs_downs=0 drs_ups=0 vsync_clock=1 vsync_resets=0 pacer_vsync_snap_max_us=120 gx_holds=0 guest_wait_drain_n=0 predecode_hit=10 predecode_miss=0 micro_17=0 micro_18_5=0 micro_20=0 micro_25=0 perf_writer_ms=0\n"
                "dkperf host_frames=150 gpu_ms=8.5 gpu_max_ms=10.2 busy_max_ms=10.1 late_scene_frames=0 early_tail_late=0\n"
                "host_frames=300 fps=59.2 guest=6.5 rt_ms_step=2.5 plan_worker_ms=3.1 drs=1 drs_scale=4.0 drs_downs=1 drs_ups=0 vsync_clock=0 vsync_resets=1 pacer_vsync_snap_max_us=150 gx_holds=0 guest_wait_drain_n=0 predecode_hit=20 predecode_miss=0 micro_17=4 micro_18_5=3 micro_20=2 micro_25=1 perf_writer_ms=54.2\n"
                "dkperf host_frames=300 gpu_ms=12.0 gpu_max_ms=17.4 busy_max_ms=17.3 late_scene_frames=5 early_tail_late=5\n"
            )
            (logs / "spikes.txt").write_text(
                "session_start\n"
                "spike t=1.0 host=200 guest=100 kind=step refreshes=4 expected=1 stage=guest guest_ms=72.0 game_ms=73.0 render_ms=2.0 gpu_ms=9.0 pacer_ms=0.0 top=- top_ms=0.0 ctx=load guest_top=00123456:68.2 svc_top=0x32:1.5\n"
            )
            (logs / "deko3d.txt").write_text(
                "shaders: fragment arithmetic fast\n"
                "programs (frame): stages vertex=12 fragment=80 loaded=100 missing=0\n"
                "programs (frame): compiled on the console 0 (0 ms in all, 0 blocking / 0.0 ms wait / max 0.0 ms, 0 waits cut short, 0 failed), read from the card 5, draws skipped while compiling 0\n"
                "resources (frame): textures created=50 evicted=0 live=20 MiB predecoded=50 etc2=0 replacements=0 failures=0\n"
                "pica (frame): raw_copies=0 derived=0 scanouts=300 fills=0 depth_fills_repeated=0 alpha_zero_drop_draws=100 depth_only_draws=20 clears=0\n"
            )

            rep = triage.analyze_logs_dir(pathlib.Path(tmp))
            self.assertEqual(rep["hitches"]["count"], 6)
            buckets = {b["bucket"]: b["count"] for b in rep["hitches"]["ranked_causes"]}
            self.assertEqual(buckets["fs_sync_read"], 4)
            self.assertEqual(buckets["shader_gen_cpu"], 1)
            self.assertEqual(buckets["host_core0_non_guest"], 1)
            cadences = rep["hitches"]["periodic_cadences"]
            self.assertEqual(len(cadences), 1)
            self.assertAlmostEqual(cadences[0]["period_frames"], 645.0, delta=1.0)
            self.assertEqual(rep["perf"]["vsync_unlocked_windows"], 1)
            self.assertEqual(rep["perf"]["total_late_scenes"], 5)
            self.assertEqual(rep["spikes"]["worst_events"][0]["guest_top"], "00123456:68.2")
            self.assertEqual(rep["deko3d"]["raw_copies"], 0)
            text = triage.format_report(rep)
            self.assertIn("PERIODIC: fs_sync_read every ~645.0 frames", text)
            self.assertIn("guest_top=00123456:68.2", text)

    def test_single_window_perf_with_dkperf_not_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs = pathlib.Path(tmp) / "logs"
            logs.mkdir()
            (logs / "perf.txt").write_text(
                "host_frames=150 fps=60.0 drs=1 drs_scale=4.5 gx_holds=0 micro_17=0\n"
                "dkperf host_frames=150 gpu_ms=4.0 gpu_max_ms=5.0 late_scene_frames=0 early_tail_late=0\n"
            )
            rep = triage.analyze_logs_dir(logs)
            self.assertEqual(rep["perf"]["windows"], 1)
            self.assertEqual(rep["perf"]["drs_enabled"], 1)
            self.assertAlmostEqual(rep["perf"]["gpu_max_ms"], 5.0)

    def test_locked_60_visual_and_coop_jitter_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs = pathlib.Path(tmp) / "logs"
            logs.mkdir()
            (logs / "perf.txt").write_text(
                "host_frames=150 fps=60.0 step_frames=0 repeats=150 hold_2=0 repeat_fallbacks=0 interp_dropped=0 discontinuities=0 superseded_frames=0 late_steps=0\n"
                "host_frames=300 fps=60.0 step_frames=75 transitions=75 repeats=4 hold_2=3 repeat_fallbacks=2 interp_dropped=1 discontinuities=5 unmatched_no_camera=2 superseded_frames=1 late_steps=2 unmatched_cur=4.5\n"
            )
            (logs / "coop_probe.log").write_text(
                "COOP_PROBE f=120 p1=00000001 p2=00000002 st=2 sf=0 cf=0 cmax=145.5 cjmp=2 cjit=6\n"
            )
            rep = triage.analyze_logs_dir(logs)
            vj = rep["perf"]["visual_jitter"]
            # Paused window (step_frames=0) repeats=150 must NOT inflate gameplay_repeats.
            self.assertEqual(vj["gameplay_repeats"], 4)
            self.assertEqual(vj["hold_2p"], 3)
            self.assertEqual(vj["repeat_fallbacks"], 2)
            self.assertEqual(vj["discontinuities"], 5)
            self.assertAlmostEqual(vj["max_unmatched_cur"], 4.5)
            self.assertEqual(rep["coop_probe"]["cam_jump_events"], 2)
            self.assertEqual(rep["coop_probe"]["cam_jitter_flips"], 6)
            text = triage.format_report(rep)
            self.assertIn("Visual / Interpolation / Cadence Jitter", text)
            self.assertIn("jitter_flips=6", text)

    def test_markers_gpu_late_perf_coop_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp) / "before" / "logs"
            curr = pathlib.Path(tmp) / "after" / "logs"
            base.mkdir(parents=True)
            curr.mkdir(parents=True)
            (base / "perf.txt").write_text(
                "host_frames=300 fps=59.0 micro_17=12 micro_18_5=8 micro_20=5 micro_25=2 gpu_late=6 sync_fs_reads_live=3 "
                "step_frames=75 transitions=75 repeats=5 hold_2=4 interp_dropped=2 "
                "coop=1 coop_cam_steps=180 coop_cam_max=160.0 coop_cam_jumps=3 coop_cam_flips=9\n"
                "dkperf host_frames=300 gpu_ms=14.0 gpu_max_ms=18.2 late_scene_frames=10 early_tail_late=6\n"
            )
            (base / "stderr.log").write_text(
                "SM3DL_BOOT_MAIN patch_cache=miss patch_ms=140.0 plugin_ms=110.0\n"
                "SM3DL_BOOT stage=preparation_done ms=950\n"
            )
            (base / "hitches.txt").write_text(
                "session_start\n"
                "marker frame=10 t=0.200 event=stage detail=Field_A16\n"
                "gpu_late frame=20 t=0.400 dt_ms=16.6 gpu_ms=17.9 rt_ms=3.1 swap_ms=0.3 gx_ms=1.1 pacer_ms=2.0 kind=step drs=3.50 prepass=1 stage=Field_A16\n"
                "marker frame=50 t=0.900 event=settings_menu detail=open\n"
                "frame=60 t=1.100 dt_ms=19.2 late_ms=2.5 cause=render guest_ms=2.0 game_ms=2.5 rt_ms=1.2 gpu_ms=4.0 swap_ms=0.2 pacer_ms=14.5 kind=other drs=3.50 prepass=0\n"
            )
            (curr / "perf.txt").write_text(
                "host_frames=300 fps=60.0 micro_17=0 micro_18_5=0 micro_20=0 micro_25=0 gpu_late=0 sync_fs_reads_live=0 "
                "step_frames=75 transitions=75 repeats=0 hold_2=0 interp_dropped=0 "
                "coop=1 coop_cam_steps=180 coop_cam_max=22.5 coop_cam_jumps=0 coop_cam_flips=0\n"
                "dkperf host_frames=300 gpu_ms=9.5 gpu_max_ms=12.1 late_scene_frames=0 early_tail_late=0\n"
            )
            (curr / "stderr.log").write_text(
                "SM3DL_BOOT_MAIN patch_cache=hit patch_ms=1.5 plugin_ms=98.0\n"
                "SM3DL_BOOT stage=preparation_done ms=520\n"
            )
            (curr / "deko3d.txt").write_text(
                "shaders: read 24.7 MiB in 180 ms (137.2 MiB/s) [prefetched]\n"
            )
            (curr / "hitches.txt").write_text("session_start\n")

            rep_b = triage.analyze_logs_dir(base)
            rep_c = triage.analyze_logs_dir(curr)
            self.assertEqual(rep_b["hitches"]["gpu_late_count"], 1)
            self.assertEqual(rep_b["hitches"]["marker_count"], 2)
            self.assertEqual(rep_b["boot"]["boot_ms"], 950)
            self.assertEqual(rep_c["boot"]["boot_ms"], 520)
            self.assertTrue(rep_c["boot"]["shader_pack_prefetched"])
            self.assertEqual(rep_b["perf"]["sync_fs_reads_live"], 3)
            self.assertEqual(rep_c["perf"]["sync_fs_reads_live"], 0)
            screens = {s["screen"]: s for s in rep_b["hitches"]["by_screen"]}
            self.assertEqual(screens["Field_A16"]["gpu_late"], 1)
            self.assertEqual(screens["Field_A16[settings_menu]"]["hitches"], 1)
            self.assertEqual(rep_b["hitches"]["worst_events"][0]["bucket"], "pacer_wait")
            self.assertEqual(rep_b["perf"]["coop_cam"]["jump_events"], 3)
            self.assertEqual(rep_b["perf"]["coop_cam"]["jitter_flips"], 9)

            report_txt = triage.format_report(rep_c)
            self.assertIn("boot: prep_done=520ms", report_txt)
            self.assertIn("[prefetched]", report_txt)
            self.assertIn("sync_fs_live=0", report_txt)
            report_b_txt = triage.format_report(rep_b)
            self.assertIn("Breakdown by Screen / Marker", report_b_txt)
            self.assertIn("GPU-Late Frames", report_b_txt)
            self.assertIn("coop_cam(perf):", report_b_txt)

            cmp_rows = {r["metric"]: r for r in triage.build_comparison(rep_b, rep_c)}
            self.assertEqual(cmp_rows["boot_ms"]["delta"], -430)
            self.assertEqual(cmp_rows["boot_ms"]["status"], "BETTER")
            self.assertEqual(cmp_rows["sync_fs_reads_live"]["delta"], -3)
            self.assertEqual(cmp_rows["micro_17"]["delta"], -12)
            self.assertEqual(cmp_rows["micro_17"]["status"], "BETTER")
            self.assertEqual(cmp_rows["gpu_late"]["delta"], -6)
            self.assertEqual(cmp_rows["coop_cam_flips"]["delta"], -9)
            cmp_txt = triage.format_comparison(rep_b, rep_c)
            self.assertIn("Before vs After Delta", cmp_txt)
            self.assertIn("BETTER", cmp_txt)


if __name__ == "__main__":
    unittest.main()
