#!/usr/bin/env python3
"""Automated Starboard Switch/Ryujinx hardware log triage.

Slices the latest session from perf.txt, hitches.txt, spikes.txt, and
deko3d.txt in a logs directory, ranks every >16.7 ms spike root cause, detects
periodic hitch cadences (e.g. streaming audio or swapchain drain), and prints a
compact triage table (or JSON with --json).
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
from typing import Any


def parse_kv_line(line: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def as_float(d: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(d.get(key, default))
    except (TypeError, ValueError):
        return default


def as_int(d: dict[str, str], key: str, default: int = 0) -> int:
    try:
        return int(float(d.get(key, default)))
    except (TypeError, ValueError):
        return default


def slice_latest_session(text: str, markers: tuple[str, ...]) -> str:
    best = -1
    for m in markers:
        # Match at start of text or immediately after a newline so e.g.
        # "host_frames=150 " does not match inside "dkperf host_frames=150 ".
        idx = text.rfind("\n" + m)
        if idx >= 0:
            best = max(best, idx + 1)
        elif text.startswith(m):
            best = max(best, 0)
    return text[best:] if best >= 0 else text


def parse_perf(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {"present": False}
    raw = path.read_text(errors="replace")
    session = slice_latest_session(raw, ("session_start", "host_frames=150 "))
    perf_rows: list[dict[str, str]] = []
    dk_by_hf: dict[int, dict[str, str]] = {}
    for line in session.splitlines():
        if line.startswith("host_frames="):
            perf_rows.append(parse_kv_line(line))
        elif line.startswith("dkperf "):
            kv = parse_kv_line(line)
            dk_by_hf[as_int(kv, "host_frames")] = kv

    if not perf_rows:
        return {"present": True, "windows": 0}

    last = perf_rows[-1]
    prev_m = (0, 0, 0, 0)
    worst_windows: list[dict[str, Any]] = []
    vsync_unlocked_windows = 0
    max_gpu_ms = 0.0
    total_late_scenes = 0
    total_tail_late = 0
    max_plan_w = 0.0
    max_perf_w = 0.0
    drs_scales: list[float] = []
    # Locked-60 visual / interpolation / cadence jitter accumulators.
    jitter_totals = {
        "gameplay_repeats": 0,
        "hold_2p": 0,
        "repeat_fallbacks": 0,
        "interp_dropped": 0,
        "interp_reduced": 0,
        "discontinuities": 0,
        "unmatched_no_camera": 0,
        "superseded_frames": 0,
        "late_steps": 0,
        "cadence_switches": 0,
    }
    max_unmatched_cur = 0.0
    worst_jitter_windows: list[dict[str, Any]] = []
    coop_cam = {
        "present": False,
        "steps": 0,
        "max_step_delta": 0.0,
        "jump_events": 0,
        "jitter_flips": 0,
    }

    for row in perf_rows:
        hf = as_int(row, "host_frames")
        cur_m = (
            as_int(row, "micro_17"),
            as_int(row, "micro_18_5"),
            as_int(row, "micro_20"),
            as_int(row, "micro_25"),
        )
        dm = tuple(max(0, c - p) for c, p in zip(cur_m, prev_m))
        prev_m = cur_m
        if "vsync_clock" in row and as_int(row, "vsync_clock") == 0:
            vsync_unlocked_windows += 1
        drs_s = as_float(row, "drs_scale")
        if drs_s > 0.0:
            drs_scales.append(drs_s)
        plan_w = as_float(row, "plan_worker_ms")
        perf_w = as_float(row, "perf_writer_ms")
        max_plan_w = max(max_plan_w, plan_w)
        max_perf_w = max(max_perf_w, perf_w)

        step_frames = as_int(row, "step_frames")
        other_frames = as_int(row, "other_frames")
        transitions = as_int(row, "transitions")
        active_gameplay = step_frames > 0 or transitions > 0
        # Subtract intentional paused-menu reused scanouts (other_frames) so
        # only genuine unexpected duplicate-frame repeats in gameplay count.
        w_repeats = max(0, as_int(row, "repeats") - other_frames) if active_gameplay else 0
        w_hold_2p = as_int(row, "hold_2") + as_int(row, "hold_3") + as_int(row, "hold_4p")
        w_rfb = as_int(row, "repeat_fallbacks")
        w_idrop = as_int(row, "interp_dropped")
        w_ired = as_int(row, "interp_reduced")
        w_disc = as_int(row, "discontinuities")
        w_nocam = as_int(row, "unmatched_no_camera")
        w_sup = as_int(row, "superseded_frames")
        w_late_st = as_int(row, "late_steps")
        w_csw = as_int(row, "cadence_switches")
        w_unm_cur = as_float(row, "unmatched_cur") if transitions > 0 else 0.0
        max_unmatched_cur = max(max_unmatched_cur, w_unm_cur)
        if "coop_cam_steps" in row or "coop_cam_max" in row:
            coop_cam["present"] = True
            coop_cam["steps"] = max(coop_cam["steps"], as_int(row, "coop_cam_steps"))
            coop_cam["max_step_delta"] = max(
                coop_cam["max_step_delta"], as_float(row, "coop_cam_max")
            )
            coop_cam["jump_events"] = max(
                coop_cam["jump_events"], as_int(row, "coop_cam_jumps")
            )
            coop_cam["jitter_flips"] = max(
                coop_cam["jitter_flips"], as_int(row, "coop_cam_flips")
            )

        jitter_totals["gameplay_repeats"] += w_repeats
        jitter_totals["hold_2p"] += w_hold_2p
        jitter_totals["repeat_fallbacks"] += w_rfb
        jitter_totals["interp_dropped"] += w_idrop
        jitter_totals["interp_reduced"] += w_ired
        jitter_totals["discontinuities"] += w_disc
        jitter_totals["unmatched_no_camera"] += w_nocam
        jitter_totals["superseded_frames"] += w_sup
        jitter_totals["late_steps"] += w_late_st
        jitter_totals["cadence_switches"] += w_csw

        jscore = (
            w_hold_2p * 4 + w_rfb * 4 + w_idrop * 4 + w_disc * 3 +
            w_repeats * 2 + w_sup * 3 + w_late_st * 2 + w_nocam * 2 + w_ired
        )
        if jscore > 0:
            worst_jitter_windows.append({
                "hf": hf,
                "score": jscore,
                "repeats": w_repeats,
                "hold_2p": w_hold_2p,
                "repeat_fallbacks": w_rfb,
                "interp_dropped": w_idrop,
                "discontinuities": w_disc,
                "unmatched_no_camera": w_nocam,
                "superseded_frames": w_sup,
                "late_steps": w_late_st,
                "unmatched_cur": round(w_unm_cur, 2),
                "fps": as_float(row, "fps"),
            })

        dk = dk_by_hf.get(hf, {})
        gmax = as_float(dk, "gpu_max_ms")
        bmax = as_float(dk, "busy_max_ms")
        late_sc = as_int(dk, "late_scene_frames")
        tail_late = as_int(dk, "early_tail_late")
        max_gpu_ms = max(max_gpu_ms, gmax)
        total_late_scenes += late_sc
        total_tail_late += tail_late

        score = dm[3] * 10 + dm[2] * 5 + dm[1] * 3 + dm[0] * 2 + late_sc
        if score > 0 or gmax >= 15.0:
            worst_windows.append({
                "hf": hf,
                "score": score,
                "dm17": dm[0],
                "dm18_5": dm[1],
                "dm20": dm[2],
                "dm25": dm[3],
                "fps": as_float(row, "fps"),
                "guest_ms": as_float(row, "guest"),
                "gpu_avg_ms": as_float(dk, "gpu_ms", as_float(row, "gpu_ms_step")),
                "gpu_max_ms": gmax,
                "busy_max_ms": bmax,
                "late_sc": late_sc,
                "tail_late": tail_late,
                "rt_ms": as_float(row, "rt_ms_step"),
                "plan_w_ms": plan_w,
                "drs": drs_s,
            })

    worst_windows.sort(key=lambda w: (w["score"], w["gpu_max_ms"]), reverse=True)
    worst_jitter_windows.sort(key=lambda w: (w["score"], w["hold_2p"]), reverse=True)
    return {
        "present": True,
        "windows": len(perf_rows),
        "host_frames": as_int(last, "host_frames"),
        "micro_17": as_int(last, "micro_17"),
        "micro_18_5": as_int(last, "micro_18_5"),
        "micro_20": as_int(last, "micro_20"),
        "micro_25": as_int(last, "micro_25"),
        "gpu_late": as_int(last, "gpu_late"),
        "sync_fs_reads_live": as_int(last, "sync_fs_reads_live"),
        "drs_enabled": as_int(last, "drs"),
        "drs_min_seen": min(drs_scales) if drs_scales else 0.0,
        "drs_max_seen": max(drs_scales) if drs_scales else 0.0,
        "drs_downs": as_int(last, "drs_downs"),
        "drs_ups": as_int(last, "drs_ups"),
        "vsync_clock_last": as_int(last, "vsync_clock", -1),
        "vsync_resets": as_int(last, "vsync_resets"),
        "vsync_snap_max_us": as_int(last, "pacer_vsync_snap_max_us"),
        "vsync_unlocked_windows": vsync_unlocked_windows,
        "gx_holds": as_int(last, "gx_holds"),
        "guest_wait_drain_n": as_int(last, "guest_wait_drain_n"),
        "predecode_hit": as_int(last, "predecode_hit"),
        "predecode_miss": as_int(last, "predecode_miss"),
        "gpu_max_ms": round(max_gpu_ms, 2),
        "total_late_scenes": total_late_scenes,
        "total_tail_late": total_tail_late,
        "max_plan_worker_ms": round(max_plan_w, 2),
        "max_perf_writer_ms": round(max_perf_w, 2),
        "visual_jitter": {
            **jitter_totals,
            "max_unmatched_cur": round(max_unmatched_cur, 2),
            "worst_windows": worst_jitter_windows,
        },
        "coop_cam": coop_cam,
        "worst_windows": worst_windows,
    }


def classify_hitch(kv: dict[str, str]) -> tuple[str, float]:
    dt = as_float(kv, "dt_ms")
    if dt >= 2000.0:
        return ("home_or_sleep_pause", dt)
    guest = as_float(kv, "guest_ms")
    game = as_float(kv, "game_ms")
    host_non_guest = max(0.0, game - guest)
    shgen = as_float(kv, "shgen_ms")
    fs_ms = as_float(kv, "fs_ms")
    fs_bg = as_float(kv, "fs_bg_ms")
    tex_ms = as_float(kv, "tex_ms")
    prog_ms = as_float(kv, "prog_ms")
    plan_ms = as_float(kv, "plan_ms")
    gx_ms = as_float(kv, "gx_ms")
    rt_ms = as_float(kv, "rt_ms")
    gpu_ms = as_float(kv, "gpu_ms")
    swap_ms = as_float(kv, "swap_ms")
    pacer_ms = as_float(kv, "pacer_ms", -1.0)
    tail_late = as_int(kv, "tail_late")

    candidates = [
        ("fs_sync_read", fs_ms),
        ("shader_gen_cpu", shgen),
        ("host_core0_non_guest", host_non_guest if host_non_guest >= 10.0 else 0.0),
        ("program_load", prog_ms),
        ("texture_upload", tex_ms),
        ("plan_consumer_stall", plan_ms),
        ("swap_or_acquire", swap_ms if swap_ms >= 8.0 else 0.0),
        ("gx_frontend", gx_ms if gx_ms >= 8.0 else 0.0),
        ("guest_logic", guest if guest >= 16.0 else 0.0),
        ("gpu_bound", gpu_ms if (gpu_ms >= 14.5 or (tail_late == 1 and gpu_ms >= 12.0)) else 0.0),
        ("render_thread", rt_ms if rt_ms >= 10.0 else 0.0),
        ("fs_bg_read", fs_bg if fs_bg >= 10.0 else 0.0),
        (
            "pacer_wait",
            pacer_ms if (pacer_ms >= 12.0 and rt_ms < 5.0 and swap_ms < 5.0 and gpu_ms < 13.0) else 0.0,
        ),
    ]
    best_name, best_val = max(candidates, key=lambda x: x[1])
    if best_val < 4.0:
        return (f"other({kv.get('cause', '?')})", dt)
    return (best_name, best_val)


def detect_periodic_cadences(frames_by_bucket: dict[str, list[int]]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for bucket, frames in frames_by_bucket.items():
        if len(frames) < 4:
            continue
        ordered = sorted(frames)
        diffs = [b - a for a, b in zip(ordered, ordered[1:]) if 20 <= (b - a) <= 5000]
        if len(diffs) < 3:
            continue
        # Cluster diffs within +-5 frames.
        bins: collections.Counter[int] = collections.Counter()
        for d in diffs:
            bins[round(d / 5) * 5] += 1
        period, count = bins.most_common(1)[0]
        if count >= 3:
            exact = [d for d in diffs if abs(d - period) <= 6]
            avg_period = sum(exact) / len(exact)
            findings.append({
                "bucket": bucket,
                "period_frames": round(avg_period, 1),
                "period_seconds": round(avg_period / 60.0, 2),
                "occurrences": count + 1,
            })
    return findings


def parse_hitches(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {"present": False}
    raw = path.read_text(errors="replace")
    session = slice_latest_session(raw, ("session_start",))
    events: list[dict[str, Any]] = []
    gpu_late_events: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    thin_frames = 0
    buckets: dict[str, dict[str, Any]] = {}
    frames_by_bucket: dict[str, list[int]] = collections.defaultdict(list)
    by_screen_map: dict[str, dict[str, Any]] = {}

    cur_stage = "unknown"
    cur_mode = ""
    cur_settings = "closed"
    cur_overlay = "closed"

    def resolve_screen(kv_stage: str = "") -> str:
        stage = kv_stage if kv_stage else cur_stage
        if cur_settings == "open":
            return f"{stage}[settings_menu]"
        if cur_mode and cur_mode not in ("gameplay", "solo", "none"):
            return f"{stage}[{cur_mode}]"
        if cur_overlay == "open":
            return f"{stage}[title_overlay]"
        return stage

    def touch_screen(screen: str) -> dict[str, Any]:
        return by_screen_map.setdefault(
            screen,
            {
                "screen": screen,
                "hitches": 0,
                "gpu_late": 0,
                "max_dt_ms": 0.0,
                "max_gpu_ms": 0.0,
                "causes": collections.Counter(),
            },
        )

    for line in session.splitlines():
        if line.startswith("thin_frame "):
            thin_frames += 1
            continue
        if line.startswith("marker "):
            kv = parse_kv_line(line)
            ev = kv.get("event", "")
            detail = kv.get("detail", "")
            if ev == "stage":
                cur_stage = detail if detail and detail != "none" else "unknown"
            elif ev == "mode":
                cur_mode = detail
            elif ev == "settings_menu":
                cur_settings = detail
            elif ev == "title_overlay":
                cur_overlay = detail
            markers.append({
                "frame": as_int(kv, "frame"),
                "t": as_float(kv, "t"),
                "event": ev,
                "detail": detail,
            })
            continue
        if line.startswith("gpu_late "):
            kv = parse_kv_line(line)
            frame = as_int(kv, "frame")
            dt = as_float(kv, "dt_ms")
            gpu_ms = as_float(kv, "gpu_ms")
            stage = kv.get("stage", "")
            screen = resolve_screen(stage)
            sc = touch_screen(screen)
            sc["gpu_late"] += 1
            sc["max_gpu_ms"] = max(sc["max_gpu_ms"], gpu_ms)
            gpu_late_events.append({
                "frame": frame,
                "t": as_float(kv, "t"),
                "dt_ms": dt,
                "gpu_ms": gpu_ms,
                "rt_ms": as_float(kv, "rt_ms"),
                "swap_ms": as_float(kv, "swap_ms"),
                "pacer_ms": as_float(kv, "pacer_ms", -1.0),
                "gx_ms": as_float(kv, "gx_ms"),
                "drs": as_float(kv, "drs"),
                "prepass": as_int(kv, "prepass", -1),
                "kind": kv.get("kind", ""),
                "stage": stage or cur_stage,
                "screen": screen,
            })
            continue
        if not line.startswith("frame="):
            continue
        kv = parse_kv_line(line)
        frame = as_int(kv, "frame")
        dt = as_float(kv, "dt_ms")
        stage = kv.get("stage", "")
        screen = resolve_screen(stage)
        bucket, phase_ms = classify_hitch(kv)
        frames_by_bucket[bucket].append(frame)
        b = buckets.setdefault(bucket, {
            "count": 0,
            "total_dt_ms": 0.0,
            "max_dt_ms": 0.0,
            "max_phase_ms": 0.0,
            "sample_frames": [],
        })
        b["count"] += 1
        b["total_dt_ms"] += dt
        b["max_dt_ms"] = max(b["max_dt_ms"], dt)
        b["max_phase_ms"] = max(b["max_phase_ms"], phase_ms)
        if len(b["sample_frames"]) < 5:
            b["sample_frames"].append(frame)
        sc = touch_screen(screen)
        sc["hitches"] += 1
        sc["max_dt_ms"] = max(sc["max_dt_ms"], dt)
        sc["max_gpu_ms"] = max(sc["max_gpu_ms"], as_float(kv, "gpu_ms"))
        sc["causes"][bucket] += 1
        events.append({
            "frame": frame,
            "dt_ms": dt,
            "bucket": bucket,
            "phase_ms": round(phase_ms, 2),
            "cause": kv.get("cause", ""),
            "guest_ms": as_float(kv, "guest_ms"),
            "game_ms": as_float(kv, "game_ms"),
            "rt_ms": as_float(kv, "rt_ms"),
            "gpu_ms": as_float(kv, "gpu_ms"),
            "pacer_ms": as_float(kv, "pacer_ms", -1.0),
            "fs_ms": as_float(kv, "fs_ms"),
            "fs_kb": as_int(kv, "fs_kb"),
            "shgen_ms": as_float(kv, "shgen_ms"),
            "gx_ms": as_float(kv, "gx_ms"),
            "plan_ms": as_float(kv, "plan_ms"),
            "prog_new": as_int(kv, "prog_new"),
            "drs": as_float(kv, "drs"),
            "prepass": as_int(kv, "prepass", -1),
            "kind": kv.get("kind", ""),
            "tail_late": as_int(kv, "tail_late"),
            "stage": stage or cur_stage,
            "screen": screen,
            "guest_top": kv.get("guest_top", ""),
            "svc_top": kv.get("svc_top", ""),
        })

    ranked = sorted(
        ({"bucket": k, **v} for k, v in buckets.items()),
        key=lambda x: (x["total_dt_ms"], x["max_dt_ms"]),
        reverse=True,
    )
    by_screen = sorted(
        (
            {
                "screen": item["screen"],
                "hitches": item["hitches"],
                "gpu_late": item["gpu_late"],
                "max_dt_ms": round(item["max_dt_ms"], 1),
                "max_gpu_ms": round(item["max_gpu_ms"], 1),
                "top_causes": dict(item["causes"].most_common(3)),
            }
            for item in by_screen_map.values()
        ),
        key=lambda x: (x["hitches"] + x["gpu_late"], x["max_dt_ms"], x["max_gpu_ms"]),
        reverse=True,
    )
    events.sort(key=lambda e: e["dt_ms"], reverse=True)
    gpu_late_events.sort(key=lambda e: e["gpu_ms"], reverse=True)
    return {
        "present": True,
        "count": len(events),
        "gpu_late_count": len(gpu_late_events),
        "marker_count": len(markers),
        "thin_frames": thin_frames,
        "ranked_causes": ranked,
        "by_screen": by_screen,
        "markers": markers,
        "periodic_cadences": detect_periodic_cadences(frames_by_bucket),
        "worst_events": events,
        "worst_gpu_late": gpu_late_events,
    }


def parse_spikes(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {"present": False}
    raw = path.read_text(errors="replace")
    session = slice_latest_session(raw, ("session_start",))
    by_stage: collections.Counter[str] = collections.Counter()
    refreshes_by_stage: collections.Counter[str] = collections.Counter()
    events: list[dict[str, Any]] = []
    frames_by_stage: dict[str, list[int]] = collections.defaultdict(list)

    for line in session.splitlines():
        if not line.startswith("spike "):
            continue
        kv = parse_kv_line(line)
        stage = kv.get("stage", "?")
        host = as_int(kv, "host")
        refs = as_int(kv, "refreshes", 1)
        exp = max(1, as_int(kv, "expected", 1))
        lost = max(0, refs - exp)
        by_stage[stage] += 1
        refreshes_by_stage[stage] += lost
        frames_by_stage[f"spike:{stage}"].append(host)
        events.append({
            "host": host,
            "stage": stage,
            "kind": kv.get("kind", ""),
            "refreshes": refs,
            "guest_ms": as_float(kv, "guest_ms"),
            "game_ms": as_float(kv, "game_ms"),
            "render_ms": as_float(kv, "render_ms"),
            "gpu_ms": as_float(kv, "gpu_ms"),
            "pacer_ms": as_float(kv, "pacer_ms"),
            "top": kv.get("top", "-"),
            "top_ms": as_float(kv, "top_ms"),
            "ctx": kv.get("ctx", "-"),
            "guest_top": kv.get("guest_top", ""),
            "svc_top": kv.get("svc_top", ""),
        })

    events.sort(key=lambda e: (e["refreshes"], max(e["game_ms"], e["gpu_ms"], e["render_ms"])), reverse=True)
    return {
        "present": True,
        "count": len(events),
        "by_stage": dict(by_stage),
        "lost_refreshes_by_stage": dict(refreshes_by_stage),
        "periodic_cadences": detect_periodic_cadences(frames_by_stage),
        "worst_events": events,
    }


def parse_deko3d(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {"present": False}
    raw = path.read_text(errors="replace")
    session = slice_latest_session(raw, ("deko3d:", "Deko3D", "shaders: fragment"))
    res: dict[str, Any] = {"present": True}
    for m in re.finditer(r"stages vertex=(\d+) fragment=(\d+) loaded=(\d+) missing=(\d+)", session):
        res["vertex_stages"] = int(m.group(1))
        res["fragment_stages"] = int(m.group(2))
        res["loaded_stages"] = int(m.group(3))
        res["missing_stages"] = int(m.group(4))
    for m in re.finditer(r"compiled on the console (\d+) \((\d+) ms in all.*read from the card (\d+), draws skipped while compiling (\d+)", session):
        res["console_compiles"] = int(m.group(1))
        res["console_compile_ms"] = int(m.group(2))
        res["card_shader_reads"] = int(m.group(3))
        res["draws_skipped_compiling"] = int(m.group(4))
    for m in re.finditer(r"raw_copies=(\d+) derived=(\d+).*alpha_zero_drop_draws=(\d+) depth_only_draws=(\d+)", session):
        res["raw_copies"] = int(m.group(1))
        res["derived_textures"] = int(m.group(2))
        res["alpha_zero_drop_draws"] = int(m.group(3))
        res["depth_only_draws"] = int(m.group(4))
    for m in re.finditer(r"textures created=(\d+) evicted=(\d+) live=(\d+) MiB predecoded=(\d+).*failures=(\d+)", session):
        res["textures_created"] = int(m.group(1))
        res["textures_evicted"] = int(m.group(2))
        res["textures_live_mib"] = int(m.group(3))
        res["textures_predecoded"] = int(m.group(4))
        res["texture_failures"] = int(m.group(5))
    return res


def parse_coop_probe(logs_dir: pathlib.Path) -> dict[str, Any]:
    candidates = [
        logs_dir / "coop_probe.log",
        logs_dir / "sm3dl_native_game.log",
        logs_dir.parent / "ryujinx.log",
    ]
    probe_lines: list[str] = []
    source = ""
    for p in candidates:
        if not p.is_file():
            continue
        for line in p.read_text(errors="replace").splitlines():
            idx = line.find("COOP_PROBE ")
            if idx >= 0:
                probe_lines.append(line[idx:])
        if probe_lines:
            source = str(p)
            break
    if not probe_lines:
        return {"present": False}
    last = parse_kv_line(probe_lines[-1])
    return {
        "present": True,
        "source": source,
        "samples": len(probe_lines),
        "cam_max_step_delta": as_float(last, "cmax"),
        "cam_jump_events": as_int(last, "cjmp"),
        "cam_jitter_flips": as_int(last, "cjit"),
        "scope_faults": as_int(last, "sf"),
        "chain_faults": as_int(last, "cf"),
    }


def parse_boot(logs_dir: pathlib.Path) -> dict[str, Any]:
    stages: dict[str, int] = {}
    patch_cache = ""
    patch_ms = 0.0
    plugin_ms = 0.0
    shader_pack_ms = 0.0
    shader_pack_prefetched = False

    for bp in (logs_dir.parent / "boot-status.txt", logs_dir / "boot-status.txt"):
        if not bp.is_file():
            continue
        for line in bp.read_text(errors="replace").splitlines():
            if line.startswith("timeline_ms="):
                for tok in line.split("=", 1)[1].split():
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        if v.isdigit():
                            stages[k] = int(v)
        if stages:
            break

    stderr_path = logs_dir / "stderr.log"
    if stderr_path.is_file():
        for line in stderr_path.read_text(errors="replace").splitlines():
            m = re.search(r"\bSM3DL_BOOT\s+stage=([^\s]+)\s+ms=(\d+)", line)
            if m:
                stages[m.group(1)] = int(m.group(2))
            m2 = re.search(
                r"\bSM3DL_BOOT_MAIN\s+patch_cache=([^\s]+)\s+patch_ms=([0-9.]+)\s+plugin_ms=([0-9.]+)",
                line,
            )
            if m2:
                patch_cache = m2.group(1)
                patch_ms = float(m2.group(2))
                plugin_ms = float(m2.group(3))

    dk_path = logs_dir / "deko3d.txt"
    if dk_path.is_file():
        for line in dk_path.read_text(errors="replace").splitlines():
            m = re.search(r"shaders: read [0-9.]+ MiB in ([0-9.]+) ms[^\n]*", line)
            if m:
                shader_pack_ms = float(m.group(1))
                shader_pack_prefetched = "[prefetched]" in line

    boot_ms = stages.get("preparation_done", stages.get("runtime_loop", 0))
    if not stages and not patch_cache and shader_pack_ms == 0.0:
        return {"present": False}
    return {
        "present": True,
        "boot_ms": int(boot_ms),
        "stages": stages,
        "patch_cache": patch_cache,
        "patch_ms": round(patch_ms, 1),
        "plugin_ms": round(plugin_ms, 1),
        "shader_pack_ms": round(shader_pack_ms, 1),
        "shader_pack_prefetched": shader_pack_prefetched,
    }


def analyze_logs_dir(logs_dir: pathlib.Path) -> dict[str, Any]:
    if (logs_dir / "logs").is_dir() and not (logs_dir / "perf.txt").is_file():
        logs_dir = logs_dir / "logs"
    return {
        "logs_dir": str(logs_dir),
        "boot": parse_boot(logs_dir),
        "perf": parse_perf(logs_dir / "perf.txt"),
        "hitches": parse_hitches(logs_dir / "hitches.txt"),
        "spikes": parse_spikes(logs_dir / "spikes.txt"),
        "deko3d": parse_deko3d(logs_dir / "deko3d.txt"),
        "coop_probe": parse_coop_probe(logs_dir),
    }


def format_report(report: dict[str, Any], top_n: int = 8) -> str:
    lines: list[str] = []
    lines.append(f"=== Starboard Hardware Log Triage: {report['logs_dir']} ===")
    b = report.get("boot") or {}
    if b.get("present"):
        extra = ""
        if b.get("patch_cache"):
            extra += f" patch_cache={b['patch_cache']}({b['patch_ms']:.1f}ms) plugin={b['plugin_ms']:.1f}ms"
        if b.get("shader_pack_ms", 0.0) > 0.0:
            pf = " [prefetched]" if b.get("shader_pack_prefetched") else ""
            extra += f" shader_pack={b['shader_pack_ms']:.0f}ms{pf}"
        lines.append(f"boot: prep_done={b.get('boot_ms', 0)}ms{extra}")
    p = report["perf"]
    if p.get("present") and p.get("windows", 0) > 0:
        lines.append(
            f"perf: frames={p['host_frames']} ({p['windows']} win) "
            f"micro>=17={p['micro_17']} >=18.5={p['micro_18_5']} >=20={p['micro_20']} >=25={p['micro_25']} | "
            f"gpu_max={p['gpu_max_ms']:.2f}ms late_sc={p['total_late_scenes']} tail_late={p['total_tail_late']}"
        )
        lines.append(
            f"state: drs={p['drs_enabled']} ({p['drs_min_seen']:.2f}..{p['drs_max_seen']:.2f} downs={p['drs_downs']} ups={p['drs_ups']}) | "
            f"vsync_last={p['vsync_clock_last']} resets={p['vsync_resets']} unlocked_win={p['vsync_unlocked_windows']} snap_max={p['vsync_snap_max_us']}us | "
            f"gx_holds={p['gx_holds']} drain={p['guest_wait_drain_n']} sync_fs_live={p.get('sync_fs_reads_live', 0)} "
            f"plan_w_max={p['max_plan_worker_ms']:.2f}ms perf_w_max={p['max_perf_writer_ms']:.1f}ms"
        )
    dk = report["deko3d"]
    if dk.get("present") and "loaded_stages" in dk:
        lines.append(
            f"deko3d: stages v={dk.get('vertex_stages', 0)} f={dk.get('fragment_stages', 0)} loaded={dk.get('loaded_stages', 0)} missing={dk.get('missing_stages', 0)} | "
            f"console_compiles={dk.get('console_compiles', 0)} ({dk.get('console_compile_ms', 0)}ms) card_reads={dk.get('card_shader_reads', 0)} | "
            f"raw_copies={dk.get('raw_copies', 0)} derived={dk.get('derived_textures', 0)} tex_fail={dk.get('texture_failures', 0)}"
        )

    h = report["hitches"]
    if h.get("present") and h.get("by_screen"):
        has_named_screens = any(s["screen"] != "unknown" for s in h["by_screen"])
        if has_named_screens or h.get("gpu_late_count", 0) > 0:
            lines.append(
                f"--- Breakdown by Screen / Marker (markers={h.get('marker_count', 0)}, "
                f"gpu_late={h.get('gpu_late_count', 0)}) ---"
            )
            for sc in h["by_screen"][:top_n]:
                cause_str = ", ".join(f"{k}={v}" for k, v in sc["top_causes"].items()) or "-"
                lines.append(
                    f"  {sc['screen']:30s} hitches={sc['hitches']:3d} gpu_late={sc['gpu_late']:3d} "
                    f"max_dt={sc['max_dt_ms']:5.1f}ms max_gpu={sc['max_gpu_ms']:5.1f}ms causes=[{cause_str}]"
                )
    if h.get("present") and h.get("gpu_late_count", 0) > 0:
        lines.append(f"--- Top {min(top_n, len(h['worst_gpu_late']))} GPU-Late Frames (locked-60 visual lag) ---")
        for gl in h["worst_gpu_late"][:top_n]:
            extra = ""
            if gl["drs"] > 0.0:
                extra += f" drs={gl['drs']:.2f}"
            if gl["prepass"] >= 0:
                extra += f" prepass={gl['prepass']}"
            if gl["kind"]:
                extra += f" kind={gl['kind']}"
            lines.append(
                f"  f={gl['frame']:6d} dt={gl['dt_ms']:4.1f}ms gpu={gl['gpu_ms']:5.1f}ms "
                f"rt={gl['rt_ms']:4.1f} swap={gl['swap_ms']:4.1f} gx={gl['gx_ms']:.1f}{extra} [{gl['screen']}]"
            )
    if h.get("present") and h.get("count", 0) > 0:
        lines.append(f"--- Ranked Hitch Causes (n={h['count']}, thin_frames={h['thin_frames']}) ---")
        for item in h["ranked_causes"][:top_n]:
            frames = ",".join(str(f) for f in item["sample_frames"])
            lines.append(
                f"  {item['bucket']:22s} n={item['count']:3d}  max_dt={item['max_dt_ms']:6.1f}ms  "
                f"max_phase={item['max_phase_ms']:6.1f}ms  sum_dt={item['total_dt_ms']:7.1f}ms  frames=[{frames}]"
            )
        for cad in h.get("periodic_cadences", []):
            lines.append(
                f"  PERIODIC: {cad['bucket']} every ~{cad['period_frames']} frames "
                f"(~{cad['period_seconds']}s, {cad['occurrences']}x)"
            )
        lines.append(f"--- Top {min(top_n, len(h['worst_events']))} Individual Hitches ---")
        for ev in h["worst_events"][:top_n]:
            extra = ""
            if ev.get("pacer_ms", -1.0) >= 0.0:
                extra += f" pacer={ev['pacer_ms']:.2f}"
            if ev.get("kind"):
                extra += f" kind={ev['kind']}"
            if ev.get("drs", 0.0) > 0.0:
                extra += f" drs={ev['drs']:.2f}"
            if ev.get("screen") and ev["screen"] != "unknown":
                extra += f" screen={ev['screen']}"
            if ev.get("guest_top"):
                extra += f" guest_top={ev['guest_top']}"
            if ev.get("svc_top"):
                extra += f" svc_top={ev['svc_top']}"
            lines.append(
                f"  f={ev['frame']:6d} dt={ev['dt_ms']:5.1f}ms [{ev['bucket']}] "
                f"guest={ev['guest_ms']:.1f} game={ev['game_ms']:.1f} rt={ev['rt_ms']:.1f} gpu={ev['gpu_ms']:.1f} "
                f"fs={ev['fs_ms']:.1f}({ev['fs_kb']}k) shgen={ev['shgen_ms']:.1f} plan={ev['plan_ms']:.1f} gx={ev['gx_ms']:.1f}{extra}"
            )

    sp = report["spikes"]
    if sp.get("present") and sp.get("count", 0) > 0:
        stage_str = " ".join(f"{k}={v}(-{sp['lost_refreshes_by_stage'].get(k, 0)}ref)" for k, v in sorted(sp["by_stage"].items()))
        lines.append(f"--- Frame Spikes (n={sp['count']}: {stage_str}) ---")
        for cad in sp.get("periodic_cadences", []):
            lines.append(
                f"  PERIODIC: {cad['bucket']} every ~{cad['period_frames']} frames "
                f"(~{cad['period_seconds']}s, {cad['occurrences']}x)"
            )
        for ev in sp["worst_events"][:top_n]:
            extra = ""
            if ev["guest_top"]:
                extra += f" guest_top={ev['guest_top']}"
            if ev["svc_top"]:
                extra += f" svc_top={ev['svc_top']}"
            lines.append(
                f"  host={ev['host']:6d} ref={ev['refreshes']} stage={ev['stage']:6s} "
                f"guest={ev['guest_ms']:6.2f} game={ev['game_ms']:6.2f} ren={ev['render_ms']:5.2f} "
                f"gpu={ev['gpu_ms']:5.2f} pacer={ev['pacer_ms']:5.2f} top={ev['top']}({ev['top_ms']:.1f}) ctx={ev['ctx']}{extra}"
            )

    if p.get("present") and p.get("worst_windows"):
        lines.append(f"--- Top {min(top_n, len(p['worst_windows']))} Perf/GPU Windows ---")
        for w in p["worst_windows"][:top_n]:
            lines.append(
                f"  hf={w['hf']:6d} +m17={w['dm17']:2d} +m20={w['dm20']:2d} +m25={w['dm25']:2d} "
                f"fps={w['fps']:5.2f} gpu={w['gpu_avg_ms']:5.2f}/{w['gpu_max_ms']:5.2f}ms "
                f"late_sc={w['late_sc']:3d} tail_late={w['tail_late']:3d} rt={w['rt_ms']:4.2f} plan_w={w['plan_w_ms']:4.2f} drs={w['drs']:.2f}"
            )

    vj = p.get("visual_jitter") if p.get("present") else None
    cp = report.get("coop_probe") or {}
    cc = p.get("coop_cam") if p.get("present") else None
    has_coop = bool(cp.get("present") or (cc and cc.get("present")))
    if vj and (
        vj["hold_2p"] or vj["gameplay_repeats"] or vj["repeat_fallbacks"] or
        vj["interp_dropped"] or vj["discontinuities"] or vj["superseded_frames"] or
        vj["late_steps"] or vj["unmatched_no_camera"] or has_coop
    ):
        lines.append(
            "--- Visual / Interpolation / Cadence Jitter (locked-60 judder check) ---"
        )
        lines.append(
            f"  totals: hold_2p={vj['hold_2p']} gp_repeats={vj['gameplay_repeats']} "
            f"repeat_fb={vj['repeat_fallbacks']} interp_drop={vj['interp_dropped']} "
            f"interp_red={vj['interp_reduced']} disc={vj['discontinuities']} "
            f"unm_nocam={vj['unmatched_no_camera']} sup={vj['superseded_frames']} "
            f"late_st={vj['late_steps']} cad_sw={vj['cadence_switches']} "
            f"max_unm_cur={vj['max_unmatched_cur']:.2f}"
        )
        if cp.get("present"):
            lines.append(
                f"  coop_cam(probe): samples={cp['samples']} max_step={cp['cam_max_step_delta']:.1f} "
                f"jumps={cp['cam_jump_events']} jitter_flips={cp['cam_jitter_flips']} "
                f"sf={cp['scope_faults']} cf={cp['chain_faults']}"
            )
        elif cc and cc.get("present"):
            lines.append(
                f"  coop_cam(perf): steps={cc['steps']} max_step={cc['max_step_delta']:.1f} "
                f"jumps={cc['jump_events']} jitter_flips={cc['jitter_flips']}"
            )
        for jw in vj["worst_windows"][:top_n]:
            lines.append(
                f"  hf={jw['hf']:6d} fps={jw['fps']:5.2f} hold2p={jw['hold_2p']:3d} "
                f"rep={jw['repeats']:3d} rfb={jw['repeat_fallbacks']:2d} drop={jw['interp_dropped']:2d} "
                f"disc={jw['discontinuities']:2d} sup={jw['superseded_frames']:2d} "
                f"late_st={jw['late_steps']:2d} unm_cur={jw['unmatched_cur']:.2f}"
            )
    return "\n".join(lines)


def build_comparison(baseline: dict[str, Any], current: dict[str, Any]) -> list[dict[str, Any]]:
    def metric_val(rep: dict[str, Any], key: str) -> float:
        b_info = rep.get("boot") or {}
        p = rep.get("perf") or {}
        h = rep.get("hitches") or {}
        sp = rep.get("spikes") or {}
        dk = rep.get("deko3d") or {}
        vj = p.get("visual_jitter") or {}
        cp = rep.get("coop_probe") or {}
        cc = p.get("coop_cam") or {}
        lookup = {
            "boot_ms": b_info.get("boot_ms", 0),
            "sync_fs_reads_live": p.get("sync_fs_reads_live", 0),
            "micro_17": p.get("micro_17", 0),
            "micro_18_5": p.get("micro_18_5", 0),
            "micro_20": p.get("micro_20", 0),
            "micro_25": p.get("micro_25", 0),
            "hitches": h.get("count", 0),
            "gpu_late": max(int(p.get("gpu_late", 0)), int(h.get("gpu_late_count", 0))),
            "spikes": sp.get("count", 0),
            "gpu_max_ms": p.get("gpu_max_ms", 0.0),
            "late_scenes": p.get("total_late_scenes", 0),
            "tail_late": p.get("total_tail_late", 0),
            "vsync_resets": p.get("vsync_resets", 0),
            "vsync_unlocked_win": p.get("vsync_unlocked_windows", 0),
            "raw_copies": dk.get("raw_copies", 0),
            "console_compiles": dk.get("console_compiles", 0),
            "hold_2p": vj.get("hold_2p", 0),
            "gp_repeats": vj.get("gameplay_repeats", 0),
            "interp_drop": vj.get("interp_dropped", 0),
            "discontinuities": vj.get("discontinuities", 0),
            "coop_cam_jumps": cp.get("cam_jump_events", cc.get("jump_events", 0)),
            "coop_cam_flips": cp.get("cam_jitter_flips", cc.get("jitter_flips", 0)),
        }
        return float(lookup.get(key, 0.0))

    specs = [
        ("boot_ms", "boot_prep_ms", False),
        ("sync_fs_reads_live", "sync_fs_reads_live", False),
        ("micro_17", "micro>=17.0ms", False),
        ("micro_18_5", "micro>=18.5ms", False),
        ("micro_20", "micro>=20.0ms", False),
        ("micro_25", "micro>=25.0ms", False),
        ("hitches", "hitches_logged", False),
        ("gpu_late", "gpu_late_events", False),
        ("spikes", "frame_spikes", False),
        ("gpu_max_ms", "gpu_max_ms", True),
        ("late_scenes", "dk_late_scenes", False),
        ("tail_late", "dk_tail_late", False),
        ("vsync_resets", "vsync_resets", False),
        ("raw_copies", "dk_raw_copies", False),
        ("console_compiles", "console_compiles", False),
        ("hold_2p", "jitter_hold_2p", False),
        ("gp_repeats", "jitter_gp_repeats", False),
        ("interp_drop", "jitter_interp_drop", False),
        ("discontinuities", "jitter_disc", False),
        ("coop_cam_jumps", "coop_cam_jumps", False),
        ("coop_cam_flips", "coop_cam_flips", False),
    ]
    rows: list[dict[str, Any]] = []
    for key, label, is_float in specs:
        b = metric_val(baseline, key)
        c = metric_val(current, key)
        if (key.startswith("coop_") or key in ("boot_ms", "sync_fs_reads_live")) and b == 0.0 and c == 0.0:
            continue
        delta = c - b
        status = "SAME" if abs(delta) < 1e-6 else ("BETTER" if delta < 0.0 else "WORSE")
        rows.append({
            "metric": key,
            "label": label,
            "baseline": round(b, 2) if is_float else int(round(b)),
            "current": round(c, 2) if is_float else int(round(c)),
            "delta": round(delta, 2) if is_float else int(round(delta)),
            "is_float": is_float,
            "status": status,
        })
    return rows


def format_comparison(baseline: dict[str, Any], current: dict[str, Any]) -> str:
    rows = build_comparison(baseline, current)
    lines = [
        f"=== Before vs After Delta ({baseline['logs_dir']} -> {current['logs_dir']}) ==="
    ]
    for r in rows:
        if r["is_float"]:
            lines.append(
                f"  {r['label']:20s} {r['baseline']:7.2f} -> {r['current']:7.2f}  "
                f"({r['delta']:+7.2f})  [{r['status']}]"
            )
        else:
            lines.append(
                f"  {r['label']:20s} {r['baseline']:7d} -> {r['current']:7d}  "
                f"({r['delta']:+7d})  [{r['status']}]"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Triage Starboard Switch/Ryujinx hardware logs.")
    ap.add_argument("logs_dir", type=pathlib.Path, help="Path to logs/ directory (or parent dir containing logs/)")
    ap.add_argument("--top", type=int, default=8, help="Max rows per ranked section (default: 8)")
    ap.add_argument("--compare", type=pathlib.Path, default=None,
                    help="Optional baseline logs/ directory for a before/after delta table")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of formatted text")
    args = ap.parse_args(argv)
    if not args.logs_dir.exists():
        print(f"error: path does not exist: {args.logs_dir}", file=sys.stderr)
        return 2
    report = analyze_logs_dir(args.logs_dir)
    baseline = None
    if args.compare is not None:
        if not args.compare.exists():
            print(f"error: baseline path does not exist: {args.compare}", file=sys.stderr)
            return 2
        baseline = analyze_logs_dir(args.compare)
        report["comparison"] = build_comparison(baseline, report)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report, top_n=args.top))
        if baseline is not None:
            print()
            print(format_comparison(baseline, report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
