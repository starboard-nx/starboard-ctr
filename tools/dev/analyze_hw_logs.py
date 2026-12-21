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
        ("gpu_bound", gpu_ms if gpu_ms >= 14.5 else 0.0),
        ("render_thread", rt_ms if rt_ms >= 10.0 else 0.0),
        ("fs_bg_read", fs_bg if fs_bg >= 10.0 else 0.0),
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
    thin_frames = 0
    buckets: dict[str, dict[str, Any]] = {}
    frames_by_bucket: dict[str, list[int]] = collections.defaultdict(list)

    for line in session.splitlines():
        if line.startswith("thin_frame "):
            thin_frames += 1
            continue
        if not line.startswith("frame="):
            continue
        kv = parse_kv_line(line)
        frame = as_int(kv, "frame")
        dt = as_float(kv, "dt_ms")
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
            "fs_ms": as_float(kv, "fs_ms"),
            "fs_kb": as_int(kv, "fs_kb"),
            "shgen_ms": as_float(kv, "shgen_ms"),
            "gx_ms": as_float(kv, "gx_ms"),
            "plan_ms": as_float(kv, "plan_ms"),
            "prog_new": as_int(kv, "prog_new"),
        })

    ranked = sorted(
        ({"bucket": k, **v} for k, v in buckets.items()),
        key=lambda x: (x["total_dt_ms"], x["max_dt_ms"]),
        reverse=True,
    )
    events.sort(key=lambda e: e["dt_ms"], reverse=True)
    return {
        "present": True,
        "count": len(events),
        "thin_frames": thin_frames,
        "ranked_causes": ranked,
        "periodic_cadences": detect_periodic_cadences(frames_by_bucket),
        "worst_events": events,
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


def analyze_logs_dir(logs_dir: pathlib.Path) -> dict[str, Any]:
    if (logs_dir / "logs").is_dir() and not (logs_dir / "perf.txt").is_file():
        logs_dir = logs_dir / "logs"
    return {
        "logs_dir": str(logs_dir),
        "perf": parse_perf(logs_dir / "perf.txt"),
        "hitches": parse_hitches(logs_dir / "hitches.txt"),
        "spikes": parse_spikes(logs_dir / "spikes.txt"),
        "deko3d": parse_deko3d(logs_dir / "deko3d.txt"),
        "coop_probe": parse_coop_probe(logs_dir),
    }


def format_report(report: dict[str, Any], top_n: int = 8) -> str:
    lines: list[str] = []
    lines.append(f"=== Starboard Hardware Log Triage: {report['logs_dir']} ===")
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
            f"gx_holds={p['gx_holds']} drain={p['guest_wait_drain_n']} plan_w_max={p['max_plan_worker_ms']:.2f}ms perf_w_max={p['max_perf_writer_ms']:.1f}ms"
        )
    dk = report["deko3d"]
    if dk.get("present") and "loaded_stages" in dk:
        lines.append(
            f"deko3d: stages v={dk.get('vertex_stages', 0)} f={dk.get('fragment_stages', 0)} loaded={dk.get('loaded_stages', 0)} missing={dk.get('missing_stages', 0)} | "
            f"console_compiles={dk.get('console_compiles', 0)} ({dk.get('console_compile_ms', 0)}ms) card_reads={dk.get('card_shader_reads', 0)} | "
            f"raw_copies={dk.get('raw_copies', 0)} derived={dk.get('derived_textures', 0)} tex_fail={dk.get('texture_failures', 0)}"
        )

    h = report["hitches"]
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
            lines.append(
                f"  f={ev['frame']:6d} dt={ev['dt_ms']:5.1f}ms [{ev['bucket']}] "
                f"guest={ev['guest_ms']:.1f} game={ev['game_ms']:.1f} rt={ev['rt_ms']:.1f} gpu={ev['gpu_ms']:.1f} "
                f"fs={ev['fs_ms']:.1f}({ev['fs_kb']}k) shgen={ev['shgen_ms']:.1f} plan={ev['plan_ms']:.1f} gx={ev['gx_ms']:.1f}"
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
    if vj and (
        vj["hold_2p"] or vj["gameplay_repeats"] or vj["repeat_fallbacks"] or
        vj["interp_dropped"] or vj["discontinuities"] or vj["superseded_frames"] or
        vj["late_steps"] or vj["unmatched_no_camera"] or cp.get("present")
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
                f"  coop_cam: samples={cp['samples']} max_step={cp['cam_max_step_delta']:.1f} "
                f"jumps={cp['cam_jump_events']} jitter_flips={cp['cam_jitter_flips']} "
                f"sf={cp['scope_faults']} cf={cp['chain_faults']}"
            )
        for jw in vj["worst_windows"][:top_n]:
            lines.append(
                f"  hf={jw['hf']:6d} fps={jw['fps']:5.2f} hold2p={jw['hold_2p']:3d} "
                f"rep={jw['repeats']:3d} rfb={jw['repeat_fallbacks']:2d} drop={jw['interp_dropped']:2d} "
                f"disc={jw['discontinuities']:2d} sup={jw['superseded_frames']:2d} "
                f"late_st={jw['late_steps']:2d} unm_cur={jw['unmatched_cur']:.2f}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Triage Starboard Switch/Ryujinx hardware logs.")
    ap.add_argument("logs_dir", type=pathlib.Path, help="Path to logs/ directory (or parent dir containing logs/)")
    ap.add_argument("--top", type=int, default=8, help="Max rows per ranked section (default: 8)")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of formatted text")
    args = ap.parse_args(argv)
    if not args.logs_dir.exists():
        print(f"error: path does not exist: {args.logs_dir}", file=sys.stderr)
        return 2
    report = analyze_logs_dir(args.logs_dir)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report, top_n=args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
