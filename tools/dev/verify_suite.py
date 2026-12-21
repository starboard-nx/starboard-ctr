#!/usr/bin/env python3
"""Canonical savestate verification runner for Starboard Switch ports.

Executes a per-title manifest of hidden Ryujinx exact-screen scenarios via
run-ryujinx.sh, checks automated telemetry gates using run_report.json and
analyze_hw_logs.py, and prints a compact pass/fail summary table with
screenshot paths ready for blind visual inspection.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import analyze_hw_logs as triage  # noqa: E402


def resolve_nro_path(work_dir: pathlib.Path, slug: str) -> pathlib.Path:
    if slug == "sm3dl":
        return work_dir / "mac-ryujinx" / "sm3dl-emu-dev.nro"
    return work_dir / f"{slug}-bringup" / f"{slug}-emu-dev.nro"


def resolve_manifest_path(work_dir: pathlib.Path, slug: str) -> pathlib.Path:
    return work_dir / "verify-states" / slug / "manifest.json"


def resolve_savestate_path(manifest_dir: pathlib.Path, slug: str, raw: str) -> pathlib.Path | None:
    if not raw:
        return None
    p = pathlib.Path(raw)
    if p.is_absolute():
        return p
    local = manifest_dir / raw
    if local.is_file():
        return local
    ryu_sd = pathlib.Path.home() / "Library/Application Support/Ryujinx/sdcard/switch" / slug / "savestates" / raw
    if ryu_sd.is_file():
        return ryu_sd
    return local


def evaluate_scenario_result(
    scenario: dict[str, Any],
    run_report: dict[str, Any],
    hw_report: dict[str, Any],
    rc: int,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if rc != 0:
        reasons.append(f"exit_code={rc}")
    boot = run_report.get("boot_status") or {}
    if boot.get("status") != "completed":
        reasons.append(f"boot_status={boot.get('status', 'missing')}")
    telem = run_report.get("telemetry") or {}
    fatals = int(telem.get("fatal_or_error_count", 0))
    max_fatals = int(scenario.get("max_fatals", 0))
    if fatals > max_fatals:
        reasons.append(f"fatals={fatals}>{max_fatals}")
    shots = int(run_report.get("shot_count", 0))
    min_shots = int(scenario.get("min_shots", 1))
    if shots < min_shots:
        reasons.append(f"shots={shots}<{min_shots}")
    stage_req = str(scenario.get("require_stage_substr", "")).strip()
    if stage_req:
        stages = telem.get("stage_transitions") or []
        if not any(stage_req in str(s) for s in stages):
            reasons.append(f"missing_stage={stage_req}")
    lang_req = str(scenario.get("require_language", "")).strip()
    if lang_req:
        lang = telem.get("language") or {}
        active_lang = str(lang.get("active", ""))
        if active_lang != lang_req:
            reasons.append(f"language={active_lang or 'missing'}!={lang_req}")
    boot_ms = telem.get("boot_ms")
    if boot_ms is None:
        boot_info = hw_report.get("boot") or {}
        if boot_info.get("present") and boot_info.get("boot_ms"):
            boot_ms = int(boot_info["boot_ms"])
    if "max_boot_ms" in scenario and boot_ms is not None:
        max_boot = int(scenario["max_boot_ms"])
        if int(boot_ms) > max_boot:
            reasons.append(f"boot_ms={boot_ms}>{max_boot}")
    dk = hw_report.get("deko3d") or {}
    if dk.get("present") and "raw_copies" in dk:
        raw_copies = int(dk["raw_copies"])
        max_raw = int(scenario.get("max_raw_copies", 0))
        if raw_copies > max_raw:
            reasons.append(f"raw_copies={raw_copies}>{max_raw}")
    perf = hw_report.get("perf") or {}
    if perf.get("present") and perf.get("windows", 0) > 0:
        if scenario.get("require_zero_gx_holds", True) and int(perf.get("gx_holds", 0)) > 0:
            reasons.append(f"gx_holds={perf['gx_holds']}")
        if scenario.get("require_drs", False) and int(perf.get("drs_enabled", 0)) == 0:
            reasons.append("drs=0")
        if scenario.get("require_vsync_clock", False) and int(perf.get("vsync_clock_last", -1)) == 0:
            reasons.append("vsync_clock=0")
        if "max_sync_fs_live" in scenario:
            sync_fs = int(perf.get("sync_fs_reads_live", 0))
            max_sync_fs = int(scenario["max_sync_fs_live"])
            if sync_fs > max_sync_fs:
                reasons.append(f"sync_fs_live={sync_fs}>{max_sync_fs}")
    return (len(reasons) == 0, reasons)


def build_scenario_command(
    run_script: pathlib.Path,
    slug: str,
    nro: pathlib.Path,
    sc: dict[str, Any],
    sc_out: pathlib.Path,
    manifest_dir: pathlib.Path,
    fast_vsync: bool = False,
) -> tuple[list[str], str | None]:
    cmd = [
        str(run_script),
        "--game", slug,
        "--nro", str(nro),
        "--frames", str(sc.get("frames", 300)),
        "--shots", str(sc.get("shots", "80:100:280")),
        "--secs", str(sc.get("secs", 60)),
        "--out-dir", str(sc_out),
    ]
    if fast_vsync or sc.get("fast_vsync", False):
        cmd.append("--fast-vsync")
    else:
        cmd.append("--switch-profile")
    if sc.get("handheld", False):
        cmd.append("--handheld")
    elif sc.get("docked", False):
        cmd.append("--docked")
    if sc.get("language"):
        cmd.extend(["--language", str(sc["language"])])
    if sc.get("region"):
        cmd.extend(["--region", str(sc["region"])])
    if sc.get("sd_delay_ms") is not None:
        cmd.extend(["--sd-delay-ms", str(sc["sd_delay_ms"])])
    if sc.get("drs_scale") is not None:
        cmd.extend(["--drs-scale", str(sc["drs_scale"])])
    if sc.get("prepass"):
        cmd.extend(["--prepass", str(sc["prepass"])])

    state_path = resolve_savestate_path(manifest_dir, slug, str(sc.get("savestate", "")))
    if state_path is not None:
        if not state_path.is_file():
            return ([], f"missing savestate: {state_path}")
        cmd.extend(["--savestate", str(state_path)])
    timeline_raw = str(sc.get("timeline", ""))
    if timeline_raw:
        tl = pathlib.Path(timeline_raw)
        if not tl.is_absolute():
            tl = manifest_dir / tl
        if not tl.is_file():
            return ([], f"missing timeline: {tl}")
        cmd.extend(["--timeline", str(tl)])
    for cfg in sc.get("config") or []:
        cmd.extend(["--config", str(cfg)])
    return (cmd, None)


def run_verify(
    slug: str,
    work_dir: pathlib.Path,
    nro_override: pathlib.Path | None = None,
    out_root: pathlib.Path | None = None,
    only_names: set[str] | None = None,
    hw_parity: bool = False,
    fast_vsync: bool = False,
) -> int:
    manifest_path = resolve_manifest_path(work_dir, slug)
    if not manifest_path.is_file():
        print(f"error: verify manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text())
    scenarios = manifest.get("scenarios") or []
    if only_names:
        scenarios = [s for s in scenarios if s.get("name") in only_names]
    elif not hw_parity:
        scenarios = [s for s in scenarios if not s.get("hw_parity_only", False)]
    if not scenarios:
        print(f"error: no matching scenarios in {manifest_path}", file=sys.stderr)
        return 2

    nro = nro_override or resolve_nro_path(work_dir, slug)
    if not nro.is_file():
        print(f"error: staged emu NRO not found: {nro}", file=sys.stderr)
        return 2

    run_script = SCRIPT_DIR / "run-ryujinx.sh"
    base_out = out_root or (pathlib.Path(tempfile.gettempdir()) / f"starboard_verify_{slug}")
    base_out.mkdir(parents=True, exist_ok=True)

    mode_tag = "switch-parity" if not fast_vsync else "fast-vsync"
    if hw_parity:
        mode_tag += "+hw-stress"
    print(f"=== Starboard Verify ({slug}, {mode_tag}): {len(scenarios)} scenario(s) using {nro.name} ===")
    all_ok = True
    results: list[dict[str, Any]] = []

    for sc in scenarios:
        name = str(sc["name"])
        sc_out = base_out / name
        cmd, build_err = build_scenario_command(
            run_script, slug, nro, sc, sc_out, manifest_path.parent, fast_vsync=fast_vsync
        )
        if build_err is not None:
            print(f"  FAIL {name:30s} {build_err}")
            all_ok = False
            continue

        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.monotonic() - t0
        report_file = sc_out / "run_report.json"
        run_report = json.loads(report_file.read_text()) if report_file.is_file() else {}
        hw_report = triage.analyze_logs_dir(sc_out)
        ok, reasons = evaluate_scenario_result(sc, run_report, hw_report, proc.returncode)
        if not ok:
            all_ok = False
        dk = hw_report.get("deko3d") or {}
        perf = hw_report.get("perf") or {}
        telem = run_report.get("telemetry") or {}
        boot_ms = telem.get("boot_ms")
        if boot_ms is None and (hw_report.get("boot") or {}).get("present"):
            boot_ms = (hw_report.get("boot") or {}).get("boot_ms")
        sync_fs_live = perf.get("sync_fs_reads_live", "-") if perf.get("present") else "-"
        boot_str = f"{boot_ms}ms" if boot_ms is not None else "-"
        status = "PASS" if ok else "FAIL"
        detail = (
            f"boot={boot_str} "
            f"shots={run_report.get('shot_count', 0)} "
            f"fatals={telem.get('fatal_or_error_count', '?')} "
            f"raw={dk.get('raw_copies', '-')} "
            f"gx_holds={perf.get('gx_holds', '-')} "
            f"sync_fs={sync_fs_live} "
            f"drs={perf.get('drs_enabled', '-')}"
        )
        reason_str = f"  [{', '.join(reasons)}]" if reasons else ""
        print(f"  {status:4s} {name:30s} {dt:5.1f}s  {detail}{reason_str}")
        results.append({
            "name": name,
            "ok": ok,
            "seconds": round(dt, 2),
            "boot_ms": boot_ms,
            "sync_fs_reads_live": perf.get("sync_fs_reads_live") if perf.get("present") else None,
            "reasons": reasons,
            "shots": run_report.get("shots") or [],
            "out_dir": str(sc_out),
        })

    summary_path = base_out / "verify_summary.json"
    summary_path.write_text(json.dumps({"slug": slug, "ok": all_ok, "results": results}, indent=2) + "\n")
    print(f"-> Verify ({slug}): {'PASSED' if all_ok else 'FAILED'} (summary: {summary_path})")
    return 0 if all_ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run canonical savestate verification for a Starboard port.")
    ap.add_argument("slug", help="Title slug matching sdmc:/switch/<slug>")
    ap.add_argument("--work-dir", type=pathlib.Path, required=True, help="Starboard work/ directory")
    ap.add_argument("--nro", type=pathlib.Path, default=None, help="Optional override NRO path")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None, help="Optional output root directory")
    ap.add_argument("--scenario", action="append", default=[], help="Run only named scenario(s)")
    ap.add_argument("--hw-parity", action="store_true", help="Include Switch hardware-parity stress scenarios (handheld, SD delay, DRS/prepass, OS language)")
    ap.add_argument("--fast-vsync", action="store_true", help="Use Unbounded VSync instead of real 60 Hz Switch VSync")
    args = ap.parse_args(argv)
    return run_verify(
        args.slug,
        args.work_dir,
        nro_override=args.nro,
        out_root=args.out_dir,
        only_names=set(args.scenario) if args.scenario else None,
        hw_parity=args.hw_parity,
        fast_vsync=args.fast_vsync,
    )


if __name__ == "__main__":
    raise SystemExit(main())
