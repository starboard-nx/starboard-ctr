#!/usr/bin/env python3
"""Generate structured run_report.json and optional UI pixel crops for run-ryujinx.sh."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any

_COOP_KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s,;]+)")
_STAGE_RE = re.compile(r"\b[A-Z][A-Z0-9_]*_(?:STAGE|SCENE):.*")
_BOOT_STAGE_RE = re.compile(r"\bSM3DL_BOOT\s+stage=([^\s]+)\s+ms=(\d+)")
_BOOT_MAIN_RE = re.compile(
    r"\bSM3DL_BOOT_MAIN\s+patch_cache=([^\s]+)\s+patch_ms=([0-9.]+)\s+plugin_ms=([0-9.]+)"
)
_LANG_RE = re.compile(
    r"\bSM3DL_LANGUAGE\s+detected=(\d+)\s+configured=([^\s]+)\s+active=([^\s(]+)\((\d+)\)\s+switch_sys=(-?\d+)"
)
_FATAL_RE = re.compile(
    r"(SIGSEGV|SIGABRT|SIGBUS|FATAL|Assertion\s+.*failed|sm3dl_fatal|"
    r"GuestFault|Unhandled exception|std::terminate|abort\(\))",
    re.IGNORECASE,
)


def parse_crop_spec(spec: str) -> tuple[str, int, int, int, int]:
    """Parse 'name:x,y,w,h' into (name, x, y, w, h)."""
    if ":" not in spec:
        raise ValueError(f"invalid --crop-ui spec '{spec}' (expected name:x,y,w,h)")
    name, coords = spec.split(":", 1)
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    if not name:
        raise ValueError(f"empty crop name in '{spec}'")
    parts = [p.strip() for p in coords.split(",")]
    if len(parts) != 4:
        raise ValueError(f"invalid --crop-ui coords '{coords}' (expected x,y,w,h)")
    x, y, w, h = (int(p) for p in parts)
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError(f"invalid --crop-ui bounds '{coords}' (need x>=0, y>=0, w>0, h>0)")
    return name, x, y, w, h


def _parse_scalar(val: str) -> Any:
    if re.fullmatch(r"-?\d+", val):
        try:
            return int(val)
        except ValueError:
            return val
    if re.fullmatch(r"-?\d+\.\d+", val):
        try:
            return float(val)
        except ValueError:
            return val
    return val


def parse_coop_probe_line(line: str) -> dict[str, Any]:
    """Parse key=value pairs from a COOP_PROBE telemetry line."""
    idx = line.find("COOP_PROBE")
    body = line[idx + len("COOP_PROBE"):] if idx >= 0 else line
    out: dict[str, Any] = {}
    for key, raw in _COOP_KV_RE.findall(body):
        out[key] = _parse_scalar(raw)
    return out


def parse_telemetry(out_dir: str) -> dict[str, Any]:
    """Scan run logs for COOP_PROBE, stage transitions, fatal/error lines, and perf tail."""
    log_paths = [
        os.path.join(out_dir, "logs", "stderr.log"),
        os.path.join(out_dir, "ryujinx.log"),
        os.path.join(out_dir, "ryujinx.err.log"),
    ]
    coop_count = 0
    coop_last_raw: str | None = None
    coop_last: dict[str, Any] | None = None
    stage_transitions: list[str] = []
    boot_stages: dict[str, int] = {}
    boot_main: dict[str, Any] | None = None
    language_info: dict[str, Any] | None = None
    fatal_samples: list[str] = []
    fatal_count = 0

    for path in log_paths:
        if not os.path.exists(path):
            continue
        with open(path, errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                if "COOP_PROBE" in line:
                    coop_count += 1
                    coop_last_raw = line
                    coop_last = parse_coop_probe_line(line)
                m_boot = _BOOT_STAGE_RE.search(line)
                if m_boot:
                    boot_stages[m_boot.group(1)] = int(m_boot.group(2))
                m_bmain = _BOOT_MAIN_RE.search(line)
                if m_bmain:
                    boot_main = {
                        "patch_cache": m_bmain.group(1),
                        "patch_ms": float(m_bmain.group(2)),
                        "plugin_ms": float(m_bmain.group(3)),
                    }
                m_lang = _LANG_RE.search(line)
                if m_lang:
                    language_info = {
                        "detected": int(m_lang.group(1)),
                        "configured": m_lang.group(2),
                        "active": m_lang.group(3),
                        "system_id": int(m_lang.group(4)),
                        "switch_sys": int(m_lang.group(5)),
                    }
                m_stage = _STAGE_RE.search(line)
                if m_stage:
                    entry = m_stage.group(0)
                    if not stage_transitions or stage_transitions[-1] != entry:
                        if len(stage_transitions) < 64:
                            stage_transitions.append(entry)
                if _FATAL_RE.search(line):
                    fatal_count += 1
                    if len(fatal_samples) < 10:
                        fatal_samples.append(line[:240])

    # Fallback: parse boot-status.txt timeline_ms= if stderr_log was not present.
    bp = os.path.join(out_dir, "boot-status.txt")
    if os.path.exists(bp):
        with open(bp, errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if line.startswith("timeline_ms="):
                    for part in line.split("=", 1)[1].split():
                        if "=" in part:
                            st_k, st_v = part.split("=", 1)
                            if st_v.isdigit():
                                boot_stages.setdefault(st_k, int(st_v))

    boot_ms = boot_stages.get("preparation_done")
    if boot_ms is None:
        boot_ms = boot_stages.get("runtime_loop")

    perf_tail: list[str] = []
    perf_path = os.path.join(out_dir, "logs", "perf.txt")
    if os.path.exists(perf_path):
        with open(perf_path, errors="replace") as fh:
            non_empty = [ln.strip() for ln in fh if ln.strip()]
            perf_tail = non_empty[-8:]

    return {
        "coop_probe_count": coop_count,
        "coop_probe_last": coop_last,
        "coop_probe_last_raw": coop_last_raw,
        "stage_transitions": stage_transitions,
        "boot_ms": boot_ms,
        "boot_stages": boot_stages,
        "boot_main": boot_main,
        "language": language_info,
        "fatal_or_error_count": fatal_count,
        "fatal_or_error_samples": fatal_samples,
        "perf_tail": perf_tail,
    }


def generate_ui_crops(
    shots: list[str], out_dir: str, crop_specs: list[str]
) -> list[str]:
    """Crop every shot according to --crop-ui specs using macOS sips."""
    if not shots or not crop_specs:
        return []
    parsed = [parse_crop_spec(s) for s in crop_specs]
    sips_bin = shutil.which("sips")
    if not sips_bin:
        return []
    crops_dir = os.path.join(out_dir, "ui_crops")
    os.makedirs(crops_dir, exist_ok=True)
    generated: list[str] = []
    for shot in shots:
        stem = os.path.splitext(os.path.basename(shot))[0]
        for name, x, y, w, h in parsed:
            dst = os.path.join(crops_dir, f"{stem}_{name}.png")
            proc = subprocess.run(
                [sips_bin, "-c", str(h), str(w), "--cropOffset", str(y), str(x), shot, "--out", dst],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if proc.returncode == 0 and os.path.exists(dst):
                generated.append(dst)
    return generated


def build_report(
    out_dir: str, game: str, nro: str, crop_specs: list[str] | None = None
) -> dict[str, Any]:
    boot: dict[str, str] = {}
    bp = os.path.join(out_dir, "boot-status.txt")
    if os.path.exists(bp):
        with open(bp, errors="replace") as fh:
            for line in fh:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    boot[k] = v

    shots = sorted(glob.glob(os.path.join(out_dir, "shots", "*.png")))
    ui_crops = generate_ui_crops(shots, out_dir, crop_specs or [])
    ui_draws = os.path.join(out_dir, "logs", "ui_draws.jsonl")
    hitches = os.path.join(out_dir, "logs", "hitches.txt")
    annotated = os.path.join(out_dir, "annotated_ui_draws.png")
    telemetry = parse_telemetry(out_dir)

    hitch_lines = 0
    if os.path.exists(hitches):
        with open(hitches, errors="replace") as fh:
            hitch_lines = sum(1 for _ in fh)
    rep: dict[str, Any] = {
        "game": game,
        "nro": nro,
        "out_dir": out_dir,
        "boot_status": boot,
        "shot_count": len(shots),
        "shots": shots,
        "ui_crop_count": len(ui_crops),
        "ui_crops": ui_crops,
        "ui_draws_jsonl": ui_draws if os.path.exists(ui_draws) else None,
        "annotated_png": annotated if os.path.exists(annotated) else None,
        "hitch_lines": hitch_lines,
        "telemetry": telemetry,
    }
    return rep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build run_report.json for run-ryujinx.sh")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--game", required=True)
    parser.add_argument("--nro", required=True)
    parser.add_argument("--crop-ui", action="append", default=[])
    args = parser.parse_args(argv)

    rep = build_report(args.out_dir, args.game, args.nro, args.crop_ui)
    rp = os.path.join(args.out_dir, "run_report.json")
    with open(rp, "w") as fh:
        json.dump(rep, fh, indent=2)
    tel = rep["telemetry"]
    coop_str = ""
    if tel["coop_probe_last"]:
        parts = [f"{k}={v}" for k, v in list(tel["coop_probe_last"].items())[:8]]
        coop_str = f" coop=({' '.join(parts)})"
    print(
        f"run_report: {rp} (shots={rep['shot_count']} crops={rep['ui_crop_count']} "
        f"stages={len(tel['stage_transitions'])} fatals={tel['fatal_or_error_count']}{coop_str})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
