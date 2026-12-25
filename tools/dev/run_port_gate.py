#!/usr/bin/env python3
"""Declarative golden scenario gate runner for Starboard Switch ports.

Loads per-port kit/gate-scenarios.json manifests, validates the schema,
coordinates exclusive Ryujinx access via /tmp/starboard_ryujinx.lock, invokes
tools/dev/run-ryujinx.sh for step=1 frame captures, gates every scenario with
tools/dev/check_frame_glitches.py thresholds, and emits aggregated PASS/FAIL
tables and JSON reports.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterator, Sequence


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_LOCK_FILE = pathlib.Path("/tmp/starboard_ryujinx.lock")
SCHEMA_VERSION = 1

VALID_PROFILES = frozenset({"docked", "handheld"})
KNOWN_THRESHOLD_KEYS = frozenset({
    "max_glitches",
    "check_motion_freezes",
    "max_motion_freezes",
    "freeze_eps",
    "motion_thresh",
    "full_ratio",
    "full_threshold",
    "tile_ratio",
    "tile_threshold",
    "max_trans_unmatched_pct",
    "max_steady_hitches",
    "max_steady_micro_17",
    "max_steady_repeats",
    "max_steady_gpu_late",
    "steady_start_frame",
    "allow_console_compiles",
    "allow_release_version",
    "check_nro",
})


class SchemaError(ValueError):
    """Raised when a gate-scenarios.json manifest fails schema validation."""


def normalize_capture_range(raw: Any) -> str:
    """Normalize capture_range object {start, step, end} or 'start:step[:end]' string."""
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(":")]
        if len(parts) not in (2, 3) or not all(p.isdigit() for p in parts):
            raise SchemaError(f"invalid capture_range string: {raw!r} (expected start:step[:end])")
        start = int(parts[0])
        step = int(parts[1])
        end = int(parts[2]) if len(parts) == 3 else None
    elif isinstance(raw, dict):
        if "start" not in raw:
            raise SchemaError("capture_range object requires 'start'")
        start = raw["start"]
        step = raw.get("step", 1)
        end = raw.get("end")
        if not isinstance(start, int) or isinstance(start, bool):
            raise SchemaError(f"capture_range.start must be int, got {start!r}")
        if not isinstance(step, int) or isinstance(step, bool):
            raise SchemaError(f"capture_range.step must be int, got {step!r}")
        if end is not None and (not isinstance(end, int) or isinstance(end, bool)):
            raise SchemaError(f"capture_range.end must be int or null, got {end!r}")
    else:
        raise SchemaError(f"capture_range must be object or string, got {type(raw).__name__}")

    if start < 0:
        raise SchemaError(f"capture_range.start must be >= 0, got {start}")
    if step < 1:
        raise SchemaError(f"capture_range.step must be >= 1, got {step}")
    if end is not None and end < start:
        raise SchemaError(f"capture_range.end ({end}) must be >= start ({start})")
    return f"{start}:{step}:{end}" if end is not None else f"{start}:{step}"


def normalize_config_overrides(raw: Any) -> list[str]:
    """Normalize config dict {k: v} or list ['k=v'] into deterministic sorted k=v list."""
    if raw is None:
        return []
    if isinstance(raw, dict):
        pairs: list[str] = []
        for k in sorted(raw.keys()):
            if not isinstance(k, str) or not k.strip() or "=" in k:
                raise SchemaError(f"invalid config key: {k!r}")
            v = raw[k]
            if isinstance(v, bool):
                vs = "1" if v else "0"
            else:
                vs = str(v)
            pairs.append(f"{k.strip()}={vs}")
        return pairs
    if isinstance(raw, list):
        out: list[str] = []
        for item in raw:
            if not isinstance(item, str) or "=" not in item:
                raise SchemaError(f"config list item must be 'key=value', got {item!r}")
            out.append(item)
        return out
    raise SchemaError(f"config must be dict or list, got {type(raw).__name__}")


def validate_manifest(data: Any) -> dict[str, Any]:
    """Validate and normalize a kit/gate-scenarios.json manifest."""
    if not isinstance(data, dict):
        raise SchemaError("manifest root must be a JSON object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise SchemaError(f"unsupported schema_version={data.get('schema_version')!r} (expected {SCHEMA_VERSION})")
    slug = data.get("slug")
    if not isinstance(slug, str) or not slug.strip():
        raise SchemaError("manifest requires non-empty string 'slug'")

    defaults = data.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise SchemaError("'defaults' must be an object")
    default_profile = str(defaults.get("profile", "docked")).lower()
    if default_profile not in VALID_PROFILES:
        raise SchemaError(f"defaults.profile must be one of {sorted(VALID_PROFILES)}, got {default_profile!r}")
    default_thresholds = defaults.get("thresholds") or {}
    if not isinstance(default_thresholds, dict):
        raise SchemaError("defaults.thresholds must be an object")
    unknown_def = set(default_thresholds.keys()) - KNOWN_THRESHOLD_KEYS
    if unknown_def:
        raise SchemaError(f"unknown defaults.thresholds keys: {sorted(unknown_def)}")

    raw_scenarios = data.get("scenarios")
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        raise SchemaError("manifest requires non-empty 'scenarios' list")

    seen_names: set[str] = set()
    normalized_scenarios: list[dict[str, Any]] = []
    for idx, sc in enumerate(raw_scenarios):
        if not isinstance(sc, dict):
            raise SchemaError(f"scenarios[{idx}] must be an object")
        name = sc.get("name")
        if not isinstance(name, str) or not name.strip():
            raise SchemaError(f"scenarios[{idx}] requires non-empty string 'name'")
        if name in seen_names:
            raise SchemaError(f"duplicate scenario name: {name!r}")
        seen_names.add(name)

        profile = str(sc.get("profile", default_profile)).lower()
        if profile not in VALID_PROFILES:
            raise SchemaError(f"scenario {name!r}: invalid profile {profile!r} (expected docked or handheld)")

        frames = sc.get("frames", defaults.get("frames", 300))
        secs = sc.get("secs", defaults.get("secs", 60))
        if not isinstance(frames, int) or isinstance(frames, bool) or frames < 1:
            raise SchemaError(f"scenario {name!r}: frames must be int >= 1, got {frames!r}")
        if not isinstance(secs, int) or isinstance(secs, bool) or secs < 1:
            raise SchemaError(f"scenario {name!r}: secs must be int >= 1, got {secs!r}")

        if "capture_range" not in sc:
            raise SchemaError(f"scenario {name!r}: missing required 'capture_range'")
        shots_spec = normalize_capture_range(sc["capture_range"])

        merged_cfg: dict[str, str] = {}
        for pair in normalize_config_overrides(defaults.get("config")):
            k, v = pair.split("=", 1)
            merged_cfg[k] = v
        for pair in normalize_config_overrides(sc.get("config")):
            k, v = pair.split("=", 1)
            merged_cfg[k] = v
        config_pairs = [f"{k}={merged_cfg[k]}" for k in sorted(merged_cfg.keys())]

        sc_thresh = sc.get("thresholds") or {}
        if not isinstance(sc_thresh, dict):
            raise SchemaError(f"scenario {name!r}: thresholds must be an object")
        unknown_sc = set(sc_thresh.keys()) - KNOWN_THRESHOLD_KEYS
        if unknown_sc:
            raise SchemaError(f"scenario {name!r}: unknown threshold keys {sorted(unknown_sc)}")
        thresholds = {**default_thresholds, **sc_thresh}

        normalized_scenarios.append({
            "name": name,
            "description": str(sc.get("description", "")),
            "profile": profile,
            "switch_profile": bool(sc.get("switch_profile", defaults.get("switch_profile", True))),
            "fast_vsync": bool(sc.get("fast_vsync", defaults.get("fast_vsync", False))),
            "savestate": str(sc.get("savestate", "") or ""),
            "savedata": str(sc.get("savedata", "") or ""),
            "timeline": str(sc.get("timeline", "") or ""),
            "language": str(sc.get("language", "") or ""),
            "region": str(sc.get("region", "") or ""),
            "sd_delay_ms": sc.get("sd_delay_ms"),
            "drs_scale": sc.get("drs_scale"),
            "prepass": str(sc.get("prepass", "") or ""),
            "frames": frames,
            "secs": secs,
            "shots": shots_spec,
            "config": config_pairs,
            "thresholds": thresholds,
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "slug": slug.strip(),
        "scenarios": normalized_scenarios,
    }


def resolve_manifest_path(
    slug: str,
    *,
    root: pathlib.Path,
    manifest_override: pathlib.Path | None = None,
) -> pathlib.Path:
    if manifest_override is not None:
        return manifest_override
    candidates = [
        root / f"{slug}-switch" / "kit" / "gate-scenarios.json",
        REPO_ROOT / "kit" / "gate-scenarios.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def resolve_nro_path(work_dir: pathlib.Path, slug: str, nro_override: pathlib.Path | None = None) -> pathlib.Path:
    if nro_override is not None:
        return nro_override
    if slug == "sm3dl":
        return work_dir / "mac-ryujinx" / "sm3dl-emu-dev.nro"
    return work_dir / f"{slug}-bringup" / f"{slug}-emu-dev.nro"


def resolve_asset_path(
    raw: str,
    *,
    manifest_dir: pathlib.Path,
    work_dir: pathlib.Path,
    slug: str,
    sub_kind: str,
) -> pathlib.Path | None:
    if not raw:
        return None
    p = pathlib.Path(raw)
    if p.is_absolute():
        return p
    for cand in (
        manifest_dir / raw,
        work_dir / "verify-states" / slug / raw,
        pathlib.Path.home() / "Library" / "Application Support" / "Ryujinx" / "sdcard" / "switch" / slug / sub_kind / raw,
    ):
        if cand.exists():
            return cand
    return manifest_dir / raw


def build_ryujinx_command(
    *,
    run_script: pathlib.Path,
    slug: str,
    nro: pathlib.Path,
    scenario: dict[str, Any],
    out_dir: pathlib.Path,
    manifest_dir: pathlib.Path,
    work_dir: pathlib.Path,
) -> tuple[list[str], list[str]]:
    """Construct run-ryujinx.sh invocation and return (cmd, missing_asset_warnings)."""
    missing: list[str] = []
    cmd = [
        str(run_script),
        "--game", slug,
        "--nro", str(nro),
        "--frames", str(scenario["frames"]),
        "--shots", str(scenario["shots"]),
        "--secs", str(scenario["secs"]),
        "--out-dir", str(out_dir),
    ]
    if scenario.get("fast_vsync") or not scenario.get("switch_profile", True):
        cmd.append("--fast-vsync")
    else:
        cmd.append("--switch-profile")

    if scenario["profile"] == "handheld":
        cmd.append("--handheld")
    else:
        cmd.append("--docked")

    if scenario.get("language"):
        cmd.extend(["--language", str(scenario["language"])])
    if scenario.get("region"):
        cmd.extend(["--region", str(scenario["region"])])
    if scenario.get("sd_delay_ms") is not None:
        cmd.extend(["--sd-delay-ms", str(scenario["sd_delay_ms"])])
    if scenario.get("drs_scale") is not None:
        cmd.extend(["--drs-scale", str(scenario["drs_scale"])])
    if scenario.get("prepass"):
        cmd.extend(["--prepass", str(scenario["prepass"])])

    st = resolve_asset_path(
        scenario.get("savestate", ""),
        manifest_dir=manifest_dir,
        work_dir=work_dir,
        slug=slug,
        sub_kind="savestates",
    )
    if st is not None:
        cmd.extend(["--savestate", str(st)])
        if not st.is_file():
            missing.append(f"savestate not found: {st}")

    sd = resolve_asset_path(
        scenario.get("savedata", ""),
        manifest_dir=manifest_dir,
        work_dir=work_dir,
        slug=slug,
        sub_kind="savedata",
    )
    if sd is not None:
        cmd.extend(["--savedata", str(sd)])
        if not sd.is_dir():
            missing.append(f"savedata dir not found: {sd}")

    tl = resolve_asset_path(
        scenario.get("timeline", ""),
        manifest_dir=manifest_dir,
        work_dir=work_dir,
        slug=slug,
        sub_kind="config",
    )
    if tl is not None:
        cmd.extend(["--timeline", str(tl)])
        if not tl.is_file():
            missing.append(f"timeline not found: {tl}")

    for pair in scenario.get("config") or ():
        cmd.extend(["--config", pair])

    return (cmd, missing)


def build_gate_command(
    *,
    gate_script: pathlib.Path,
    out_dir: pathlib.Path,
    nro: pathlib.Path,
    thresholds: dict[str, Any],
) -> list[str]:
    """Construct check_frame_glitches.py invocation from scenario thresholds."""
    cmd = [
        sys.executable,
        str(gate_script),
        str(out_dir / "shots"),
        "--logs", str(out_dir / "logs"),
        "--json",
    ]
    if thresholds.get("check_nro", False):
        cmd.extend(["--nro", str(nro)])
    if thresholds.get("allow_release_version", False):
        cmd.append("--allow-release-version")
    if thresholds.get("allow_console_compiles", False):
        cmd.append("--allow-console-compiles")
    if thresholds.get("check_motion_freezes", False):
        cmd.append("--check-motion-freezes")
        if "max_motion_freezes" in thresholds:
            cmd.extend(["--max-motion-freezes", str(thresholds["max_motion_freezes"])])

    flag_map = (
        ("freeze_eps", "--freeze-eps"),
        ("motion_thresh", "--motion-thresh"),
        ("full_ratio", "--full-ratio"),
        ("full_threshold", "--full-threshold"),
        ("tile_ratio", "--tile-ratio"),
        ("tile_threshold", "--tile-threshold"),
        ("max_trans_unmatched_pct", "--max-trans-unmatched-pct"),
        ("max_steady_hitches", "--max-steady-hitches"),
        ("max_steady_micro_17", "--max-steady-micro-17"),
        ("max_steady_repeats", "--max-steady-repeats"),
        ("max_steady_gpu_late", "--max-steady-gpu-late"),
        ("steady_start_frame", "--steady-start-frame"),
    )
    for key, flag in flag_map:
        val = thresholds.get(key)
        if val is not None:
            cmd.extend([flag, str(val)])
    return cmd


@contextlib.contextmanager
def ryujinx_lock(
    lock_file: pathlib.Path = DEFAULT_LOCK_FILE,
    *,
    owner_label: str = "",
    timeout_s: float | None = None,
) -> Iterator[None]:
    """Coordinate exclusive Ryujinx execution via POSIX flock on /tmp/starboard_ryujinx.lock."""
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o644)
    acquired = False
    deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
    try:
        while True:
            flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if deadline is not None else 0)
            try:
                fcntl.flock(fd, flags)
                acquired = True
                break
            except BlockingIOError:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for Ryujinx lock: {lock_file}")
                time.sleep(0.1)
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        meta = f"pid={os.getpid()} owner={owner_label} ts={int(time.time())}\n"
        os.write(fd, meta.encode("ascii", errors="replace"))
        yield
    finally:
        if acquired:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def run_scenarios(
    manifest: dict[str, Any],
    *,
    manifest_dir: pathlib.Path,
    work_dir: pathlib.Path,
    nro: pathlib.Path,
    out_root: pathlib.Path,
    selected_names: Sequence[str] = (),
    dry_run: bool = False,
    lock_file: pathlib.Path = DEFAULT_LOCK_FILE,
    lock_timeout_s: float | None = None,
    run_script: pathlib.Path = SCRIPT_DIR / "run-ryujinx.sh",
    gate_script: pathlib.Path = SCRIPT_DIR / "check_frame_glitches.py",
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] = _default_runner,
) -> dict[str, Any]:
    """Execute (or dry-run plan) selected golden scenarios and aggregate PASS/FAIL."""
    slug = manifest["slug"]
    scenarios = manifest["scenarios"]
    if selected_names:
        wanted = set(selected_names)
        available = {s["name"] for s in scenarios}
        unknown = sorted(wanted - available)
        if unknown:
            raise ValueError(f"unknown scenario(s): {', '.join(unknown)} (available: {', '.join(sorted(available))})")
        scenarios = [s for s in scenarios if s["name"] in wanted]

    results: list[dict[str, Any]] = []
    all_ok = True

    for sc in scenarios:
        name = sc["name"]
        sc_out = out_root / name
        ryu_cmd, missing_assets = build_ryujinx_command(
            run_script=run_script,
            slug=slug,
            nro=nro,
            scenario=sc,
            out_dir=sc_out,
            manifest_dir=manifest_dir,
            work_dir=work_dir,
        )
        gate_cmd = build_gate_command(
            gate_script=gate_script,
            out_dir=sc_out,
            nro=nro,
            thresholds=sc["thresholds"],
        )

        entry: dict[str, Any] = {
            "name": name,
            "profile": sc["profile"],
            "frames": sc["frames"],
            "shots": sc["shots"],
            "out_dir": str(sc_out),
            "ryujinx_cmd": ryu_cmd,
            "gate_cmd": gate_cmd,
            "warnings": missing_assets,
            "passed": False,
            "status": "FAIL",
            "glitches": None,
            "motion_freezes": None,
            "telemetry_ok": None,
            "failures": [],
        }

        if dry_run:
            entry["passed"] = True
            entry["status"] = "DRY-RUN"
            results.append(entry)
            continue

        if not nro.is_file():
            entry["failures"].append(f"NRO not found: {nro}")
            all_ok = False
            results.append(entry)
            continue
        if missing_assets:
            entry["failures"].extend(missing_assets)
            all_ok = False
            results.append(entry)
            continue

        sc_out.mkdir(parents=True, exist_ok=True)
        with ryujinx_lock(lock_file, owner_label=f"{slug}:{name}", timeout_s=lock_timeout_s):
            ryu_proc = runner(ryu_cmd)

        if ryu_proc.returncode != 0:
            entry["failures"].append(
                f"run-ryujinx.sh exited {ryu_proc.returncode}: {(ryu_proc.stderr or ryu_proc.stdout)[-300:].strip()}"
            )
            all_ok = False
            results.append(entry)
            continue

        gate_proc = runner(gate_cmd)
        gate_doc: dict[str, Any] = {}
        try:
            gate_doc = json.loads(gate_proc.stdout)
        except json.JSONDecodeError:
            entry["failures"].append(f"gate returned non-JSON output (rc={gate_proc.returncode})")

        vis = gate_doc.get("visual") or {}
        tel = gate_doc.get("telemetry") or {}
        entry["glitches"] = vis.get("glitch_count")
        entry["motion_freezes"] = vis.get("motion_freeze_count")
        entry["telemetry_ok"] = tel.get("passed")

        max_glitches = int(sc["thresholds"].get("max_glitches", 0))
        if entry["glitches"] is not None and int(entry["glitches"]) > max_glitches:
            entry["failures"].append(f"glitches={entry['glitches']} > max_glitches={max_glitches}")

        if gate_proc.returncode != 0 or not gate_doc.get("passed", False):
            for msg in gate_doc.get("failures") or []:
                if msg not in entry["failures"]:
                    entry["failures"].append(msg)
            if not entry["failures"]:
                entry["failures"].append(f"check_frame_glitches.py exited {gate_proc.returncode}")

        entry["passed"] = len(entry["failures"]) == 0
        entry["status"] = "PASS" if entry["passed"] else "FAIL"
        if not entry["passed"]:
            all_ok = False
        results.append(entry)

    report = {
        "slug": slug,
        "dry_run": dry_run,
        "lock_file": str(lock_file),
        "passed": all_ok,
        "scenario_count": len(results),
        "passed_count": sum(1 for r in results if r["passed"]),
        "failed_count": sum(1 for r in results if not r["passed"]),
        "results": results,
    }
    if not dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "gate_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def format_list_table(manifest: dict[str, Any]) -> str:
    lines = [
        f"=== Golden Gate Scenarios ({manifest['slug']}): {len(manifest['scenarios'])} scenario(s) ===",
        "| Scenario | Profile | Frames | Shots | Savestate | MotionFreeze | MaxUnmatched | MaxHitches |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for sc in manifest["scenarios"]:
        th = sc["thresholds"]
        mf = f"<= {th.get('max_motion_freezes', 0)}" if th.get("check_motion_freezes") else "info"
        unm = f"{th['max_trans_unmatched_pct']}%" if th.get("max_trans_unmatched_pct") is not None else "-"
        hit = str(th["max_steady_hitches"]) if th.get("max_steady_hitches") is not None else "-"
        lines.append(
            f"| {sc['name']} | {sc['profile']} | {sc['frames']} | {sc['shots']} | "
            f"{sc['savestate'] or '-'} | {mf} | {unm} | {hit} |"
        )
    return "\n".join(lines)


def format_run_summary(report: dict[str, Any]) -> str:
    mode = "DRY-RUN" if report["dry_run"] else ("PASS" if report["passed"] else "FAIL")
    lines = [
        f"=== Starboard Golden Scenario Gate ({report['slug']}): {mode} "
        f"({report['passed_count']}/{report['scenario_count']}) ===",
        "| Scenario | Profile | Shots | Glitches | Freezes | Telemetry | Status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in report["results"]:
        gl = "-" if r["glitches"] is None else str(r["glitches"])
        fr = "-" if r["motion_freezes"] is None else str(r["motion_freezes"])
        tel = "-" if r["telemetry_ok"] is None else ("PASS" if r["telemetry_ok"] else "FAIL")
        lines.append(
            f"| {r['name']} | {r['profile']} | {r['shots']} | {gl} | {fr} | {tel} | {r['status']} |"
        )
    for r in report["results"]:
        if report["dry_run"]:
            lines.append(f"  PLAN [{r['name']}] run:  {' '.join(r['ryujinx_cmd'])}")
            lines.append(f"  PLAN [{r['name']}] gate: {' '.join(r['gate_cmd'])}")
            for w in r["warnings"]:
                lines.append(f"  WARN [{r['name']}]: {w}")
        for fmsg in r["failures"]:
            lines.append(f"  FAIL [{r['name']}]: {fmsg}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Declarative golden scenario gate runner using kit/gate-scenarios.json."
    )
    ap.add_argument("port", help="Port slug (matching <root>/<port>-switch/kit/gate-scenarios.json)")
    ap.add_argument("--manifest", type=pathlib.Path, default=None, help="Explicit path to gate-scenarios.json")
    ap.add_argument("--nro", type=pathlib.Path, default=None, help="Override path to emu .nro")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None, help="Output root directory for captures and summary")
    ap.add_argument("--scenario", action="append", default=[], help="Run only named scenario(s) (repeatable)")
    ap.add_argument("--list", dest="list_only", action="store_true", help="List validated scenarios and exit")
    ap.add_argument("--dry-run", action="store_true", help="Print planned commands without acquiring lock or launching Ryujinx")
    ap.add_argument("--lock-file", type=pathlib.Path, default=DEFAULT_LOCK_FILE, help="Ryujinx coordination lock file")
    ap.add_argument("--lock-timeout", type=float, default=None, help="Optional timeout seconds waiting for lock")
    ap.add_argument("--root", type=pathlib.Path, default=None, help="Workspace root override")
    ap.add_argument("--work-dir", type=pathlib.Path, default=None, help="Shared work/ directory override")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    root = args.root or pathlib.Path(os.environ.get("STARBOARD_ROOT") or DEFAULT_ROOT)
    work_dir = args.work_dir or pathlib.Path(os.environ.get("STARBOARD_WORK") or (root / "sm3dl-switch" / "work"))
    manifest_path = resolve_manifest_path(args.port, root=root, manifest_override=args.manifest)
    if not manifest_path.is_file():
        print(f"error: gate scenarios manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = validate_manifest(raw)
    except (OSError, json.JSONDecodeError, SchemaError) as exc:
        print(f"error: invalid manifest {manifest_path}: {exc}", file=sys.stderr)
        return 2

    if args.list_only:
        if args.json:
            print(json.dumps(manifest, indent=2))
        else:
            print(format_list_table(manifest))
        return 0

    nro = resolve_nro_path(work_dir, args.port, nro_override=args.nro)
    out_root = args.out_dir or (pathlib.Path(tempfile.gettempdir()) / f"starboard_gate_{args.port}")

    try:
        report = run_scenarios(
            manifest,
            manifest_dir=manifest_path.parent,
            work_dir=work_dir,
            nro=nro,
            out_root=out_root,
            selected_names=args.scenario,
            dry_run=args.dry_run,
            lock_file=args.lock_file,
            lock_timeout_s=args.lock_timeout,
        )
    except (ValueError, TimeoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_run_summary(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
