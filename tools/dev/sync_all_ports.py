#!/usr/bin/env python3
"""One-command multi-port starboard-ctr submodule sync, test, build, hygiene check & stage.

Discovers sibling <slug>-switch port repos dynamically under STARBOARD_ROOT
(or uses --ports), enforces clean git state before touching any port, bumps
deps/starboard-ctr (respecting --pin <port>=<sha> overrides), runs port host
tests, builds Switch emu+console NROs using shared ccache, verifies ELF and
NRO hygiene, stages <slug>.nro into --stage-dir, and prints a markdown summary
table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Sequence

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import check_frame_glitches as cfg  # noqa: E402


DEFAULT_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_STAGE_DIR = pathlib.Path("/tmp/switch_staging")


def resolve_default_work_dir(root: pathlib.Path) -> pathlib.Path:
    """Resolve the default Starboard work/ directory, matching starboard-dev.sh.

    Prefers ``root.parent / 'sm3dl-switch' / 'work'`` (``$ROOT/../sm3dl-switch/work``
    in ``starboard-dev.sh``) when present, falls back to ``root / 'sm3dl-switch' / 'work'``
    if that exists instead, and otherwise defaults to ``root.parent / 'sm3dl-switch' / 'work'``.
    """
    parent_work = root.parent / "sm3dl-switch" / "work"
    if parent_work.is_dir():
        return parent_work
    sibling_work = root / "sm3dl-switch" / "work"
    if sibling_work.is_dir():
        return sibling_work
    return parent_work


def discover_ports(root: pathlib.Path) -> list[str]:
    """Return sorted port slugs for sibling <slug>-switch git repos under root."""
    if not root.is_dir():
        return []
    slugs: list[str] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not entry.name.endswith("-switch"):
            continue
        if not (entry / ".git").exists():
            continue
        if not ((entry / "kit" / "starboard-game.json").is_file() or (entry / "deps" / "starboard-ctr").exists()):
            continue
        slug = entry.name[: -len("-switch")]
        if slug:
            slugs.append(slug)
    return sorted(slugs)


def parse_ports_arg(ports_args: Sequence[str] | None, root: pathlib.Path) -> list[str]:
    if not ports_args:
        return discover_ports(root)
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in ports_args:
        for tok in raw.split(","):
            slug = tok.strip()
            if slug and slug not in seen:
                seen.add(slug)
                ordered.append(slug)
    return ordered


def parse_pins(pin_args: Sequence[str] | None) -> dict[str, str]:
    """Parse repeatable --pin <port>=<sha> arguments into a mapping."""
    pins: dict[str, str] = {}
    for raw in pin_args or ():
        if "=" not in raw:
            raise ValueError(f"invalid --pin '{raw}' (expected <port>=<sha>)")
        slug, sha = raw.split("=", 1)
        slug = slug.strip()
        sha = sha.strip()
        if not slug or not sha:
            raise ValueError(f"invalid --pin '{raw}' (empty port or sha)")
        pins[slug] = sha
    return pins


def resolve_target_ctr_commit(
    slug: str,
    default_ctr_sha: str,
    pins: dict[str, str],
) -> tuple[str, bool]:
    """Return (target_sha, is_pinned) giving --pin precedence over default_ctr_sha."""
    if slug in pins:
        return (pins[slug], True)
    return (default_ctr_sha, False)


def resolve_console_nro(work_dir: pathlib.Path, slug: str) -> pathlib.Path:
    if slug == "sm3dl":
        return work_dir / "mac-ryujinx" / "sm3dl-console-dev.nro"
    return work_dir / f"{slug}-bringup" / f"{slug}-console-dev.nro"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _run_cmd(
    cmd: list[str],
    *,
    cwd: pathlib.Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True, check=False)


def _git_output(repo: pathlib.Path, *args: str) -> str:
    proc = _run_cmd(["git", "-C", str(repo), *args])
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {repo}: {(proc.stderr or proc.stdout).strip()}")
    return proc.stdout.strip()


def _short_sha(sha: str) -> str:
    return sha[:8] if len(sha) >= 8 else sha


def _format_size(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "-"
    return f"{num_bytes:,} B"


def _atomic_stage_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = pathlib.Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def sync_one_port(
    slug: str,
    *,
    root: pathlib.Path,
    work_dir: pathlib.Path,
    ctr_repo: pathlib.Path,
    target_ctr_sha: str,
    is_pinned: bool,
    stage_dir: pathlib.Path,
    dry_run: bool = False,
    skip_build: bool = False,
    push: bool = False,
    allow_release_version: bool = False,
    dev_script: pathlib.Path = SCRIPT_DIR / "starboard-dev.sh",
    runner: Callable[..., subprocess.CompletedProcess[str]] = _run_cmd,
) -> dict[str, Any]:
    """Sync, test, build, verify hygiene, and stage a single port repo."""
    port_repo = root / f"{slug}-switch"
    sub_repo = port_repo / "deps" / "starboard-ctr"
    ctr_label = f"{_short_sha(target_ctr_sha)}{' (pin)' if is_pinned else ''}"

    row: dict[str, Any] = {
        "port": slug,
        "commit": "-",
        "ctr": ctr_label,
        "ctr_target": target_ctr_sha,
        "pinned": is_pinned,
        "nacp_version": "-",
        "tests": "SKIP",
        "hygiene": "SKIP",
        "size_bytes": None,
        "sha256": "-",
        "staged_path": str(stage_dir / f"{slug}.nro"),
        "pushed": False,
        "ok": False,
        "actions": [],
        "error": "",
    }

    if not (port_repo / ".git").exists():
        row["error"] = f"missing git repo at {port_repo}"
        row["tests"] = "FAIL"
        row["hygiene"] = "FAIL"
        return row

    # 1. Clean git state check BEFORE touching anything.
    st_proc = runner(["git", "-C", str(port_repo), "status", "--porcelain"])
    if st_proc.returncode != 0:
        row["error"] = f"git status failed: {(st_proc.stderr or st_proc.stdout).strip()}"
        return row
    dirty_lines = [l for l in st_proc.stdout.splitlines() if l.strip()]

    head_proc = runner(["git", "-C", str(port_repo), "rev-parse", "--short=8", "HEAD"])
    row["commit"] = head_proc.stdout.strip() if head_proc.returncode == 0 else "?"

    cur_sub_sha = ""
    if sub_repo.exists():
        sub_proc = runner(["git", "-C", str(sub_repo), "rev-parse", "HEAD"])
        if sub_proc.returncode == 0:
            cur_sub_sha = sub_proc.stdout.strip()

    if dirty_lines:
        row["error"] = f"refusing dirty working tree ({len(dirty_lines)} modified path(s))"
        row["tests"] = "REFUSED"
        row["hygiene"] = "REFUSED"
        return row

    # Resolve full target SHA inside starboard-ctr if possible.
    resolved_target = target_ctr_sha
    if (ctr_repo / ".git").exists():
        rev = runner(["git", "-C", str(ctr_repo), "rev-parse", f"{target_ctr_sha}^{{commit}}"])
        if rev.returncode == 0 and rev.stdout.strip():
            resolved_target = rev.stdout.strip()
            row["ctr_target"] = resolved_target
            row["ctr"] = f"{_short_sha(resolved_target)}{' (pin)' if is_pinned else ''}"

    needs_bump = bool(cur_sub_sha != resolved_target)
    console_nro = resolve_console_nro(work_dir, slug)

    if dry_run:
        if needs_bump:
            row["actions"].append(f"bump deps/starboard-ctr {_short_sha(cur_sub_sha or 'none')} -> {_short_sha(resolved_target)}")
        else:
            row["actions"].append(f"deps/starboard-ctr already at {_short_sha(resolved_target)}")
        row["actions"].append(f"run starboard-dev.sh test {slug}")
        if not skip_build:
            row["actions"].append(f"run starboard-dev.sh build {slug} both")
            row["actions"].append(f"run starboard-dev.sh check-elf {slug} console")
        row["actions"].append(f"check NRO hygiene and stage -> {stage_dir / f'{slug}.nro'}")
        if push:
            row["actions"].append(f"git -C {port_repo} push")
        if console_nro.is_file():
            hyg = cfg.check_nro_hygiene(console_nro, allow_release_version=allow_release_version)
            row["nacp_version"] = hyg["metrics"].get("version") or "-"
            row["size_bytes"] = console_nro.stat().st_size
            row["sha256"] = sha256_file(console_nro)
            row["hygiene"] = "DRY-PASS" if hyg["passed"] else "DRY-FAIL"
        else:
            row["hygiene"] = "DRY-RUN"
        row["tests"] = "DRY-RUN"
        row["ok"] = True
        return row

    # 2. Bump deps/starboard-ctr submodule to resolved_target.
    if not sub_repo.exists():
        row["error"] = f"missing submodule at {sub_repo}"
        return row

    if needs_bump:
        has_obj = runner(["git", "-C", str(sub_repo), "cat-file", "-e", f"{resolved_target}^{{commit}}"])
        if has_obj.returncode != 0:
            if (ctr_repo / ".git").exists():
                runner(["git", "-C", str(sub_repo), "fetch", str(ctr_repo), resolved_target])
            has_obj = runner(["git", "-C", str(sub_repo), "cat-file", "-e", f"{resolved_target}^{{commit}}"])
            if has_obj.returncode != 0:
                runner(["git", "-C", str(sub_repo), "fetch", "origin"])
        co = runner(["git", "-C", str(sub_repo), "checkout", "--detach", resolved_target])
        if co.returncode != 0:
            row["error"] = f"submodule checkout {resolved_target} failed: {(co.stderr or co.stdout).strip()}"
            return row
        add = runner(["git", "-C", str(port_repo), "add", "deps/starboard-ctr"])
        if add.returncode != 0:
            row["error"] = f"git add deps/starboard-ctr failed: {(add.stderr or add.stdout).strip()}"
            return row
        diff_idx = runner(["git", "-C", str(port_repo), "diff", "--cached", "--quiet"])
        if diff_idx.returncode != 0:
            msg = f"Bump deps/starboard-ctr to {_short_sha(resolved_target)}"
            cm = runner(["git", "-C", str(port_repo), "commit", "-m", msg])
            if cm.returncode != 0:
                row["error"] = f"git commit failed: {(cm.stderr or cm.stdout).strip()}"
                return row
            row["actions"].append(f"committed: {msg}")
        head_proc = runner(["git", "-C", str(port_repo), "rev-parse", "--short=8", "HEAD"])
        if head_proc.returncode == 0:
            row["commit"] = head_proc.stdout.strip()

    sub_env = dict(os.environ)
    sub_env["STARBOARD_ROOT"] = str(root)
    sub_env["STARBOARD_WORK"] = str(work_dir)

    # 3. Run port host tests.
    test_proc = runner([str(dev_script), "test", slug], env=sub_env)
    if test_proc.returncode != 0:
        row["tests"] = "FAIL"
        row["error"] = f"test {slug} failed: {(test_proc.stderr or test_proc.stdout)[-400:].strip()}"
        return row
    row["tests"] = "PASS"

    # 4. Build both variants + check-elf (unless --skip-build).
    if not skip_build:
        build_proc = runner([str(dev_script), "build", slug, "both"], env=sub_env)
        if build_proc.returncode != 0:
            row["hygiene"] = "BUILD-FAIL"
            row["error"] = f"build {slug} failed: {(build_proc.stderr or build_proc.stdout)[-400:].strip()}"
            return row
        for variant in ("console", "emu"):
            elf_proc = runner([str(dev_script), "check-elf", slug, variant], env=sub_env)
            if elf_proc.returncode != 0:
                row["hygiene"] = f"ELF-FAIL({variant})"
                row["error"] = f"check-elf {slug} {variant} failed: {(elf_proc.stderr or elf_proc.stdout).strip()}"
                return row

    # 5. Check NRO hygiene and stage <slug>.nro.
    if not console_nro.is_file():
        row["hygiene"] = "MISSING-NRO"
        row["error"] = f"console NRO not found: {console_nro}"
        return row

    hyg = cfg.check_nro_hygiene(console_nro, allow_release_version=allow_release_version)
    row["nacp_version"] = hyg["metrics"].get("version") or "-"
    if not hyg["passed"]:
        row["hygiene"] = "FAIL"
        row["error"] = "; ".join(hyg["failures"])
        return row
    row["hygiene"] = "PASS"

    staged = stage_dir / f"{slug}.nro"
    _atomic_stage_copy(console_nro, staged)
    row["size_bytes"] = staged.stat().st_size
    row["sha256"] = sha256_file(staged)
    row["actions"].append(f"staged {staged}")

    # 6. Optional git push (strictly opt-in).
    if push:
        push_proc = runner(["git", "-C", str(port_repo), "push"])
        if push_proc.returncode != 0:
            row["error"] = f"git push failed: {(push_proc.stderr or push_proc.stdout).strip()}"
            return row
        row["pushed"] = True
        row["actions"].append("pushed to origin")

    row["ok"] = True
    return row


def format_markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    headers = ["Port", "Commit", "CTR", "NACP Version", "Tests", "Hygiene", "Size", "SHA-256"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        sha_disp = r["sha256"][:12] if r["sha256"] and r["sha256"] != "-" else "-"
        vals = [
            str(r["port"]),
            str(r["commit"]),
            str(r["ctr"]),
            str(r["nacp_version"]),
            str(r["tests"]),
            str(r["hygiene"]),
            _format_size(r.get("size_bytes")),
            sha_disp,
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Sync deps/starboard-ctr across sibling Switch ports, test, build, verify hygiene, and stage NROs."
    )
    ap.add_argument("--ports", action="append", default=None, help="Comma-separated port slugs (default: all sibling *-switch repos)")
    ap.add_argument("--ctr-commit", default=None, help="Target starboard-ctr commit SHA (default: starboard-ctr HEAD)")
    ap.add_argument("--pin", action="append", default=[], help="Pin a port to a specific starboard-ctr SHA (<port>=<sha>, repeatable)")
    ap.add_argument("--stage-dir", type=pathlib.Path, default=DEFAULT_STAGE_DIR, help="Output staging directory for <slug>.nro")
    ap.add_argument("--dry-run", action="store_true", help="Plan and validate clean state without modifying repos or building")
    ap.add_argument("--skip-build", action="store_true", help="Skip Switch build and check-elf (still runs tests and NRO hygiene on existing NRO)")
    ap.add_argument("--push", action="store_true", help="Push port commits to origin after all checks pass (off by default)")
    ap.add_argument("--allow-release-version", action="store_true", help="Allow release NACP versions without -dev.<hash>")
    ap.add_argument("--root", type=pathlib.Path, default=None, help="Workspace root containing starboard-ctr and *-switch repos")
    ap.add_argument("--work-dir", type=pathlib.Path, default=None, help="Shared Starboard work/ directory")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    root = args.root or pathlib.Path(os.environ.get("STARBOARD_ROOT") or DEFAULT_ROOT)
    env_work = os.environ.get("STARBOARD_WORK")
    work_dir = args.work_dir or (pathlib.Path(env_work) if env_work else resolve_default_work_dir(root))
    ctr_repo = root / "starboard-ctr"

    try:
        pins = parse_pins(args.pin)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    ports = parse_ports_arg(args.ports, root)
    if not ports:
        print(f"error: no sibling *-switch ports found under {root}", file=sys.stderr)
        return 2

    default_ctr = args.ctr_commit
    if not default_ctr:
        try:
            default_ctr = _git_output(ctr_repo, "rev-parse", "HEAD")
        except Exception as exc:
            print(f"error: failed to resolve starboard-ctr HEAD: {exc}", file=sys.stderr)
            return 2

    rows: list[dict[str, Any]] = []
    for slug in ports:
        target_sha, is_pinned = resolve_target_ctr_commit(slug, default_ctr, pins)
        row = sync_one_port(
            slug,
            root=root,
            work_dir=work_dir,
            ctr_repo=ctr_repo,
            target_ctr_sha=target_sha,
            is_pinned=is_pinned,
            stage_dir=args.stage_dir,
            dry_run=args.dry_run,
            skip_build=args.skip_build,
            push=args.push,
            allow_release_version=args.allow_release_version,
        )
        rows.append(row)

    all_ok = all(r["ok"] for r in rows)
    if args.json:
        print(json.dumps({"ok": all_ok, "dry_run": args.dry_run, "stage_dir": str(args.stage_dir), "ports": rows}, indent=2))
    else:
        mode = "DRY-RUN" if args.dry_run else ("PASS" if all_ok else "FAIL")
        print(f"=== Starboard Multi-Port Sync & Stage ({mode}) ===")
        print(format_markdown_table(rows))
        for r in rows:
            if r["error"]:
                print(f"  ERROR [{r['port']}]: {r['error']}")
            elif args.dry_run and r["actions"]:
                print(f"  PLAN  [{r['port']}]: " + " -> ".join(r["actions"]))

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
