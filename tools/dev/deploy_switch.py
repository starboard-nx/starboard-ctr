#!/usr/bin/env python3
"""Zero-touch verified Switch FTP NRO deployer.

Runs full check_frame_glitches.py --nro hygiene validation BEFORE opening any
FTP connection, enforces a strict port-slug whitelist and remote-path boundary
(/switch/<slug>/<slug>.nro ONLY; never touches savedata/, config/, or root /),
verifies exact remote byte size after upload, and prints a live version/size/
SHA-256 summary table.
"""

from __future__ import annotations

import argparse
import ftplib
import hashlib
import json
import os
import pathlib
import posixpath
import re
import sys
from typing import Any, Callable, Iterable, Sequence

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import check_frame_glitches as cfg  # noqa: E402


DEFAULT_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_STAGING_DIR = pathlib.Path("/tmp/switch_staging")
DEFAULT_HOST = "192.168.0.244"
DEFAULT_PORT = 5000

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,23}$")
FORBIDDEN_SEGMENTS = frozenset({
    ".",
    "..",
    "savedata",
    "config",
    "logs",
    "game",
    "shadercache",
    "savestates",
    "nintendo",
    "switch",
})


def discover_allowed_slugs(root: pathlib.Path) -> frozenset[str]:
    """Discover the strict whitelist of valid port slugs from sibling *-switch repos."""
    if not root.is_dir():
        return frozenset()
    slugs: set[str] = set()
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not entry.name.endswith("-switch"):
            continue
        if not (entry / ".git").exists():
            continue
        if not (entry / "kit" / "starboard-game.json").is_file():
            continue
        slug = entry.name[: -len("-switch")]
        if SLUG_RE.match(slug) and slug not in FORBIDDEN_SEGMENTS:
            slugs.add(slug)
    return frozenset(slugs)


def validate_slug_and_remote_path(slug: str, allowed_slugs: Iterable[str]) -> str:
    """Validate slug against strict whitelist and return exact /switch/<slug>/<slug>.nro path."""
    allowed = frozenset(allowed_slugs)
    if not allowed:
        raise ValueError("allowed slug whitelist is empty; refusing deploy")
    if not slug or not SLUG_RE.match(slug) or slug in FORBIDDEN_SEGMENTS:
        raise ValueError(f"invalid or forbidden port slug: {slug!r}")
    if slug not in allowed:
        raise ValueError(
            f"port slug {slug!r} is not in the allowed whitelist ({', '.join(sorted(allowed))})"
        )
    remote = f"/switch/{slug}/{slug}.nro"
    norm = posixpath.normpath(remote)
    if (
        norm != remote
        or remote.count("/") != 3
        or not remote.startswith(f"/switch/{slug}/")
        or not remote.endswith(f"/{slug}.nro")
    ):
        raise ValueError(f"unsafe remote path rejected: {remote!r}")
    return remote


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_csv_slugs(raw_args: Sequence[str] | None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_args or ():
        for tok in raw.split(","):
            s = tok.strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
    return out


def preflight_stage_nros(
    slugs: Sequence[str],
    *,
    staging_dir: pathlib.Path,
    allowed_slugs: Iterable[str],
    allow_release_version: bool = False,
) -> tuple[bool, list[dict[str, Any]]]:
    """Validate whitelist, file existence, and full NRO hygiene BEFORE any FTP connection."""
    allowed = frozenset(allowed_slugs)
    items: list[dict[str, Any]] = []
    all_ok = True

    if not slugs:
        return (False, [])

    for slug in slugs:
        entry: dict[str, Any] = {
            "port": slug,
            "local_path": str(staging_dir / f"{slug}.nro"),
            "remote_path": "-",
            "version": "-",
            "size_bytes": 0,
            "remote_size_bytes": None,
            "sha256": "-",
            "hygiene_ok": False,
            "uploaded": False,
            "status": "REFUSED",
            "failures": [],
        }
        try:
            remote = validate_slug_and_remote_path(slug, allowed)
            entry["remote_path"] = remote
        except ValueError as exc:
            entry["failures"].append(str(exc))
            all_ok = False
            items.append(entry)
            continue

        local_path = staging_dir / f"{slug}.nro"
        if not local_path.is_file():
            entry["failures"].append(f"staged NRO missing: {local_path}")
            all_ok = False
            items.append(entry)
            continue

        hyg = cfg.check_nro_hygiene(local_path, allow_release_version=allow_release_version)
        m = hyg["metrics"]
        entry["version"] = m.get("version") or "-"
        entry["size_bytes"] = local_path.stat().st_size
        entry["sha256"] = sha256_file(local_path)

        # Explicitly enforce all required safety gates.
        hygiene_failures = list(hyg["failures"])
        if not m.get("icon_valid", False) and not any("icon" in f for f in hygiene_failures):
            hygiene_failures.append("invalid NRO JPEG icon")
        if int(m.get("feat_gcs", 0)) != 0 and not any("FEAT_GCS" in f for f in hygiene_failures):
            hygiene_failures.append(f"FEAT_GCS={m.get('feat_gcs')} (expected 0)")
        if int(m.get("host_path_leaks", 0)) != 0 and not any("host path" in f for f in hygiene_failures):
            hygiene_failures.append(f"host_path_leaks={m.get('host_path_leaks')} (expected 0)")

        if hygiene_failures or not hyg["passed"]:
            entry["failures"].extend(hygiene_failures or ["NRO hygiene gate failed"])
            entry["hygiene_ok"] = False
            all_ok = False
        else:
            entry["hygiene_ok"] = True
            entry["status"] = "READY"
        items.append(entry)

    return (all_ok, items)


def _ensure_switch_slug_dir(ftp: Any, slug: str, allowed_slugs: frozenset[str]) -> None:
    """Create only /switch and /switch/<slug> (never savedata/, config/, or root /)."""
    validate_slug_and_remote_path(slug, allowed_slugs)
    for target_dir in ("/switch", f"/switch/{slug}"):
        try:
            ftp.mkd(target_dir)
        except ftplib.error_perm:
            pass


def deploy_verified_nros(
    slugs: Sequence[str],
    *,
    staging_dir: pathlib.Path,
    allowed_slugs: Iterable[str],
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    allow_release_version: bool = False,
    dry_run: bool = False,
    timeout: float = 15.0,
    ftp_factory: Callable[[], Any] = ftplib.FTP,
) -> dict[str, Any]:
    """Run full preflight hygiene checks and upload verified NROs to Switch FTP."""
    allowed = frozenset(allowed_slugs)
    preflight_ok, items = preflight_stage_nros(
        slugs,
        staging_dir=staging_dir,
        allowed_slugs=allowed,
        allow_release_version=allow_release_version,
    )
    report: dict[str, Any] = {
        "passed": False,
        "dry_run": dry_run,
        "host": host,
        "port": port,
        "staging_dir": str(staging_dir),
        "ftp_connected": False,
        "items": items,
    }

    if not preflight_ok or not items:
        return report

    if dry_run:
        for item in items:
            item["status"] = "DRY-RUN"
        report["passed"] = True
        return report

    ftp = ftp_factory()
    ftp.connect(host, port, timeout=timeout)
    ftp.login()
    ftp.set_pasv(True)
    report["ftp_connected"] = True

    all_uploaded = True
    try:
        for item in items:
            slug = item["port"]
            remote = validate_slug_and_remote_path(slug, allowed)
            local_path = pathlib.Path(item["local_path"])
            local_size = item["size_bytes"]
            _ensure_switch_slug_dir(ftp, slug, allowed)
            with local_path.open("rb") as fh:
                ftp.storbinary(f"STOR {remote}", fh, blocksize=65536)
            remote_size = ftp.size(remote)
            item["remote_size_bytes"] = remote_size
            if remote_size != local_size:
                item["status"] = "SIZE-MISMATCH"
                item["failures"].append(
                    f"remote size mismatch for {remote}: local={local_size} remote={remote_size}"
                )
                all_uploaded = False
            else:
                item["uploaded"] = True
                item["status"] = "VERIFIED"
    finally:
        try:
            ftp.quit()
        except Exception:
            try:
                ftp.close()
            except Exception:
                pass

    report["passed"] = all_uploaded
    return report


def format_deploy_table(report: dict[str, Any]) -> str:
    mode = "DRY-RUN" if report["dry_run"] else ("PASS" if report["passed"] else "FAIL")
    lines = [
        f"=== Starboard Verified Switch Deploy ({mode}) -> ftp://{report['host']}:{report['port']} ===",
        "| Port | Live Version | Remote Path | Size | SHA-256 | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for it in report["items"]:
        size_s = f"{it['size_bytes']:,} B" if it["size_bytes"] else "-"
        sha_s = it["sha256"][:12] if it["sha256"] and it["sha256"] != "-" else "-"
        lines.append(
            f"| {it['port']} | {it['version']} | {it['remote_path']} | {size_s} | {sha_s} | {it['status']} |"
        )
    for it in report["items"]:
        for msg in it["failures"]:
            lines.append(f"  REFUSED [{it['port']}]: {msg}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Zero-touch verified Switch FTP deployer (NRO hygiene preflight + strict slug whitelist)."
    )
    ap.add_argument("--ports", action="append", default=None, help="Comma-separated port slugs to deploy (default: staged allowed NROs)")
    ap.add_argument("--staging-dir", type=pathlib.Path, default=DEFAULT_STAGING_DIR, help="Directory holding staged <slug>.nro files")
    ap.add_argument("--host", default=DEFAULT_HOST, help=f"Switch FTP host IP (default: {DEFAULT_HOST})")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Switch FTP port (default: {DEFAULT_PORT})")
    ap.add_argument("--allow-release-version", action="store_true", help="Allow release NACP versions without -dev.<hash>")
    ap.add_argument("--dry-run", action="store_true", help="Run full whitelist + NRO hygiene preflight without connecting to FTP")
    ap.add_argument("--allowed-slugs", action="append", default=None, help="Explicit comma-separated slug whitelist override")
    ap.add_argument("--root", type=pathlib.Path, default=None, help="Workspace root used to discover sibling *-switch port slugs")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    root = args.root or pathlib.Path(os.environ.get("STARBOARD_ROOT") or DEFAULT_ROOT)
    if args.allowed_slugs:
        allowed_slugs = frozenset(parse_csv_slugs(args.allowed_slugs))
    else:
        allowed_slugs = discover_allowed_slugs(root)

    if not allowed_slugs:
        print(f"error: no allowed port slugs discovered under {root} (pass --allowed-slugs)", file=sys.stderr)
        return 2

    if args.ports:
        slugs = parse_csv_slugs(args.ports)
    else:
        slugs = sorted(
            s for s in allowed_slugs if (args.staging_dir / f"{s}.nro").is_file()
        )
        if not slugs:
            print(f"error: no staged allowed <slug>.nro files found in {args.staging_dir}", file=sys.stderr)
            return 2

    report = deploy_verified_nros(
        slugs,
        staging_dir=args.staging_dir,
        allowed_slugs=allowed_slugs,
        host=args.host,
        port=args.port,
        allow_release_version=args.allow_release_version,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_deploy_table(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
