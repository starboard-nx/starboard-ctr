#!/usr/bin/env python3
"""Read-only Switch FTP session puller and compact hardware telemetry + video analyzer.

Pulls /switch/<game>/logs/, /switch/<game>/config/, and any new /Nintendo/Album/
.mp4/.jpg files after --since (YYYYMMDDHHMMSS) over read-only FTP, scans pulled
.mp4 clips via macOS AVFoundation (zero ffmpeg) using check_frame_glitches.py's
exact detector, and prints a compact <=25-line session report.
"""

from __future__ import annotations

import argparse
import collections
import ftplib
import hashlib
import json
import pathlib
import platform
import re
import struct
import subprocess
import sys
import tempfile
from typing import Any, Sequence

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import analyze_hw_logs  # noqa: E402
import check_frame_glitches as cfg  # noqa: E402


ALBUM_TS_RE = re.compile(r"^(\d{14})")

# Zero-ffmpeg macOS AVFoundation frame luma + optional keyframe extractor.
AV_EXTRACTOR_SWIFT = r"""
import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO

guard CommandLine.arguments.count >= 5 else {
    fputs("usage: av_luma <input.mp4> <out.bin> <w> <h> [keyframes_dir]\n", stderr)
    exit(2)
}

let inPath = CommandLine.arguments[1]
let outPath = CommandLine.arguments[2]
let dstW = max(16, Int(CommandLine.arguments[3]) ?? 160)
let dstH = max(9, Int(CommandLine.arguments[4]) ?? 90)
let keyDir: String? = CommandLine.arguments.count >= 6 && !CommandLine.arguments[5].isEmpty ? CommandLine.arguments[5] : nil

let url = URL(fileURLWithPath: inPath)
let asset = AVURLAsset(url: url)
guard let track = asset.tracks(withMediaType: .video).first else {
    fputs("error: no video track in \(inPath)\n", stderr)
    exit(1)
}
guard let reader = try? AVAssetReader(asset: asset) else {
    fputs("error: AVAssetReader failed for \(inPath)\n", stderr)
    exit(1)
}
let settings: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
]
let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
output.alwaysCopiesSampleData = false
reader.add(output)
guard reader.startReading() else {
    fputs("error: AVAssetReader startReading failed\n", stderr)
    exit(1)
}

if let kd = keyDir {
    try? FileManager.default.createDirectory(atPath: kd, withIntermediateDirectories: true)
}

func saveKeyframe(_ pb: CVPixelBuffer, path: String) {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    let w = CVPixelBufferGetWidth(pb)
    let h = CVPixelBufferGetHeight(pb)
    let bpr = CVPixelBufferGetBytesPerRow(pb)
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
    let data = Data(bytes: base, count: bpr * h)
    guard let provider = CGDataProvider(data: data as CFData) else { return }
    let info = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
    guard let cg = CGImage(
        width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: bpr,
        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: info),
        provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
    ) else { return }
    let outUrl = URL(fileURLWithPath: path)
    guard let dest = CGImageDestinationCreateWithURL(outUrl as CFURL, "public.jpeg" as CFString, 1, nil) else { return }
    let opts = [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary
    CGImageDestinationAddImage(dest, cg, opts)
    CGImageDestinationFinalize(dest)
}

var ptsList: [Double] = []
var lumaBlob = Data()
lumaBlob.reserveCapacity(dstW * dstH * 1800)
var frameBuf = [UInt8](repeating: 0, count: dstW * dstH)
var seenSecs = Set<Int>()

while let sb = output.copyNextSampleBuffer() {
    let pts = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sb))
    guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    let w = CVPixelBufferGetWidth(pb)
    let h = CVPixelBufferGetHeight(pb)
    let bpr = CVPixelBufferGetBytesPerRow(pb)
    if let base = CVPixelBufferGetBaseAddress(pb) {
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        for dy in 0..<dstH {
            let sy = (dy * h) / dstH
            let row = ptr + sy * bpr
            let dstRow = dy * dstW
            for dx in 0..<dstW {
                let sx = (dx * w) / dstW
                let px = row + sx * 4
                let b = Int(px[0]), g = Int(px[1]), r = Int(px[2])
                frameBuf[dstRow + dx] = UInt8((r * 77 + g * 150 + b * 29) >> 8)
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, .readOnly)
    ptsList.append(pts.isFinite ? pts : 0.0)
    lumaBlob.append(contentsOf: frameBuf)

    if let kd = keyDir {
        let sec = Int(floor(max(0.0, pts.isFinite ? pts : 0.0)))
        if !seenSecs.contains(sec) {
            seenSecs.insert(sec)
            let kfPath = String(format: "%@/sec_%03d.jpg", kd, sec)
            saveKeyframe(pb, path: kfPath)
        }
    }
}

var out = Data()
var wLE = UInt32(dstW).littleEndian
var hLE = UInt32(dstH).littleEndian
var countLE = UInt32(ptsList.count).littleEndian
out.append(Data(bytes: &wLE, count: 4))
out.append(Data(bytes: &hLE, count: 4))
out.append(Data(bytes: &countLE, count: 4))
for p in ptsList {
    var bits = p.bitPattern.littleEndian
    out.append(Data(bytes: &bits, count: 8))
}
out.append(lumaBlob)
do {
    try out.write(to: URL(fileURLWithPath: outPath))
} catch {
    fputs("error: failed to write \(outPath): \(error)\n", stderr)
    exit(1)
}
"""


def parse_album_timestamp(filename: str) -> str | None:
    """Extract YYYYMMDDHHMMSS prefix from a Switch Album filename, or None."""
    m = ALBUM_TS_RE.match(filename)
    return m.group(1) if m else None


def is_album_media_after_since(filename: str, since: str | None) -> bool:
    low = filename.lower()
    if not (low.endswith(".mp4") or low.endswith(".jpg") or low.endswith(".jpeg")):
        return False
    if not since:
        return True
    ts = parse_album_timestamp(filename)
    if ts is None:
        return False
    return ts >= since


def album_date_dir_eligible(year: str, month: str | None, day: str | None, since: str | None) -> bool:
    """Fast directory pruning for /Nintendo/Album/YYYY/MM/DD against --since."""
    if not since:
        return True
    if not year.isdigit() or len(year) != 4:
        return False
    if year < since[:4]:
        return False
    if year > since[:4]:
        return True
    if month is None:
        return True
    if not month.isdigit() or len(month) != 2:
        return False
    if month < since[4:6]:
        return False
    if month > since[4:6]:
        return True
    if day is None:
        return True
    if not day.isdigit() or len(day) != 2:
        return False
    return day >= since[6:8]


def _ftp_list_entries(ftp: Any, remote_dir: str) -> list[tuple[str, bool]]:
    """Strictly read-only directory listing returning [(name, is_dir), ...]."""
    entries: list[tuple[str, bool]] = []
    if hasattr(ftp, "mlsd"):
        try:
            for name, facts in ftp.mlsd(remote_dir):
                if name in (".", ".."):
                    continue
                ftype = str(facts.get("type", "")).lower()
                entries.append((name, ftype == "dir"))
            return entries
        except Exception:
            pass
    lines: list[str] = []
    try:
        ftp.retrlines(f"LIST {remote_dir}", lines.append)
    except Exception:
        return []
    for line in lines:
        parts = line.split(None, 8)
        if len(parts) < 9:
            continue
        name = parts[8].strip()
        if name in (".", "..") or not name:
            continue
        is_dir = line.startswith("d")
        entries.append((name, is_dir))
    return entries


def _ftp_download_file(ftp: Any, remote_path: str, local_path: pathlib.Path) -> int:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with local_path.open("wb") as fh:
        ftp.retrbinary(f"RETR {remote_path}", fh.write, blocksize=65536)
    return local_path.stat().st_size


def pull_switch_tree_readonly(
    ftp: Any,
    game: str,
    out_dir: pathlib.Path,
    *,
    since: str | None = None,
    pull_media: bool = True,
) -> dict[str, Any]:
    """Pull logs/, config/, boot-status.txt, and Album media strictly read-only."""
    pulled_logs: list[str] = []
    pulled_config: list[str] = []
    pulled_media: list[pathlib.Path] = []

    base = f"/switch/{game}"
    for sub, target_list in (("logs", pulled_logs), ("config", pulled_config)):
        remote_sub = f"{base}/{sub}"
        for name, is_dir in _ftp_list_entries(ftp, remote_sub):
            if is_dir:
                continue
            dest = out_dir / sub / name
            try:
                _ftp_download_file(ftp, f"{remote_sub}/{name}", dest)
                target_list.append(name)
            except Exception:
                if dest.exists() and dest.stat().st_size == 0:
                    dest.unlink()

    # Also check root boot-status.txt.
    boot_dest = out_dir / "boot-status.txt"
    try:
        _ftp_download_file(ftp, f"{base}/boot-status.txt", boot_dest)
        pulled_logs.append("boot-status.txt")
    except Exception:
        if boot_dest.exists() and boot_dest.stat().st_size == 0:
            boot_dest.unlink()

    if pull_media:
        album_root = "/Nintendo/Album"
        for year, y_is_dir in sorted(_ftp_list_entries(ftp, album_root)):
            if not y_is_dir or not album_date_dir_eligible(year, None, None, since):
                continue
            for month, m_is_dir in sorted(_ftp_list_entries(ftp, f"{album_root}/{year}")):
                if not m_is_dir or not album_date_dir_eligible(year, month, None, since):
                    continue
                for day, d_is_dir in sorted(_ftp_list_entries(ftp, f"{album_root}/{year}/{month}")):
                    if not d_is_dir or not album_date_dir_eligible(year, month, day, since):
                        continue
                    day_dir = f"{album_root}/{year}/{month}/{day}"
                    for fname, f_is_dir in sorted(_ftp_list_entries(ftp, day_dir)):
                        if f_is_dir or not is_album_media_after_since(fname, since):
                            continue
                        dest = out_dir / "media" / fname
                        try:
                            _ftp_download_file(ftp, f"{day_dir}/{fname}", dest)
                            pulled_media.append(dest)
                        except Exception:
                            if dest.exists() and dest.stat().st_size == 0:
                                dest.unlink()

    return {
        "logs": pulled_logs,
        "config": pulled_config,
        "media": [str(p) for p in pulled_media],
    }


def _ensure_av_extractor_binary() -> pathlib.Path | None:
    if platform.system() != "Darwin":
        return None
    digest = hashlib.sha256(AV_EXTRACTOR_SWIFT.encode("utf-8")).hexdigest()[:12]
    bin_path = pathlib.Path(tempfile.gettempdir()) / f"starboard_av_luma_{digest}"
    if bin_path.is_file():
        return bin_path
    src_path = bin_path.with_suffix(".swift")
    src_path.write_text(AV_EXTRACTOR_SWIFT, encoding="utf-8")
    tmp_bin = bin_path.with_suffix(".tmp")
    proc = subprocess.run(
        [
            "swiftc",
            "-O",
            "-framework",
            "AVFoundation",
            "-framework",
            "CoreGraphics",
            "-framework",
            "CoreVideo",
            "-framework",
            "ImageIO",
            str(src_path),
            "-o",
            str(tmp_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    tmp_bin.replace(bin_path)
    return bin_path


def decode_av_luma_stream(stream_bytes: bytes, label_prefix: str = "f") -> list[cfg.LumaFrame]:
    if len(stream_bytes) < 12:
        return []
    w, h, count = struct.unpack_from("<III", stream_bytes, 0)
    frame_bytes = w * h
    expected = 12 + count * 8 + count * frame_bytes
    if count == 0 or len(stream_bytes) < expected:
        return []
    pts_list = struct.unpack_from(f"<{count}d", stream_bytes, 12)
    pix_base = 12 + count * 8
    frames: list[cfg.LumaFrame] = []
    for idx in range(count):
        off = pix_base + idx * frame_bytes
        raw = stream_bytes[off : off + frame_bytes]
        frames.append(
            cfg.make_luma_frame_from_bytes(
                idx,
                f"{label_prefix}{idx:04d}",
                raw,
                w,
                h,
                pts=pts_list[idx],
            )
        )
    return frames


def analyze_mp4_clip(
    clip_path: pathlib.Path,
    *,
    keyframes_dir: pathlib.Path | None = None,
    sample_w: int = cfg.DEFAULT_SAMPLE_W,
    sample_h: int = cfg.DEFAULT_SAMPLE_H,
) -> dict[str, Any]:
    helper = _ensure_av_extractor_binary()
    if helper is None:
        return {
            "clip": clip_path.name,
            "skipped": True,
            "reason": "macOS AVFoundation swiftc helper unavailable",
            "glitch_count": 0,
            "anomalies": [],
        }
    with tempfile.NamedTemporaryFile(prefix="starboard_clip_", suffix=".bin", delete=False) as tf:
        bin_out = pathlib.Path(tf.name)
    try:
        cmd = [str(helper), str(clip_path), str(bin_out), str(sample_w), str(sample_h)]
        if keyframes_dir is not None:
            cmd.append(str(keyframes_dir / clip_path.stem))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return {
                "clip": clip_path.name,
                "skipped": True,
                "reason": proc.stderr.strip() or f"exit {proc.returncode}",
                "glitch_count": 0,
                "anomalies": [],
            }
        frames = decode_av_luma_stream(bin_out.read_bytes(), label_prefix=f"{clip_path.stem}:f")
        res = cfg.detect_glitches_from_luma_frames(frames)
        res["clip"] = clip_path.name
        res["skipped"] = False
        return res
    finally:
        bin_out.unlink(missing_ok=True)


def parse_session_logs(logs_dir: pathlib.Path) -> dict[str, Any]:
    """Parse perf.txt, hitches.txt, and deko3d.txt into structured summary metrics."""
    if (logs_dir / "logs").is_dir() and not (logs_dir / "perf.txt").is_file() and not (logs_dir / "deko3d.txt").is_file():
        logs_dir = logs_dir / "logs"

    summary: dict[str, Any] = {
        "logs_dir": str(logs_dir),
        "perf_present": False,
        "hitches_present": False,
        "deko3d_present": False,
        "windows": 0,
        "host_frames": 0,
        "fps_avg": 0.0,
        "pictures_fps_avg": 0.0,
        "gpu_ms_step_avg": 0.0,
        "gpu_ms_step_max": 0.0,
        "rt_ms_step_avg": 0.0,
        "rt_ms_step_max": 0.0,
        "scene_ms_avg": 0.0,
        "tail_ms_avg": 0.0,
        "drs_scale_dist": {},
        "superseded_frames": 0,
        "steady_superseded_frames": 0,
        "thin_frame": 0,
        "trans_unmatched": 0,
        "hold_2p": 0,
        "interp_dropped": 0,
        "gpu_late": 0,
        "replacements_count": 0,
        "replacements_mib": 0,
        "textures_live_mib": 0,
        "evicted": 0,
        "targets_count": 0,
        "targets_mib": 0,
        "raw_copies": 0,
        "derived": 0,
        "console_compiles": 0,
        "failures": 0,
        "hitch_count": 0,
        "top_hitches": [],
    }

    perf_path = logs_dir / "perf.txt"
    if perf_path.is_file():
        summary["perf_present"] = True
        raw = perf_path.read_text(errors="replace")
        session = analyze_hw_logs.slice_latest_session(raw, ("session_start", "host_frames=150 "))
        perf_rows: list[dict[str, str]] = []
        dk_rows: list[dict[str, str]] = []
        for line in session.splitlines():
            if line.startswith("host_frames="):
                perf_rows.append(analyze_hw_logs.parse_kv_line(line))
            elif line.startswith("dkperf "):
                dk_rows.append(analyze_hw_logs.parse_kv_line(line))

        summary["windows"] = len(perf_rows)
        if perf_rows:
            last = perf_rows[-1]
            summary["host_frames"] = analyze_hw_logs.as_int(last, "host_frames")
            summary["gpu_late"] = analyze_hw_logs.as_int(last, "gpu_late")
            steady = perf_rows[1:] if len(perf_rows) > 1 else perf_rows
            fps_vals = [analyze_hw_logs.as_float(r, "fps") for r in steady if "fps" in r]
            pic_vals = [analyze_hw_logs.as_float(r, "pictures_fps") for r in steady if "pictures_fps" in r]
            gpu_steps = [
                analyze_hw_logs.as_float(r, "gpu_ms_step")
                for r in perf_rows
                if "gpu_ms_step" in r and analyze_hw_logs.as_float(r, "gpu_ms_step") > 0.0
            ]
            rt_steps = [
                analyze_hw_logs.as_float(r, "rt_ms_step")
                for r in perf_rows
                if "rt_ms_step" in r and analyze_hw_logs.as_float(r, "rt_ms_step") > 0.0
            ]
            if fps_vals:
                summary["fps_avg"] = round(sum(fps_vals) / len(fps_vals), 2)
            if pic_vals:
                summary["pictures_fps_avg"] = round(sum(pic_vals) / len(pic_vals), 2)
            if gpu_steps:
                summary["gpu_ms_step_avg"] = round(sum(gpu_steps) / len(gpu_steps), 2)
                summary["gpu_ms_step_max"] = round(max(gpu_steps), 2)
            if rt_steps:
                summary["rt_ms_step_avg"] = round(sum(rt_steps) / len(rt_steps), 2)
                summary["rt_ms_step_max"] = round(max(rt_steps), 2)

            drs_counts: collections.Counter[str] = collections.Counter()
            for r in perf_rows:
                ds = analyze_hw_logs.as_float(r, "drs_scale")
                if ds > 0.0:
                    drs_counts[f"{ds:.2f}x"] += 1
            total_drs = sum(drs_counts.values())
            summary["drs_scale_dist"] = {
                k: {"windows": c, "pct": round(100.0 * c / total_drs, 1)}
                for k, c in sorted(drs_counts.items(), key=lambda kv: float(kv[0][:-1]))
            }
            summary["superseded_frames"] = sum(analyze_hw_logs.as_int(r, "superseded_frames") for r in perf_rows)
            summary["steady_superseded_frames"] = sum(analyze_hw_logs.as_int(r, "superseded_frames") for r in steady)
            summary["trans_unmatched"] = sum(analyze_hw_logs.as_int(r, "trans_unmatched") for r in perf_rows)
            summary["hold_2p"] = sum(
                analyze_hw_logs.as_int(r, "hold_2")
                + analyze_hw_logs.as_int(r, "hold_3")
                + analyze_hw_logs.as_int(r, "hold_4p")
                for r in perf_rows
            )
            summary["interp_dropped"] = sum(analyze_hw_logs.as_int(r, "interp_dropped") for r in perf_rows)

        if dk_rows:
            scene_vals = [analyze_hw_logs.as_float(r, "scene_ms") for r in dk_rows if "scene_ms" in r]
            tail_vals = [analyze_hw_logs.as_float(r, "tail_ms") for r in dk_rows if "tail_ms" in r]
            if scene_vals:
                summary["scene_ms_avg"] = round(sum(scene_vals) / len(scene_vals), 2)
            if tail_vals:
                summary["tail_ms_avg"] = round(sum(tail_vals) / len(tail_vals), 2)

    hitches_path = logs_dir / "hitches.txt"
    if hitches_path.is_file():
        summary["hitches_present"] = True
        h = analyze_hw_logs.parse_hitches(hitches_path)
        summary["thin_frame"] = int(h.get("thin_frames", 0))
        summary["hitch_count"] = int(h.get("count", 0))
        summary["top_hitches"] = [
            {
                "frame": ev["frame"],
                "dt_ms": round(ev["dt_ms"], 1),
                "bucket": ev["bucket"],
                "gpu_ms": round(ev["gpu_ms"], 1),
                "rt_ms": round(ev["rt_ms"], 1),
                "guest_ms": round(ev["guest_ms"], 1),
                "fs_ms": round(ev["fs_ms"], 1),
                "drs": round(ev.get("drs", 0.0), 2),
            }
            for ev in h.get("worst_events", [])[:5]
        ]

    deko_path = logs_dir / "deko3d.txt"
    if deko_path.is_file():
        summary["deko3d_present"] = True
        raw = deko_path.read_text(errors="replace")
        session = analyze_hw_logs.slice_latest_session(raw, ("deko3d:", "Deko3D", "shaders: fragment"))
        dk = analyze_hw_logs.parse_deko3d(deko_path)
        summary["evicted"] = int(dk.get("textures_evicted", 0))
        summary["textures_live_mib"] = int(dk.get("textures_live_mib", 0))
        summary["raw_copies"] = int(dk.get("raw_copies", 0))
        summary["derived"] = int(dk.get("derived_textures", 0))
        summary["console_compiles"] = int(dk.get("console_compiles", 0))
        summary["failures"] = int(dk.get("texture_failures", 0))
        for m in re.finditer(r"replacements=(\d+)\s+\((\d+)\s+MiB\)", session):
            summary["replacements_count"] = int(m.group(1))
            summary["replacements_mib"] = int(m.group(2))
        for m in re.finditer(r"targets=(\d+)\s+\((\d+)\s+MiB\)", session):
            summary["targets_count"] = int(m.group(1))
            summary["targets_mib"] = int(m.group(2))
        for m in re.finditer(r"\bfailures=(\d+)", session):
            summary["failures"] = max(summary["failures"], int(m.group(1)))

    return summary


def format_compact_report(
    game: str,
    summary: dict[str, Any],
    clip_results: Sequence[dict[str, Any]] = (),
    pulled: dict[str, Any] | None = None,
) -> str:
    """Format a compact <=25-line hardware session report."""
    lines: list[str] = [f"=== Switch Session Report: {game} ({summary['logs_dir']}) ==="]
    if pulled is not None:
        lines.append(
            f"pulled: logs={len(pulled.get('logs', []))} config={len(pulled.get('config', []))} "
            f"media={len(pulled.get('media', []))}"
        )
    if summary["perf_present"]:
        lines.append(
            f"perf: frames={summary['host_frames']} ({summary['windows']}w) "
            f"fps={summary['fps_avg']:.2f} pic_fps={summary['pictures_fps_avg']:.2f}"
        )
        lines.append(
            f"gpu/rt: gpu_ms_step={summary['gpu_ms_step_avg']:.2f} (max {summary['gpu_ms_step_max']:.2f}) | "
            f"rt_ms_step={summary['rt_ms_step_avg']:.2f} (max {summary['rt_ms_step_max']:.2f}) | "
            f"scene={summary['scene_ms_avg']:.2f} tail={summary['tail_ms_avg']:.2f}"
        )
        if summary["drs_scale_dist"]:
            dist_s = " ".join(f"{k}:{v['pct']:.0f}%({v['windows']})" for k, v in summary["drs_scale_dist"].items())
        else:
            dist_s = "n/a"
        lines.append(f"drs_scale: {dist_s}")
        lines.append(
            f"sync/jitter: superseded={summary['superseded_frames']} (steady={summary['steady_superseded_frames']}) "
            f"thin_frame={summary['thin_frame']} trans_unmatched={summary['trans_unmatched']} "
            f"hold_2p={summary['hold_2p']} dropped={summary['interp_dropped']} gpu_late={summary['gpu_late']}"
        )
    if summary["deko3d_present"]:
        lines.append(
            f"deko3d: replacements={summary['replacements_count']} ({summary['replacements_mib']} MiB) "
            f"live={summary['textures_live_mib']} MiB evicted={summary['evicted']} "
            f"targets={summary['targets_count']} ({summary['targets_mib']} MiB)"
        )
        lines.append(
            f"deko3d_ops: raw_copies={summary['raw_copies']} derived={summary['derived']} "
            f"console_compiles={summary['console_compiles']} failures={summary['failures']}"
        )
    if summary["top_hitches"]:
        lines.append(f"top_hitches (total={summary['hitch_count']}, thin_frame={summary['thin_frame']}):")
        for h in summary["top_hitches"][:5]:
            lines.append(
                f"  f={h['frame']:6d} dt={h['dt_ms']:5.1f}ms [{h['bucket']}] "
                f"gpu={h['gpu_ms']:.1f} rt={h['rt_ms']:.1f} guest={h['guest_ms']:.1f} "
                f"fs={h['fs_ms']:.1f} drs={h['drs']:.2f}"
            )
    if clip_results:
        total_glitches = sum(int(c.get("glitch_count", 0)) for c in clip_results)
        lines.append(f"clips ({len(clip_results)} scanned, total_glitches={total_glitches}):")
        for c in clip_results[:6]:
            if c.get("skipped"):
                lines.append(f"  {c['clip']}: skipped ({c.get('reason', 'unknown')})")
            else:
                lines.append(
                    f"  {c['clip']}: frames={c.get('frame_count', 0)} glitches={c.get('glitch_count', 0)} "
                    f"(black={len(c.get('black_flashes', []))} full={len(c.get('full_frame_anomalies', []))} "
                    f"tile={len(c.get('tile_anomalies', []))} overlay={len(c.get('overlay_spikes', []))})"
                )
    return "\n".join(lines[:25])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Read-only Switch FTP session puller and telemetry + AVFoundation video analyzer."
    )
    ap.add_argument("game", help="App folder slug under /switch/<slug>/")
    ap.add_argument("--since", default=None, help="Only pull Album media >= YYYYMMDDHHMMSS")
    ap.add_argument("--host", default="192.168.0.244", help="Switch FTP host (default: 192.168.0.244)")
    ap.add_argument("--port", type=int, default=5000, help="Switch FTP port (default: 5000)")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Destination directory for pulled session")
    ap.add_argument("--local-dir", type=pathlib.Path, default=None, help="Analyze an already-pulled local directory (no FTP)")
    ap.add_argument("--skip-media", action="store_true", help="Skip pulling /Nintendo/Album media")
    ap.add_argument("--extract-keyframes", action="store_true", help="Save 1-fps keyframe JPEGs alongside clip scan")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    if args.since is not None and (not args.since.isdigit() or len(args.since) != 14):
        ap.error("--since must be 14 digits YYYYMMDDHHMMSS")

    pulled: dict[str, Any] | None = None
    if args.local_dir is not None:
        out_dir = args.local_dir
        if not out_dir.is_dir():
            print(f"error: local directory does not exist: {out_dir}", file=sys.stderr)
            return 2
        mp4s = sorted(p for p in out_dir.rglob("*.mp4") if p.is_file())
    else:
        out_dir = args.out or pathlib.Path(f"switch-session-{args.game}")
        out_dir.mkdir(parents=True, exist_ok=True)
        ftp = ftplib.FTP()
        ftp.connect(args.host, args.port, timeout=15)
        ftp.login()
        ftp.set_pasv(True)
        try:
            pulled = pull_switch_tree_readonly(
                ftp,
                args.game,
                out_dir,
                since=args.since,
                pull_media=not args.skip_media,
            )
        finally:
            try:
                ftp.quit()
            except Exception:
                ftp.close()
        mp4s = [pathlib.Path(p) for p in pulled["media"] if p.lower().endswith(".mp4")]

    summary = parse_session_logs(out_dir)
    kf_dir = (out_dir / "keyframes") if args.extract_keyframes else None
    clip_results = [analyze_mp4_clip(p, keyframes_dir=kf_dir) for p in mp4s]

    payload = {
        "game": args.game,
        "out_dir": str(out_dir),
        "pulled": pulled,
        "summary": summary,
        "clips": clip_results,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_compact_report(args.game, summary, clip_results, pulled))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
