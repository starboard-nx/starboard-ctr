#!/usr/bin/env bash
# Unified hidden/background macOS Ryujinx runner for any Starboard Switch port.
# Never steals desktop focus (uses open -g -j + AppKit hide).
#
# Usage:
#   run-ryujinx.sh --game <slug> --nro <path.nro> [options]
#
# Options:
#   --game <slug>            Title slug matching sdmc:/switch/<slug>
#   --nro <path>             Path to .nro to run
#   --sd-src <dir>           Source SD directory containing game/ (or $STARBOARD_SD_SRC)
#   --secs <N>               Max wall-clock timeout in seconds (default: 40)
#   --frames <N>             Exit cleanly after N host frames
#   --shots <start:every[:end]>  Screenshot sequence schedule (default: 60:60)
#   --timeline <json>        Input timeline JSON file
#   --savestate <path>       Load a Switch/Ryujinx .state savestate directly at boot
#   --save-state-out <path:frame>  Save a state to <path> at <frame>
#   --savedata <dir>         Copy savedata directory into Ryujinx SD before launch
#   --dump-ui-draws <spec>   One-shot 2D UI draw dump spec (e.g. "120,240" or "every:60")
#   --hud-tune <ini>         Live HUD tuning INI copied to config/hud_tune.ini
#   --config <k=v>           Repeatable Switch config override (written to config/<k>)
#   --out-dir <dir>          Output directory for shots, logs, annotated PNGs, run_report.json
#   --fast-forward           Pass --throughput-benchmark
set -euo pipefail

GAME=""
NRO=""
SD_SRC=""
SECS=40
FRAMES=""
SHOTS="60:60"
TIMELINE=""
SAVESTATE=""
SAVE_STATE_OUT=""
SAVEDATA=""
DUMP_UI_DRAWS=""
HUD_TUNE=""
OUT_DIR=""
FAST_FORWARD=0
CONFIG_OVERRIDES=()

while [ $# -gt 0 ]; do
  case "$1" in
    --game) GAME="$2"; shift 2 ;;
    --nro) NRO="$2"; shift 2 ;;
    --sd-src) SD_SRC="$2"; shift 2 ;;
    --secs) SECS="$2"; shift 2 ;;
    --frames) FRAMES="$2"; shift 2 ;;
    --shots) SHOTS="$2"; shift 2 ;;
    --timeline) TIMELINE="$2"; shift 2 ;;
    --savestate) SAVESTATE="$2"; shift 2 ;;
    --save-state-out) SAVE_STATE_OUT="$2"; shift 2 ;;
    --savedata) SAVEDATA="$2"; shift 2 ;;
    --dump-ui-draws) DUMP_UI_DRAWS="$2"; shift 2 ;;
    --hud-tune) HUD_TUNE="$2"; shift 2 ;;
    --config) CONFIG_OVERRIDES+=("$2"); shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --fast-forward) FAST_FORWARD=1; shift ;;
    *) echo "error: unknown option '$1'" >&2; exit 2 ;;
  esac
done

[ -n "$GAME" ] || { echo "error: --game is required" >&2; exit 2; }
[ -n "$NRO" ] && [ -f "$NRO" ] || { echo "error: missing --nro: $NRO" >&2; exit 2; }

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RYU_DIR="$HOME/Library/Application Support/Ryujinx"
SD_DST="$RYU_DIR/sdcard/switch/$GAME"
RYU_APP="/Applications/Ryujinx.app"

if [ -z "$SD_SRC" ]; then
  if [ -n "${STARBOARD_SD_SRC:-}" ] && [ -d "$STARBOARD_SD_SRC" ]; then
    SD_SRC="$STARBOARD_SD_SRC"
  else
    SD_SRC="$SD_DST"
  fi
fi
if [ -z "$OUT_DIR" ]; then
  OUT_DIR="/tmp/starboard-ryu-${GAME}-$(date -u +%Y%m%dT%H%M%SZ)"
fi

mkdir -p "$SD_DST/config" "$SD_DST/shots" "$SD_DST/logs" "$SD_DST/shadercache" \
         "$SD_DST/game/exefs" "$SD_DST/savedata" "$SD_DST/savestates" \
         "$OUT_DIR/shots" "$OUT_DIR/logs"

install -m 0644 "$NRO" "$SD_DST/${GAME}.nro"

if [ "$SD_SRC" != "$SD_DST" ] && [ -d "$SD_SRC/game" ]; then
  for f in "${GAME}_title_aot.so" sm3dl_title_aot.so code.bin exheader.bin romfs.bin \
           "${GAME}_native_process_manifest.json" sm3dl_native_process_manifest.json; do
    if [ -f "$SD_SRC/game/$f" ]; then
      cmp -s "$SD_SRC/game/$f" "$SD_DST/game/$f" 2>/dev/null || install -m 0644 "$SD_SRC/game/$f" "$SD_DST/game/$f"
    fi
  done
  for ef in "$SD_SRC/game/exefs/"*; do
    [ -f "$ef" ] || continue
    bn=$(basename "$ef")
    cmp -s "$ef" "$SD_DST/game/exefs/$bn" 2>/dev/null || install -m 0644 "$ef" "$SD_DST/game/exefs/$bn"
  done
  [ -f "$SD_SRC/resources.o2r" ] && install -m 0644 "$SD_SRC/resources.o2r" "$SD_DST/resources.o2r"
fi

if [ -n "$SAVEDATA" ] && [ -d "$SAVEDATA" ]; then
  cp -Rf "$SAVEDATA/." "$SD_DST/savedata/"
fi

# Clean per-run logs, shots, and stale dev configs.
rm -f "$SD_DST"/shots/* "$SD_DST/boot-status.txt" "$SD_DST/logs/"*.txt \
      "$SD_DST/logs/"*.jsonl "$SD_DST/logs/stderr.log" \
      "$SD_DST/config/dump_ui_draws" "$SD_DST/config/hud_tune.ini"
rm -rf "$SD_DST/logs/deko3d_shaders" "$SD_DST/shadercache/failed"

# Base deterministic bring-up config.
: > "$SD_DST/config/stderr_log"
echo "deko3d" > "$SD_DST/config/renderer"
echo 4 > "$SD_DST/config/deko3d_swapchain_images"
echo 1 > "$SD_DST/config/shader_fast"
echo 1 > "$SD_DST/config/gpu_raw_copies"
echo 1 > "$SD_DST/config/gx_worker"
echo 3 > "$SD_DST/config/resolution_scale"
echo 4.5 > "$SD_DST/config/resolution_scale_docked"
[ -n "$DUMP_UI_DRAWS" ] && printf '%s\n' "$DUMP_UI_DRAWS" > "$SD_DST/config/dump_ui_draws"
[ -n "$HUD_TUNE" ] && [ -f "$HUD_TUNE" ] && install -m 0644 "$HUD_TUNE" "$SD_DST/config/hud_tune.ini"
for pair in "${CONFIG_OVERRIDES[@]:-}"; do
  [ -n "$pair" ] || continue
  key="${pair%%=*}"
  val="${pair#*=}"
  printf '%s\n' "$val" > "$SD_DST/config/$key"
done

IFS=':' read -r SHOT_START SHOT_EVERY SHOT_END <<< "$SHOTS"
SHOT_START="${SHOT_START:-60}"
SHOT_EVERY="${SHOT_EVERY:-60}"

{
  echo "--screenshot"
  echo "sdmc:/switch/$GAME/shots/q.png"
  echo "--screenshot-sequence"
  echo "--screenshot-start-frame"
  echo "$SHOT_START"
  echo "--screenshot-interval"
  echo "$SHOT_EVERY"
  [ -n "${SHOT_END:-}" ] && { echo "--screenshot-end-frame"; echo "$SHOT_END"; }
  if [ -n "$SAVESTATE" ]; then
    [ -f "$SAVESTATE" ] || { echo "error: missing --savestate: $SAVESTATE" >&2; exit 2; }
    install -m 0644 "$SAVESTATE" "$SD_DST/savestates/replay_in.state"
    echo "--load-state"
    echo "sdmc:/switch/$GAME/savestates/replay_in.state"
  fi
  if [ -n "$SAVE_STATE_OUT" ]; then
    local_out="${SAVE_STATE_OUT%:*}"
    local_fr="${SAVE_STATE_OUT##*:}"
    echo "--save-state"
    echo "sdmc:/switch/$GAME/savestates/replay_out.state"
    echo "--save-state-frame"
    echo "${local_fr:-600}"
  fi
  [ "$FAST_FORWARD" = "1" ] && echo "--throughput-benchmark"
  [ -n "$FRAMES" ] && { echo "--frames"; echo "$FRAMES"; }
  if [ -n "$TIMELINE" ]; then
    install -m 0644 "$TIMELINE" "$SD_DST/config/timeline.json"
    echo "--input-timeline"
    echo "sdmc:/switch/$GAME/config/timeline.json"
  fi
} > "$SD_DST/config/extra_args.txt"

# Wait for any previous Ryujinx instance to exit cleanly.
for _ in $(seq 1 20); do
  pgrep -x Ryujinx >/dev/null 2>&1 || break
  sleep 0.5
done

LOG="$OUT_DIR/ryujinx.log"
LOG_ERR="$OUT_DIR/ryujinx.err.log"
: > "$LOG"
: > "$LOG_ERR"
echo "Launching hidden Ryujinx (${SECS}s max): $SD_DST/${GAME}.nro -> $OUT_DIR"
open -g -j -n -W -a "$RYU_APP" --stdout "$LOG" --stderr "$LOG_ERR" --args \
  --no-gui --graphics-backend Vulkan --audio-volume 0 --vsync-mode Unbounded \
  "$SD_DST/${GAME}.nro" &
OPEN_PID=$!

RYU_PID=""
for _ in $(seq 1 50); do
  RYU_PID=$(pgrep -nx Ryujinx 2>/dev/null || true)
  [ -n "$RYU_PID" ] && break
  kill -0 "$OPEN_PID" 2>/dev/null || break
  sleep 0.2
done
RYU_PID="${RYU_PID:-$OPEN_PID}"
osascript -l JavaScript -e "ObjC.import('AppKit'); var a = \$.NSRunningApplication.runningApplicationWithProcessIdentifier($RYU_PID); if (a && !a.isNil()) a.hide;" >/dev/null 2>&1 || true

(
  ticks=0
  max_ticks=$((SECS * 5))
  while kill -0 "$RYU_PID" 2>/dev/null; do
    if [ "$ticks" -le 30 ] && [ $((ticks % 5)) -eq 0 ]; then
      osascript -l JavaScript -e "ObjC.import('AppKit'); var a = \$.NSRunningApplication.runningApplicationWithProcessIdentifier($RYU_PID); if (a && !a.isNil() && !a.isHidden) a.hide;" >/dev/null 2>&1 || true
    fi
    if grep -qE '^status=(completed|failed|cancelled)' "$SD_DST/boot-status.txt" 2>/dev/null; then
      kill -TERM "$RYU_PID" 2>/dev/null || true
      sleep 0.4
      kill -KILL "$RYU_PID" 2>/dev/null || true
      kill "$OPEN_PID" 2>/dev/null || true
      break
    fi
    if [ "$ticks" -ge "$max_ticks" ]; then
      kill -TERM "$RYU_PID" 2>/dev/null || true
      sleep 0.8
      kill -KILL "$RYU_PID" 2>/dev/null || true
      kill "$OPEN_PID" 2>/dev/null || true
      break
    fi
    sleep 0.2
    ticks=$((ticks + 1))
  done
) &
WATCHER=$!

wait "$OPEN_PID" 2>/dev/null || true
kill "$WATCHER" 2>/dev/null || true
wait "$WATCHER" 2>/dev/null || true

cp -f "$SD_DST"/shots/*.png "$OUT_DIR/shots/" 2>/dev/null || true
cp -f "$SD_DST"/logs/*.txt "$SD_DST"/logs/*.jsonl "$SD_DST"/logs/stderr.log "$OUT_DIR/logs/" 2>/dev/null || true
cp -f "$SD_DST/boot-status.txt" "$OUT_DIR/boot-status.txt" 2>/dev/null || true
if [ -n "$SAVE_STATE_OUT" ] && [ -f "$SD_DST/savestates/replay_out.state" ]; then
  out_state_path="${SAVE_STATE_OUT%:*}"
  install -m 0644 "$SD_DST/savestates/replay_out.state" "$out_state_path"
fi

# Auto-annotate matching UI draw dumps if present.
if [ -f "$OUT_DIR/logs/ui_draws.jsonl" ] && [ -f "$SCRIPT_DIR/annotate_ui_draws.py" ]; then
  last_shot=$(ls -1 "$OUT_DIR/shots/"*.png 2>/dev/null | sort | tail -n 1 || true)
  if [ -n "$last_shot" ]; then
    python3 "$SCRIPT_DIR/annotate_ui_draws.py" \
      --draws "$OUT_DIR/logs/ui_draws.jsonl" \
      --png "$last_shot" \
      --out-png "$OUT_DIR/annotated_ui_draws.png" \
      > "$OUT_DIR/ui_draws_table.md" 2>/dev/null || true
  fi
fi

# Write structured run_report.json for fast automated inspection.
python3 - "$OUT_DIR" "$GAME" "$NRO" <<'PYEOF'
import glob, json, os, sys
out_dir, game, nro = sys.argv[1], sys.argv[2], sys.argv[3]
boot = {}
bp = os.path.join(out_dir, "boot-status.txt")
if os.path.exists(bp):
    for line in open(bp, errors="replace"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            boot[k] = v
shots = sorted(glob.glob(os.path.join(out_dir, "shots", "*.png")))
ui_draws = os.path.join(out_dir, "logs", "ui_draws.jsonl")
hitches = os.path.join(out_dir, "logs", "hitches.txt")
rep = {
    "game": game,
    "nro": nro,
    "out_dir": out_dir,
    "boot_status": boot,
    "shot_count": len(shots),
    "shots": shots,
    "ui_draws_jsonl": ui_draws if os.path.exists(ui_draws) else None,
    "annotated_png": os.path.join(out_dir, "annotated_ui_draws.png") if os.path.exists(os.path.join(out_dir, "annotated_ui_draws.png")) else None,
    "hitch_lines": sum(1 for _ in open(hitches, errors="replace")) if os.path.exists(hitches) else 0,
}
rp = os.path.join(out_dir, "run_report.json")
with open(rp, "w") as f:
    json.dump(rep, f, indent=2)
print(json.dumps(rep, indent=2))
PYEOF
