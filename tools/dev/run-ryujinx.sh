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
#   --config <k=v>           Repeatable Switch config override (hermetic: restored on exit unless --keep-config)
#   --keep-config            Leave --config overrides on Ryujinx SD after exit
#   --crop-ui <name:x,y,w,h> Repeatable zoomed UI crop spec saved to <out-dir>/ui_crops/
#   --out-dir <dir>          Output directory for shots, logs, crops, annotated PNGs, run_report.json
#   --switch-profile         Match shipping Switch VSync (60 Hz), 3-image swapchain, and 17.0 ms hitch/spike logs (default)
#   --fast-vsync             Use Unbounded VSync instead of real 60 Hz Switch VSync
#   --handheld               Run Ryujinx in 720p handheld Switch mode (--disable-docked-mode)
#   --docked                 Run Ryujinx in 1080p docked Switch mode (default)
#   --language <Lang>        Override Switch OS system language (e.g. German, French, Japanese)
#   --region <Region>        Override Switch OS system region (e.g. Europe, USA, Japan)
#   --sd-delay-ms <N>        Simulate Switch microSD read latency via config/file_read_delay_ms (hermetic)
#   --drs-scale <S>          Exercise Switch DRS scale via config/resolution_scale[_docked] (hermetic)
#   --prepass <auto|on|off>  Exercise depth prepass mode via config/depth_prepass (hermetic)
#   --fast-forward           Pass --throughput-benchmark (implies --fast-vsync)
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
SWITCH_PROFILE=1
HANDHELD=0
DOCKED=0
SYS_LANG=""
SYS_REGION=""
SD_DELAY_MS=""
DRS_SCALE=""
PREPASS_MODE=""
KEEP_CONFIG=0
CONFIG_OVERRIDES=()
CROP_UI_SPECS=()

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
    --keep-config) KEEP_CONFIG=1; shift ;;
    --crop-ui) CROP_UI_SPECS+=("$2"); shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --switch-profile) SWITCH_PROFILE=1; shift ;;
    --fast-vsync) SWITCH_PROFILE=0; shift ;;
    --handheld) HANDHELD=1; DOCKED=0; shift ;;
    --docked) DOCKED=1; HANDHELD=0; shift ;;
    --language) SYS_LANG="$2"; shift 2 ;;
    --region) SYS_REGION="$2"; shift 2 ;;
    --sd-delay-ms) SD_DELAY_MS="$2"; shift 2 ;;
    --drs-scale) DRS_SCALE="$2"; shift 2 ;;
    --prepass) PREPASS_MODE="$2"; shift 2 ;;
    --fast-forward) FAST_FORWARD=1; SWITCH_PROFILE=0; shift ;;
    -h|--help) sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; exit 2 ;;
  esac
done

[ -n "$GAME" ] || { echo "error: --game is required" >&2; exit 2; }

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RYU_DIR="$HOME/Library/Application Support/Ryujinx"
SD_DST="$RYU_DIR/sdcard/switch/$GAME"
if [ -z "$NRO" ]; then
  # Prefer freshly staged dev NRO from starboard-dev.sh build <game> emu so edits
  # are never silently masked by an older copy sitting on Ryujinx's virtual SD.
  WORKSPACE_PARENT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
  for cand in \
    "$WORKSPACE_PARENT/${GAME}-switch/work/mac-ryujinx/${GAME}-emu-dev.nro" \
    "$HOME/Projects/${GAME}-switch/work/mac-ryujinx/${GAME}-emu-dev.nro" \
    "$WORKSPACE_PARENT/sm3dl-switch/work/${GAME}-bringup/${GAME}-emu-dev.nro" \
    "$HOME/Projects/sm3dl-switch/work/${GAME}-bringup/${GAME}-emu-dev.nro" \
    "$SD_DST/${GAME}.nro"; do
    if [ -f "$cand" ]; then
      NRO="$cand"
      break
    fi
  done
fi
[ -f "$NRO" ] || { echo "error: missing --nro: $NRO" >&2; exit 2; }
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

if [ ! "$NRO" -ef "$SD_DST/${GAME}.nro" ]; then
  install -m 0644 "$NRO" "$SD_DST/${GAME}.nro"
fi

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

# Base shipping Switch config (3-image swapchain, deko3d, fast shaders, GX worker).
: > "$SD_DST/config/stderr_log"
echo "deko3d" > "$SD_DST/config/renderer"
rm -f "$SD_DST/config/deko3d_swapchain_images"
echo 1 > "$SD_DST/config/shader_fast"
echo 1 > "$SD_DST/config/gpu_raw_copies"
echo 1 > "$SD_DST/config/gx_worker"
echo 3 > "$SD_DST/config/resolution_scale"
echo 4.5 > "$SD_DST/config/resolution_scale_docked"
[ -n "$DUMP_UI_DRAWS" ] && printf '%s\n' "$DUMP_UI_DRAWS" > "$SD_DST/config/dump_ui_draws"
[ -n "$HUD_TUNE" ] && [ -f "$HUD_TUNE" ] && install -m 0644 "$HUD_TUNE" "$SD_DST/config/hud_tune.ini"

# Convert Switch-parity flags into hermetic config overrides (backed up & restored on exit).
if [ "$SWITCH_PROFILE" = "1" ]; then
  CONFIG_OVERRIDES=("hitch_threshold_ms=17.0" "frame_spikes=1" "${CONFIG_OVERRIDES[@]:-}")
fi
if [ -n "$SYS_LANG" ]; then
  CONFIG_OVERRIDES+=("use_system_language=1" "language=")
fi
if [ -n "$SD_DELAY_MS" ]; then
  CONFIG_OVERRIDES+=("file_read_delay_ms=$SD_DELAY_MS")
fi
if [ -n "$DRS_SCALE" ]; then
  if [ "$HANDHELD" = "1" ]; then
    CONFIG_OVERRIDES+=("resolution_scale=$DRS_SCALE")
  else
    CONFIG_OVERRIDES+=("resolution_scale_docked=$DRS_SCALE")
  fi
fi
if [ -n "$PREPASS_MODE" ]; then
  CONFIG_OVERRIDES+=("depth_prepass=$PREPASS_MODE")
fi
CONFIG_BACKUP_DIR=""
restore_hermetic_configs() {
  if [ "$KEEP_CONFIG" = "1" ]; then
    return
  fi
  rm -f "$SD_DST/config/extra_args.txt" "$SD_DST/config/timeline.json" \
        "$SD_DST/config/dump_ui_draws" "$SD_DST/config/hud_tune.ini" \
        "$SD_DST/savestates/replay_in.state" "$SD_DST/savestates/replay_out.state"
  if [ -z "$CONFIG_BACKUP_DIR" ]; then
    return
  fi
  for pair in "${CONFIG_OVERRIDES[@]:-}"; do
    [ -n "$pair" ] || continue
    local key="${pair%%=*}"
    if [ -f "$CONFIG_BACKUP_DIR/$key" ]; then
      cp -f "$CONFIG_BACKUP_DIR/$key" "$SD_DST/config/$key"
    else
      rm -f "$SD_DST/config/$key"
    fi
  done
  rm -rf "$CONFIG_BACKUP_DIR"
}
trap restore_hermetic_configs EXIT

if [ "$KEEP_CONFIG" != "1" ] && [ "${#CONFIG_OVERRIDES[@]}" -gt 0 ]; then
  CONFIG_BACKUP_DIR="$(mktemp -d /tmp/starboard-ryu-cfg.XXXXXX)"
fi
for pair in "${CONFIG_OVERRIDES[@]:-}"; do
  [ -n "$pair" ] || continue
  key="${pair%%=*}"
  val="${pair#*=}"
  if [ -n "$CONFIG_BACKUP_DIR" ] && [ -f "$SD_DST/config/$key" ] && [ ! -f "$CONFIG_BACKUP_DIR/$key" ]; then
    cp -f "$SD_DST/config/$key" "$CONFIG_BACKUP_DIR/$key"
  fi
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
    echo "--savestate-action"
    echo "${local_fr:-600}:save:sdmc:/switch/$GAME/savestates/replay_out.state"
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
RYU_ARGS=(--no-gui --graphics-backend Vulkan --audio-volume 0)
if [ "$SWITCH_PROFILE" = "1" ]; then
  RYU_ARGS+=(--vsync-mode Switch)
else
  RYU_ARGS+=(--vsync-mode Unbounded)
fi
[ "$HANDHELD" = "1" ] && RYU_ARGS+=(--disable-docked-mode)
[ -n "$SYS_LANG" ] && RYU_ARGS+=(--system-language "$SYS_LANG")
[ -n "$SYS_REGION" ] && RYU_ARGS+=(--system-region "$SYS_REGION")
RYU_ARGS+=("$SD_DST/${GAME}.nro")

echo "Launching hidden Ryujinx (${SECS}s max, vsync=$([ "$SWITCH_PROFILE" = "1" ] && echo Switch || echo Unbounded)$( [ "$HANDHELD" = "1" ] && echo ', handheld' || echo ', docked' )): $SD_DST/${GAME}.nro -> $OUT_DIR"
open -g -j -n -W -a "$RYU_APP" --stdout "$LOG" --stderr "$LOG_ERR" --args "${RYU_ARGS[@]}" &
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
    if grep -qE '^(status=(completed|failed|cancelled)|stage=runtime_window_closed)' "$SD_DST/boot-status.txt" 2>/dev/null; then
      # Allow up to 6.0s for window/GPU teardown to write status=completed before terminating.
      for _w in $(seq 1 30); do
        grep -qE '^status=(completed|failed|cancelled)' "$SD_DST/boot-status.txt" 2>/dev/null && break
        sleep 0.2
      done
      sleep 0.2
      kill -TERM "$RYU_PID" 2>/dev/null || true
      sleep 0.4
      kill -KILL "$RYU_PID" 2>/dev/null || true
      kill "$OPEN_PID" 2>/dev/null || true
      sleep 0.3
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

# Write structured run_report.json (with telemetry + optional --crop-ui crops).
REPORT_ARGS=(--out-dir "$OUT_DIR" --game "$GAME" --nro "$NRO")
for spec in "${CROP_UI_SPECS[@]:-}"; do
  [ -n "$spec" ] && REPORT_ARGS+=(--crop-ui "$spec")
done
python3 "$SCRIPT_DIR/parse_ryujinx_report.py" "${REPORT_ARGS[@]}"
