# kit/ui.sh — Starboard (starboard-nx/.github) terminal theme for Bash scripts.
# Pure Bash 3.2 built-ins only (zero external commands like tput/tr/grep) so it works
# on macOS, Linux, containers, and minimal-PATH test harnesses.
#
# Palette (matching starboard-nx/.github/assets/starboard-nx-banner.svg):
#   Port / Joy-Con Red:      #FF3B4E  (left horizon bar, errors)
#   Starboard / Joy-Con Cyan:#00C3E3  (right horizon bar, step badges)
#   Sail White:              #F8FAFC  (centre horizon bar, headings)
#   Lantern / Star Gold:     #FACC15  (star mark, warnings, highlights)
#   Ocean Blue:              #38BDF8  (product title)
#   Slate:                   #64748B  (muted notes, brackets)
#   Mint:                    #34D399  (completion headline)

if [ "${_STARBOARD_UI_LOADED:-0}" = "1" ]; then
  return 0 2>/dev/null || exit 0
fi
_STARBOARD_UI_LOADED=1

_SB_CAP=1
case "${COLORTERM:-}" in
  *truecolor*|*TRUECOLOR*|*24bit*|*24BIT*) _SB_CAP=2 ;;
esac
case "${TERM_PROGRAM:-}" in
  iTerm.app|vscode|WezTerm|ghostty|Ghostty|Hyper|Alacritty|WarpTerminal) _SB_CAP=2 ;;
esac
if [ -n "${WT_SESSION:-}" ]; then
  _SB_CAP=2
fi

_SB_COLOR_OUT=0
_SB_COLOR_ERR=0
if [ -n "${NO_COLOR:-}" ]; then
  _SB_COLOR_OUT=0
  _SB_COLOR_ERR=0
elif { [ -n "${FORCE_COLOR:-}" ] && [ "${FORCE_COLOR}" != "0" ]; } || \
     { [ -n "${CLICOLOR_FORCE:-}" ] && [ "${CLICOLOR_FORCE}" != "0" ]; }; then
  _SB_COLOR_OUT=$_SB_CAP
  _SB_COLOR_ERR=$_SB_CAP
elif [ "${TERM:-}" != "dumb" ] && [ -n "${TERM:-}" ]; then
  if [ -t 1 ]; then
    _SB_COLOR_OUT=$_SB_CAP
  fi
  if [ -t 2 ]; then
    _SB_COLOR_ERR=$_SB_CAP
  fi
fi

_SB_UNICODE=0
if [ "$_SB_COLOR_OUT" -gt 0 ] || [ "$_SB_COLOR_ERR" -gt 0 ]; then
  case "${LC_ALL:-${LC_CTYPE:-${LANG:-}}}" in
    *[Uu][Tt][Ff]-8*|*[Uu][Tt][Ff]8*) _SB_UNICODE=1 ;;
  esac
fi

_sb_init_palette() {
  local mode=$1
  if [ "$mode" -eq 2 ]; then
    _SB_Z=$'\033[0m'
    _SB_B=$'\033[1m'
    _SB_R=$'\033[38;2;255;59;78m'
    _SB_C=$'\033[38;2;0;195;227m'
    _SB_W=$'\033[38;2;248;250;252m'
    _SB_G=$'\033[38;2;250;204;21m'
    _SB_O=$'\033[38;2;56;189;248m'
    _SB_S=$'\033[38;2;100;116;139m'
    _SB_M=$'\033[38;2;52;211;153m'
  elif [ "$mode" -eq 1 ]; then
    _SB_Z=$'\033[0m'
    _SB_B=$'\033[1m'
    _SB_R=$'\033[38;5;203m'
    _SB_C=$'\033[38;5;44m'
    _SB_W=$'\033[38;5;255m'
    _SB_G=$'\033[38;5;220m'
    _SB_O=$'\033[38;5;39m'
    _SB_S=$'\033[38;5;244m'
    _SB_M=$'\033[38;5;79m'
  else
    _SB_Z="" _SB_B="" _SB_R="" _SB_C="" _SB_W="" _SB_G="" _SB_O="" _SB_S="" _SB_M=""
  fi
}

sb_color_enabled_stdout() {
  [ "$_SB_COLOR_OUT" -gt 0 ]
}

sb_rule() {
  _sb_init_palette "$_SB_COLOR_OUT"
  if [ "$_SB_UNICODE" -eq 1 ]; then
    printf '  %s━━━━━━━━━━━━━━━━━━%s━━━━━━━━━━━━━━%s━━━━━━━━━━━━━━━━━━%s\n' \
      "$_SB_R" "$_SB_W" "$_SB_C" "$_SB_Z"
  else
    printf '  %s------------------%s--------------%s------------------%s\n' \
      "$_SB_R" "$_SB_W" "$_SB_C" "$_SB_Z"
  fi
}

sb_banner() {
  local product=$1
  local subtitle=${2:-}
  _sb_init_palette "$_SB_COLOR_OUT"
  local star="*" sep="-"
  if [ "$_SB_UNICODE" -eq 1 ]; then
    star="✦"
    sep="·"
  fi
  printf '\n  %s%s%s  %sSTARBOARD%s  %s%s%s  %s%s%s\n' \
    "$_SB_G" "$star" "$_SB_Z" \
    "$_SB_B" "$_SB_Z" \
    "$_SB_S" "$sep" "$_SB_Z" \
    "$_SB_O" "$product" "$_SB_Z"
  sb_rule
  if [ -n "$subtitle" ]; then
    printf '  %s%s%s\n' "$_SB_S" "$subtitle" "$_SB_Z"
  fi
}

sb_step() {
  local badge=$1
  local title=$2
  local meta=${3:-}
  _sb_init_palette "$_SB_COLOR_OUT"
  if [ -n "$meta" ]; then
    printf '\n  %s[%s%s%s%s%s%s]%s %s%s%s  %s(%s)%s\n' \
      "$_SB_S" "$_SB_Z" "$_SB_B" "$_SB_C" "$badge" "$_SB_Z" "$_SB_S" "$_SB_Z" \
      "$_SB_B" "$title" "$_SB_Z" \
      "$_SB_S" "$meta" "$_SB_Z"
  else
    printf '\n  %s[%s%s%s%s%s%s]%s %s%s%s\n' \
      "$_SB_S" "$_SB_Z" "$_SB_B" "$_SB_C" "$badge" "$_SB_Z" "$_SB_S" "$_SB_Z" \
      "$_SB_B" "$title" "$_SB_Z"
  fi
}

sb_info() {
  _sb_init_palette "$_SB_COLOR_OUT"
  printf '  %s%s%s\n' "$_SB_S" "$*" "$_SB_Z"
}

sb_kv() {
  local key=$1
  local val=$2
  _sb_init_palette "$_SB_COLOR_OUT"
  printf '     %s%-11s%s %s\n' "$_SB_S" "$key" "$_SB_Z" "$val"
}

sb_kv_accent() {
  local key=$1
  local val=$2
  _sb_init_palette "$_SB_COLOR_OUT"
  printf '     %s%-11s%s %s%s%s%s\n' "$_SB_S" "$key" "$_SB_Z" "$_SB_B" "$_SB_C" "$val" "$_SB_Z"
}

sb_ok() {
  local headline=$1
  local detail=${2:-}
  _sb_init_palette "$_SB_COLOR_OUT"
  local star="*"
  if [ "$_SB_UNICODE" -eq 1 ]; then
    star="✦"
  fi
  printf '\n  %s%s%s  %s%s%s%s\n' "$_SB_G" "$star" "$_SB_Z" "$_SB_B" "$_SB_M" "$headline" "$_SB_Z"
  sb_rule
  if [ -n "$detail" ]; then
    printf '     %s\n' "$detail"
  fi
}

sb_warn() {
  _sb_init_palette "$_SB_COLOR_ERR"
  printf '%s%sWarning:%s %s\n' "$_SB_B" "$_SB_G" "$_SB_Z" "$*" >&2
}

sb_note() {
  _sb_init_palette "$_SB_COLOR_ERR"
  printf '%s%sNote:%s %s\n' "$_SB_B" "$_SB_O" "$_SB_Z" "$*" >&2
}

sb_err() {
  _sb_init_palette "$_SB_COLOR_ERR"
  if [ "$_SB_COLOR_ERR" -gt 0 ]; then
    printf '%s%sError:%s %s\n' "$_SB_B" "$_SB_R" "$_SB_Z" "$*" >&2
  else
    printf '%s\n' "$*" >&2
  fi
}
