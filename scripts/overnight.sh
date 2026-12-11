#!/usr/bin/env bash
# Run resumable training chunks back to back until a wall-clock deadline,
# stopping early when the compute-unit balance drops below a floor.
#
#   scripts/overnight.sh --until "2026-12-12 00:00" --chunk-hours 2.5 --run runs/l4_fa [--preset l4] [--set k=v ...]
#
# Each chunk is scripts/orchestrate_colab.sh, which always downloads the latest
# checkpoint and stops the VM on exit. This never buys compute units.
set -uo pipefail
UNTIL=""; CHUNK=2.5; FLOOR=10; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --until) UNTIL="$2"; shift 2 ;;
    --chunk-hours) CHUNK="$2"; shift 2 ;;
    --floor) FLOOR="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
cd "$(dirname "$0")/.."
AUTH="${COLAB_AUTH_FLAG---auth=adc}"
end=$(date -u -d "$UNTIL" +%s)
log() { echo "[overnight $(date -u +%H:%M:%S)] $*"; }
balance() { colab $AUTH usage 2>/dev/null | grep -oiE "balance[^0-9]*[0-9.]+" | grep -oE "[0-9.]+$" | head -1; }
n=0
while :; do
  now=$(date -u +%s); left_h=$(python3 -c "print(($end - $now) / 3600)")
  if python3 -c "import sys; sys.exit(0 if $left_h < 0.75 else 1)"; then log "deadline reached"; break; fi
  bal=$(balance); log "balance ${bal:-unknown} units, ${left_h:0:4} h left"
  if [ -n "$bal" ] && python3 -c "import sys; sys.exit(0 if float('$bal') < $FLOOR else 1)"; then
    log "balance under $FLOOR units: stopping"; break
  fi
  hours=$(python3 -c "print(round(min($CHUNK, $left_h - 0.4), 2))")  # leave time for setup and download
  n=$((n + 1)); log "chunk $n: $hours h"
  bash scripts/orchestrate_colab.sh --hours "$hours" "${ARGS[@]}" || log "chunk $n exited with an error (checkpoint kept)"
  sleep 30
done
colab $AUTH sessions 2>&1 | tail -3
log "done after $n chunks; balance $(balance)"
