#!/usr/bin/env bash
# Play a checkpoint against Nolelle's bot on a LOCAL Showdown server, greedy
# and sampled, on mirrored pairs of the held-out Reg M-C teams.
#
#   bash benchmarks/oss/run_nolelle.sh CHECKPOINT [PAIRS] [OUT_DIR]
set -euo pipefail
cd "$(dirname "$0")/../.."
CK="$1"; PAIRS="${2:-50}"; OUT="${3:-runs/gauntlet}"
PY="${PYTHON:-python3}"
mkdir -p "$OUT"
(cd vendor/pokemon-showdown && exec node pokemon-showdown start 8000 --no-security > /tmp/showdown.log 2>&1) &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true; pkill -f nolelle_opponent.py 2>/dev/null || true' EXIT
for i in $(seq 60); do curl -s localhost:8000 >/dev/null && break; sleep 1; done
for mode in greedy sampled; do
  flag=""; [ "$mode" = sampled ] && flag="--sample"
  vendor/.venv-oss/bin/python benchmarks/oss/nolelle_opponent.py --pairs "$PAIRS" > "$OUT/nolelle_${mode}.log" 2>&1 &
  BOT=$!
  sleep 15  # the bot loads its usage priors before it logs in
  "$PY" -m vgc_ai.showdown_client --checkpoint "$CK" --challenge nolelle-local --pool benchmarks/team_pools/regmc_eval_50.json \
    --pairs "$PAIRS" $flag --out "$OUT/nolelle_${mode}.json" --save-logs "$OUT/logs_${mode}"
  wait $BOT || true
done
