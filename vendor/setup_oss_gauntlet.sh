#!/usr/bin/env bash
# One-time setup for the open-source gauntlet (a local Showdown server and
# Nolelle's bot). Everything is pinned; rerunning skips finished steps.
#
#   bash vendor/setup_oss_gauntlet.sh            # then: bash benchmarks/oss/run_nolelle.sh
#
# Installs, all inside this checkout:
#   vendor/pokemon-showdown/node_modules  npm ci from Showdown's own package-lock (commit in fetch.sh)
#   vendor/.venv-oss                      Python 3.12 with poke-env 0.15.0 and numpy 2.x, as in
#                                         Nolelle's uv.lock (the bot's code stays in vendor/, not in git)
#   websockets for our client in the current Python (pyproject extra "client")
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
t0=$(date +%s)
bash vendor/fetch.sh
if [ ! -d vendor/pokemon-showdown/node_modules ]; then
  (cd vendor/pokemon-showdown && npm ci --no-audit --no-fund --omit=optional)
fi
(cd vendor/pokemon-showdown && [ -f config/config.js ] || cp config/config-example.js config/config.js)
(cd vendor/pokemon-showdown && node build >/dev/null)
if [ ! -x vendor/.venv-oss/bin/python ]; then
  uv venv --python 3.12 vendor/.venv-oss
fi
uv pip install --python vendor/.venv-oss/bin/python "poke-env==0.15.0" "numpy>=2.0,<3"
"$PY" -m pip install -q "websockets>=13"
echo "oss gauntlet ready in $(( $(date +%s) - t0 )) s"
