#!/usr/bin/env bash
# Run a benchmark suite (scripts/bench_suite.py) on a Colab L4 and pull the results.
#
#   scripts/orchestrate_bench.sh --spec scripts/bench_specs/arch3.json --tree vgc_main=main --tree vgc_fa=fast-arch --out runs/arch3_bench
#
# Uploads this working tree's tracked files as /content/vgc and each
# --tree NAME=REV git revision as /content/NAME, builds the engine once, runs the suite
# detached, polls, downloads every result as it lands, and always stops the VM
# on exit. Spends Colab compute units; nothing here needs a secret.
set -euo pipefail

SESSION="vgc-bench"
SPEC=""
TREES=()
OUT="runs/bench"
POLL=300
HOURS_MAX=5
AUTH_FLAG="${COLAB_AUTH_FLAG---auth=adc}"
while [ $# -gt 0 ]; do
  case "$1" in
    --spec) SPEC="$2"; shift 2 ;;
    --tree) TREES+=("$2"); shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --poll) POLL="$2"; shift 2 ;;
    --hours-max) HOURS_MAX="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[ -n "$SPEC" ] || { echo "--spec is required" >&2; exit 2; }
cd "$(dirname "$0")/.."
mkdir -p "$OUT"
TMP="$(mktemp -d)"
DEADLINE=$(( $(date +%s) + HOURS_MAX * 3600 ))
log() { echo "[bench $(date +%H:%M:%S)] $*"; }
vm_upload() {
  local i; for i in 1 2 3 4; do colab $AUTH_FLAG upload -s "$SESSION" "$1" "$2" && return 0; log "upload failed (try $i)"; sleep $((5 * i)); done; return 1
}
vm_exec() {
  local i; for i in 1 2 3 4; do timeout 180 colab $AUTH_FLAG exec -s "$SESSION" --timeout 60 -f "$1" && return 0; log "exec of $(basename "$1") failed (try $i)"; sleep $((10 * i)); done; return 1
}
pull() {
  for f in $(python3 -c "import json,sys; print(' '.join(s['label'] for s in json.load(open(sys.argv[1]))))" "$SPEC") suite_done; do
    [ -f "$OUT/$f.json" ] && continue
    colab $AUTH_FLAG download -s "$SESSION" "/content/work/bench/$f.json" "$OUT/$f.json" >/dev/null 2>&1 || rm -f "$OUT/$f.json"
  done
  colab $AUTH_FLAG download -s "$SESSION" /content/work/suite.log "$OUT/suite.log" >/dev/null 2>&1 || true
}
cleanup() {
  set +e
  log "pulling results and stopping $SESSION"
  pull
  colab $AUTH_FLAG stop -s "$SESSION"
  colab $AUTH_FLAG sessions
  rm -rf "$TMP"
}

colab $AUTH_FLAG usage
trap cleanup EXIT
for i in $(seq 1 20); do
  colab $AUTH_FLAG new -s "$SESSION" --gpu L4 && break
  [ "$i" = 20 ] && { log "no L4 after 20 tries"; exit 1; }
  log "no L4 yet (try $i); waiting 3 minutes"; sleep 180
done

git ls-files -z | tar --null -T - -czf "$TMP/vgc_src.tar.gz"
vm_upload "$TMP/vgc_src.tar.gz" /content/vgc_src.tar.gz
for t in "${TREES[@]}"; do
  git archive --format=tar.gz -o "$TMP/tree_${t%%=*}.tar.gz" "${t#*=}"
  vm_upload "$TMP/tree_${t%%=*}.tar.gz" "/content/tree_${t%%=*}.tar.gz"
done
vm_upload "$SPEC" /content/bench_spec.json
vm_upload scripts/colab_bootstrap.py /content/colab_bootstrap.py
cat > "$TMP/bstart.py" <<'PY'
import os, subprocess, sys
os.makedirs("/content/work", exist_ok=True)
import glob
for t in glob.glob("/content/tree_*.tar.gz"):
    d = "/content/" + os.path.basename(t)[len("tree_"):-len(".tar.gz")]
    os.makedirs(d, exist_ok=True)
    subprocess.run(["tar", "-xzf", t, "-C", d], check=True)
if os.path.exists("/content/bootstrap.pid"):
    pid = int(open("/content/bootstrap.pid").read())
    if os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z":
        print("[bootstrap] already running", pid, flush=True); sys.exit(0)
p = subprocess.Popen([sys.executable, "/content/colab_bootstrap.py"], stdout=open("/content/bootstrap.log", "ab"),
                     stderr=subprocess.STDOUT, start_new_session=True, cwd="/content")
open("/content/bootstrap.pid", "w").write(str(p.pid))
print("[bootstrap] started", p.pid, flush=True)
PY
cat > "$TMP/bpoll.py" <<'PY'
import json, os
pid = int(open("/content/bootstrap.pid").read())
alive = os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z"
print("BOOT", json.dumps({"alive": alive, "done": os.path.exists("/content/work/bootstrap_done.json")}), flush=True)
PY
vm_exec "$TMP/bstart.py"
BOOT_DEADLINE=$(( $(date +%s) + 2400 ))
while :; do
  sleep 30
  O="$(timeout 180 colab $AUTH_FLAG exec -s "$SESSION" --timeout 60 -f "$TMP/bpoll.py" 2>&1 || true)"
  echo "$O" | grep -q '"done": true' && { log "engine built"; break; }
  echo "$O" | grep -q '"alive": false' && { log "bootstrap failed"; echo "$O"; exit 1; }
  [ "$(date +%s)" -gt "$BOOT_DEADLINE" ] && { log "bootstrap too slow"; exit 1; }
done

cat > "$TMP/launch.py" <<'PY'
import os, subprocess, sys
if os.path.exists("/content/work/suite.pid"):
    pid = int(open("/content/work/suite.pid").read())
    if os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z":
        print("[launch] already running", pid, flush=True); sys.exit(0)
cmd = [sys.executable, "/content/vgc/scripts/bench_suite.py", "/content/bench_spec.json", "/content/work/bench",
       "/content/vgc/data/teams/regmc_train_pool.json"]
p = subprocess.Popen(cmd, stdout=open("/content/work/suite.log", "ab"), stderr=subprocess.STDOUT,
                     start_new_session=True, cwd="/content/vgc")
open("/content/work/suite.pid", "w").write(str(p.pid))
print("[launch] pid", p.pid, flush=True)
PY
cat > "$TMP/poll.py" <<'PY'
import json, os, subprocess
pid = int(open("/content/work/suite.pid").read())
alive = os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z"
print("STATUS", json.dumps({"alive": alive, "done": os.path.exists("/content/work/bench/suite_done.json")}), flush=True)
print(subprocess.run(["tail", "-n", "4", "/content/work/suite.log"], capture_output=True, text=True).stdout, flush=True)
PY
vm_exec "$TMP/launch.py"
while :; do
  sleep "$POLL"
  O="$(timeout 300 colab $AUTH_FLAG exec -s "$SESSION" --timeout 120 -f "$TMP/poll.py" 2>&1 || true)"
  echo "$O" | grep -v "│\|╭\|╰" | tail -n 6
  pull
  echo "$O" | grep -q '"alive": false' && { log "suite ended"; break; }
  [ "$(date +%s)" -gt "$DEADLINE" ] && { log "deadline passed"; break; }
done
