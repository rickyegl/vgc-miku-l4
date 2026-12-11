#!/usr/bin/env bash
# Local supervisor for one resumable training chunk on a Colab L4 VM.
#
#   scripts/orchestrate_colab.sh --smoke              # ~15 min: bootstrap, 10-min chunk, stop
#   scripts/orchestrate_colab.sh --hours 4            # one 4-hour chunk (resumes runs/l4/latest.pt)
#
# Needs google-colab-cli (`uv tool install "google-colab-cli>=0.7.4"`) and
# Application Default Credentials from
#   gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
#
# Spends Colab compute units. Whatever happens (error, Ctrl-C, disconnect),
# the EXIT trap downloads the latest checkpoint and metrics, then stops the
# VM and lists sessions so no VM is left running. Never pass secrets with
# --env: nothing here needs any.
set -euo pipefail

SESSION="vgc-l4"
HOURS=4.0
RUN="runs/l4"
PRESET="l4"
POLL=300
SMOKE=0
BENCH_UPDATE=0
ATTACH=0
AUTH_FLAG="${COLAB_AUTH_FLAG---auth=adc}"
EXTRA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=1; HOURS=0.17; shift ;;
    --bench-update) BENCH_UPDATE=1; shift ;;
    --attach) ATTACH=1; shift ;;  # session already created and bootstrapped: just launch and poll
    --hours) HOURS="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --run) RUN="$2"; shift 2 ;;
    --preset) PRESET="$2"; shift 2 ;;
    --poll) POLL="$2"; shift 2 ;;
    --set) EXTRA+=("--set" "$2"); shift 2 ;;
    -h|--help) sed -n 2,16p "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.."
command -v colab >/dev/null || { echo "colab CLI not found: uv tool install \"google-colab-cli>=0.7.4\"" >&2; exit 2; }
mkdir -p "$RUN"
MINUTES=$(python3 -c "print(round(float('$HOURS') * 60, 1))")
DEADLINE=$(( $(date +%s) + ${MINUTES%.*} * 60 + 3600 ))  # chunk + bootstrap + grace
TMP="$(mktemp -d)"

log() { echo "[orchestrator $(date +%H:%M:%S)] $*"; }

# Run a short script on the VM; the exec stream sometimes drops ("Connection was lost"), so retry.
vm_exec() {
  local f="$1" i
  for i in 1 2 3 4; do
    timeout 180 colab $AUTH_FLAG exec -s "$SESSION" --timeout 60 -f "$f" && return 0
    log "exec of $(basename "$f") failed (try $i); retrying"
    sleep $((10 * i))
  done
  return 1
}

pull() {
  colab $AUTH_FLAG download -s "$SESSION" /content/work/ckpt/latest.pt "$RUN/latest.pt.part" \
    && mv "$RUN/latest.pt.part" "$RUN/latest.pt" || true
  colab $AUTH_FLAG download -s "$SESSION" /content/work/metrics.jsonl "$RUN/metrics.jsonl" || true
}

cleanup() {
  set +e
  log "pulling the latest checkpoint and stopping $SESSION"
  pull
  for f in chunk.log chunk_done.json bootstrap_done.json bench_env.json config.json update_bench.json update_best.json; do
    colab $AUTH_FLAG download -s "$SESSION" "/content/work/$f" "$RUN/$f" >/dev/null 2>&1
  done
  colab $AUTH_FLAG log -s "$SESSION" -o "$RUN/session_$(date +%Y%m%d_%H%M%S).ipynb"
  colab $AUTH_FLAG stop -s "$SESSION"
  colab $AUTH_FLAG sessions
  rm -rf "$TMP"
}

# 1. Compute units before allocating.
colab $AUTH_FLAG usage

trap cleanup EXIT
if [ "$ATTACH" = 0 ]; then
log "creating $SESSION (L4)"
colab $AUTH_FLAG new -s "$SESSION" --gpu L4

# 2. Code (tracked files only, so nothing ignored or secret goes up) and checkpoint.
git ls-files -z | tar --null -T - -czf "$TMP/vgc_src.tar.gz"
colab $AUTH_FLAG upload -s "$SESSION" "$TMP/vgc_src.tar.gz" /content/vgc_src.tar.gz
if [ -f "$RUN/latest.pt" ]; then
  # Large single uploads time out, so send the checkpoint in 32 MB parts
  # (each retried), then join them on the VM and check the checksum.
  rm -rf "$TMP/ckpt_parts"; mkdir -p "$TMP/ckpt_parts"
  split -b 32M -d -a 3 "$RUN/latest.pt" "$TMP/ckpt_parts/part."
  for f in "$TMP"/ckpt_parts/part.*; do
    for i in 1 2 3 4; do
      colab $AUTH_FLAG upload -s "$SESSION" "$f" "/content/ckpt_$(basename "$f")" && break
      [ "$i" = 4 ] && { log "upload of $(basename "$f") failed"; exit 1; }
      sleep $((5 * i))
    done
  done
  SUM="$(sha256sum "$RUN/latest.pt" | cut -d' ' -f1)"
  printf '%s\n' \
    'import glob, hashlib, shutil' \
    'parts = sorted(glob.glob("/content/ckpt_part.*"))' \
    'with open("/content/latest.pt", "wb") as out:' \
    '    for p in parts:' \
    '        out.write(open(p, "rb").read())' \
    'got = hashlib.sha256(open("/content/latest.pt", "rb").read()).hexdigest()' \
    "assert got == \"$SUM\", 'checkpoint checksum mismatch ' + got" \
    '[__import__("os").remove(p) for p in parts]' \
    'print("[join] checkpoint ok,", len(parts), "parts", flush=True)' > "$TMP/join.py"
  colab $AUTH_FLAG exec -s "$SESSION" --timeout 300 -f "$TMP/join.py"
fi

# 3. Rust, maturin, engine wheel, env benchmark.
colab $AUTH_FLAG exec -s "$SESSION" --timeout 1800 -f scripts/colab_bootstrap.py
else
  log "attaching to $SESSION"
  echo 'print(open("/content/work/bootstrap_done.json").read())' > "$TMP/attach.py"
  vm_exec "$TMP/attach.py"
fi

# 4. Start the chunk detached on the VM (survives a dropped `exec` stream).
ARGS=(--run /content/work --preset "$PRESET" --minutes "$MINUTES" --teams /content/vgc/data/teams/regmc_train_pool.json "${EXTRA[@]}")
if [ "$SMOKE" = 1 ]; then ARGS+=(--eval-every 20 --eval-battles 256); fi
if [ "$BENCH_UPDATE" = 1 ]; then ARGS+=(--overrides /content/work/update_best.json); fi
python3 - "$TMP/launch.py" "$BENCH_UPDATE" "$PRESET" "${ARGS[@]}" <<'EOF'
import json, shlex, sys
out, bench, preset, args = sys.argv[1], sys.argv[2] == "1", sys.argv[3], sys.argv[4:]
open(out, "w").write(f'''import os, shlex, subprocess, sys
if os.path.exists("/content/work/chunk.pid"):  # a retried launch must not start a second chunk
    pid = int(open("/content/work/chunk.pid").read())
    if os.path.exists(f"/proc/{{pid}}") and open(f"/proc/{{pid}}/stat").read().split()[2] != "Z":
        print("[launch] already running, pid", pid, flush=True)
        sys.exit(0)
chunk = [sys.executable, "/content/vgc/scripts/colab_train_chunk.py"] + {json.dumps(args)}
bench = [sys.executable, "/content/vgc/scripts/bench_update.py", "--preset", {json.dumps(preset)},
         "--teams", "/content/vgc/data/teams/regmc_train_pool.json",
         "--out", "/content/work/update_bench.json", "--overrides-out", "/content/work/update_best.json"]
# The benchmark picks the fastest update settings; the chunk runs even if it fails (then with the preset's).
cmd = ["bash", "-c", (shlex.join(bench) + "; " if {bench} else "") + shlex.join(chunk)]
log = open("/content/work/chunk.log", "ab")
p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/content/vgc")
open("/content/work/chunk.pid", "w").write(str(p.pid))
print("[launch] pid", p.pid, " ".join(cmd), flush=True)
''')
EOF
cat > "$TMP/poll.py" <<'EOF'
import json, os, subprocess
pid = int(open("/content/work/chunk.pid").read())
alive = os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z"
done = os.path.exists("/content/work/chunk_done.json")
tail = subprocess.run(["tail", "-n", "3", "/content/work/chunk.log"], capture_output=True, text=True).stdout
last = ""
if os.path.exists("/content/work/metrics.jsonl"):
    lines = open("/content/work/metrics.jsonl").read().splitlines()
    if lines:
        r = json.loads(lines[-1])
        last = {k: r.get(k) for k in ("env_steps", "updates", "env_steps_per_sec", "entropy", "explained_variance", "win_vs_league")}
        last["eval_win_rate"] = (r.get("eval") or {}).get("win_rate")
print("STATUS", json.dumps({"alive": alive, "done": done}), flush=True)
print(tail, last, flush=True)
EOF
rm -f "$TMP/clear.py"; echo 'import os; [os.remove(p) for p in ("/content/work/chunk_done.json",) if os.path.exists(p)]' > "$TMP/clear.py"
vm_exec "$TMP/clear.py"
vm_exec "$TMP/launch.py"

# 5. Poll until the chunk finishes; pull the checkpoint every poll.
while :; do
  sleep "$POLL"
  OUT="$(timeout 300 colab $AUTH_FLAG exec -s "$SESSION" --timeout 120 -f "$TMP/poll.py" 2>&1 || true)"
  echo "$OUT" | tail -n 6
  pull
  if echo "$OUT" | grep -q '"alive": false'; then log "chunk process ended"; break; fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then log "deadline passed; stopping"; break; fi
done
log "done; cleanup runs on exit"
