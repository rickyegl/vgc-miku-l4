#!/usr/bin/env bash
# Local supervisor for one resumable training chunk on a Colab L4 VM.
#
#   scripts/orchestrate_colab.sh --smoke              # ~15 min: bootstrap, 10-min chunk, stop
#   scripts/orchestrate_colab.sh --hours 4            # one 4-hour chunk (resumes runs/l4/latest.pt)
#   scripts/orchestrate_colab.sh --run runs/regmd_ft --hours 3 --init play.pt \
#     --overrides runs/regmd_ft_results/overrides.json --teams data/teams/regmd_train_pool.json \
#     --eval-teams benchmarks/team_pools/regmd_eval_tournament.json   # fine-tune from saved weights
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
TEAMS="data/teams/regmc_train_pool.json"
EVAL_TEAMS=""
EVAL_TEAMS2=""
INIT=""
OVERRIDES=""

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
    --teams) TEAMS="$2"; shift 2 ;;  # training pool, a path inside the repo
    --eval-teams) EVAL_TEAMS="$2"; shift 2 ;;  # held-out pool, a path inside the repo
    --eval-teams2) EVAL_TEAMS2="$2"; shift 2 ;;  # second held-out pool, a path inside the repo
    --init) INIT="$2"; shift 2 ;;  # local model weights to start a new run from (ignored once the run has latest.pt)
    --overrides) OVERRIDES="$2"; shift 2 ;;  # PPOConfig overrides JSON, a path inside the repo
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

# Upload with retries (single uploads time out now and then).
vm_upload() {
  local i
  for i in 1 2 3 4; do
    colab $AUTH_FLAG upload -s "$SESSION" "$1" "$2" && return 0
    log "upload of $(basename "$1") failed (try $i); retrying"
    sleep $((5 * i))
  done
  return 1
}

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

# Durable copy outside this machine's disk (the container can be rebuilt):
# the last two checkpoints and the metrics. Never in the git repo.
BACKUP="${VGC_BACKUP_DIR:-/mnt/project-files/vgc-miku-l4/runs}/$(basename "$RUN")"

backup() {
  [ -d "$(dirname "$BACKUP")" ] || mkdir -p "$(dirname "$BACKUP")" 2>/dev/null || return 0
  mkdir -p "$BACKUP" || return 0
  if [ -f "$RUN/latest.pt" ] && ! cmp -s "$RUN/latest.pt" "$BACKUP/latest.pt"; then
    [ -f "$BACKUP/latest.pt" ] && mv -f "$BACKUP/latest.pt" "$BACKUP/previous.pt"
    cp "$RUN/latest.pt" "$BACKUP/latest.pt.tmp" && mv -f "$BACKUP/latest.pt.tmp" "$BACKUP/latest.pt"
  fi
  [ -f "$RUN/metrics.jsonl" ] && cp "$RUN/metrics.jsonl" "$BACKUP/metrics.jsonl"
  return 0
}

pull() {
  # Keep the old checkpoint unless the new one downloads whole and loads.
  if colab $AUTH_FLAG download -s "$SESSION" /content/work/ckpt/latest.pt "$RUN/latest.pt.part" \
     && python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).testzip()" "$RUN/latest.pt.part" 2>/dev/null; then
    mv "$RUN/latest.pt.part" "$RUN/latest.pt"
  else
    rm -f "$RUN/latest.pt.part"
  fi
  colab $AUTH_FLAG download -s "$SESSION" /content/work/metrics.jsonl "$RUN/metrics.jsonl.part" \
    && mv "$RUN/metrics.jsonl.part" "$RUN/metrics.jsonl" || rm -f "$RUN/metrics.jsonl.part"
  backup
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

# 0. A rebuilt machine resumes from the durable copy.
if [ ! -f "$RUN/latest.pt" ] && [ -f "$BACKUP/latest.pt" ]; then
  log "restoring $RUN from $BACKUP"
  cp "$BACKUP/latest.pt" "$RUN/latest.pt"
  [ -f "$BACKUP/metrics.jsonl" ] && [ ! -f "$RUN/metrics.jsonl" ] && cp "$BACKUP/metrics.jsonl" "$RUN/metrics.jsonl"
fi

# 1. Compute units before allocating.
colab $AUTH_FLAG usage

trap cleanup EXIT
if [ "$ATTACH" = 0 ]; then
log "creating $SESSION (L4)"
# L4 capacity comes and goes (HTTP 503): retry for up to an hour.
for i in $(seq 1 20); do
  colab $AUTH_FLAG new -s "$SESSION" --gpu L4 && break
  [ "$i" = 20 ] && { log "no L4 available after 20 tries"; exit 1; }
  log "no L4 yet (try $i); waiting 3 minutes"
  sleep 180
done

# 2. Code (tracked files only, so nothing ignored or secret goes up) and checkpoint.
git ls-files -z | tar --null -T - -czf "$TMP/vgc_src.tar.gz"
vm_upload "$TMP/vgc_src.tar.gz" /content/vgc_src.tar.gz
upload_parts() {  # local file, remote path
  # Large single uploads time out, so send the file in 32 MB parts
  # (each retried), then join them on the VM and check the checksum.
  local src="$1" dst="$2"
  rm -rf "$TMP/ckpt_parts"; mkdir -p "$TMP/ckpt_parts"
  split -b 32M -d -a 3 "$src" "$TMP/ckpt_parts/part."
  for f in "$TMP"/ckpt_parts/part.*; do
    vm_upload "$f" "/content/ckpt_$(basename "$f")" || { log "upload of $(basename "$f") failed"; exit 1; }
  done
  SUM="$(sha256sum "$src" | cut -d' ' -f1)"
  printf '%s\n' \
    'import glob, hashlib, os, sys' \
    "want, dst = \"$SUM\", \"$dst\"" \
    'if os.path.exists(dst) and hashlib.sha256(open(dst, "rb").read()).hexdigest() == want:' \
    '    print("[join] ok (already joined)", dst, flush=True); sys.exit(0)' \
    'parts = sorted(glob.glob("/content/ckpt_part.*"))' \
    'with open(dst, "wb") as out:' \
    '    for p in parts:' \
    '        out.write(open(p, "rb").read())' \
    'got = hashlib.sha256(open(dst, "rb").read()).hexdigest()' \
    "assert got == want, 'checksum mismatch ' + got" \
    '[os.remove(p) for p in parts]' \
    'print("[join] ok,", dst, len(parts), "parts", flush=True)' > "$TMP/join.py"
  vm_exec "$TMP/join.py"
}
if [ -f "$RUN/latest.pt" ]; then
  upload_parts "$RUN/latest.pt" /content/latest.pt
elif [ -n "$INIT" ]; then
  upload_parts "$INIT" /content/init.pt
fi

# 3. Rust, maturin, engine wheel, env benchmark.
# Run detached and poll, so a dropped exec stream can't cut the build short.
vm_upload scripts/colab_bootstrap.py /content/colab_bootstrap.py
cat > "$TMP/bstart.py" <<'EOF'
import os, subprocess, sys
os.makedirs("/content/work", exist_ok=True)
if os.path.exists("/content/bootstrap.pid"):
    pid = int(open("/content/bootstrap.pid").read())
    if os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z":
        print("[bootstrap] already running, pid", pid, flush=True)
        sys.exit(0)
p = subprocess.Popen([sys.executable, "/content/colab_bootstrap.py"], stdout=open("/content/bootstrap.log", "ab"),
                     stderr=subprocess.STDOUT, start_new_session=True, cwd="/content")
open("/content/bootstrap.pid", "w").write(str(p.pid))
print("[bootstrap] started, pid", p.pid, flush=True)
EOF
cat > "$TMP/bpoll.py" <<'EOF'
import json, os, subprocess
pid = int(open("/content/bootstrap.pid").read())
alive = os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z"
done = os.path.exists("/content/work/bootstrap_done.json")
print("BOOT", json.dumps({"alive": alive, "done": done}), flush=True)
print(subprocess.run(["tail", "-n", "2", "/content/bootstrap.log"], capture_output=True, text=True).stdout, flush=True)
EOF
vm_exec "$TMP/bstart.py"
BOOT_DEADLINE=$(( $(date +%s) + 2400 ))
while :; do
  sleep 30
  OUT="$(timeout 180 colab $AUTH_FLAG exec -s "$SESSION" --timeout 60 -f "$TMP/bpoll.py" 2>&1 || true)"
  if echo "$OUT" | grep -q '"done": true'; then echo "$OUT" | tail -n 2; break; fi
  if echo "$OUT" | grep -q '"alive": false'; then echo "$OUT"; log "bootstrap failed"; exit 1; fi
  if [ "$(date +%s)" -gt "$BOOT_DEADLINE" ]; then log "bootstrap took too long"; exit 1; fi
done
# Earlier chunks' metrics go up too: the chunk appends, so a fresh VM doesn't overwrite the run's history.
if [ -f "$RUN/metrics.jsonl" ]; then vm_upload "$RUN/metrics.jsonl" /content/work/metrics.jsonl; fi
else
  log "attaching to $SESSION"
  echo 'print(open("/content/work/bootstrap_done.json").read())' > "$TMP/attach.py"
  vm_exec "$TMP/attach.py"
fi

# 4. Start the chunk detached on the VM (survives a dropped `exec` stream).
ARGS=(--run /content/work --preset "$PRESET" --minutes "$MINUTES" --teams "/content/vgc/$TEAMS" "${EXTRA[@]}")
[ -n "$EVAL_TEAMS" ] && ARGS+=(--eval-teams "/content/vgc/$EVAL_TEAMS")
[ -n "$EVAL_TEAMS2" ] && ARGS+=(--eval-teams2 "/content/vgc/$EVAL_TEAMS2")
[ -n "$INIT" ] && ARGS+=(--init-mode checkpoint --bc-checkpoint /content/init.pt)
[ -n "$OVERRIDES" ] && ARGS+=(--overrides "/content/vgc/$OVERRIDES")
if [ "$SMOKE" = 1 ]; then ARGS+=(--eval-every 20 --eval-battles 256); else ARGS+=(--eval-every 25 --eval-battles 256); fi
if [ "$BENCH_UPDATE" = 1 ] && [ -z "$OVERRIDES" ]; then ARGS+=(--overrides /content/work/update_best.json); fi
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
