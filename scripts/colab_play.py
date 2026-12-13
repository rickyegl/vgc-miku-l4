"""Host a private Showdown server with the bot on a Colab VM, reachable from a phone.

Colab VMs have their own internet access, so this runs the pinned Showdown
server, the bot and a no-account tunnel there, and prints a page address that
opens in any browser (Chrome on Android included).

In a Colab notebook cell (a CPU runtime is enough, about 0.08 units an hour):

    !git clone https://github.com/rickyegl/vgc-miku-l4
    # upload the model as /content/play.pt (see below), then:
    !python vgc-miku-l4/scripts/colab_play.py --only-from YOUR_SHOWDOWN_NAME

or from a computer with the Colab CLI: upload the model with
`colab upload -s SESSION play.pt /content/play.pt`, then
`colab exec -s SESSION --timeout 1800 -f scripts/colab_play.py` after editing
ONLY_FROM below (exec passes no arguments).

The model is not in the repo. Make a small copy of a training checkpoint
(weights and config only, about 40 MB instead of 350 MB) with:

    python -c "import torch; c=torch.load('latest.pt', map_location='cpu', weights_only=False); \
torch.save({k: c[k] for k in ('cfg', 'model', 'env_steps', 'updates')}, 'play.pt')"

What it does, each step skipped when already done in this VM:
1. Clones this repo (when not run from a checkout) and installs it.
2. Builds and installs the patched pikapro engine (rustup + maturin), unless
   --wheel points at a prebuilt one.
3. Clones the pinned smogon/pokemon-showdown commit and builds it.
4. Starts the server (no login checks, so anyone on the page can pick any
   name), a tunnel (Cloudflare quick tunnel, retried; localhost.run as a last
   resort), and the bot, all stopped by `timeout` after --hours.
5. Prints the page address and the challenge command.

Anyone with the page address can open it. The bot plays private challenges
only: it never searches the ladder, and accepts only --only-from. Stop the
runtime afterwards so it stops using compute units.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time

ONLY_FROM = ""  # used under `colab exec -f`, which passes no arguments
SD_URL = "https://github.com/smogon/pokemon-showdown.git"
SD_REV = "7aa073fb2e466ad984fa24619312f87e42543a46"  # same pin as vendor/fetch.sh
REPO_URL = "https://github.com/rickyegl/vgc-miku-l4.git"
BASE = "/content"


def sh(cmd, cwd=None, env=None):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd, env=env)


def detached(cmd, log, cwd):
    """Start cmd in its own session so it outlives this cell; output goes to log."""
    subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True, executable="/bin/bash")


def repo_dir():
    here = os.path.dirname(os.path.abspath(globals().get("__file__", "") or "."))
    root = os.path.dirname(here)
    if os.path.exists(os.path.join(root, "vgc_ai", "showdown_client.py")):
        return root
    root = os.path.join(BASE, "vgc-miku-l4")
    if not os.path.exists(root):
        sh(f"git clone --depth 1 {REPO_URL} {root}")
    return root


def install_engine(repo, wheel):
    if wheel:
        sh(f"{sys.executable} -m pip install -q --force-reinstall --no-deps {wheel}")
        return
    marker = os.path.join(BASE, ".engine_built")
    if os.path.exists(marker):
        return
    env = dict(os.environ, PATH=os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"])
    if not shutil.which("cargo", path=env["PATH"]):
        sh("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", env=env)
    sh(f"{sys.executable} -m pip install -q 'maturin>=1.7,<2' numpy", env=env)
    sh(f"rm -f {repo}/engine_rs/dist/*.whl; bash {repo}/engine_rs/build_engine.sh {BASE}/build", env=env)
    sh(f"{sys.executable} -m pip install -q --force-reinstall --no-deps {repo}/engine_rs/dist/pikapro-*.whl")
    open(marker, "w").close()


def install_showdown():
    sd = os.path.join(BASE, "pokemon-showdown")
    if not os.path.exists(os.path.join(sd, "dist")):
        if not os.path.exists(sd):
            sh(f"git clone --filter=blob:none {SD_URL} {sd}")
        sh(f"git checkout -q {SD_REV}", cwd=sd)
        sh("npm ci --no-audit --no-fund && node build", cwd=sd)
    for d in ("logs/repl", "logs/chat", "logs/modlog", "databases"):
        os.makedirs(os.path.join(sd, d), exist_ok=True)
    return sd


def start_tunnel(port, seconds, cf_tries=5):
    """Cloudflare quick tunnel, retried while it answers 429; localhost.run as a last resort.

    localhost.run's free tier moves the tunnel to a new address now and then, so
    a page opened on its address stops working; Cloudflare's address stays for
    the tunnel's life. Returns the public host.
    """
    cf = os.path.join(BASE, "cloudflared")
    if not os.path.exists(cf):
        sh(f"curl -sL -o {cf} https://github.com/cloudflare/cloudflared/releases/latest/download/"
           "cloudflared-linux-amd64 && chmod +x " + cf)
    log = os.path.join(BASE, "tunnel.log")
    for attempt in range(cf_tries):
        detached(f"timeout {seconds} {cf} tunnel --no-autoupdate --url http://localhost:{port}", log, BASE)
        for _ in range(30):
            time.sleep(2)
            text = open(log).read()
            m = re.search(r"https://([a-z0-9-]+\.trycloudflare\.com)", text)
            if m:
                return m.group(1)
            if "failed" in text:
                break
        subprocess.run("pkill -f '[c]loudflared tunnel'", shell=True)
        print(f"Cloudflare tunnel try {attempt + 1} failed: {open(log).read()[-200:]}", flush=True)
        time.sleep(60)
    detached(f"timeout {seconds} ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "
             f"-o ExitOnForwardFailure=yes -R 80:localhost:{port} nokey@localhost.run -- --output json", log, BASE)
    for _ in range(30):
        time.sleep(2)
        m = re.search(r"https://([a-z0-9]+\.app\.lhr\.life)", open(log).read())
        if m:
            print("WARNING: localhost.run may move this tunnel to a new address; "
                  f"if the page stops connecting, look for the newest address in {log}", flush=True)
            return m.group(1)
    raise SystemExit(f"no tunnel came up; see {log}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only-from", default=ONLY_FROM, help="the one Showdown name the bot accepts")
    ap.add_argument("--checkpoint", default=os.path.join(BASE, "play.pt"))
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--team-size", type=int, default=4, choices=(4, 5, 6))
    ap.add_argument("--format", default=None, help="default: the current Champions VGC regulation")
    ap.add_argument("--random-preset", default="pool", choices=("pool", "champions"),
                    help="pool: doubles sets from the tournament team pool; champions: random-battle sets")
    ap.add_argument("--wheel", default=None, help="prebuilt pikapro wheel (skips the Rust build)")
    ap.add_argument("--port", type=int, default=8000)
    args, _ = ap.parse_known_args()  # `colab exec` leaves kernel arguments in sys.argv
    if not args.only_from:
        raise SystemExit("set --only-from (or ONLY_FROM at the top) to your Showdown name")
    if not os.path.exists(args.checkpoint):
        raise SystemExit(f"upload the model to {args.checkpoint} first (see the docstring)")

    t0 = time.time()
    repo = repo_dir()
    install_engine(repo, args.wheel)
    sh(f"{sys.executable} -m pip install -q websockets")
    sys.path.insert(0, repo)
    from vgc_ai.teams import latest_champions_format, sized_format

    fmt = args.format or latest_champions_format()
    sd = install_showdown()
    seconds = int(args.hours * 3600) + 300
    subprocess.run(f"pkill -f 'node [p]okemon-showdown start {args.port}'", shell=True)
    detached(f"timeout {seconds} node pokemon-showdown start {args.port} --no-security",
             os.path.join(BASE, "showdown.log"), sd)
    time.sleep(15)
    host = start_tunnel(args.port, seconds)
    bot = (f"OMP_NUM_THREADS={os.cpu_count() or 2} {sys.executable} -u -m vgc_ai.showdown_client "
           f"--checkpoint {args.checkpoint} --uri ws://localhost:{args.port}/showdown/websocket "
           f"--accept --only-from '{args.only_from}' --username MikuL4Bot --format {fmt} "
           f"--team-size {args.team_size} --random-team --random-preset {args.random_preset} "
           f"--search --search-preset fast --games 100000 --out {BASE}/play_results.json --save-logs {BASE}/play_logs")
    # Restart the bot if it ever exits, until the deadline.
    detached(f"end=$(( $(date +%s) + {seconds} )); while [ $(date +%s) -lt $end ]; do "
             f"timeout $(( end - $(date +%s) )) {bot}; echo \"bot exited $? at $(date +%T)\"; sleep 5; done",
             os.path.join(BASE, "bot.log"), repo)
    page = f"https://play.pokemonshowdown.com/~~{host}:443"  # Showdown's client, pointed at this server
    print(f"\nReady in {time.time() - t0:.0f} s, for {args.hours:g} h.")
    print(f"Page: {page}")
    print(f"Name: {args.only_from} (Choose name on the page)")
    print(f"Type in the Lobby chat: /challenge MikuL4Bot, {sized_format(fmt, args.team_size)}")
    print("(a challenge with only 'Min Team Size' set to the same size works too)")
    print("Anyone with the page address can open it. Stop the runtime when done.")


if __name__ == "__main__":
    main()
