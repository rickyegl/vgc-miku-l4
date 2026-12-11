"""Bootstrap the Colab L4 runtime (run in the remote kernel with `colab exec -f`).

`colab exec -f` streams this file into the Colab kernel, so it takes no
command-line arguments: everything it needs is at a fixed path that
`orchestrate_colab.sh` uploads first.

1. Unpacks `/content/vgc_src.tar.gz` (the repo) into `/content/vgc`.
2. Installs a minimal Rust toolchain (rustup) and maturin if missing.
3. Builds the patched pikapro engine as a release wheel for this CPU
   (`engine_rs/build_engine.sh`) and installs it. The build directory is
   kept under /content/build, so a second bootstrap in the same VM is fast.
4. Puts an uploaded `/content/latest.pt` in place as the run's checkpoint
   (`/content/work/ckpt/latest.pt`) unless the run already has one.
5. Runs a short environment benchmark and writes
   `/content/work/bootstrap_done.json`.

No credentials are read or written here.
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

SRC_TAR = "/content/vgc_src.tar.gz"
REPO = "/content/vgc"
BUILD = "/content/build"
WORK = "/content/work"


def sh(cmd, env=None):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, env=env)


def main():
    t0 = time.time()
    if os.path.isdir(REPO):
        shutil.rmtree(REPO)
    os.makedirs(REPO)
    with tarfile.open(SRC_TAR) as tar:
        tar.extractall(REPO, filter="data")
    env = dict(os.environ)
    cargo_bin = os.path.expanduser("~/.cargo/bin")
    env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
    if shutil.which("cargo", path=env["PATH"]) is None:
        sh("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", env)
    sh(f"{sys.executable} -m pip install -q 'maturin>=1.7,<2' numpy", env)
    env["MATURIN_ARGS"] = "--release"
    env["RUSTFLAGS"] = "-C target-cpu=native"
    sh(f"bash {REPO}/engine_rs/build_engine.sh {BUILD}", env)
    wheels = sorted(f for f in os.listdir(f"{REPO}/engine_rs/dist") if f.endswith(".whl"))
    sh(f"{sys.executable} -m pip install -q --force-reinstall --no-deps {REPO}/engine_rs/dist/{wheels[-1]}", env)
    os.makedirs(f"{WORK}/ckpt", exist_ok=True)
    if os.path.exists("/content/latest.pt") and not os.path.exists(f"{WORK}/ckpt/latest.pt"):
        shutil.copy("/content/latest.pt", f"{WORK}/ckpt/latest.pt")
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", env)
    sh(f"{sys.executable} {REPO}/scripts/bench_env.py --threads 12 --n 4096 --steps 40 --engine-battles 2000 --out {WORK}/bench_env.json", env)
    done = {"seconds": time.time() - t0, "wheel": wheels[-1], "python": sys.version}
    with open(f"{WORK}/bootstrap_done.json", "w") as f:
        json.dump(done, f)
    print("[bootstrap] done", json.dumps(done), flush=True)


main()
