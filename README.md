# vgc-miku-l4

A closed-team-sheet **[Gen 9 Champions] VGC 2026 Reg M-C**
(`gen9championsvgc2026regmc`) bot in the style of `mikumiku37`: an
~10M-parameter entity Transformer trained by league self-play PPO on a
fast Rust simulator, plus belief sampling and payoff-matrix (Nash) search
at play time. Training targets a Google Colab **L4** driven from a local
terminal with `google-colab-cli`.

This repo implements `PLAN.md` phase by phase. Status is tracked below;
every number in it was measured in this repo unless marked otherwise.

## Status

| phase | gate | status |
|---|---|---|
| 0. Engine parity | 0 divergences over 10,000 Reg M-C turns vs Showdown | **pass**: 12,898 turns, 800 battles, 0 divergences, draw for draw (`runs/parity/parity_report.json`) |
| 0. Engine speed | >= 3,000 battles/s on one core; >= 15k env steps/s vectorized | **pass**: 6,506 battles/s on one core; 87,141 env steps/s on 4 cores with token observations for both players (`runs/parity/bench_env.json`) |
| 1. Model | 8.0M to 10.5M params | **pass**: 10.4M (`tests/test_model.py`) |
| 1. Fog of war | actor logit delta exactly 0.0 when hidden foe info changes | **pass** (`tests/test_fog_of_war.py`) |
| 1. Compile | bf16 fwd+bwd at batch 4096 under `torch.compile` | needs the L4 (`scripts/check_compile.py`) |
| 2. Team pool, priors | | in progress |
| 3. L4 training | | needs Google sign-in (see below) |
| 4. Belief + Nash search | | in progress |
| 5. OSS gauntlet | | not started |
| 5.4 Live ladder | | **gated**: needs the owner's go-ahead and Showdown account |

## Layout

```text
engine_rs/            Rust: the `tokens` observation encoder (vgc-tokens crate) and
                      the build that links it into the pikapro engine's PyO3 wheel
vgc_ai/
  tokenizer.py        observation contract; critic (full-state) tokens from both views
  model.py            entity Transformer, autoregressive 2v2 head, team-preview head
scripts/
  parity_fuzz.py      differential fuzzer vs Pokemon Showdown (Phase 0 gate)
  bench_env.py        env throughput benchmark (Phase 0 gate)
tests/                unit tests, fog-of-war gate
vendor/               fetch.sh clones pinned references (not committed)
runs/                 reports; checkpoints are gitignored
```

## Quick start (local CPU)

```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy torch pytest maturin
bash engine_rs/build_engine.sh            # clones pikapro at the pin, builds the wheel
pip install --force-reinstall --no-deps engine_rs/dist/pikapro-*.whl
pytest -q

# Phase 0 gates
(cd engine_rs/.build/pikapro-engine/tools/showdown-oracle && npm ci)   # Node 22.18+
python scripts/parity_fuzz.py --turns 10000 --pikapro engine_rs/.build/pikapro-engine
python scripts/bench_env.py --threads 1 4
```

## Plan deviations (verified against the real sources, 2026-12-11)

* **Engine base: pikapro, not a fork of openVGCengine.** The plan says to
  adopt Nolelle/pokemon-vgc-ai's Rust crate if it passes parity and speed.
  That crate is **pikapro** (`spedr/pikapro-engine`, MIT, on PyPI and
  crates.io), the simulator mikumiku37 itself ran on. It already provides
  the vectorized, GIL-free, zero-copy `VecEnv` with Rayon threads that the
  plan asks `engine_rs` to build, plus a draw-for-draw conformance harness
  against Showdown. So `engine_rs/` adds only what is ours: the
  `vgc-tokens` encoder, compiled into pikapro's PyO3 module
  (`observation="tokens"`).
* **Parity is checked against Showdown's simulator, draw for draw**, via
  pikapro-conformance at Showdown commit `7aa073fb2`, rather than by
  comparing outcomes over a `--no-security` server. Every log line, request
  and random draw must match, which covers damage rolls, speed order,
  Mega Evolution, Tailwind / Trick Room, Protect decay and spread moves.
* **Nolelle/pokemon-vgc-ai has no license file**, so none of its code or
  data is copied here; it is used only as a benchmark opponent, fetched by
  `vendor/fetch.sh`. It also now targets Reg M-D; its Reg M-C results are
  historical. `docs/mikumiku_replication_pilot.md` lives under
  `docs/archive/` there.
* **Reg M-D is the current regulation** on Showdown and in pikapro's
  `championsvgc` preset; Reg M-C stays playable by its own format id,
  which every script here uses.
* **Model width.** `d_ff = 896` with 6 layers and the embedding tables comes
  to 10.76M parameters, over the 10.5M gate; `d_ff = 832` gives 10.4M.
* **Double buffering** is left to the training loop: pikapro's `VecEnv`
  can be split into two halves stepped alternately (`StepOut.split_battles`
  in Rust; two envs in Python), see `vgc_ai/ppo_league.py`.
* **`google-colab-cli` and its flags are unverified** in this environment
  (no Colab CLI, no Google sign-in). The orchestration scripts follow the
  plan's commands; check `colab --help` before the first run.

## Training on Colab (Phase 3)

Needs a one-time Google sign-in on your machine:

```bash
uv tool install "google-colab-cli>=0.7.4"
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

## Fair play

Bots on the public Showdown ladder may break Showdown's rules; openVGCengine,
for one, refuses to connect to public servers for that reason. This repo
does not play on the public ladder unless its owner decides to, after the
open-source gauntlet passes.

## License

MIT for the code in this repo. Third-party projects keep their own licenses
(`vendor/README.md`).
