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
| 1. Model | 8.0M to 10.5M params | **pass**: 10.11M, MoE feed-forward (4 experts) with grouped-query attention (`tests/test_model.py`) |
| 1. Fog of war | actor logit delta exactly 0.0 when hidden foe info changes | **pass** (`tests/test_fog_of_war.py`) |
| 1. Compile | bf16 fwd+bwd at batch 4096 under `torch.compile` | **pass on CPU** at batch 128, fp32 (compiled loss equals eager); the bf16 batch-4096 run needs the L4 (`scripts/check_compile.py`) |
| 2. Team pool | 300 to 1,000 teams, 10 to 20% perturbed, >= 10% anti-bot archetypes, no leakage | **pass**: 600 valid teams (360 generated, 150 perturbed, 90 archetype = 15% over 10 archetypes); 0 leaks and 0 near-duplicates vs the 50 held-out eval teams (`scripts/check_team_leakage.py`) |
| 2. Usage priors | per-species set, item, ability, move, spread and tera priors | **done**: 278 species (`data/usage_priors/regmc_priors.json`); Smogon chaos stats can be merged in with `--smogon` |
| 2. BC warm start | optional, `--init-mode bc` | **done**: clones the built-in heuristic (`scripts/train_bc.py`); no human replays were reachable here |
| 3. PPO league | trainer, league, KL magnet, resumable chunks | **training on the L4**: 102.9M steps in 3.9 hours at about 8,200 steps/s; 85% vs the heuristic (greedy, 50 held-out Reg M-C teams, 1,033 games), 82% sampled, 99.6% vs random (`runs/l4_v2`, not in git). Equal-time comparison of trainer variants: `benchmarks/arch3_bench` |
| 4. Belief + Nash search | K seeds, reveal and speed constraints, top-M x top-M matrix, RM+, 85/15 mix, depth 2 at <= 4 mons | **done**: on the smoke model, search lifts the heuristic win rate from 38% to 56% and beats the raw policy 64% head to head (`runs/gauntlet_smoke/report.json`, 50 games each) |
| 5. OSS gauntlet | Nolelle >= 70%, openVGCengine >= 65%, vgc-bench >= 75%, vgc.bot and heuristic >= 90% | **harness done** (`benchmarks/run_oss_gauntlet.py`, `vgc_ai/showdown_client.py`); waits on a trained L4 checkpoint |
| 5.4 Live ladder, pkmn.ai | | **gated**: needs the owner's go-ahead and Showdown account |

## Layout

```text
engine_rs/            Rust: the `tokens` observation encoder (vgc-tokens crate), the
                      search patches (Battle.determinize, Battle.encode_tokens) and the
                      build that links both into the pikapro engine's PyO3 wheel
vgc_ai/
  tokenizer.py        observation contract; critic (full-state) tokens from both views
  model.py            entity Transformer, autoregressive 2v2 head, team-preview head
  policy.py           two-stage sampling and log-probs for the factored action space
  ppo_league.py       PPO league trainer (75% latest / 25% PFSP, KL magnet, snapshots)
  teams.py            Showdown export parse and format; random legal teams; team-size formats
  battle_adapter.py   the policy on a single pikapro.Battle (row <-> position actions)
  belief_sampler.py   K hypothetical foe teams consistent with what was revealed
  nash_search.py      payoff matrix over determinised worlds, RM+ solve, 85/15 mix
  agents.py           raw, search and built-in agents, mirrored matches, Wilson CI
  showdown_client.py  policy or search over the Showdown protocol (local server only)
scripts/
  play_vs_ai.py                         play your team against the AI, or stress-test it
  parity_fuzz.py, bench_env.py          Phase 0 gates
  check_compile.py                      Phase 1 compile gate
  build_team_pool.py, check_team_leakage.py, build_usage_priors.py, train_bc.py   Phase 2
  colab_train_chunk.py, colab_bootstrap.py, orchestrate_colab.sh                   Phase 3
benchmarks/
  team_pools/regmc_eval_50.json         held-out evaluation teams
  run_oss_gauntlet.py                   Phase 5 gauntlet
data/                 training team pool, usage priors
tests/                unit tests and gates (pytest -q: 21 tests)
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

- **PPO epochs 2, not 3.** On the L4 the update is GPU-bound (57 s at 3 epochs, 40 s at 2) and a rollout costs ~9 s, so 2 epochs buy about 35% more fresh self-play data for the same GPU time.
- **KL magnet starts at the first anchor refresh.** Before update `anchor_every` the anchor is the starting network (random weights on a scratch run), so the magnet is off until then (`Trainer.kl_coef`).
- **EMA anchor after the first refresh.** At update `anchor_every` the anchor becomes a copy of the network; after that it trails the network by an EMA (`anchor_ema=0.99`, about 100 updates) instead of jumping every 100 updates. `anchor_ema=0` restores the plan's hard refresh.
- **HL-Gauss targets for the 51-atom value head.** The plan's optional distributional head is trained as an auxiliary loss (`c51_coef=0.5`) on Gaussian-smoothed targets (`hl_gauss_sigma=0.03`, about 0.75 bin widths). The scalar head still drives the advantages.
- **Muon is available but off.** `optimizer="muon"` (`vgc_ai/muon.py`) uses Muon for 2-D weight matrices and AdamW for the rest. It stays opt-in until it has been compared against AdamW on the L4.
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
* **Team pool from generated sets, not pokepast.es or Smogon.** Both sites
  refuse connections from the build environment, so the 600-team pool uses
  pikapro's Reg M-C set generator plus support sets (Tailwind, Trick Room,
  Follow Me, Perish Song, ...) from its uniform generator, and the usage
  priors come from those sets. `build_team_pool.py --pokepaste-list` and
  `build_usage_priors.py --smogon` take real data where it is reachable
  (for example on Colab).
* **BC teacher.** With no replay data, the optional warm start clones
  pikapro's `simple_heuristics` policy instead of ladder players.
* **Search needs a full engine state.** `Battle.determinize` (our engine
  patch) swaps the opponent's hidden sets for sampled ones while keeping
  everything public, so search runs on any `pikapro.Battle`: local matches
  and the gauntlet. A Showdown room gives only text, so the engine patch
  `engine_rs/patches/bridge.rs` adds `ChannelSession.to_battle(seed)`: a
  `Battle` rebuilt from what the room showed one player (our side exact
  from the request, the opponent's from the public record, unknown sets
  as placeholders that `determinize` then samples). `showdown_client.py
  --search` runs NashSearch on it and falls back to the policy, counted,
  if the rebuild fails or picks an action the room doesn't allow.
  `tests/test_showdown_bridge.py`: over 120 replayed games the rebuilt
  battle's legal actions and our tokens match the real battle's on more
  than 99% of move turns, including Mega Evolution, weather, terrain,
  Trick Room, Tailwind, Protect chains, Choice locks and Transform; the
  misses are Illusion, which the public record can't see through.
* **Belief constraints.** Reveal constraints (moves, items, abilities, item
  clause) and move-order speed constraints are applied; damage-roll
  constraints are not yet. Speed facts come only from turns with no field
  effect, priority change, Speed change, paralysis, Mega Evolution or
  speed ability in play, so the true foe team violates almost none of them
  (`tests/test_belief.py`).
* **Search budget.** The plan's K = 64 seeds and M = 24 candidates per side
  are the defaults (`SearchConfig`); on CPU the smoke gauntlet ran with
  K = 4 and M = 6 to finish in minutes.
* **Trainer setup chosen by an equal-time L4 benchmark** (`benchmarks/arch3_bench`):
  one PPO epoch over every sample, Muon for matrices, a critic that reads the
  actor's hidden state (`fast_critic`), a bilinear action head, and an MoE +
  GQA model. After 30 minutes from scratch it won 69% vs the heuristic,
  against 54% for the plan's 2-epoch AdamW setup. Using half the samples per
  update (`train_frac 0.5`) was faster but learned less (59%), so it is off.
* **Metrics.** `metrics.jsonl` logs env steps/s, GPU utilisation, explained
  variance, approximate KL, entropy, win rate vs the league and periodic
  win rate vs the heuristic; team-preview win rate is not split out.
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

Then, from the repo root:

```bash
scripts/orchestrate_colab.sh --smoke      # about 15 min: build the engine on the L4, 10-min chunk, stop
scripts/orchestrate_colab.sh --hours 4    # one 4-hour chunk; rerun to continue from runs/l4/latest.pt
```

The orchestrator checks compute units, creates the `vgc-l4` VM, uploads
tracked files only, builds the engine (`colab_bootstrap.py`), starts the
chunk detached on the VM, polls it and pulls `latest.pt` and
`metrics.jsonl` every few minutes. On any exit it downloads the latest
checkpoint, stops the VM and lists sessions, so nothing is left running.
Check `colab --help` once first; the CLI could not be tried here.

Locally (CPU smoke):

```bash
python scripts/colab_train_chunk.py --run /tmp/smoke --preset smoke --minutes 10
```

## Search and evaluation (Phases 4 and 5)

```bash
# raw vs search vs the built-ins, mirrored pairs on the held-out teams
python benchmarks/run_oss_gauntlet.py --checkpoint runs/l4/latest.pt --pairs 100 \
  --search-samples 64 --search-top 24

# an open-source bot on a LOCAL Showdown server (node pokemon-showdown start --no-security)
python -m vgc_ai.showdown_client --checkpoint runs/l4/latest.pt --challenge <BotName> --games 100 \
  --out runs/showdown/nolelle.json
python benchmarks/run_oss_gauntlet.py --checkpoint runs/l4/latest.pt --external nolelle=runs/showdown/nolelle.json
```

`showdown_client.py` refuses any server other than localhost.

## Play your team against the AI (2+2 or 6)

Export your team as text (pokemon-zone.com or Showdown's teambuilder) into
`my_team.txt`. A team of 4 plays 2+2: two active, two in back, no picking at
preview. A team of 6 plays the regular bring 6 pick 4. The AI gets a fresh
random team legal in the newest Champions regulation pikapro knows (Reg M-D
in the pinned engine) every game.

```bash
python scripts/play_vs_ai.py --my-team my_team.txt --cli          # play in the terminal
python scripts/play_vs_ai.py --my-team my_team.txt --showdown --start-server  # in a browser, localhost:8000
python scripts/play_vs_ai.py --my-team my_team.txt --sim 200      # win rate, by lead pair, top threats
```

`--random-preset pool` draws the AI's sets from a team pool instead, and
`--checkpoint` points at the model (checkpoints aren't in the repo).

Champions VGC requires 6 Pokémon, so teams of 4 use Showdown's own custom
rules: `gen9championsvgc2026regmd@@@!! Min Team Size = 4, Max Team Size = 4`.
The engine reads them (`engine_rs/patches/team_size_core.rs`), and a Showdown
server takes the same id in a challenge. The action space doesn't change:
team preview keeps its 360 orders, with the 24 orders of positions 1-4 legal.
The model was trained on Reg M-C, so Reg M-D's new Pokémon and items (38
species, Basculegion among them; Choice Band, Choice Specs, Assault Vest and
more) are ones it never saw in training. The belief sampler draws sets for
species missing from the Reg M-C usage priors from pikapro's random-battle
sets.

### From a phone: a private server on Colab

`scripts/colab_play.py` runs the pinned Showdown server, the bot and a
no-account Cloudflare tunnel on a Colab CPU runtime (about 0.08 compute units
an hour), then prints an address that opens Showdown's own page pointed at
that server, plus the challenge command. In a Colab notebook:

```
!git clone https://github.com/rickyegl/vgc-miku-l4
# upload a small play checkpoint as /content/play.pt (one-liner in the script's docstring)
!python vgc-miku-l4/scripts/colab_play.py --only-from YOUR_SHOWDOWN_NAME --hours 1
```

The first run builds the engine and the server, which takes a while; later
runs in the same VM start in seconds. The server skips login checks, so
anyone with the address can open the page and pick any name; the bot only
accepts challenges from `--only-from` and never plays on the ladder. Public
Showdown was not an option from the development machine: its main server
locked that cloud address as a proxy.

### Move advisor: the model's pick for a game you play elsewhere

`scripts/advisor_server.py` serves a phone-first page (`web/advisor.html`):
paste your six (Showdown export, or pick six species to use common sets),
type the opponent's six at team preview and press Go for the four to bring
and the two to lead. Then each turn set the actives, HP, status, Mega, stat
changes, Protect and the field, and press Go for both slots' moves and
targets (the policy's top three with their probabilities, plus a short
search). Sprites load from Pokémon Showdown's sprite server.

    python scripts/advisor_server.py --checkpoint play.pt --port 8001

The advisor runs the Reg M-D fine-tuned model (`regmd_ft`, 73.4M steps from the 192M model; see
`runs/README.md`) since 2026-12-15: make `play.pt` from its checkpoint with only `cfg` and `model` kept.

`vgc_ai/advisor.py` rebuilds the typed state as the Showdown text a player
would have seen and feeds it to a `ChannelSession`, so the model reads it as
it reads a live game (checked against real engine games: same picks on
turn 1, close on later turns). It knows only what is typed in: no move
history or PP used, and a field effect counts from the turn it was switched
on in the page. The model was trained on Reg M-C; the page uses Reg M-D's
rules.

## Fair play

Bots on the public Showdown ladder may break Showdown's rules; openVGCengine,
for one, refuses to connect to public servers for that reason. This repo
does not play on the public ladder unless its owner decides to, after the
open-source gauntlet passes.

## License

MIT for the code in this repo. Third-party projects keep their own licenses
(`vendor/README.md`).
