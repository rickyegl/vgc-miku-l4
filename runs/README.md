# runs/

Training output stays out of git (checkpoints are hundreds of MB and are never
pushed). These folders are the exceptions: small result files only.

| folder | what |
|---|---|
| `parity/` | engine parity and speed reports (Phase 0) |
| `gauntlet_smoke/` | the CPU smoke gauntlet (Phase 4 search vs raw, tiny model) |
| `l4_smoke_results/` | first L4 smoke chunk and engine benchmark |
| `l4_v2_results/` | the overnight L4 run of 2026-12-11 (102.9M steps): `metrics.jsonl` (every update, with evals vs the heuristic every 25 updates), `eval_summary.json` (final evaluation, 1,000+ games each), `gauntlet_rule_bots.json` (400 games each vs random, max base power and the heuristic, greedy and sampled, mirrored pairs on held-out teams), `gauntlet_nolelle.json` (100 games greedy and 100 sampled vs Nolelle's open-source bot on a local Showdown server; rerun with `bash vendor/setup_oss_gauntlet.sh` then `bash benchmarks/oss/run_nolelle.sh CHECKPOINT`), `search_vs_heuristic.json` and `search_vs_raw.json` (200 games each with search, from `benchmarks/search_bench.py`), `raw_vs_heuristic_same_pairs.json` (the raw policy on the same 200 games, for comparison), `c51_gradient.json` (C51 vs scalar value gradient on this checkpoint, from `scripts/measure_c51_grad.py`). The audit of the post-103M plan is in `docs/next_steps_audit.md` |

The 30-minute equal-time comparison of trainer setups that chose the current
preset is in `benchmarks/arch3_bench/` (one JSON per run; `s*` are speed runs,
`l*` are 30-minute learning runs with their evaluations).

## Training curves, 0 to 192M steps

![l4_v2 training](../docs/charts/l4_v2_training_0_192M.png)

`scripts/plot_training.py` draws it. The first chunk (0 to 55M) has only the points the Colab monitor printed every few
minutes, recovered from the session notebooks by `scripts/recover_poll_metrics.py` into
`l4_v2_results/metrics_0_55M_from_polls.json` (64 updates, 3 evals): that chunk's `metrics.jsonl` was overwritten when the
second chunk started on a fresh VM. From 55M on, `l4_v2_results/metrics.jsonl` has every update.

## l4_v2_unstick: 103M to 192M with the move x target head and doubles teams (`l4_v2_unstick_results/`)

Resumed `l4_v2/latest.pt` at 102.9M with `mt_rank` 64 (zero-initialised), the 1,800-team `regmc_train_pool_v2.json`,
cosine LR 1.5e-4 to 3e-5, entropy 0.02 to 0.006, `c51_coef` 0.05, `snapshot_every` 10M, `league_active` 6,
`latest_frac` 0.65. A 30-minute gate (to 116.5M, 1.65 units) came first; the 3-hour run went on to 192.3M (8.77 units).

Greedy win rate vs `simple_heuristics`, CPU, about 2,060 games per pool for every checkpoint (`eval_cpu.json`):

| checkpoint | new held-out doubles teams | old held-out (`regmc_eval_50`) | random sets |
|---|---|---|---|
| 103M (before) | 73.5% | 83.9% | 81.8% |
| 116.5M (gate end) | 81.1% | 85.9% | 84.7% |
| 147.6M | 83.8% | 84.7% | 84.7% |
| 172.6M | 85.7% | 84.5% | 84.4% |
| 192.3M (end) | 86.2% | 84.2% | 84.7% |

Head to head, 192M vs 103M, 500 mirrored pairs (1,000 games) per pool (`h2h_*.json`):

| play | new held-out doubles teams | old held-out |
|---|---|---|
| sampled | 73.4% [70.6-76.0] | 58.5% [55.4-61.5] |
| greedy | 70.1% [67.2-72.9] | 54.0% [50.9-57.1] |

Value loss (about 0.34) and explained variance (about 0.57) did not improve; entropy fell from 1.62 to 0.92.
Throughput fell from 8,170 to about 6,800 steps/s as the league filled: each active snapshot adds about 0.5 s to the
rollout (separate opponent batches), so `league_active` 4 would keep about 7,700.

### Rule bots and Nolelle's bot, 192M vs 103M

Rule bots (`gauntlet_rule_bots_*.json`): 200 mirrored pairs (400 games) per opponent, same command and seed as
`l4_v2_results/gauntlet_rule_bots.json`. Greedy / sampled win rates:

| opponent | old held-out, 103M | old held-out, 192M | doubles held-out, 103M | doubles held-out, 192M |
|---|---|---|---|---|
| random | 99.5% / 99.8% | 99.8% / 99.0% | 98.3% / 97.5% | 99.5% / 99.0% |
| max base power | 94.0% / 93.0% | 94.3% / 94.5% | 88.5% / 81.3% | 92.3% / 94.0% |
| simple heuristics | 81.8% / 80.5% | 86.5% / 86.8% | 75.8% / 69.8% | 83.3% / 81.8% |

Nolelle's default bot on a local Showdown server (`nolelle/`), old held-out teams, 200 mirrored pairs (400 games)
per mode for both checkpoints, the first 50 pairs being the ones the earlier 100-game match used:

| checkpoint | greedy | sampled |
|---|---|---|
| 103M | 72.0% [67.4-76.2] | 65.3% [60.5-69.8] |
| 192M | 71.3% [66.6-75.5] | 72.5% [67.9-76.6] |

The earlier 81% greedy result for 103M (100 games, `l4_v2_results/gauntlet_nolelle.json`) was a lucky first 50
pairs: over 400 games it is 72%. No forfeits or timeouts in any game. Battle logs are kept outside the repo.

## Option A and option B gates, Dec 12 (branch `option-ab-v3`)

### Option B: 30-minute L4 warm start of the v3 head from 192M (`l4_v3_gate_results/`)

Settings: `--reset-opt`, `model={"mt_rank":64,"fast_critic_layers":2,"move_meta":true}`, cosine LR 1.5e-4 to 3e-5
over 192.3M to 292.3M, entropy coefficient held at 0.0075 (the 192M run's last value), league_active 6, doubles
training pool. 10.4M steps (192.3M to 202.6M), 2.17 compute units including setup.

| Gate | Target | Result | Pass |
|---|---|---|---|
| Explained variance | above 0.62 | 0.571 first 10 updates, 0.567 last 10 (192M: 0.57) | no |
| Speed vs 192M (6,800 steps/s) | drop at most 12% | 6,120 steps/s, 10% slower (collect 10.0 s vs 8.8 s, update 11.3 s vs 10.4 s) | yes |
| Greedy vs heuristic, doubles pool (2,074 games) | above 86.24% | 85.0% | no |
| Greedy vs heuristic, old pool (2,049 games) | above 84.23%, no regression | 85.2% | yes |
| Greedy vs heuristic, random sets (2,065 games) | | 84.7% (192M 84.7%) | |

The 2-block fast critic reruns the last two trunk blocks on the actor's final hidden state, so the value head shifts
at warm start (mean |dv| 0.077 on real states, correlation 0.989) while the actor's logits stay identical.

### Option A: batched NashSearch with the 192M checkpoint (`option_a_results/`)

`pikapro.rl.ChannelSession` has no `to_battle()` and pikapro 0.3.0 cannot build a `Battle` from a Showdown room, so
`SearchPlayer` always falls back to the policy on Showdown and a search rematch against Nolelle's bot is not possible
yet. The gate ran in the engine instead (real battles, belief-sampled worlds, so no hidden information), CPU,
2 threads, greedy, 400 games per row, same team pairs as the rule-bot rematches.

| Matchup | Doubles pool (vgc_100) | Old pool (eval_50) |
|---|---|---|
| Policy vs heuristic | 83.3% [79.3, 86.6] | 86.5% [82.8, 89.5] |
| Search (fast) vs heuristic | 84.5% [80.6, 87.7] | 87.0% [83.3, 89.9] |
| Search (fast) vs policy | 57.3% [52.4, 62.0] | 53.5% [48.6, 58.3] |
| Search ms per move decision, median / p95 | 44-52 / 970-1,360 | 41-51 / 980-1,490 |

The live preset took 955 ms median and 13.3 s at p95 per move on 4 CPU threads (endgame depth-2 search).
