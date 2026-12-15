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

### Nolelle rematch with search over Showdown (`l4_v2_unstick_results/nolelle/192M_fast_search/`)

The 192M checkpoint with NashSearch (`--search --search-preset fast`) on the battle that
`ChannelSession.to_battle()` rebuilds from the room (the Showdown bridge, commit d10032f), against Nolelle's
default bot on a local Showdown server. Same pool, pairs and order as the policy-only rows above: old held-out
teams, 200 mirrored pairs (400 games) per mode. CPU, 3 threads.

| 192M | greedy | sampled |
|---|---|---|
| policy only (above) | 71.3% [66.6-75.5] | 72.5% [67.9-76.6] |
| with fast search | 74.5% [70.0-78.5] | 75.5% [71.1-79.5] |
| games won only with search / only without | 62 / 49 (p = 0.26) | 57 / 45 (p = 0.28) |

Both modes together: 75.0% vs 71.9% over 800 games, 119 / 94 paired (exact McNemar p = 0.10), so a gain of about
3 points that this sample can't yet separate from noise. Search time per move turn: median 452 ms and p95 3.2 s
greedy, median 399 ms and p95 2.8 s sampled. No protocol errors, forfeits or timeouts. Search ran on 1,919 of
1,934 and 1,871 of 1,883 move turns; 6 and 7 turns fell back to the policy because the rebuilt battle disagreed
with the room on a transformed Ditto (`*_search.json`). Commit cd163b0 fixes those: replaying all 3,817 move turns
from the saved logs, the rebuilt battle now allows exactly the room's actions on every turn.

## Option A: batched NashSearch with the 192M checkpoint (`option_a_results/`)

Run in the engine (real battles, belief-sampled worlds, no hidden information), CPU, 2 threads, greedy, same team
pairs as the rule-bot rematches. 400 games per row unless noted.

| Matchup | Doubles pool (vgc_100) | Old pool (eval_50) |
|---|---|---|
| Policy vs heuristic | 83.3% [79.3, 86.6] | 86.5% [82.8, 89.5] |
| Search (fast) vs heuristic | 84.5% [80.6, 87.7] | 87.0% [83.3, 89.9] |
| Search (fast) vs policy | 57.3% [52.4, 62.0] | 53.5% [48.6, 58.3] |
| Search (live) vs policy, 200 games | | 53.5% [46.6, 60.3] |

Fast: about 50 ms median and 1-1.5 s p95 per move decision. Live: 62 ms median and 9.2 s p95 (endgame depth 2).
The option B v3 head and its 30-minute gate are on branch `option-ab-v3`.

## regmd_ft: fine-tune the 192M model on real Reg M-D teams (`regmd_ft_results/`)

Run on 2026-12-15 (73.4M steps in 2.8 hours on an L4, 8.06 units). Started a new run from the 192.3M weights (`--init-mode checkpoint`; the saved model has
no optimizer state, so Muon starts fresh) in `gen9championsvgc2026regmd`, with `regmd_ft_results/overrides.json`:
the same model and trainer settings, cosine LR 1e-4 to 2e-5 over 80M steps, entropy 0.01 to 0.005, no HP
shaping, `snapshot_every` 5M. The model already has an embedding for every species in the engine; the 8 species
new in Reg M-D (Heatran, Regieleki, Regidrago, Basculegion, Latios, Latias, Regirock, Cobalion) start from their
untrained embeddings.

Teams: `data/teams/regmd_train_pool.json` (1,199 teams, from `scripts/build_regmd_pool.py`): 55 tournament team
sheets and ~310 variants with other real sets of the same species, ~360 teams built from the 100 most used teams
on Pikalytics (more for the more used ones), every team built in this project and ~150 variants, and 300 teams of
the old Reg M-C pool that are legal in Reg M-D. The held-out pool `benchmarks/team_pools/regmd_eval_tournament.json`
is 16 tournament sheets whose species sets appear in no training team (`check_team_leakage.py`: 0 leaks).

```
python scripts/colab_train_chunk.py --run runs/regmd_ft --minutes 30 \
  --init-mode checkpoint --bc-checkpoint play.pt \
  --teams data/teams/regmd_train_pool.json --eval-teams benchmarks/team_pools/regmd_eval_tournament.json \
  --overrides runs/regmd_ft_results/overrides.json
```

A CPU smoke test (64 envs, 23 updates) trained, saved and resumed: 84% vs the heuristic on random Reg M-D sets
and 95% greedy on the held-out tournament teams at the start.

### Results

![regmd_ft training](../docs/charts/regmd_ft_0_73M.png)

* Against the 192M model on the 16 held-out tournament teams (mirrored, sampled play, `scripts/h2h_models.py`):
  64% at 4.5M steps, 68% at 10M, 70% at 20M, 72% at 46M, **73.2% ±1.6 at 73.4M** (3,840 games). The final model
  beats the 54M one 53% ±2.2, so gains had mostly flattened.
* Against the heuristic: 88% greedy on the held-out tournament teams (192M: 77%), level on random sets (~77–79%).
* Popular-teams test (the model plays both sides, `popular_teams_73M.json` vs `popular_teams_192M.json`): the user's
  team versions fall from 49–63% to 30–46% weighted against the Pikalytics top 30, and the order changes
  (keep-Farigiraf 46%, Sneasler-for-Garchomp 45%, original 36%, roster-best 32%, tuned 30%). Both the popular teams
  and these versions are in the training pool, so this measures the teams with a pilot that now knows the Reg M-D
  meta, not held-out generalisation.
* Files: `metrics.jsonl`, `config.json`, `h2h_vs_192M.json`, `eval_summary.json`. The weights are not in git; a
  copy is kept outside the repo.
