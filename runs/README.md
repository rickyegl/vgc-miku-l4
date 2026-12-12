# runs/

Training output stays out of git (checkpoints are hundreds of MB and are never
pushed). These folders are the exceptions: small result files only.

| folder | what |
|---|---|
| `parity/` | engine parity and speed reports (Phase 0) |
| `gauntlet_smoke/` | the CPU smoke gauntlet (Phase 4 search vs raw, tiny model) |
| `l4_smoke_results/` | first L4 smoke chunk and engine benchmark |
| `l4_v2_results/` | the overnight L4 run of 2026-12-11 (102.9M steps): `metrics.jsonl` (every update, with evals vs the heuristic every 25 updates), `eval_summary.json` (final evaluation, 1,000+ games each), `gauntlet_rule_bots.json` (400 games each vs random, max base power and the heuristic, greedy and sampled, mirrored pairs on held-out teams), `gauntlet_nolelle.json` (100 games greedy and 100 sampled vs Nolelle's open-source bot on a local Showdown server; rerun with `bash vendor/setup_oss_gauntlet.sh` then `bash benchmarks/oss/run_nolelle.sh CHECKPOINT`) |

The 30-minute equal-time comparison of trainer setups that chose the current
preset is in `benchmarks/arch3_bench/` (one JSON per run; `s*` are speed runs,
`l*` are 30-minute learning runs with their evaluations).
