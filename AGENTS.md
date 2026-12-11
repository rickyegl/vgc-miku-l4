# AGENTS.md: rules for agents working in this repo

## Colab CLI operator protocol (from PLAN.md section 2)

1. Never run interactive TTY commands: no `colab repl`, `colab console`,
   `colab auth`, `colab drivemount`, or interactive `colab ssh`.
2. Always name sessions and pass auth explicitly, before the subcommand:
   `colab --auth=adc new -s vgc-l4 --gpu L4`. Omit `--high-mem` on L4.
3. Never pass secrets with `--env`: the CLI writes executed code and env
   values in plaintext to local `.jsonl` history. Upload `chmod 600`,
   gitignored files with `colab upload` instead.
4. `colab exec -s <name> -f script.py` for stateful runs (kernel state
   persists across `exec`), `colab run` for one-offs.
5. Billing hygiene, every time:
   * `colab --auth=adc usage` before a chunk;
   * wrap every remote run in a `try/finally` / `trap` that downloads the
     latest checkpoint, runs `colab --auth=adc stop -s <name>`, then
     `colab --auth=adc sessions` to confirm nothing is left running.
6. `colab log -o x.ipynb` exports cell history; use `colab download` for
   checkpoints, TensorBoard logs and metrics.

Verify every flag above against `colab --help` for the installed version
before relying on it (see README, "Plan deviations").

## Hard stops (ask the owner first)

* Any play on the public Pokemon Showdown ladder (PLAN 5.4), which also
  needs their Showdown account.
* Submitting to the pkmn.ai arena.
* Anything that spends money or Colab compute units beyond a short smoke
  test.

## Test gates

| gate | command | pass |
|---|---|---|
| unit tests | `pytest -q` | all pass |
| engine parity | `python scripts/parity_fuzz.py --turns 10000 --pikapro <checkout>` | 0 divergences |
| engine speed | `python scripts/bench_env.py --threads 1 4` | >= 15k env steps/s on 6+ cores, >= 3k battles/s/core |
| fog of war | `pytest tests/test_fog_of_war.py` | actor logit delta exactly 0.0 |
| model budget | `pytest tests/test_model.py` | 8.0M to 10.5M params |
| compile (L4) | `python scripts/check_compile.py --batch 4096` | bf16 fwd+bwd compiles |
| team leakage | `python scripts/check_team_leakage.py` | 0 eval teams in training pool |
| belief sampler | `pytest tests/test_belief.py` | samples keep revealed info; actor view unchanged; true team violates <= 5% of speed facts |
| search | `pytest tests/test_search.py` | legal choices; Battle tokens equal VecEnv observations |
| Showdown client | `pytest tests/test_showdown_client.py` | plays from room text; local servers only |
| gauntlet | `python benchmarks/run_oss_gauntlet.py --checkpoint <ckpt>` | heuristic >= 90%; OSS gates in README |

## Commits

End every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
Do not rewrite or force-push existing history.

## Licensing

`vendor/` is fetched, never committed. `Nolelle/pokemon-vgc-ai` has no
license file: use it only as an opponent, never copy its code or data
into this repo.

## Commits

Every commit message ends with both trailers:

    Co-Authored-By: codex <codex@openai.com>
    Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
