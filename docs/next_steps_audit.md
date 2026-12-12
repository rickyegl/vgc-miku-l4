# Audit of the post-103M next-steps plan (2026-12-12)

The external plan's claims were checked against `main` at `f894670` and the
`runs/l4_v2` checkpoint (update 785, 102.9M steps). Results files are in
`runs/l4_v2_results/`.

## Claims

| Claim | Verdict | What the repo shows |
|---|---|---|
| Move and target scores are additive (`model.py` `_bilinear_logits`) | Holds | Each logit is `s_user + s_move[m] + s_tgt[t] + ...`, all against the same query, so within one slot the preferred target cannot depend on the move. |
| Team pools lack support moves | Holds | Held-out pool (50 teams): 0 Trick Room, Tailwind, Follow Me, Rage Powder, Wide Guard, Helping Hand; 12 Protect, 2 Fake Out. Training pool (600): 21 Trick Room, 14 Tailwind, 6 Follow Me, 6 Rage Powder, 6 Wide Guard, 32 Helping Hand. Every reported win rate is on the easier held-out pool. |
| Search fell back to `battle.fork()` (real hidden state) when no belief world fit | Holds, fixed | Now plays the raw policy instead (`865c724`, with a test). In the 400 games below the fallback never fired. |
| Search on 103M untested; Showdown client can't run search | Holds | Benchmarked below. `showdown_client.py` drives a `ChannelSession`, which has no forkable battle. |
| League snapshots too sparse (`snapshot_every` 50M) | Holds | One frozen opponent from 50M to 100M; the learner beat it 53.7% over 1.18M games. |
| Entropy coefficient pinned near 0.03 | Holds | Linear 0.03 to 0.005 over `total_steps` 2B, so 0.0287 at 103M; entropy about 1.6. That this causes the greedy/sampled gap is a reasonable guess, not shown. |
| Showdown greedy decoding differs from `evaluate_builtin` | Holds (minor) | The client takes the joint argmax over pairs; `policy.py` takes slot 0's argmax then slot 1's. "Strictly better" is not shown. |
| Constant learning rate | Holds | `lr` 3e-4 with no schedule; clipfrac 0.11 to 0.13 and value loss about 0.33 flat from 55M to 103M; held-out heuristic eval flat at about 82 to 87% (about 260 games each). |
| `c51_coef` 0.5 dominates the value gradient | Holds | On this checkpoint the C51 term's trunk gradient is 2.4x the scalar term's, cosine 0.57 (`c51_gradient.json`). The earlier 0.22x figure was measured on a checkpoint whose C51 head was untrained and is superseded. That it caps explained variance is not shown: the C51 mean and the scalar head explain the same variance (0.41 on this batch). |
| Tokenizer lacks move type, category, accuracy, target class | Holds, smaller impact | Move tokens carry base power, priority, PP and disabled plus a learned per-move embedding, which can learn static facts for moves seen in training. Explicit facts mainly help rare moves and type matchups. |
| Phase 2 needs a fresh run | Overstated | A move x target term and new move features can start at zero (zero-initialised output projection), so they can resume from `l4_v2`. |
| Phase 2 is 4 to 6 L4 hours for 250 to 300M steps | Overstated | At the measured ~8,200 steps/s, 300M steps is about 10 hours (about 28 units at 2.73 units/hour). |

## Phase 0 results (CPU, no Colab units)

Search settings from the plan: 8 belief samples, top 8 joint actions per side,
2 rolls, depth 2 with 4 or fewer Pokemon left, greedy over the search mix.
Mirrored pairs on the held-out pool.

| Matchup | Games | Win rate (95% CI) |
|---|---|---|
| Search vs heuristic | 200 | 85.5% (80.0 to 89.7) |
| Raw greedy vs heuristic, same pairs and seeds | 200 | 81.5% (75.5 to 86.3) |
| Search vs raw greedy, head to head | 200 | 58.5% (51.6 to 65.1) |

Search beats the raw policy head to head, but against the heuristic its gain
is inside the noise and it stays under the 90% gate. It costs about 7 to 8 s
per searched move on one CPU core.
