# Vendored references (fetched, not committed)

`vendor/fetch.sh` clones each reference at a pinned commit into `vendor/`.
Nothing here is redistributed in this repository; each project keeps its
own license.

| dir | source | commit | license | used for |
|---|---|---|---|---|
| `pikapro-engine` | https://github.com/spedr/pikapro-engine | `bd86e0728a719207e564e6a3e05baf08c35d5f27` | MIT | the battle engine (`engine_rs/` builds it with our encoder) |
| `pokemon-showdown` | https://github.com/smogon/pokemon-showdown | `7aa073fb2e466ad984fa24619312f87e42543a46` | MIT | local server for the gauntlet; pikapro's conformance pin |
| `pokemon-vgc-ai` | https://github.com/Nolelle/pokemon-vgc-ai | `902bcf1558d1f4cfb2751d6185382c9cd86b230c` | **none stated** | Tier 1 benchmark opponent only (not copied: no license file) |
| `openVGCengine` | https://github.com/HibikiDev/openVGCengine | `8775ca8aeea3bb442d49e82951b78596f8fd937c` | MIT | Tier 1 benchmark opponent (Springtime Haze) |

`vendor/setup_oss_gauntlet.sh` does the one-time setup for playing the
open-source bots on a local Showdown server (Showdown's npm packages, a
Python 3.12 env with poke-env for Nolelle's bot, websockets for our client);
`benchmarks/oss/run_nolelle.sh CHECKPOINT` then plays the match.
