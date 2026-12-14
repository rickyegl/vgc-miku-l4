# Reg M-D simulation results (bot vs bot)

The trained bot (checkpoint `play.pt`, trained on Reg M-C) plays both sides with sampled moves.
Sets are the most-used Reg M-D builds from Pikalytics (Dec 11 data), listed in `scripts/team_search.py`.
Pokémon and items new in M-D were never seen in training, so results with them are unreliable.

## Team search (`scripts/team_search.py`)
- `round_robin.json`: 9 top teams, 400 games per pairing.
- `climb_team2.json`: swaps tried on C's Team 2 against the 8 other teams. Annihilape for Farigiraf (59% to 80%), then Sneasler for Garchomp (78% to 80% on a recheck).

## 1v1 tier list (`scripts/tier_duels.py`, `scripts/tier_list.py`)
Each side brings its Pokémon plus five Protect-only partners with no item (Persian, Ariados, Castform, Kecleon, Wigglytuff); the Pokémon leads. 200 games per pairing, all 595 pairs of 35 Pokémon, 60-turn cap (no game hit it). Partners can Struggle once Protect runs out. Tiers by average score: S 70%+, A 60%+, B 50%+, C 40%+, D below.

| Tier | Pokemon | Avg 1v1 win | Best matchup | Worst matchup |
|---|---|---|---|---|
| S | Archaludon | 76% | Whimsicott 100% | Kingambit 0% |
| S | Kingambit | 76% | Whimsicott 100% | Sneasler 0% |
| S | Annihilape | 71% | Incineroar 100% | Floette-Eternal 7% |
| A | Primarina | 70% | Regidrago 100% | Rillaboom 4% |
| A | Gholdengo | 68% | Sneasler 100% | Kingambit 0% |
| A | Sylveon | 66% | Regidrago 100% | Heatran 0% |
| A | Froslass | 65% | Sneasler 100% | Heatran 0% |
| A | Heatran (new in M-D, unreliable) | 65% | Whimsicott 100% | Sneasler 3% |
| A | Floette-Eternal | 64% | Regidrago 100% | Heatran 0% |
| B | Gengar | 57% | Ninetales-Alola 100% | Incineroar 3% |
| B | Rillaboom | 56% | Regieleki 98% | Salamence 0% |
| B | Charizard | 51% | Ninetales-Alola 100% | Heatran 0% |
| B | Tatsugiri (new in M-D, unreliable) | 51% | Basculegion 98% | Primarina 0% |
| B | Venusaur | 50% | Whimsicott 100% | Heatran 0% |
| C | Salamence | 49% | Rillaboom 100% | Froslass 0% |
| C | Incineroar | 48% | Farigiraf 100% | Heatran 0% |
| C | Gardevoir | 48% | Regidrago 100% | Kingambit 0% |
| C | Staraptor | 47% | Incineroar 100% | Salamence 0% |
| C | Sneasler | 46% | Kingambit 100% | Froslass 0% |
| C | Farigiraf | 46% | Sneasler 100% | Heatran 0% |
| C | Swampert | 46% | Regieleki 100% | Venusaur 2% |
| C | Regieleki (new in M-D, unreliable) | 45% | Pelipper 100% | Garchomp 0% |
| C | Regidrago (new in M-D, unreliable) | 44% | Raichu 97% | Primarina 0% |
| C | Indeedee-F | 43% | Talonflame 100% | Incineroar 0% |
| C | Dondozo (new in M-D, unreliable) | 42% | Incineroar 100% | Regieleki 0% |
| C | Latios (new in M-D, unreliable) | 42% | Garchomp 100% | Gholdengo 0% |
| C | Ninetales-Alola | 40% | Regidrago 100% | Heatran 0% |
| D | Grimmsnarl | 40% | Regidrago 100% | Heatran 0% |
| D | Pelipper | 39% | Staraptor 99% | Froslass 0% |
| D | Whimsicott | 38% | Regidrago 98% | Heatran 0% |
| D | Raichu | 38% | Kingambit 97% | Basculegion 0% |
| D | Terrakion (new in M-D, unreliable) | 35% | Kingambit 100% | Staraptor 0% |
| D | Basculegion | 35% | Raichu 100% | Kingambit 0% |
| D | Garchomp | 30% | Regieleki 100% | Froslass 0% |
| D | Talonflame | 25% | Whimsicott 97% | Heatran 0% |
