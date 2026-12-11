
// ---- vgc-miku-l4 patch: determinised search states -------------------------
//
// Appended to `crates/pikapro/src/battle.rs` by `engine_rs/patch_pikapro.py`.

impl Battle {
    /// A copy of this battle in which `side`'s hidden set information is
    /// replaced by hypothetical sets (`sets[id]` for the Pokémon registered
    /// at index `id`; `None` keeps the real one), with its future randomness
    /// from `seed`. For belief-sampled (determinised) search: the caller
    /// passes sets consistent with what the searching player has seen.
    ///
    /// Replaced per Pokémon: item (unless the real one is already gone),
    /// ability (the set ability; the current one too unless an effect
    /// changed it), moves (PP kept for a move the real set also has, in
    /// proportion otherwise), EVs, IVs, nature, Tera type, and every stat
    /// computed from them; HP keeps its fraction (at least 1 while alive).
    /// Species, level, status, boosts, volatiles and the field are public
    /// and stay.
    ///
    /// The event filters are widened to every event, so any ability or item
    /// introduced here is consulted (a little slower, never wrong).
    pub fn determinize(&self, seed: Seed, side: SideId, sets: &[Option<PokemonSet>]) -> Battle {
        let mut b = self.fork(seed);
        let format = b.format.clone();
        let dex = format.dex;
        let level_rule = format.level;
        let s = b.state.side_mut(side);
        for mon in s.team.iter_mut() {
            let Some(Some(set)) = sets.get(mon.id as usize) else { continue };
            if set.species != mon.set_species {
                continue; // the caller's team is not this side's
            }
            let level = level_rule.apply(set.level);
            let (evs, ivs) = set.investment.effective();
            let old_max = mon.stats[Stat::Hp].max(1) as u32;
            let cur = dex.species(mon.species);
            let base = dex.species(mon.base_species);
            let mut stats = Stats::splat(0u16);
            let mut set_stats = Stats::splat(0u16);
            for st in Stat::ALL {
                stats[st] = calc_stat(st, cur.base_stats[st], ivs[st], evs[st], level, set.nature);
                set_stats[st] = calc_stat(st, base.base_stats[st], ivs[st], evs[st], level, set.nature);
            }
            if mon.hp > 0 {
                let hp = (mon.hp as u32 * stats[Stat::Hp] as u32 + old_max - 1) / old_max;
                mon.hp = hp.clamp(1, stats[Stat::Hp] as u32) as u16;
            }
            mon.stats = stats;
            mon.set_stats = set_stats;
            mon.evs = evs;
            mon.ivs = ivs;
            mon.nature = set.nature;
            mon.speed = stats[Stat::Spe] as i32;
            if mon.item.is_some() {
                mon.item = set.item;
            }
            if mon.ability == mon.base_ability {
                mon.ability = set.ability;
            }
            mon.base_ability = set.ability;
            mon.set_ability = set.ability;
            if !mon.terastallized {
                mon.tera_type = set.tera_type.unwrap_or(cur.types.primary);
            }
            let old = mon.moves;
            let mut moves: StackVec<MoveSlot, { crate::state::MAX_MOVES }> = StackVec::new();
            for (i, &id) in set.moves.iter().enumerate() {
                let max_pp = move_max_pp(format.mechanics, dex.move_(id));
                let pp = match old.iter().find(|m| m.id == id) {
                    Some(m) => m.pp.min(max_pp),
                    None => match old.get(i) {
                        Some(m) if m.max_pp > 0 => ((m.pp as u32 * max_pp as u32) / m.max_pp as u32) as u8,
                        _ => max_pp,
                    },
                };
                moves.push(MoveSlot { id, pp, max_pp, disabled: false, target: None });
            }
            mon.moves = moves;
            if mon.species == mon.set_species {
                mon.can_mega_evo = crate::resolve::mega::can_mega_evo(&format, mon.species, mon.item);
            }
        }
        b.event_filter = u128::MAX;
        b.prefixed_filter = u128::MAX;
        b.masks_memo = resolve::events::MasksMemo::EMPTY;
        b.conditions_changed();
        b.refresh_legal();
        b
    }
}
