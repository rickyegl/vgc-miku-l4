//! vgc-miku-l4 patch: the Showdown bridge.
//!
//! Copied to `crates/pikapro-py/src/bridge.rs` by `engine_rs/patch_pikapro.py`.
//!
//! [`to_battle`] builds a [`Game`] at the start of the current turn from
//! what a player's Showdown channel showed it ([`ChannelSession`]): its own
//! team exactly (from its team sheet and the last request), the opponent's
//! from the public record (species in registration order, HP fractions,
//! status, boosts, revealed moves, items and abilities, volatiles, side and
//! field conditions). The opponent's hidden information is a placeholder
//! (the revealed facts, or the species' first ability, no EVs, a filler
//! item and Protect): search replaces it with sampled sets
//! (`Battle.determinize`) before it plays anything out. The battle's event
//! log is the channel's, so its views and logs read as the real battle's.
//!
//! Only the start of a turn (a move request) is rebuilt; Pokémon the
//! opponent brought but hasn't shown are guessed (seeded) from the unseen
//! ones.

use std::sync::Arc;

use pikapro::state::{BattleState, PokemonState, PseudoWeather, SideCondition, Status, Volatiles, Weather};
use pikapro::{Battle, Format, Gimmick, MAX_ACTIVE, Seed, SideId};
use pikapro_data::{BoostId, ItemId, Stat, TypeSet};
use pikapro_protocol::TeamSheet;
use pikapro_rl::session::{ChannelSession, RequestKind};
use pikapro_view::{AbilityState, ItemState, MonView, PublicSide, PublicVolatiles, StatusKind};

use crate::game::{Game, parse_team};
use crate::space::ActionSpace;

/// Splitmix64, for the seeded guesses.
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The registration ids of `side`'s Pokémon by row (`None`: no id).
fn ids_by_row(side: &PublicSide) -> Vec<Option<u8>> {
    (0..side.mons.len() as u8).map(|r| side.id_of(r)).collect()
}

/// The opponent's placeholder team: its previewed species in registration
/// order, with what the log revealed.
fn foe_sheet(format: &Format, side: &PublicSide) -> Result<TeamSheet, String> {
    let dex = format.dex;
    let n = side.mons.len();
    let mut by_id: Vec<Option<&MonView>> = vec![None; n.max(6)];
    for (row, id) in ids_by_row(side).into_iter().enumerate() {
        if let Some(id) = id {
            if (id as usize) < by_id.len() {
                by_id[id as usize] = Some(&side.mons[row]);
            }
        }
    }
    let protect = dex.move_by_name("Protect");
    let mut text = String::new();
    for m in by_id.iter().take(n).flatten() {
        // The set's species: the forme the preview showed.
        let sp = dex.species(m.details_species);
        let set_species = if sp.battle_only { dex.species(sp.base_species) } else { sp };
        text.push_str(set_species.name);
        text.push('\n');
        let ability = match m.base_ability {
            AbilityState::Known(a) if !set_species_is_mega(set_species.name) => a,
            _ => set_species.abilities.primary,
        };
        text.push_str(&format!("Ability: {}\n", dex.ability(ability).name));
        text.push_str(&format!("Level: {}\n", m.level.max(1)));
        let mut moves = 0;
        for mv in m.moves.iter() {
            if moves == 4 {
                break;
            }
            text.push_str(&format!("- {}\n", dex.move_(mv.id).name));
            moves += 1;
        }
        if moves == 0 {
            let id = protect.ok_or("no Protect in the dex")?;
            text.push_str(&format!("- {}\n", dex.move_(id).name));
        }
        text.push('\n');
    }
    parse_team(&text, format)
}

fn set_species_is_mega(name: &str) -> bool {
    name.contains("-Mega")
}

fn status_of(kind: StatusKind, turns: u8) -> Status {
    match kind {
        StatusKind::None => Status::None,
        StatusKind::Burn => Status::Burn,
        StatusKind::Freeze => Status::Freeze { turns: 3u8.saturating_sub(turns).max(1) },
        StatusKind::Paralysis => Status::Paralysis,
        StatusKind::Poison => Status::Poison,
        StatusKind::Toxic => Status::Toxic { counter: turns.min(15) },
        StatusKind::Sleep => Status::Sleep { turns: 2u8.saturating_sub(turns).max(1) },
    }
}

fn boosts_of(b: &[i8; 7]) -> pikapro::state::Boosts {
    pikapro::state::Boosts {
        atk: b[BoostId::Atk as usize],
        def: b[BoostId::Def as usize],
        spa: b[BoostId::SpA as usize],
        spd: b[BoostId::SpD as usize],
        spe: b[BoostId::Spe as usize],
        accuracy: b[BoostId::Accuracy as usize],
        evasion: b[BoostId::Evasion as usize],
    }
}

/// Changes `mon` into `species` (a Mega Evolution or another permanent
/// forme change the log showed), recomputing its stats from its set.
fn set_forme(format: &Format, mon: &mut PokemonState, species: pikapro_data::SpeciesId) {
    if mon.species == species {
        return;
    }
    let dex = format.dex;
    let data = dex.species(species);
    let level = mon.level;
    let old_max = mon.stats[Stat::Hp].max(1) as u32;
    let mut stats = mon.stats;
    for st in Stat::ALL {
        stats[st] =
            pikapro::stats::calc_stat(st, data.base_stats[st], mon.ivs[st], mon.evs[st], level, mon.nature);
    }
    // Max HP never changes with a forme.
    stats[Stat::Hp] = old_max as u16;
    mon.stats = stats;
    mon.set_stats = stats;
    mon.species = species;
    mon.base_species = species;
    mon.base_types = data.types;
    mon.species_types = data.types;
    mon.types = data.types;
    mon.ability = data.abilities.primary;
    mon.base_ability = data.abilities.primary;
    mon.speed = stats[Stat::Spe] as i32;
}

/// The engine's volatiles for an active Pokémon from what the log showed.
fn set_volatiles(mon: &mut PokemonState, slot: &pikapro_view::ActiveView, side: SideId, choiced: bool) {
    let v = slot.volatiles;
    let c = slot.counters;
    let vs = &mut mon.volatiles;
    let vc = &mut mon.volatile_counters;
    let foe = pikapro::state::Position::new(side.foe(), 0);
    let map: [(u64, u128); 33] = [
        (PublicVolatiles::SUBSTITUTE, Volatiles::SUBSTITUTE),
        (PublicVolatiles::CONFUSION, Volatiles::CONFUSION),
        (PublicVolatiles::TAUNT, Volatiles::TAUNT),
        (PublicVolatiles::ENCORE, Volatiles::ENCORE),
        (PublicVolatiles::DISABLE, Volatiles::DISABLE),
        (PublicVolatiles::LEECH_SEED, Volatiles::LEECH_SEED),
        (PublicVolatiles::YAWN, Volatiles::YAWN),
        (PublicVolatiles::PERISH_SONG, Volatiles::PERISH_SONG),
        (PublicVolatiles::CURSE, Volatiles::CURSE),
        (PublicVolatiles::ATTRACT, Volatiles::ATTRACT),
        (PublicVolatiles::TORMENT, Volatiles::TORMENT),
        (PublicVolatiles::SALT_CURE, Volatiles::SALT_CURE),
        (PublicVolatiles::SYRUP_BOMB, Volatiles::SYRUP_BOMB),
        (PublicVolatiles::THROAT_CHOP, Volatiles::THROAT_CHOP),
        (PublicVolatiles::HEAL_BLOCK, Volatiles::HEAL_BLOCK),
        (PublicVolatiles::IMPRISON, Volatiles::IMPRISON),
        (PublicVolatiles::NO_RETREAT, Volatiles::NO_RETREAT),
        (PublicVolatiles::TRAPPED, Volatiles::TRAPPED),
        (PublicVolatiles::PARTIALLY_TRAPPED, Volatiles::PARTIALLY_TRAPPED),
        (PublicVolatiles::SMACK_DOWN, Volatiles::SMACK_DOWN),
        (PublicVolatiles::MAGNET_RISE, Volatiles::MAGNET_RISE),
        (PublicVolatiles::AQUA_RING, Volatiles::AQUA_RING),
        (PublicVolatiles::INGRAIN, Volatiles::INGRAIN),
        (PublicVolatiles::CHARGE, Volatiles::CHARGE),
        (PublicVolatiles::FOCUS_ENERGY, Volatiles::FOCUS_ENERGY),
        (PublicVolatiles::DRAGON_CHEER, Volatiles::DRAGON_CHEER),
        (PublicVolatiles::TAR_SHOT, Volatiles::TAR_SHOT),
        (PublicVolatiles::STOCKPILE, Volatiles::STOCKPILE),
        (PublicVolatiles::GLAIVE_RUSH, Volatiles::GLAIVE_RUSH),
        (PublicVolatiles::MINIMIZE, Volatiles::MINIMIZE),
        (PublicVolatiles::DEFENSE_CURL, Volatiles::DEFENSE_CURL),
        (PublicVolatiles::FLASH_FIRE, Volatiles::FLASH_FIRE),
        (PublicVolatiles::ABILITY_SUPPRESSED, Volatiles::GASTRO_ACID),
    ];
    vs.clear(u128::MAX);
    for (p, e) in map {
        if v.has(p) {
            vs.set(e);
        }
    }
    if v.has(PublicVolatiles::SUBSTITUTE) {
        vc.substitute_hp_halves = 2 * (mon_max_hp_quarter(mon.stats[Stat::Hp]));
    }
    let has = |f: u64| v.has(f);
    if has(PublicVolatiles::CONFUSION) {
        vc.confusion = 3u8.saturating_sub(c.confusion_turns).max(1);
    }
    if has(PublicVolatiles::TAUNT) {
        vc.taunt = 3u8.saturating_sub(c.taunt_turns).max(1);
    }
    if has(PublicVolatiles::ENCORE) {
        vc.encore = 3u8.saturating_sub(c.encore_turns).max(1);
        if let Some(m) = slot.encore_move {
            vc.encore_move = m;
        }
    }
    if has(PublicVolatiles::DISABLE) {
        vc.disable = 4u8.saturating_sub(c.disable_turns).max(1);
        if let Some(m) = slot.disabled_move {
            vc.disable_move = m;
        }
    }
    if has(PublicVolatiles::YAWN) {
        vc.yawn = 2u8.saturating_sub(c.yawn_turns).max(1);
    }
    if has(PublicVolatiles::PERISH_SONG) {
        vc.perish_song = c.perish;
    }
    if has(PublicVolatiles::HEAL_BLOCK) {
        vc.heal_block = 5u8.saturating_sub(c.heal_block_turns).max(1);
    }
    if has(PublicVolatiles::THROAT_CHOP) {
        vc.throat_chop = 2u8.saturating_sub(c.throat_chop_turns).max(1);
    }
    if has(PublicVolatiles::MAGNET_RISE) {
        vc.magnet_rise = 5u8.saturating_sub(c.magnet_rise_turns).max(1);
    }
    if has(PublicVolatiles::SYRUP_BOMB) {
        vc.syrup_bomb = 3u8.saturating_sub(c.syrup_bomb_turns).max(1);
    }
    if has(PublicVolatiles::PARTIALLY_TRAPPED) {
        vc.partially_trapped = 4u8.saturating_sub(c.partial_trap_turns).max(1);
        if let Some((_, _, m)) = slot.partial_trap {
            vc.partially_trapped_move = m;
        }
    }
    vc.stockpile_layers = c.stockpile;
    if has(PublicVolatiles::LEECH_SEED) {
        vc.leech_seed_slot = foe;
    }
    // A rampage on its second turn or later (`[from] lockedmove`): at most
    // one more turn.
    if let (true, Some(m)) = (v.has(PublicVolatiles::LOCKED_MOVE), slot.locked_move) {
        vs.set(Volatiles::LOCKED_MOVE);
        vc.locked_move_id = m;
        vc.locked_move = 1;
        vc.locked_true_duration = 1;
    }
    if v.has(PublicVolatiles::TYPE_ADD) {
        vc.added_type = slot.added_type;
    }
    if let (Some(m), true) = (slot.choice_move.or(slot.last_move), choiced && !slot.item_received) {
        vs.set(Volatiles::CHOICE_LOCK);
        vc.choice_lock = m;
    }
    if v.has(PublicVolatiles::TYPE_CHANGE) {
        if let Some(t) = slot.types {
            mon.types = t;
        }
    }
    // The engine counts a fainted Pokémon's turns as 0.
    mon.active_turns = if mon.hp == 0 { 0 } else { slot.turns_active as u16 };
    // Move actions on this stint (Fake Out, First Impression): the public
    // record shows whether it has used a move since it came in.
    mon.active_move_actions = u8::from(slot.last_move.is_some() || slot.moved_this_turn);
    mon.last_move = slot.last_move;
    mon.protect_counter = c.protect_chain;
    mon.stall_turns = if c.protect_chain > 0 { 1 } else { 0 };
    mon.boosts = boosts_of(&slot.boosts);
}

fn mon_max_hp_quarter(max: u16) -> u16 {
    max / 4
}

/// Turns left of a condition that lasts `base` turns and has had
/// `elapsed` end-of-turn upkeeps.
fn left(base: u8, elapsed: u8) -> u8 {
    base.saturating_sub(elapsed).max(1)
}

/// The weather's, terrain's and screens' extending items.
fn extends(item: Option<ItemId>, format: &Format, names: &[&str]) -> bool {
    let dex = format.dex;
    item.is_some_and(|i| names.iter().any(|n| dex.item_by_name(n) == Some(i)))
}

fn is_choice(item: Option<ItemId>, format: &Format) -> bool {
    extends(item, format, &["Choice Band", "Choice Specs", "Choice Scarf"])
}

/// Builds the battle at the start of the current turn. See the module docs.
pub fn to_battle(sess: &ChannelSession, seed: u64) -> Result<Game, String> {
    if sess.request_kind() != RequestKind::Move {
        return Err(format!("to_battle needs a move request, not {}", sess.request_kind().name()));
    }
    let me = sess.side().ok_or("the session's side is not known yet")?;
    let foe = me.foe();
    let format = sess.format().clone();
    let dex = format.dex;
    let tracker = sess.tracker();
    let own = sess.overlay();
    let own_team = sess.played_team().ok_or("to_battle needs the session's team (team=...)")?.clone();
    let own_sheet = TeamSheet::new(own_team);
    let pub_me = &tracker.sides[me.index()];
    let pub_foe = &tracker.sides[foe.index()];
    let foe_sheet = foe_sheet(&format, pub_foe)?;

    // Own side: the request's order.
    let own_order: Vec<u8> = own.mons.iter().map(|m| m.id).collect();
    let mut own_active = [false; MAX_ACTIVE];
    for slot in 0..format.active_per_side().min(own.mons.len()) {
        own_active[slot] = own.mons[slot].active && own.mons[slot].hp > 0;
    }

    // The opponent's side: the active Pokémon first, then the others it
    // brought (the seen ones, and seeded guesses for the rest).
    let rows = ids_by_row(pub_foe);
    let id_of_row = |r: u8| rows.get(r as usize).copied().flatten();
    let bring = (pub_foe.team_size as usize).min(rows.len()).max(1);
    let mut foe_order: Vec<u8> = Vec::new();
    let mut foe_active = [false; MAX_ACTIVE];
    let fainted_rows: Vec<u8> =
        (0..pub_foe.mons.len() as u8).filter(|&r| pub_foe.mons[r as usize].is_fainted()).collect();
    let mut spare_fainted = fainted_rows.iter().copied();
    let n_active = format.active_per_side();
    for slot in 0..n_active {
        // The Pokémon in the slot; an empty slot holds a fainted one (any the
        // record knows), which keeps the engine's slot layout.
        let mut placed = false;
        if let Some(r) = pub_foe.slots[slot].row {
            if let Some(id) = id_of_row(r).filter(|id| !foe_order.contains(id)) {
                foe_order.push(id);
                foe_active[slot] = !pub_foe.mons[r as usize].is_fainted();
                placed = true;
            }
        }
        if !placed {
            for r in spare_fainted.by_ref() {
                if let Some(id) = id_of_row(r).filter(|id| !foe_order.contains(id)) {
                    foe_order.push(id);
                    placed = true;
                    break;
                }
            }
        }
        if !placed {
            // No known fainted Pokémon left: any registration id not used yet,
            // marked fainted below by `foe_active[slot] = false`.
            if let Some(id) = rows.iter().flatten().copied().find(|id| !foe_order.contains(id)) {
                foe_order.push(id);
                foe_active[slot] = false;
            }
        }
    }
    if foe_order.len() < n_active.min(bring) {
        return Err("the opponent's active Pokémon are not known".into());
    }
    for (r, m) in pub_foe.mons.iter().enumerate() {
        if m.is_revealed() || m.is_fainted() {
            if let Some(id) = id_of_row(r as u8) {
                if !foe_order.contains(&id) && foe_order.len() < bring {
                    foe_order.push(id);
                }
            }
        }
    }
    let mut unseen: Vec<u8> = (0..pub_foe.mons.len() as u8).filter_map(id_of_row).filter(|id| !foe_order.contains(id)).collect();
    let mut x = mix(seed ^ 0x5EED);
    while foe_order.len() < bring && !unseen.is_empty() {
        x = mix(x);
        let i = (x % unseen.len() as u64) as usize;
        foe_order.push(unseen.remove(i));
    }

    let mut orders = [Vec::new(), Vec::new()];
    orders[me.index()] = own_order;
    orders[foe.index()] = foe_order;
    let mut actives = [[false; MAX_ACTIVE]; 2];
    actives[me.index()] = own_active;
    actives[foe.index()] = foe_active;
    let mut sheets = [own_sheet.clone(), own_sheet];
    sheets[foe.index()] = foe_sheet;
    let teams = [sheets[0].team.clone(), sheets[1].team.clone()];
    let mut battle = Battle::bridge_new(
        format.clone(),
        teams,
        [&orders[0], &orders[1]],
        actives,
        Seed::fast(seed),
    )
    .map_err(|e| format!("team: {e}"))?;

    let leftovers = dex.item_by_name("Leftovers");
    {
        let st: &mut BattleState = battle.bridge_state_mut();
        // ---- own side: the request (exact) and the public record.
        let s = st.side_mut(me);
        for (pos, om) in own.mons.iter().enumerate() {
            let Some(mon) = s.team.get_mut(pos) else { continue };
            debug_assert_eq!(mon.id, om.id);
            if om.species != mon.species {
                set_forme(&format, mon, om.species);
                mon.can_mega_evo = None;
            }
            // The request's stats are exact.
            mon.stats[Stat::Hp] = om.max_hp;
            for (i, st) in [Stat::Atk, Stat::Def, Stat::SpA, Stat::SpD, Stat::Spe].into_iter().enumerate() {
                mon.stats[st] = om.stats[i];
            }
            mon.set_stats = mon.stats;
            mon.speed = mon.stats[Stat::Spe] as i32;
            mon.hp = om.hp.min(om.max_hp);
            mon.item = om.item;
            mon.ability = om.ability;
            mon.base_ability = om.base_ability;
            if let Some(t) = om.terastallized {
                mon.terastallized = true;
                mon.tera_type = t;
            }
            // PP: the active Pokémon's from the request, a benched one's as
            // the requests last showed it.
            let team_mon = sess.team().mons.get(om.id as usize).copied();
            let row = pub_me.row_of(om.id);
            let pm = row.and_then(|r| pub_me.mons.get(r as usize));
            let status_turns = pm.map_or(0, |m| m.status_turns);
            mon.status = status_of(om.status, status_turns);
            if let Some(pm) = pm {
                for rm in pm.moves.iter() {
                    if let Some(sl) = mon.moves.iter_mut().find(|s| s.id == rm.id) {
                        sl.pp = sl.pp.min(sl.max_pp.saturating_sub(rm.pp_spent));
                    }
                }
            }
            if let Some(tm) = team_mon {
                if tm.pp_known {
                    for (i, slot) in mon.moves.iter_mut().enumerate() {
                        if let Some(j) = tm.moves.iter().position(|&m| m == slot.id) {
                            slot.pp = slot.pp.min(tm.pp[j]);
                        } else if i < tm.pp.len() {
                            // keep
                        }
                    }
                }
            }
        }
        for slot in 0..n_active {
            if let (Some(oa), Some(mon)) = (own.active.get(slot).copied().flatten(), s.team.get_mut(slot)) {
                if let pikapro_view::OwnMoves::Moves(ms) = oa.moves {
                    for m in ms.iter() {
                        if let Some(sl) = mon.moves.iter_mut().find(|s| s.id == m.id) {
                            sl.pp = m.pp;
                        }
                    }
                }
            }
            if let Some(mon) = s.team.get_mut(slot) {
                if pub_me.slots[slot].row.is_some() {
                    let choiced = is_choice(mon.item, &format);
                    set_volatiles(mon, &pub_me.slots[slot], me, choiced);
                    // Our own choice lock is exact from the request: a Choice
                    // item that arrived after the move (Trick) locks nothing
                    // until the next move, and then every other move is disabled.
                    // Locked into a move the public record doesn't show yet
                    // (a rampage's first turn): the request does.
                    if let Some(pikapro_view::OwnMoves::Locked(m)) = own.active.get(slot).copied().flatten().map(|a| a.moves) {
                        if !mon.volatiles.has(Volatiles::LOCKING) {
                            mon.volatiles.set(Volatiles::LOCKED_MOVE);
                            let vc = &mut mon.volatile_counters;
                            vc.locked_move_id = m;
                            vc.locked_move = 1;
                            vc.locked_true_duration = 2;
                        }
                    }
                    if mon.volatiles.has(Volatiles::CHOICE_LOCK) {
                        if let Some(pikapro_view::OwnMoves::Moves(ms)) = own.active.get(slot).copied().flatten().map(|a| a.moves) {
                            let lock = mon.volatile_counters.choice_lock;
                            if ms.iter().any(|m| m.id != lock && !m.disabled) {
                                mon.volatiles.clear(Volatiles::CHOICE_LOCK);
                            }
                        }
                    }
                }
            }
        }

        // ---- the opponent's side: the public record.
        let s = st.side_mut(foe);
        for mon in s.team.iter_mut() {
            let Some(row) = pub_foe.row_of(mon.id) else { continue };
            let pm = &pub_foe.mons[row as usize];
            if pm.species != mon.species && dex.species(pm.species).battle_only {
                set_forme(&format, mon, pm.species);
                mon.can_mega_evo = None;
            }
            if let AbilityState::Known(a) = pm.ability {
                mon.ability = a;
            }
            if let AbilityState::Known(a) = pm.base_ability {
                mon.base_ability = a;
            }
            mon.item = match pm.item {
                ItemState::Known(i) => Some(i),
                ItemState::NoItem | ItemState::Gone { .. } => None,
                ItemState::Unknown => leftovers,
            };
            if pm.hp.is_known() {
                let max = mon.stats[Stat::Hp] as u32;
                let hp = (pm.hp.hp as u32 * max).div_ceil(pm.hp.max.max(1) as u32);
                mon.hp = if pm.is_fainted() { 0 } else { hp.clamp(1, max) as u16 };
            }
            if pm.is_fainted() {
                mon.hp = 0;
            }
            mon.status = status_of(pm.status, pm.status_turns);
            if let Some(t) = pm.tera_type.filter(|_| pm.flags.has(pikapro_view::MonFlags::TERASTALLIZED)) {
                mon.terastallized = true;
                mon.tera_type = t;
                mon.types = TypeSet::mono(t);
            }
            for rm in pm.moves.iter() {
                if let Some(sl) = mon.moves.iter_mut().find(|s| s.id == rm.id) {
                    sl.pp = sl.max_pp.saturating_sub(rm.pp_spent);
                }
            }
        }
        for slot in 0..n_active {
            if let Some(mon) = s.team.get_mut(slot) {
                if pub_foe.slots[slot].row.is_some() {
                    let choiced = is_choice(mon.item, &format);
                    set_volatiles(mon, &pub_foe.slots[slot], foe, choiced);
                }
            }
        }

        // ---- both sides' conditions and gimmicks.
        for side in SideId::BOTH {
            let ps = &tracker.sides[side.index()];
            let s = st.side_mut(side);
            if ps.mega_used {
                s.gimmicks_used = s.gimmicks_used.with(Gimmick::MegaEvolve);
                for m in s.team.iter_mut() {
                    m.can_mega_evo = None;
                }
            }
            if ps.tera_used {
                s.gimmicks_used = s.gimmicks_used.with(Gimmick::Terastallize);
            }
            s.total_fainted = ps.fainted;
            for c in SideCondition::ALL {
                let cv = ps.condition(c);
                if cv.layers == 0 {
                    continue;
                }
                let n = if c.is_hazard() {
                    cv.layers
                } else {
                    let base = match c {
                        SideCondition::Tailwind => 4,
                        SideCondition::Reflect | SideCondition::LightScreen | SideCondition::AuroraVeil => {
                            let setter = ps.screen_setter(c).and_then(|r| ps.id_of(r));
                            let item = if side == me {
                                setter.and_then(|id| sess.team().mons.get(id as usize).and_then(|m| m.item))
                            } else {
                                None
                            };
                            if extends(item, &format, &["Light Clay"]) { 8 } else { 5 }
                        }
                        SideCondition::FirePledge | SideCondition::GrassPledge | SideCondition::WaterPledge => 4,
                        SideCondition::WideGuard | SideCondition::QuickGuard => 1,
                        _ => 5,
                    };
                    left(base, cv.turns)
                };
                *s.conditions.turns_mut(c) = n;
                s.conditions.order.push(c);
            }
        }

        // ---- the field.
        let f = &tracker.field;
        let setter_item = |setter: Option<(SideId, u8)>| {
            setter.filter(|(s, _)| *s == me).and_then(|(_, r)| pub_me.id_of(r)).and_then(|id| {
                sess.team().mons.get(id as usize).and_then(|m| m.item)
            })
        };
        st.field.weather = f.weather;
        st.field.weather_turns = match f.weather {
            Some(Weather::HarshSun | Weather::HeavyRain | Weather::StrongWinds) | None => 0,
            Some(_) => {
                let rock = extends(
                    setter_item(f.weather_setter),
                    &format,
                    &["Heat Rock", "Damp Rock", "Smooth Rock", "Icy Rock"],
                );
                left(if rock { 8 } else { 5 }, f.weather_turns)
            }
        };
        st.field.weather_source = None;
        st.field.terrain = f.terrain;
        st.field.terrain_turns = if f.terrain.is_some() {
            let ext = extends(setter_item(f.terrain_setter), &format, &["Terrain Extender"]);
            left(if ext { 8 } else { 5 }, f.terrain_turns)
        } else {
            0
        };
        st.field.pseudo_order = Default::default();
        st.field.trick_room_turns = f.trick_room.map_or(0, |n| left(5, n));
        if f.trick_room.is_some() {
            st.field.pseudo_order.push(PseudoWeather::TrickRoom);
        }
        st.field.gravity_turns = f.gravity.map_or(0, |n| left(5, n));
        if f.gravity.is_some() {
            st.field.pseudo_order.push(PseudoWeather::Gravity);
        }
        st.field.magic_room_turns = f.magic_room.map_or(0, |n| left(5, n));
        if f.magic_room.is_some() {
            st.field.pseudo_order.push(PseudoWeather::MagicRoom);
        }
        st.field.wonder_room_turns = f.wonder_room.map_or(0, |n| left(5, n));
        if f.wonder_room.is_some() {
            st.field.pseudo_order.push(PseudoWeather::WonderRoom);
        }
    }
    // Transform: copy the target still on the field; our own transformed
    // Pokémon's moves and PP are the request's.
    for side in SideId::BOTH {
        let pubs = &tracker.sides[side.index()];
        for slot in 0..n_active {
            let Some(tv) = pubs.slots[slot].transformed else { continue };
            let tpub = &tracker.sides[tv.side.index()];
            let tslot = (0..n_active).find(|&t| tpub.slots[t].row == Some(tv.row));
            let done = tslot.is_some_and(|t| battle.bridge_transform((side, slot as u8), (tv.side, t as u8)));
            // The target has left the field (or can't be copied now): our own
            // Pokémon still gets the request's moves and the species' types.
            if side == me {
                if !done {
                    let types = dex.species(tv.species).types;
                    if let Some(mon) = battle.bridge_state_mut().side_mut(me).team.get_mut(slot) {
                        mon.types = types;
                        mon.base_types = types;
                    }
                }
                let req = own.active.get(slot).copied().flatten().map(|a| a.moves);
                if let Some(mon) = battle.bridge_state_mut().side_mut(me).team.get_mut(slot) {
                    match req {
                        // The request lists every copied move, in order.
                        Some(pikapro_view::OwnMoves::Moves(ms)) => {
                            mon.moves = ms
                                .iter()
                                .map(|m| pikapro::state::MoveSlot { id: m.id, pp: m.pp, max_pp: m.max_pp, disabled: false, target: None })
                                .collect();
                        }
                        // Out of PP on every copied move: Struggle.
                        Some(pikapro_view::OwnMoves::Struggle) => {
                            for sl in mon.moves.iter_mut() {
                                sl.pp = 0;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    battle.bridge_finish(sess.history(), tracker.turn.max(1));

    let space = Arc::new(ActionSpace::new(&format));
    let mut g = Game::from_battle(battle, space, Arc::new(sheets));
    g.team[me.index()] = *sess.team();
    Ok(g)
}
