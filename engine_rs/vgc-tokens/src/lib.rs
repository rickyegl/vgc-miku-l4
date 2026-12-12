//! `tokens`: the entity-token observation of vgc-miku-l4.
//!
//! Thirteen tokens of [`TOKEN`] floats each, per player: the player's six
//! Pokémon (by identity row), the foe's six (by public row), then one field
//! token. The first [`ID_SLOTS`] floats of a Pokémon token are integer ids
//! (stored as floats) that the model embeds:
//!
//! | float | id | 0 means |
//! |---|---|---|
//! | 0 | species index + 1 | no Pokémon / unknown |
//! | 1 | item index + 2 (1 = known to hold nothing or lost it) | unknown |
//! | 2 | ability index + 1 | unknown |
//! | 3..7 | move index + 2 (1 = known empty slot) | unknown |
//!
//! Everything after the ids is a flag or a number near 0..1.
//!
//! **Fog of war.** The encoder implements [`pikapro_rl::encode::Encoder`],
//! which receives a [`PlayerView`] and never a battle, so a foe's
//! unrevealed moves, item, ability, stats and exact HP cannot reach the
//! actor's observation. The critic's full-state observation is assembled
//! on the Python side from *both* players' views in self-play: the foe's
//! own tokens in the foe's view are ground truth.

use pikapro::MAX_MOVES;
use pikapro::state::{SideCondition, Terrain, Weather};
use pikapro_data::{MoveTarget, Type};
use pikapro_rl::encode::ctx::{MonRef, MoveKnowledge, ROWS, ViewCtx};
use pikapro_rl::encode::{Encoder, flag, one_hot};
use pikapro_rl::tables::{MoveFacts, Tables};
use pikapro_view::{AbilityState, ItemState, OwnRequest, PlayerView, PublicVolatiles};

/// Floats per token.
pub const TOKEN: usize = 128;
/// Tokens per player: 6 own, 6 foe, 1 field.
pub const TOKENS: usize = 2 * ROWS + 1;
/// Leading id floats of a Pokémon token.
pub const ID_SLOTS: usize = 3 + MAX_MOVES;
/// Floats per player.
pub const SIZE: usize = TOKENS * TOKEN;

// Offsets inside a Pokémon token.
pub mod off {
    pub const SPECIES: usize = 0;
    pub const ITEM: usize = 1;
    pub const ABILITY: usize = 2;
    pub const MOVES: usize = 3;
    pub const PRESENT: usize = 7;
    pub const OWN: usize = 8;
    pub const ACTIVE: usize = 9;
    pub const FAINTED: usize = 10;
    pub const HP: usize = 11;
    pub const STATUS: usize = 12; // 6
    pub const BOOSTS: usize = 18; // 7
    pub const TYPES: usize = 25; // 18
    pub const MEGA: usize = 43;
    pub const SLOT: usize = 44; // 2
    pub const BROUGHT: usize = 46;
    pub const REVEALED: usize = 47;
    pub const PREVIEWED: usize = 48;
    pub const ITEM_KNOWN: usize = 49;
    pub const ITEM_GONE: usize = 50;
    pub const ABILITY_KNOWN: usize = 51;
    pub const STATS: usize = 52; // 6
    pub const HAS_STATS: usize = 58;
    pub const MOVE_PP: usize = 59; // 4
    pub const MOVE_DISABLED: usize = 63; // 4
    pub const MOVE_KNOWN: usize = 67; // 4
    pub const MOVE_BP: usize = 71; // 4
    pub const MOVE_PRIORITY: usize = 75; // 4
    pub const LEVEL: usize = 79;
    pub const STATUS_TURNS: usize = 80;
    pub const VOLATILES: usize = 81; // 16
    pub const TURNS_ACTIVE: usize = 97;
    pub const PROTECT_CHAIN: usize = 98;
    pub const PERISH: usize = 99;
    pub const TAUNT_TURNS: usize = 100;
    pub const ENCORE_TURNS: usize = 101;
    pub const CHOICE_LOCKED: usize = 102;
    // Per-move facts of known moves (4 floats each), read only by the model's `move_meta` head.
    pub const MOVE_TYPE: usize = 103; // 4: type + 1 (1..18), 0 unknown
    pub const MOVE_CAT: usize = 107; // 4: 1 physical, 2 special, 3 status, 0 unknown
    pub const MOVE_ACC: usize = 111; // 4: accuracy 0..1, 1 for a move that never misses
    pub const MOVE_SPREAD: usize = 115; // 4: 1 if it hits all adjacent foes / Pokémon
    pub const MOVE_SELF_ALLY: usize = 119; // 4: 1 if it targets the user, an ally or the user's side
    pub const TRUTH: usize = 126; // set on the Python side (critic observations)
    pub const TOKEN_KIND: usize = 127; // 0 Pokémon, 1 field
}

/// The volatiles a token flags, in [`off::VOLATILES`] order.
pub const VOLATILE_FLAGS: [u64; 16] = [
    PublicVolatiles::SUBSTITUTE,
    PublicVolatiles::CONFUSION,
    PublicVolatiles::TAUNT,
    PublicVolatiles::ENCORE,
    PublicVolatiles::DISABLE,
    PublicVolatiles::LEECH_SEED,
    PublicVolatiles::YAWN,
    PublicVolatiles::PERISH_SONG,
    PublicVolatiles::PROTECT,
    PublicVolatiles::HELPING_HAND,
    PublicVolatiles::TRAPPED,
    PublicVolatiles::PARTIALLY_TRAPPED,
    PublicVolatiles::COMMANDING,
    PublicVolatiles::COMMANDED,
    PublicVolatiles::CENTER_OF_ATTENTION,
    PublicVolatiles::MUST_RECHARGE,
];

const N_TYPES: usize = Type::COUNT;
const N_CONDITIONS: usize = SideCondition::ALL.len();

/// The entity-token encoder.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tokens;

impl Tokens {
    pub const SIZE: usize = SIZE;

    /// One name per float, `t{token}.{field}`.
    pub fn columns() -> Vec<String> {
        let mut names = vec![String::new(); SIZE];
        for t in 0..TOKENS {
            for k in 0..TOKEN {
                names[t * TOKEN + k] = format!("t{t}.f{k}");
            }
        }
        names
    }
}

fn weather_index(w: Weather) -> usize {
    match w {
        Weather::Sun => 0,
        Weather::Rain => 1,
        Weather::Sand => 2,
        Weather::Snow => 3,
        Weather::HarshSun => 4,
        Weather::HeavyRain => 5,
        Weather::StrongWinds => 6,
    }
}

fn terrain_index(t: Terrain) -> usize {
    match t {
        Terrain::Electric => 0,
        Terrain::Grassy => 1,
        Terrain::Misty => 2,
        Terrain::Psychic => 3,
    }
}

/// (type + 1, category + 1, accuracy, spread, self/ally) of a known move.
fn move_meta(tables: &Tables, id: pikapro_data::MoveId, facts: &MoveFacts) -> (f32, f32, f32, f32, f32) {
    let ty = if usize::from(facts.ty) < N_TYPES { f32::from(facts.ty) + 1.0 } else { 0.0 };
    let cat = f32::from(facts.category.min(2)) + 1.0;
    let acc = f32::from(facts.accuracy.min(100)) / 100.0;
    let target = tables.dex.move_(id).target;
    let spread = flag(matches!(target, MoveTarget::AllAdjacentFoes | MoveTarget::AllAdjacent));
    let self_ally = flag(matches!(
        target,
        MoveTarget::User
            | MoveTarget::AdjacentAlly
            | MoveTarget::AdjacentAllyOrSelf
            | MoveTarget::Allies
            | MoveTarget::AllySide
            | MoveTarget::AllyTeam
    ));
    (ty, cat, acc, spread, self_ally)
}

fn mon_token(m: &MonRef<'_>, tables: &Tables, o: &mut [f32]) {
    use off::*;
    if !m.present() {
        return;
    }
    if let Some(s) = m.species() {
        o[SPECIES] = (s.index() + 1) as f32;
    }
    match m.item() {
        ItemState::Unknown => {}
        ItemState::Known(i) => {
            o[ITEM] = (i.index() + 2) as f32;
            o[ITEM_KNOWN] = 1.0;
        }
        ItemState::NoItem => {
            o[ITEM] = 1.0;
            o[ITEM_KNOWN] = 1.0;
        }
        ItemState::Gone { .. } => {
            o[ITEM] = 1.0;
            o[ITEM_KNOWN] = 1.0;
            o[ITEM_GONE] = 1.0;
        }
    }
    if let AbilityState::Known(a) = m.ability() {
        o[ABILITY] = (a.index() + 1) as f32;
        o[ABILITY_KNOWN] = 1.0;
    }
    for (k, mv) in m.moves().iter().enumerate() {
        match mv.slot {
            MoveKnowledge::Unknown => {}
            MoveKnowledge::Empty => o[MOVES + k] = 1.0,
            MoveKnowledge::Known(id) => {
                let facts = tables.move_facts(id);
                o[MOVES + k] = (id.index() + 2) as f32;
                o[MOVE_KNOWN + k] = 1.0;
                o[MOVE_BP + k] = f32::from(facts.base_power) / 200.0;
                o[MOVE_PRIORITY + k] = f32::from(facts.priority) / 5.0;
                o[MOVE_PP + k] = mv.pp_frac(tables);
                o[MOVE_DISABLED + k] = flag(mv.disabled);
                let (ty, cat, acc, spread, self_ally) = move_meta(tables, id, &facts);
                o[MOVE_TYPE + k] = ty;
                o[MOVE_CAT + k] = cat;
                o[MOVE_ACC + k] = acc;
                o[MOVE_SPREAD + k] = spread;
                o[MOVE_SELF_ALLY + k] = self_ally;
            }
        }
    }
    o[PRESENT] = 1.0;
    o[OWN] = flag(m.own);
    o[ACTIVE] = flag(m.is_active());
    o[FAINTED] = flag(m.is_fainted());
    o[HP] = m.hp_frac();
    let status = m.status() as usize;
    if status > 0 {
        one_hot(&mut o[STATUS..STATUS + 6], status - 1);
    }
    o[STATUS_TURNS] = f32::from(m.status_turns().min(5)) / 5.0;
    if m.is_active() {
        for (k, b) in m.boosts().iter().enumerate() {
            o[BOOSTS + k] = f32::from(*b) / 6.0;
        }
    }
    if let Some(t) = m.types(tables) {
        let types = &mut o[TYPES..TYPES + N_TYPES];
        one_hot(types, t.set.primary as usize);
        if let Some(s) = t.set.secondary {
            one_hot(types, s as usize);
        }
        if let Some(a) = t.added {
            one_hot(types, a as usize);
        }
    }
    o[MEGA] = flag(m.is_mega() || m.terastallized());
    if let Some(slot) = m.slot {
        one_hot(&mut o[SLOT..SLOT + 2], usize::from(slot));
    }
    o[BROUGHT] = flag(m.brought);
    o[REVEALED] = flag(m.is_revealed());
    o[PREVIEWED] = flag(m.is_previewed());
    if let Some(stats) = m.exact_stats() {
        for (k, s) in stats.iter().enumerate() {
            o[STATS + k] = f32::from(*s) / 400.0;
        }
        o[HAS_STATS] = 1.0;
    }
    o[LEVEL] = f32::from(m.level()) / 100.0;
    if let Some(a) = m.active {
        for (k, v) in VOLATILE_FLAGS.iter().enumerate() {
            o[VOLATILES_OFF + k] = flag(a.volatiles.has(*v));
        }
        o[TURNS_ACTIVE] = f32::from(a.turns_active.min(5)) / 5.0;
        o[PROTECT_CHAIN] = f32::from(a.counters.protect_chain.min(3)) / 3.0;
        o[PERISH] = f32::from(a.counters.perish.min(4)) / 4.0;
        o[TAUNT_TURNS] = f32::from(a.counters.taunt_turns.min(4)) / 4.0;
        o[ENCORE_TURNS] = f32::from(a.counters.encore_turns.min(4)) / 4.0;
        o[CHOICE_LOCKED] = flag(a.choice_move.is_some());
    }
}

const VOLATILES_OFF: usize = off::VOLATILES;

/// The field token: own side, foe side, field.
fn field_token(ctx: &ViewCtx<'_>, o: &mut [f32]) {
    let mut at = 0;
    for side in 0..2 {
        let s = ctx.sides[side];
        let size = s.team_size.min(ROWS as u8);
        o[at] = f32::from(size) / 6.0;
        o[at + 1] = if size > 0 { f32::from(s.fainted.min(size)) / f32::from(size) } else { 0.0 };
        o[at + 2] = flag(s.tera_used || s.mega_used);
        at += 3;
        for c in SideCondition::ALL {
            let cond = s.conditions[c as usize];
            if cond.layers > 0 {
                o[at] = f32::from(cond.layers.min(3)) / 3.0;
                // Turns since it started; screens last 5 (8), Tailwind 4.
                o[at + N_CONDITIONS] = f32::from(cond.turns.min(8)) / 8.0;
            }
            at += 1;
        }
        at += N_CONDITIONS;
    }
    let f = ctx.view.field();
    if let Some(w) = f.weather {
        one_hot(&mut o[at..at + 7], weather_index(w));
        o[at + 7] = f32::from(f.weather_turns.min(8)) / 8.0;
    }
    at += 8;
    if let Some(t) = f.terrain {
        one_hot(&mut o[at..at + 4], terrain_index(t));
        o[at + 4] = f32::from(f.terrain_turns.min(8)) / 8.0;
    }
    at += 5;
    for (k, on) in [f.trick_room, f.gravity, f.magic_room, f.wonder_room].iter().enumerate() {
        if let Some(turns) = on {
            o[at + 2 * k] = 1.0;
            o[at + 2 * k + 1] = f32::from((*turns).min(5)) / 5.0;
        }
    }
    at += 8;
    o[at] = f32::from(ctx.view.turn().min(100)) / 100.0;
    at += 1;
    let request = match ctx.view.own.request {
        OwnRequest::Wait => 0,
        OwnRequest::TeamPreview { .. } => 1,
        OwnRequest::Move => 2,
        OwnRequest::ForceSwitch { .. } => 3,
    };
    one_hot(&mut o[at..at + 4], request);
    o[off::TOKEN_KIND] = 1.0;
}

impl Encoder for Tokens {
    fn size(&self) -> usize {
        SIZE
    }

    fn encode(&self, view: &PlayerView<'_>, tables: &Tables, out: &mut [f32]) {
        out.fill(0.0);
        let ctx = ViewCtx::new(view, tables);
        for (side, rows) in ctx.mons.iter().enumerate() {
            for (row, m) in rows.iter().enumerate() {
                let t = side * ROWS + row;
                mon_token(m, tables, &mut out[t * TOKEN..(t + 1) * TOKEN]);
            }
        }
        field_token(&ctx, &mut out[2 * ROWS * TOKEN..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_fits() {
        assert!(off::CHOICE_LOCKED < off::MOVE_TYPE);
        assert_eq!(off::MOVE_SELF_ALLY + MAX_MOVES, 123);
        assert!(off::MOVE_SELF_ALLY + MAX_MOVES <= off::TRUTH && off::TRUTH < off::TOKEN_KIND);
        // field token: 2 sides * (3 + 2*conditions) + weather 8 + terrain 5 + pseudo 8 + turn 1 + request 4
        let field = 2 * (3 + 2 * N_CONDITIONS) + 8 + 5 + 8 + 1 + 4;
        assert!(field <= off::TOKEN_KIND, "field token too long: {field}");
        assert_eq!(VOLATILE_FLAGS.len(), off::TURNS_ACTIVE - off::VOLATILES);
    }
}
