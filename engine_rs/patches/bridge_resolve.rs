
// ---- vgc-miku-l4 patch: Showdown bridge -------------------------------------
// Appended to `crates/pikapro/src/resolve/mod.rs` by `engine_rs/patch_pikapro.py`.

/// What `endTurn` computes for the next turn's requests, for a battle
/// built at the start of a turn (`Battle::bridge_new`): each active
/// Pokémon's disabled moves (`DisableMove`) and traps (`TrapPokemon`).
pub(crate) fn bridge_turn_start(battle: &mut Battle) {
    for side in SideId::BOTH {
        for slot in 0..battle.format.active_per_side() {
            let pos = Position::new(side, slot as u8);
            if battle.state.at(pos).is_some_and(|m| !m.is_fainted()) {
                volatiles::disable_moves(battle, pos);
                conditions::trap_pokemon_event(battle, pos);
            }
        }
    }
}

/// Transform (Imposter or the move) as the public record shows it, for a
/// battle built by `Battle::bridge_new`: `user` takes `target`'s species,
/// stats, types and moves (5 PP each), keeping the boosts it has now.
pub(crate) fn bridge_transform(battle: &mut Battle, user: Position, target: Position) -> bool {
    let boosts = battle.state.at(user).map(|m| m.boosts);
    let ok = order::transform_into(battle, user, target, None);
    if let (true, Some(b), Some(m)) = (ok, boosts, battle.state.at_mut(user)) {
        m.boosts = b;
    }
    ok
}
