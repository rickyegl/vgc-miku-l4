
// ---- vgc-miku-l4 patch: Showdown bridge -------------------------------------
//
// Appended to `crates/pikapro/src/battle.rs` by `engine_rs/patch_pikapro.py`.
// `pikapro-py`'s `bridge.rs` builds a `Battle` from what a Showdown channel
// showed one player (`ChannelSession`): these give it the crate-private
// parts it needs.

impl Battle {
    /// A battle at the start of a turn, built from `teams` without playing
    /// team preview: each side's team becomes the registered Pokémon
    /// `orders[side]` (registration indices, in Showdown's `side.pokemon`
    /// order: the active ones first), with slot `i` active when
    /// `actives[side][i]`. Both sides get [`Request::Move`]. The caller
    /// then sets the state ([`Battle::bridge_state_mut`]) and finishes with
    /// [`Battle::bridge_finish`].
    pub fn bridge_new(
        format: Format,
        teams: [Team; 2],
        orders: [&[u8]; 2],
        actives: [[bool; crate::state::MAX_ACTIVE]; 2],
        seed: Seed,
    ) -> Result<Battle, TeamError> {
        let mut b = Battle::new(format, teams, BattleOptions::new(seed))?;
        for side in SideId::BOTH {
            let s = b.state.side_mut(side);
            let old = s.team;
            let mut team: StackVec<PokemonState, { crate::state::MAX_TEAM }> = StackVec::new();
            for &id in orders[side.index()] {
                if let Some(m) = old.iter().find(|m| m.id == id) {
                    team.push(*m);
                }
            }
            s.team = team;
            for slot in 0..crate::state::MAX_ACTIVE {
                s.active[slot] = (actives[side.index()][slot] && slot < s.team.len()).then_some(slot as u8);
            }
        }
        b.queue = resolve::Queue::default();
        b.mid_turn = false;
        b.requests = [Request::Move; 2];
        b.pending = [None; 2];
        b.active_move = None;
        b.state.turn = 1;
        Ok(b)
    }

    /// Transforms the Pokémon in `user` (side, slot) into the one in
    /// `target`, as Transform or Imposter did in the real battle.
    pub fn bridge_transform(&mut self, user: (SideId, u8), target: (SideId, u8)) -> bool {
        use crate::state::Position;
        resolve::bridge_transform(self, Position::new(user.0, user.1), Position::new(target.0, target.1))
    }

    /// The state, for [`Battle::bridge_new`]'s caller to set.
    pub fn bridge_state_mut(&mut self) -> &mut BattleState {
        &mut self.state
    }

    /// Finishes a bridged battle: its event log becomes `events` (what the
    /// channel showed, so views and logs read as the real battle's), every
    /// event is consulted (abilities and items set by hand), and the
    /// requests and legal actions are computed from the state.
    pub fn bridge_finish(&mut self, events: &[BattleEvent], turn: u16) {
        self.state.turn = turn;
        self.event_filter = u128::MAX;
        self.prefixed_filter = u128::MAX;
        self.masks_memo = resolve::events::MasksMemo::EMPTY;
        self.conditions_changed();
        // Disabled moves and traps, as the end of the last turn left them
        // (their messages, if any, are not the channel's: dropped).
        self.log.set_enabled(false);
        resolve::bridge_turn_start(self);
        self.log = EventLog::new(true);
        for e in events {
            self.log.push(e.clone());
        }
        self.log.mark_sent();
        self.event_filter = u128::MAX;
        self.prefixed_filter = u128::MAX;
        self.masks_memo = resolve::events::MasksMemo::EMPTY;
        self.conditions_changed();
        // `resolve` updates the speeds when the turn's choices come in.
        self.refresh_legal();
    }
}
