
    // ---- vgc-miku-l4 patch: search helpers ---------------------------------

    /// A determinised copy for search: `side`'s hidden set information
    /// replaced by the sets of `team` (Showdown export text, the same species
    /// in the same registration order; a Pokémon whose species differs keeps
    /// its real set) and future randomness from `seed`. `side`'s team sheet
    /// becomes `team`, so its own view shows the hypothetical sets.
    #[pyo3(signature = (side, team, seed))]
    fn determinize(&self, side: &Bound<'_, PyAny>, team: &str, seed: &Bound<'_, PyAny>) -> PyResult<PyBattle> {
        let side = side_arg(side)?;
        let format = self.game.battle.format().clone();
        let sheet = game::parse_team(team, &format).map_err(err)?;
        let sets: Vec<Option<pikapro::PokemonSet>> = sheet.team.sets.iter().cloned().map(Some).collect();
        let battle = self.game.battle.determinize(seed_arg(seed)?, side, &sets);
        let mut sheets = (*self.game.sheets).clone();
        sheets[side.index()] = sheet;
        let mut g = Game::from_battle(battle, self.game.space.clone(), Arc::new(sheets));
        g.players = self.game.players.clone();
        // The other side's memory of its own team (benched PP) is unchanged.
        let keep = side.foe().index();
        g.team[keep] = self.game.team[keep];
        Ok(PyBattle { game: g })
    }

    /// `side`'s observation with the `vgc-tokens` encoder (float32, 1664):
    /// the same values as `VecEnv(observation="tokens")` gives that player.
    /// Needs a battle that records events.
    fn encode_tokens<'py>(&self, py: Python<'py>, side: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        use pikapro_rl::encode::Encoder;
        let side = side_arg(side)?;
        let tables = pikapro_rl::tables::Tables::for_format(self.game.battle.format());
        let enc = vgc_tokens::Tokens;
        let mut out = vec![0.0f32; vgc_tokens::Tokens::SIZE];
        self.game.with_view(side, |view| enc.encode(view, &tables, &mut out)).map_err(err)?;
        Ok(PyArray1::from_vec(py, out))
    }
