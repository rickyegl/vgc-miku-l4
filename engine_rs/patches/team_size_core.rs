
// vgc-miku-l4 patch: team size rules
impl Format {
    /// This format with Showdown's team-size custom rules applied, as a
    /// challenge's `format@@@rule, rule` names them: `Min Team Size = N`,
    /// `Max Team Size = N` and `Picked Team Size = N` (N from 1 to 6). So
    /// `gen9championsvgc2026regmd@@@Min Team Size = 4, Max Team Size = 4`
    /// is Reg M-D doubles with teams of exactly 4 (2 active, 2 in back),
    /// the same id a Showdown server takes in a challenge. A rule may start
    /// with Showdown's `!!` (override the format's own value): Champions
    /// formats need `!! Min Team Size = 4` there.
    ///
    /// `strict`: any other rule is an error. Otherwise other rules are left
    /// to whoever reads them.
    pub fn with_team_size_rules(&self, rules: &str, strict: bool) -> Result<Format, String> {
        let mut f = self.clone();
        for rule in rules.split(',').map(str::trim).filter(|r| !r.is_empty()) {
            let parsed = rule.split_once('=').and_then(|(name, value)| {
                let n: u8 = value.trim().parse().ok()?;
                Some((pikapro_data::to_id(name), n))
            });
            match parsed {
                Some((name, n)) if matches!(name.as_str(), "minteamsize" | "maxteamsize" | "pickedteamsize") => {
                    if !(1..=6).contains(&n) {
                        return Err(format!("{rule:?}: a team size is 1 to 6"));
                    }
                    match name.as_str() {
                        "minteamsize" => f.team_size.0 = n,
                        "maxteamsize" => f.team_size.1 = n,
                        _ => f.team_preview = TeamPreview::Pick(n),
                    }
                }
                _ if strict => {
                    return Err(format!(
                        "unsupported rule {rule:?} (supported: Min Team Size, Max Team Size, Picked Team Size)"
                    ));
                }
                _ => {}
            }
        }
        if f.team_size.0 > f.team_size.1 {
            return Err(format!("Min Team Size {} is above Max Team Size {}", f.team_size.0, f.team_size.1));
        }
        if let TeamPreview::Pick(n) = f.team_preview
            && n > f.team_size.0.max(1)
        {
            return Err(format!("Picked Team Size {n} is above the smallest team ({})", f.team_size.0));
        }
        Ok(f)
    }
}
