"""Wire the vgc-tokens encoder into a pikapro-engine checkout.

Usage: python patch_pikapro.py <pikapro-engine checkout> <vgc-tokens crate dir>

Copies the crate into crates/vgc-tokens, makes it a workspace member that
uses the workspace's own pikapro crates, adds it to pikapro-py, and adds
the observation names "tokens" to pikapro-py's observation_arg. Also adds
the search helpers in patches/: `Battle::determinize` in the core crate and
`Battle.determinize` / `Battle.encode_tokens` in the Python bindings.
Idempotent.
"""
import re
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
src = Path(sys.argv[2]).resolve()
dst = root / "crates" / "vgc-tokens"
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("target", "Cargo.lock"))

manifest = dst / "Cargo.toml"
text = manifest.read_text()
text = re.sub(r'^(pikapro[a-z-]*) = "=0\.3\.0"$', r"\1.workspace = true", text, flags=re.M)
manifest.write_text(text)

ws = root / "Cargo.toml"
text = ws.read_text()
if '"crates/vgc-tokens"' not in text:
    text = text.replace('"crates/pikapro-py",', '"crates/pikapro-py", "crates/vgc-tokens",', 1)
    text = text.replace(
        'pikapro-rl = { path = "crates/pikapro-rl", version = "0.3.0" }',
        'pikapro-rl = { path = "crates/pikapro-rl", version = "0.3.0" }\n'
        'vgc-tokens = { path = "crates/vgc-tokens" }',
        1,
    )
ws.write_text(text)

py = root / "crates" / "pikapro-py" / "Cargo.toml"
text = py.read_text()
if "vgc-tokens" not in text:
    text = text.replace("pikapro-view.workspace = true\n", "pikapro-view.workspace = true\nvgc-tokens.workspace = true\n", 1)
py.write_text(text)

rl = root / "crates" / "pikapro-py" / "src" / "rl.rs"
text = rl.read_text()
needle = '        other => Err(err(format!("unknown observation {other:?} (names: basic)"))),'
if needle in text:
    text = text.replace(
        needle,
        '        "tokens" => Ok((\n'
        "            Observation::new(vgc_tokens::Tokens),\n"
        '            ObsInfo { kind: "tokens".into(), size: vgc_tokens::Tokens::SIZE, columns: vgc_tokens::Tokens::columns() },\n'
        "        )),\n"
        '        other => Err(err(format!("unknown observation {other:?} (names: basic, tokens)"))),',
    )
elif '"tokens" =>' not in text:
    sys.exit("observation_arg not found: the pikapro pin changed")
rl.write_text(text)

pp = root / "crates" / "pikapro-py" / "pyproject.toml"
text = pp.read_text()
text = text.replace('features = ["python", "pyo3/abi3-py310"]', 'features = ["python", "pyo3/abi3-py310"]', 1)
pp.write_text(text)
patches = Path(__file__).resolve().parent / "patches"
MARK = "vgc-miku-l4 patch"

core = root / "crates" / "pikapro" / "src" / "battle.rs"
text = core.read_text()
if MARK not in text:
    text = text.rstrip("\n") + "\n" + (patches / "determinize.rs").read_text()
core.write_text(text)

pyb = root / "crates" / "pikapro-py" / "src" / "python.rs"
text = pyb.read_text()
anchor = "    fn __copy__(&self) -> PyBattle {\n"
if MARK not in text:
    if text.count(anchor) != 1:
        sys.exit("PyBattle.__copy__ not found: the pikapro pin changed")
    text = text.replace(anchor, (patches / "py_battle_methods.rs").read_text() + "\n" + anchor, 1)
pyb.write_text(text)
print("patched", root)

# ---- the Showdown bridge (`ChannelSession.to_battle`) ------------------------
BMARK = "vgc-miku-l4 patch: Showdown bridge"


def edit(path, pairs, mark):
    """Replace each (old, new) once, unless `mark` is already in the file."""
    text = path.read_text()
    if mark in text:
        return
    for old, new in pairs:
        if text.count(old) != 1:
            sys.exit(f"{path.name}: anchor not found once: {old[:60]!r} (the pikapro pin changed)")
        text = text.replace(old, new, 1)
    path.write_text(text)


text = core.read_text()
if BMARK not in text:
    core.write_text(text.rstrip("\n") + "\n" + (patches / "bridge_core.rs").read_text())
res = root / "crates" / "pikapro" / "src" / "resolve" / "mod.rs"
text = res.read_text()
if BMARK not in text:
    res.write_text(text.rstrip("\n") + "\n" + (patches / "bridge_resolve.rs").read_text())

# The view's row <-> registration id maps, for the bridge.
edit(
    root / "crates" / "pikapro-view" / "src" / "side.rs",
    [
        ("    pub(crate) fn row_of(&self, id: u8) -> Option<u8> {",
         "    // vgc-miku-l4 patch: Showdown bridge (pub)\n    pub fn row_of(&self, id: u8) -> Option<u8> {"),
        ("    pub(crate) fn id_of(&self, row: u8) -> Option<u8> {", "    pub fn id_of(&self, row: u8) -> Option<u8> {"),
    ],
    BMARK,
)

# The session keeps every event its channel showed, and its played team.
edit(
    root / "crates" / "pikapro-rl" / "src" / "session.rs",
    [
        ("    events: Vec<BattleEvent>,\n",
         "    events: Vec<BattleEvent>,\n    /// vgc-miku-l4 patch: Showdown bridge. Every event so far.\n    history: Vec<BattleEvent>,\n"),
        ("            events: Vec::new(),\n", "            events: Vec::new(),\n            history: Vec::new(),\n"),
        ("        for e in &self.events {\n            self.tracker.apply(e);\n        }\n",
         "        for e in &self.events {\n            self.tracker.apply(e);\n        }\n"
         "        self.history.extend(self.events.iter().cloned());\n"),
        ("    pub fn tracker(&self) -> &PublicTracker {",
         "    /// Every event the channel showed so far, in order.\n"
         "    pub fn history(&self) -> &[BattleEvent] {\n        &self.history\n    }\n\n"
         "    /// The team the player plays, as the session plays it.\n"
         "    pub fn played_team(&self) -> Option<&pikapro::Team> {\n        self.options.team.as_ref()\n    }\n\n"
         "    pub fn tracker(&self) -> &PublicTracker {"),
    ],
    BMARK,
)

shutil.copy(patches / "bridge.rs", root / "crates" / "pikapro-py" / "src" / "bridge.rs")
edit(
    root / "crates" / "pikapro-py" / "src" / "lib.rs",
    [("pub mod game;\n", "pub mod game;\n// vgc-miku-l4 patch: Showdown bridge\npub mod bridge;\n")],
    BMARK,
)
edit(
    root / "crates" / "pikapro-py" / "src" / "session.rs",
    [
        ("    #[getter]\n    fn request_kind(&self) -> &'static str {\n",
         "    /// vgc-miku-l4 patch: Showdown bridge. The battle at the start of\n"
         "    /// this turn, rebuilt from what the channel showed (see `bridge.rs`).\n"
         "    #[pyo3(signature = (seed=0))]\n"
         "    fn to_battle(&self, seed: u64) -> PyResult<crate::python::PyBattle> {\n"
         "        let game = crate::bridge::to_battle(&self.s, seed).map_err(err)?;\n"
         "        Ok(crate::python::PyBattle { game })\n"
         "    }\n\n"
         "    #[getter]\n    fn request_kind(&self) -> &'static str {\n"),
    ],
    BMARK,
)
edit(
    root / "crates" / "pikapro-py" / "python" / "pikapro" / "rl" / "session.py",
    [
        ("    @property\n    def side(self) -> Optional[str]:\n",
         "    # vgc-miku-l4 patch: Showdown bridge\n"
         "    def to_battle(self, seed: int = 0):\n"
         "        \"\"\"The battle at the start of this turn, rebuilt from what the channel\n"
         "        showed (own team exact, the opponent's hidden sets a placeholder).\"\"\"\n"
         "        return self._s.to_battle(int(seed))\n\n"
         "    @property\n    def side_index(self) -> int:\n"
         "        \"\"\"0 for p1, 1 for p2 (p1 before the side is known).\"\"\"\n"
         "        return 1 if self._s.side == \"p2\" else 0\n\n"
         "    @property\n    def side(self) -> Optional[str]:\n"),
    ],
    BMARK,
)
print("bridge patched", root)

# ---- team size rules (2+2: teams of 4) ---------------------------------------
TMARK = "vgc-miku-l4 patch: team size rules"
fmt_rs = root / "crates" / "pikapro" / "src" / "format.rs"
text = fmt_rs.read_text()
if TMARK not in text:
    fmt_rs.write_text(text.rstrip("\n") + "\n" + (patches / "team_size_core.rs").read_text())
# Python ids: `format@@@Min Team Size = 4, Max Team Size = 4`.
edit(
    root / "crates" / "pikapro-py" / "src" / "game.rs",
    [("pub fn format_by_id(id: &str) -> Result<Format, String> {\n",
      "pub fn format_by_id(id: &str) -> Result<Format, String> {\n"
      "    // vgc-miku-l4 patch: team size rules\n"
      "    if let Some((base, rules)) = id.split_once(\"@@@\") {\n"
      "        return format_by_id(base)?.with_team_size_rules(rules, true);\n"
      "    }\n")],
    TMARK,
)
# A Showdown challenge's team size rules, for ChannelSession.
edit(
    root / "crates" / "pikapro-protocol" / "src" / "channel" / "mod.rs",
    [("    found.map(|f| ShowdownFormat { best_of: custom_best_of.or(f.best_of), ..f })\n",
      "    // vgc-miku-l4 patch: team size rules\n"
      "    let found = found.and_then(|f| Some(ShowdownFormat { format: f.format.with_team_size_rules(rules, false).ok()?, ..f }));\n"
      "    found.map(|f| ShowdownFormat { best_of: custom_best_of.or(f.best_of), ..f })\n")],
    TMARK,
)
# The validator checks the team size the format's rules give.
edit(
    root / "crates" / "pikapro-validate" / "src" / "lib.rs",
    [("        Some(v) => {\n            let validator = Validator::new(v);\n",
      "        Some(mut v) => {\n"
      "            // vgc-miku-l4 patch: team size rules\n"
      "            v.min_team_size = v.min_team_size.min(format.team_size.0.max(1));\n"
      "            v.max_team_size = v.max_team_size.min(format.team_size.1);\n"
      "            let validator = Validator::new(v);\n")],
    TMARK,
)
# And so does the random team generator.
edit(
    root / "crates" / "pikapro-teams" / "src" / "lib.rs",
    [("        let vformat = ValidationFormat::for_format(format).ok_or_else(|| Error::UnknownFormat(format.id.to_owned()))?;\n",
      "        let mut vformat = ValidationFormat::for_format(format).ok_or_else(|| Error::UnknownFormat(format.id.to_owned()))?;\n"
      "        // vgc-miku-l4 patch: team size rules\n"
      "        vformat.min_team_size = vformat.min_team_size.min(format.team_size.0.max(1));\n"
      "        vformat.max_team_size = vformat.max_team_size.min(format.team_size.1);\n")],
    TMARK,
)
print("team size rules patched", root)
